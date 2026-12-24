// Static costs and logical core assignment for the FP32 npu.pipeline program.
#pragma once
#include "MatrixEngine.h"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <tuple>
#include <vector>

namespace npu {

struct MatrixProblem {
  int64_t m, n, k, biasRank;
  bool activation;
  int64_t capacity, mxu, vpu, startup, bandwidth, bankPenalty;
  int64_t cores, split, shared, sharedBandwidth, linkStartup, linkBandwidth;
  bool shrink, balance;
  int64_t promotion; // -1: compare, 0: direct, bit 0: A, bit 1: B
  BankLayout layout;
  int64_t channels, depth, retain; // -1: compare, 0: neither, 1: A, 2: B
  int64_t outputs; // 0: search the accumulator ring depth
  FabricSpec fabric;
  int64_t weightPacking = 0; // -1: auto, 0: off, 1: pre-packed B
  int64_t multicast = 0;     // -1: auto, 0: off, 1: wave panel multicast
  int64_t prefetch = -1; // -2: auto, -1: default (stages - 1), >=0: explicit lookahead
  PEDataflow dataflow = PEDataflow::Throughput;
  int64_t vpuLatency = 0, vpuInterval = 1;

  Hardware hardware() const {
    return {mxu, vpu, startup, bandwidth, bankPenalty, sharedBandwidth, linkStartup, linkBandwidth,
            layout, dataflow, false, vpuLatency, vpuInterval};
  }
};

struct MatrixCost : MatrixMetrics {
  int64_t bm, bn, bk, stages;
  bool swizzle;
  int64_t bytes, split, groupM, groupN, promotion;
  bool balanced = false, panelAffinity = false;
  int64_t padding = 0, retain = 0, outputs = 1, mapping = 0;
  int64_t routing = 0, prefetch = 0;
  bool weightPacking = false, multicast = false;

  auto rank() const {
    return std::make_tuple(makespan, bytes, split, stages, bm, bn, bk, swizzle, promotion, retain,
                           outputs, mapping, routing, weightPacking, multicast, prefetch);
  }
};

struct Assignment {
  int64_t row, col;
  std::vector<int64_t> cores;
};

// Contiguous, nonempty K partitions. Earlier cores take the extra tiles.
inline int64_t splitStart(int64_t count, int64_t split, int64_t part) {
  return part * (count / split) + std::min(part, count % split);
}

// The accumulator stays live while bias reuses the dead A/B rings.
inline int64_t availableSlots(int64_t capacity, int64_t acc, int64_t pair, int64_t bias) {
  int64_t space = capacity / 4 - acc;
  return space >= bias ? space / pair : 0;
}

inline bool validXorWidth(int64_t cols) {
  int64_t phase = std::min<int64_t>(16, cols);
  return (phase & (phase - 1)) == 0 && cols % phase == 0;
}

// Keep full-K A/B panels in shared SRAM until all their output tiles finish.
// Minimize HBM input words, then the number of panel loads.
inline bool chooseGroup(const MatrixProblem &p, MatrixCost &c) {
  const int64_t rows = ceilRatio(p.m, c.bm), cols = ceilRatio(p.n, c.bn);
  if (!c.promotion) {
    c.groupM = rows;
    c.groupN = cols;
    return true;
  }
  int64_t space = p.shared / 4 / p.k;
  // A alone can be shared across all N tiles, B across all M tiles.
  if (c.promotion == 1 || c.promotion == 2) {
    c.groupM = c.promotion == 2 || p.m <= space ? rows : space / c.bm;
    c.groupN = c.promotion == 1 || p.n <= space ? cols : space / c.bn;
    return c.groupM > 0 && c.groupN > 0;
  }
  std::pair<int64_t, int64_t> best{INT64_MAX, INT64_MAX};
  for (int64_t i = 1; i <= rows; ++i) {
    int64_t left = space - std::min(p.m, i * c.bm);
    int64_t j = left >= p.n ? cols : left / c.bn;
    if (j < 1)
      break;
    int64_t x = ceilRatio(rows, i), y = ceilRatio(cols, j);
    auto rank = std::make_pair(x * p.n + y * p.m, x * y);
    if (rank < best) {
      best = rank;
      c.groupM = i;
      c.groupN = j;
    }
  }
  return c.groupM > 0;
}

inline int64_t ringSlots(const MatrixProblem &p, const MatrixCost &c, int operand) {
  return c.retain == operand ? std::max(c.stages, ceilRatio(p.k, c.bk)) : c.stages;
}

inline int64_t inputWords(const MatrixProblem &p, const MatrixCost &c) {
  return (ringSlots(p, c, 1) * c.bm + ringSlots(p, c, 2) * c.bn) * c.bk;
}

inline int64_t storage(const MatrixCost &c, int64_t words, int64_t bias) {
  // Retained inputs are live across the bias load.
  return 4 * (c.outputs * c.bm * c.bn +
              (c.retain || c.outputs > 1 ? words + c.outputs * bias : std::max(words, bias)));
}

inline BankCost accessCost(const MatrixProblem &p, const MatrixCost &c, int64_t t,
                           int64_t m, int64_t n, int64_t k, int64_t hit = 0) {
  int64_t a = (t % ringSlots(p, c, 1)) * c.bm * c.bk;
  int64_t b = ringSlots(p, c, 1) * c.bm * c.bk + c.padding / 4 + (t % ringSlots(p, c, 2)) * c.bk * c.bn;
  Swizzle sa{c.swizzle ? std::min<int64_t>(16, c.bk) : 1};
  Swizzle sb{c.swizzle ? std::min<int64_t>(16, c.bn) : 1};
  return matrixBanks(p.layout, sa, sb, a, b, m, n, k, c.bk, c.bn, hit, c.weightPacking);
}

// One bank period covers every possible phase of B relative to A.
inline void placeRings(const MatrixProblem &p, MatrixCost &c, int64_t bias) {
  if (!p.layout.banks || !p.layout.optimize || !p.bankPenalty)
    return;
  int64_t best = INT64_MAX, selected = 0;
  int64_t words = inputWords(p, c);
  for (int64_t i = 0; i < p.layout.banks; ++i) {
    int64_t bytes = storage(c, words + i, bias);
    if (bytes > p.capacity)
      break;
    c.padding = 4 * i;
    int64_t stalls = 0;
    for (int64_t t = 0; t < std::min(c.stages, ceilRatio(p.k, c.bk)); ++t) {
      auto cost = accessCost(p, c, t, c.bm, c.bn, c.bk);
      stalls += cost.read + cost.write;
    }
    if (stalls < best) {
      best = stalls;
      selected = c.padding;
      c.bytes = bytes;
    }
    if (!best)
      break;
  }
  c.padding = selected;
}

// Emit the same K-loop order for native MLIR operations and timing-only trials.
template <typename Issue, typename Consume>
inline void pipelineK(int64_t begin, int64_t end, int64_t prefetch, Issue issue, Consume consume) {
  int64_t next = begin;
  for (int64_t t = begin; t < end; ++t) {
    while (next < end && next <= t + prefetch)
      issue(next++);
    consume(t);
  }
}

// Instruction sequences are cached by active shape and panel residency.
// The simulator owns the clocks, completion tickets and unit service times.
// Mirror the VMEM ranges of ISA view() in the data-free scheduler.
struct OutputPorts {
  PortUse acc, epilogue, store, biasLoad, biasAdd;
};

inline OutputPorts outputPorts(const MatrixProblem &p, const MatrixCost &c, int64_t m, int64_t n,
                               int64_t slot) {
  OutputPorts out;
  if (!p.layout.contend) return out;
  auto stride = c.bm * c.bn;
  auto base = c.bytes / 4 - (c.outputs - slot) * stride;
  out.acc.add(p.layout, true, base, m * c.bn);
  out.store.add(p.layout, false, base, m * c.bn);
  out.epilogue = {out.store.read, out.acc.write};
  out.biasAdd = out.epilogue;
  if (p.biasRank) {
    auto bias = c.retain || c.outputs > 1 ? inputWords(p, c) + c.padding / 4 : 0;
    bias += slot * (p.biasRank == 1 ? c.bn : stride);
    out.biasLoad.add(p.layout, true, bias, p.biasRank == 1 ? n : m * n);
    out.biasAdd.read |= out.biasLoad.write;
  }
  return out;
}

struct PartitionWork {
  std::vector<MatrixStep> steps;
  std::vector<PortUse> inputs;

  void submit(MatrixEngine &engine, int64_t core, int64_t prefetch, const OutputPorts &out) const {
    engine.beginPartition(core, steps.front());
    std::vector<Timing::Id> loads;
    loads.reserve(steps.size());
    auto issue = [&](int64_t i) {
      if (!inputs.empty()) engine.ports = {{}, inputs[i].write};
      loads.push_back(engine.loadPair(core, steps[i]));
    };
    pipelineK(0, steps.size(), prefetch, issue, [&](int64_t i) {
      engine.issue(core, Timing::InputWait, 0, 0, 0, false, loads[i]);
      if (!inputs.empty()) engine.ports = {inputs[i].read, out.acc.write};
      engine.compute(core, steps[i]);
    });
  }
};

inline PartitionWork partitionWork(const MatrixProblem &p, const MatrixCost &c, int64_t m,
                                   int64_t n, int64_t begin, int64_t end, int64_t hit,
                                   int64_t mcastMask = 0) {
  PartitionWork w;
  w.steps.reserve(end - begin);
  for (int64_t t = begin; t < end; ++t) {
    int64_t k = p.shrink ? std::min(c.bk, p.k - t * c.bk) : c.bk;
    if (p.layout.contend) {
      auto a = (t % ringSlots(p, c, 1)) * c.bm * c.bk;
      auto b = ringSlots(p, c, 1) * c.bm * c.bk + c.padding / 4 + (t % ringSlots(p, c, 2)) * c.bk * c.bn;
      PortUse use;
      use.add(p.layout, false, a, m * c.bk);
      use.add(p.layout, false, b, k * c.bn);
      if (hit != 1) use.add(p.layout, true, a, m * c.bk);
      if (hit != 2) use.add(p.layout, true, b, k * c.bn);
      w.inputs.push_back(use);
    }
    w.steps.push_back(p.hardware().step(m, n, k, accessCost(p, c, t, m, n, k, hit),
                                        c.promotion, hit, mcastMask));
  }
  return w;
}

struct TileWork {
  std::vector<PartitionWork> cold, warm;
  int64_t count, biasBytes;
  bool activation;
  std::vector<OutputPorts> ports;
  MatrixMetrics isolated;

  Timing::Id output(MatrixEngine &engine, const std::vector<int64_t> &ids, bool overlap, int64_t slot) const {
    const auto &out = ports[slot];
    engine.ports = out.acc;
    auto owner = ids.front();
    if (ids.size() > 1) {
      engine.barrier(ids, false);
      for (size_t i = 1; i < ids.size(); ++i)
        engine.reduce(owner, ids[i], count);
      engine.barrier(ids, false);
    }
    Timing::Id chain = 0;
    if (biasBytes) {
      engine.ports = out.biasLoad;
      engine.bias(owner, biasBytes);
      engine.ports = out.biasAdd;
      chain = engine.epilogue(owner, count, overlap);
    }
    if (activation) {
      engine.ports = out.epilogue;
      chain = engine.epilogue(owner, count, overlap, chain);
    }
    engine.ports = out.store;
    return engine.store(owner, 4 * count, overlap, chain);
  }
};

inline TileWork tileWork(const MatrixProblem &p, const MatrixCost &c, int64_t m, int64_t n, bool measure) {
  TileWork w;
  int64_t count = ceilRatio(p.k, c.bk), acc = m * n;
  w.count = acc;
  w.biasBytes = 4 * (p.biasRank == 2 ? acc : (p.biasRank == 1 ? n : 0));
  w.activation = p.activation;
  for (int64_t slot = 0; slot < c.outputs; ++slot)
    w.ports.push_back(outputPorts(p, c, m, n, slot));
  for (int64_t part = 0; part < c.split; ++part) {
    int64_t begin = splitStart(count, c.split, part), end = splitStart(count, c.split, part + 1);
    w.cold.push_back(partitionWork(p, c, m, n, begin, end, 0));
    if (c.retain)
      w.warm.push_back(partitionWork(p, c, m, n, begin, end, c.retain));
  }
  if (measure) {
    MatrixEngine local(p.hardware(), {}, 0, c.split, p.channels, p.depth);
    std::vector<int64_t> group;
    for (int64_t i = 0; i < c.split; ++i) {
      group.push_back(i);
      w.cold[i].submit(local, i, c.prefetch, w.ports.front());
    }
    w.output(local, group, false, 0);
    w.isolated = local.complete();
  }
  return w;
}

// All split participants hold their private accumulators until the reduction
// completes. Only the owner executes the epilogue and the output store.
inline void scheduleGrid(const MatrixProblem &p, MatrixCost &c, bool balance,
                         std::vector<Assignment> *plan = nullptr) {
  c.balanced = balance;
  int64_t rows = ceilRatio(p.m, c.bm), cols = ceilRatio(p.n, c.bn);
  bool tailM = p.shrink && p.m % c.bm, tailN = p.shrink && p.n % c.bn;
  TileWork work[2][2];
  bool simple = p.cores == 1 && !c.promotion && !c.retain && c.outputs == 1 && !p.fabric.hbm && !c.multicast;
  for (int i = 0; i <= tailM; ++i)
    for (int j = 0; j <= tailN; ++j) {
      auto &w = work[i][j];
      w = tileWork(p, c, i ? p.m % c.bm : c.bm, j ? p.n % c.bn : c.bn, simple || balance);
      int64_t copies = (i ? 1 : rows - tailM) * (j ? 1 : cols - tailN);
      if (simple)
        c.repeat(w.isolated, copies);
    }
  if (simple)
    return;

  std::vector<int64_t> resident(c.retain ? p.cores * c.split : 0, -1);
  auto physical = p.fabric.order(p.cores, c.mapping);
  // Greedy placement uses local issue times. The final score always includes
  // all configured resources, including shared HBM and directed links.
  MatrixEngine engine(p.hardware(), plan ? FabricSpec{} : p.fabric, c.routing, p.cores, p.channels, p.depth);
  std::optional<MatrixEngine> local;
  if (balance && p.fabric.hbm && !plan)
    local.emplace(p.hardware(), FabricSpec{}, 0, p.cores, p.channels, p.depth);
  auto &placement = local ? *local : engine;
  if (balance && p.fabric.hbm)
    placement.estimateDistances(p.fabric);
  std::vector<int64_t> group(c.split), ids(p.cores), visits(p.cores);
  std::vector<Timing::Id> released(p.cores * c.outputs), localReleased(local ? released.size() : 0);
  std::iota(ids.begin(), ids.end(), 0);
  int64_t next = 0;
  int64_t waveCount = 0;
  std::vector<int64_t> waveRows, waveCols;
  int64_t countK = ceilRatio(p.k, c.bk);
  for (int64_t r = 0; r < rows; r += c.groupM)
    for (int64_t s = 0; s < cols; s += c.groupN) {
      int64_t endM = std::min(rows, r + c.groupM), endN = std::min(cols, s + c.groupN);
      if (c.promotion) {
        int64_t m = std::min(p.m, endM * c.bm) - r * c.bm;
        int64_t n = std::min(p.n, endN * c.bn) - s * c.bn;
        int64_t size = 4 * p.k * ((c.promotion & 1 ? m : 0) + (c.promotion & 2 ? n : 0));
        engine.stagePanel(size);
        if (local)
          local->stagePanel(size);
      }
      struct Job { int64_t row, col; const TileWork *work; };
      std::vector<Job> jobs;
      for (int64_t i = r; i < endM; ++i)
        for (int64_t j = s; j < endN; ++j)
          jobs.push_back({i, j, &work[tailM && i == rows - 1][tailN && j == cols - 1]});
      if (c.retain == 2)
        std::stable_sort(jobs.begin(), jobs.end(), [](const Job &a, const Job &b) {
          return a.col < b.col;
        });
      if (balance)
        std::stable_sort(jobs.begin(), jobs.end(), [](const Job &a, const Job &b) {
          return a.work->isolated.makespan > b.work->isolated.makespan;
        });
      for (const auto &job : jobs) {
        if (c.panelAffinity) {
          // Bind all outputs that share a retained input panel to its owner.
          // With one K partition the same VMEM ring then services every hit.
          int64_t panel = c.retain == 1 ? job.row : job.col;
          ids[0] = panel % p.cores;
        } else if (balance)
          std::partial_sort(ids.begin(), ids.begin() + c.split, ids.end(), [&](auto a, auto b) {
            return std::make_pair(placement.cursor(physical[a]), a) <
                   std::make_pair(placement.cursor(physical[b]), b);
          });
        else
          for (int64_t i = 0; i < c.split; ++i)
            ids[i] = next++ % p.cores;
        for (int64_t i = 0; i < c.split; ++i)
          group[i] = physical[ids[i]];
        if (plan) {
          plan->push_back({job.row, job.col, group});
          if (!balance)
            continue;
        }
        const auto &w = *job.work;
        int64_t mcastMask = 0;
        if (c.multicast && p.cores > 1 && c.split == 1) {
          if (waveCount % p.cores == 0) {
            waveRows.clear();
            waveCols.clear();
          }
          if (std::find(waveRows.begin(), waveRows.end(), job.row) != waveRows.end())
            mcastMask |= 1;
          else
            waveRows.push_back(job.row);
          if (std::find(waveCols.begin(), waveCols.end(), job.col) != waveCols.end())
            mcastMask |= 2;
          else
            waveCols.push_back(job.col);
          ++waveCount;
        }
        for (int64_t i = 0; i < c.split; ++i) {
          bool hit = false;
          if (c.retain) {
            auto &tag = resident[ids[i] * c.split + i];
            int64_t panel = c.retain == 1 ? job.row : job.col;
            hit = tag == panel;
            tag = panel;
          }
          PartitionWork mcastPart;
          const PartitionWork *partPtr = nullptr;
          if (mcastMask) {
            int64_t tm = (tailM && job.row == rows - 1) ? p.m % c.bm : c.bm;
            int64_t tn = (tailN && job.col == cols - 1) ? p.n % c.bn : c.bn;
            mcastPart = partitionWork(p, c, tm, tn, 0, countK, hit ? c.retain : 0, mcastMask);
            partPtr = &mcastPart;
          } else {
            partPtr = &(hit ? w.warm[i] : w.cold[i]);
          }
          const auto &part = *partPtr;
          int64_t id = ids[i], slot = visits[id]++ % c.outputs;
          auto submit = [&](MatrixEngine &clock, auto &slots) {
            auto &release = slots[id * c.outputs + slot];
            if (release) {
              clock.issue(group[i], Timing::OutputWait, 0, 0, 0, false, release);
              release = 0;
            }
            part.submit(clock, group[i], c.prefetch, w.ports[slot]);
          };
          submit(engine, released);
          if (local)
            submit(*local, localReleased);
        }
        auto owner = ids.front();
        auto output = [&](MatrixEngine &clock, auto &slots) {
          auto done = w.output(clock, group, c.outputs > 1, (visits[owner] - 1) % c.outputs);
          if (c.outputs > 1)
            slots[owner * c.outputs + (visits[owner] - 1) % c.outputs] = done;
        };
        output(engine, released);
        if (local)
          output(*local, localReleased);
      }
    }
  if (!plan)
    static_cast<MatrixMetrics &>(c) = engine.complete();
}

inline void scoreTile(const MatrixProblem &p, int64_t bm, int64_t bn, int64_t bk,
                      int64_t stages, bool swizzle, std::vector<MatrixCost> &costs) {
  int64_t acc = bm * bn, pair = (bm + bn) * bk;
  int64_t bias = p.biasRank == 2 ? acc : (p.biasRank == 1 ? bn : 0);
  if (availableSlots(p.capacity, acc, pair, bias) < stages)
    return;
  int64_t bytes = 4 * (acc + std::max(bias, stages * pair));
  int64_t count = ceilRatio(p.k, bk);
  int64_t outputs = ceilRatio(p.m, bm) * ceilRatio(p.n, bn);
  int64_t limit = std::min(p.cores, count);
  if (p.split > limit)
    return;
  // Bound all serialized work (including staging and reduction) before i64 arithmetic.
  __int128 vectorExtra = p.vpuLatency + __int128(acc) * (p.vpuInterval - 1);
  __int128 perStep = __int128(acc) * bk + (p.layout.banks ? 4 * p.layout.lanes : 30) * p.bankPenalty + 8 * pair +
                     2 * p.startup + p.linkStartup + 5 * acc + vectorExtra;
  // Every streaming tick has at least one MAC. Weight shifts are extra.
  if (p.dataflow == PEDataflow::WeightStationary)
    perStep += __int128(bk) * bn;
  if (p.fabric.hbm)
    perStep += (__int128(p.cores) + 1) * (16 * pair + 16 * acc + 4 * p.fabric.hop);
  if ((perStep * count + 10 * acc + 2 * (p.startup + vectorExtra)) > INT64_MAX / outputs)
    return;
  for (int64_t mode = 0; mode <= 3; ++mode) {
    if (p.promotion != -1 && p.promotion != mode)
      continue;
    if (mode && !p.shared)
      continue;
    for (int64_t retain = 0; retain <= 2; ++retain) {
      if (p.retain != -1 && p.retain != retain)
        continue;
      if (p.retain == -1 && ((retain == 1 && p.n <= bn) || (retain == 2 && p.m <= bm)))
        continue;
      int64_t maxOutputs = p.outputs ? p.outputs : std::min<int64_t>(3, outputs);
      for (int64_t slots = p.outputs ? p.outputs : 1; slots <= maxOutputs; ++slots) {
        MatrixCost base{{}, bm, bn, bk, stages, swizzle, bytes, 1, 0, 0, mode};
        base.retain = retain;
        base.outputs = slots;
        int64_t words = inputWords(p, base);
        if (words > p.capacity / 4 || (base.bytes = storage(base, words, bias)) > p.capacity)
          continue;
        if (!chooseGroup(p, base))
          continue;
        // Only tiles in the same group see the staged panel before it is replaced.
        bool reuse = ((mode & 1) && base.groupN > 1) || ((mode & 2) && base.groupM > 1);
        if (p.promotion == -1 && mode && !reuse)
          continue;
        for (int64_t mapping = 0; mapping <= 2; ++mapping) {
          if (p.fabric.mapping != -1 && p.fabric.mapping != mapping)
            continue;
          base.mapping = mapping;
          for (int64_t routing = 0; routing <= 2; ++routing) {
            if (p.fabric.routing != -1 && p.fabric.routing != routing)
              continue;
            if (!p.fabric.hbm && routing != 0)
              continue;
            base.routing = routing;
            for (int64_t pack = 0; pack <= 1; ++pack) {
              if (p.weightPacking != -1 && p.weightPacking != pack)
                continue;
              MatrixCost packedBase = base;
              packedBase.weightPacking = bool(pack);
              placeRings(p, packedBase, bias);
              for (int64_t mcast = 0; mcast <= 1; ++mcast) {
                if (p.multicast != -1 && p.multicast != mcast)
                  continue;
                if (mcast && (p.cores <= 1 || mode == 3))
                  continue;
                packedBase.multicast = bool(mcast);
                int64_t minP = p.prefetch == -2 ? 0 : (p.prefetch == -1 ? stages - 1 : std::min(p.prefetch, stages - 1));
                int64_t maxP = p.prefetch == -2 ? stages - 1 : minP;
                for (int64_t pref = minP; pref <= maxP; ++pref) {
                  packedBase.prefetch = pref;
                  for (int64_t split = p.split ? p.split : 1; split <= (p.split ? p.split : limit); ++split) {
                    if (mcast && split > 1)
                      continue;
                    packedBase.split = split;
                    MatrixCost cyclic = packedBase;
                    scheduleGrid(p, cyclic, false);
                    bool uneven = p.shrink && (p.m % bm || p.n % bn);
                    if (p.balance && p.cores > 1 && (uneven || split > 1 || mcast)) {
                      MatrixCost greedy = packedBase;
                      scheduleGrid(p, greedy, true);
                      if (greedy.makespan < cyclic.makespan)
                        cyclic = greedy;
                    }
                    if (p.balance && p.cores > 1 && split == 1 && retain) {
                      MatrixCost pinned = packedBase;
                      pinned.panelAffinity = true;
                      scheduleGrid(p, pinned, false);
                      if (std::tie(pinned.makespan, pinned.hbmRead) < std::tie(cyclic.makespan, cyclic.hbmRead))
                        cyclic = pinned;
                    }
                    costs.push_back(cyclic);
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

inline std::vector<MatrixCost> rankTiles(const MatrixProblem &p, int64_t bm, int64_t bn,
                                         int64_t bk, int64_t stages, int64_t swizzle) {
  std::vector<MatrixCost> costs;
  // Zero marks an unspecified dimension. Descend to sub-MXU sizes only if nothing fits.
  for (int64_t d = p.mxu; d && costs.empty(); d /= 2) {
    auto sizes = [d](int64_t fixed, bool reduction = false) {
      if (fixed)
        return std::vector<int64_t>{fixed};
      std::vector<int64_t> values;
      for (int64_t factor = 1; factor <= (reduction ? 2 : 4); factor *= 2)
        if (d * factor <= INT32_MAX)
          values.push_back(d * factor);
      return values;
    };
    auto ms = sizes(bm), ns = sizes(bn), ks = sizes(bk, true);
    for (int64_t m : ms)
      for (int64_t n : ns)
        for (int64_t k : ks) {
          int64_t limit = stages ? stages : std::min<int64_t>(3, ceilRatio(p.k, k));
          for (int64_t s = stages ? stages : 1; s <= limit; ++s)
            for (bool xorLayout : {false, true}) {
              if (swizzle != -1 && swizzle != xorLayout)
                continue;
              if (xorLayout && (!validXorWidth(n) || !validXorWidth(k)))
                continue;
              scoreTile(p, m, n, k, s, xorLayout, costs);
            }
        }
  }
  std::sort(costs.begin(), costs.end(), [](const auto &a, const auto &b) {
    return a.rank() < b.rank();
  });
  return costs;
}

} // namespace npu
