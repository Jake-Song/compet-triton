// Static costs and logical core assignment for the FP32 npu.pipeline program.
#pragma once
#include "BankLayout.h"

#include <algorithm>
#include <cstdint>
#include <numeric>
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
};

struct MatrixCost {
  int64_t bm, bn, bk, stages;
  bool swizzle;
  int64_t bytes, split, groupM, groupN, promotion;
  int64_t sharedBytes = 0, hbmRead = 0;
  int64_t mxu = 0, bank = 0, wait = 0, epilogue = 0, store = 0;
  int64_t reduction = 0, staging = 0, makespan = 0;
  bool balanced = false;
  int64_t padding = 0, writeStalls = 0;

  auto rank() const {
    return std::make_tuple(makespan, bytes, split, stages, bm, bn, bk, swizzle, promotion);
  }
};

struct Assignment {
  int64_t row, col;
  std::vector<int64_t> cores;
};

inline int64_t ceilRatio(int64_t n, int64_t d) { return n ? 1 + (n - 1) / d : 0; }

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

// One simultaneous column read, 32 FP32 banks and at most 16 rows.
// Shrinking the active region leaves the physical ring stride unchanged.
inline int64_t bankWays(int64_t rows, int64_t cols, bool swizzle) {
  int hits[32] = {}, worst = 0;
  for (int64_t r = 0; r < std::min<int64_t>(rows, 16); ++r) {
    int64_t col = swizzle ? r % std::min<int64_t>(16, cols) : 0;
    worst = std::max(worst, ++hits[(r * cols + col) % 32]);
  }
  return worst;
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

inline BankCost accessCost(const MatrixProblem &p, const MatrixCost &c, int64_t t,
                           int64_t m, int64_t n, int64_t k) {
  if (!p.layout.banks)
    return {bankWays(m, c.bk, c.swizzle) + bankWays(k, c.bn, c.swizzle) - 2, 0};
  int64_t a = (t % c.stages) * c.bm * c.bk;
  int64_t b = c.stages * c.bm * c.bk + c.padding / 4 + (t % c.stages) * c.bk * c.bn;
  return matrixBanks(p.layout, c.swizzle, a, b, m, n, k, c.bk, c.bn);
}

// One bank period covers every possible phase of B relative to A.
inline void placeRings(const MatrixProblem &p, MatrixCost &c, int64_t bias) {
  if (!p.layout.banks || !p.layout.optimize || !p.bankPenalty)
    return;
  int64_t best = INT64_MAX, selected = 0;
  int64_t words = c.stages * (c.bm + c.bn) * c.bk;
  for (int64_t i = 0; i < p.layout.banks; ++i) {
    int64_t bytes = 4 * (c.bm * c.bn + std::max(words + i, bias));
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

struct TileWork {
  std::vector<int64_t> partials;
  int64_t writeStalls = 0;
  int64_t mxu = 0, bank = 0, wait = 0, epilogue = 0, store = 0, reduce = 0, hbmRead = 0;

  int64_t duration() const {
    return *std::max_element(partials.begin(), partials.end()) + reduce + epilogue + store;
  }
};

// A grid has at most four distinct output shapes, including the corner.
inline TileWork tileWork(const MatrixProblem &p, const MatrixCost &c, int64_t m, int64_t n) {
  TileWork w;
  int64_t count = ceilRatio(p.k, c.bk), acc = m * n;
  int64_t bias = p.biasRank == 2 ? acc : (p.biasRank == 1 ? n : 0);
  int64_t vpu = ceilRatio(acc, p.vpu);
  w.hbmRead = 4 * bias;
  w.epilogue = bias ? p.startup + ceilRatio(4 * bias, p.bandwidth) + vpu : 0;
  if (p.activation)
    w.epilogue += vpu;
  w.store = p.startup + ceilRatio(4 * acc, p.bandwidth);
  w.reduce = (c.split - 1) * (p.linkStartup + ceilRatio(4 * acc, p.linkBandwidth) + vpu);
  for (int64_t part = 0; part < c.split; ++part) {
    int64_t begin = splitStart(count, c.split, part), end = splitStart(count, c.split, part + 1);
    std::vector<int64_t> release(std::min(end - begin, c.stages), 0);
    int64_t core = 0, bus = 0;
    for (int64_t t = begin; t < end; ++t) {
      int64_t k = p.shrink ? std::min(c.bk, p.k - t * c.bk) : c.bk;
      // One input DMA port serializes both legs of a mixed-source pair.
      int64_t shared = 4 * k * ((c.promotion & 1 ? m : 0) + (c.promotion & 2 ? n : 0));
      int64_t direct = 4 * (m + n) * k - shared;
      w.hbmRead += direct;
      int64_t transfer = ceilRatio(direct, p.bandwidth) + ceilRatio(shared, p.sharedBandwidth);
      int64_t mxu = ceilRatio(acc * k, p.mxu * p.mxu);
      auto access = accessCost(p, c, t, m, n, k);
      int64_t bank = access.read * p.bankPenalty;
      transfer += access.write * p.bankPenalty;
      w.writeStalls += access.write * p.bankPenalty;
      // DMA can issue when the previous occupant of this slot retires.
      int64_t &issue = release[(t - begin) % c.stages];
      bus = std::max(bus, issue) + transfer;
      int64_t ready = std::max({core, issue + (direct ? p.startup : 0), bus});
      w.wait += ready - core;
      w.mxu += mxu;
      w.bank += bank;
      issue = core = ready + mxu + bank;
    }
    w.partials.push_back(core);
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
  int64_t serial = 0;
  for (int i = 0; i <= tailM; ++i)
    for (int j = 0; j <= tailN; ++j) {
      auto &w = work[i][j];
      w = tileWork(p, c, i ? p.m % c.bm : c.bm, j ? p.n % c.bn : c.bn);
      int64_t copies = (i ? 1 : rows - tailM) * (j ? 1 : cols - tailN);
      c.hbmRead += copies * w.hbmRead;
      c.mxu += copies * w.mxu;
      c.bank += copies * w.bank;
      c.writeStalls += copies * w.writeStalls;
      c.wait += copies * w.wait;
      c.reduction += copies * w.reduce;
      c.epilogue += copies * w.epilogue;
      c.store += copies * w.store;
      serial += copies * w.duration();
    }
  if (p.cores == 1 && !c.promotion) {
    c.makespan = serial;
    return;
  }

  std::vector<int64_t> clocks(p.cores, 0), ids(p.cores);
  std::iota(ids.begin(), ids.end(), 0);
  int64_t next = 0;
  for (int64_t r = 0; r < rows; r += c.groupM)
    for (int64_t s = 0; s < cols; s += c.groupN) {
      int64_t endM = std::min(rows, r + c.groupM), endN = std::min(cols, s + c.groupN);
      if (c.promotion) {
        int64_t m = std::min(p.m, endM * c.bm) - r * c.bm;
        int64_t n = std::min(p.n, endN * c.bn) - s * c.bn;
        int64_t size = 4 * p.k * ((c.promotion & 1 ? m : 0) + (c.promotion & 2 ? n : 0));
        c.sharedBytes = std::max(c.sharedBytes, size);
        c.hbmRead += size;
        int64_t load = p.startup + ceilRatio(size, p.bandwidth);
        c.staging += load;
        std::fill(clocks.begin(), clocks.end(), c.makespan + load);
      }
      struct Job { int64_t row, col; const TileWork *work; };
      std::vector<Job> jobs;
      for (int64_t i = r; i < endM; ++i)
        for (int64_t j = s; j < endN; ++j)
          jobs.push_back({i, j, &work[tailM && i == rows - 1][tailN && j == cols - 1]});
      if (balance)
        std::stable_sort(jobs.begin(), jobs.end(), [](const Job &a, const Job &b) {
          return a.work->duration() > b.work->duration();
        });
      for (const auto &job : jobs) {
        if (balance)
          std::partial_sort(ids.begin(), ids.begin() + c.split, ids.end(), [&](auto a, auto b) {
            return std::tie(clocks[a], a) < std::tie(clocks[b], b);
          });
        else
          for (int64_t i = 0; i < c.split; ++i)
            ids[i] = next++ % p.cores;
        const auto &w = *job.work;
        int64_t ready = 0;
        for (int64_t i = 0; i < c.split; ++i)
          ready = std::max(ready, clocks[ids[i]] + w.partials[i]);
        for (int64_t i = 0; i < c.split; ++i)
          clocks[ids[i]] = ready + w.reduce;
        clocks[ids[0]] += w.epilogue + w.store;
        c.makespan = std::max(c.makespan, clocks[ids[0]]);
        if (plan)
          plan->push_back({job.row, job.col, {ids.begin(), ids.begin() + c.split}});
      }
    }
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
  __int128 perStep = __int128(acc) * bk + (p.layout.banks ? 4 * p.layout.lanes : 30) * p.bankPenalty + 8 * pair +
                     2 * p.startup + p.linkStartup + 5 * acc;
  if ((perStep * count + 10 * acc + 2 * p.startup) > INT64_MAX / outputs)
    return;
  for (int64_t mode = 0; mode <= 3; ++mode) {
    if (p.promotion != -1 && p.promotion != mode)
      continue;
    if (mode && !p.shared)
      continue;
    MatrixCost base{bm, bn, bk, stages, swizzle, bytes, 1, 0, 0, mode};
    placeRings(p, base, bias);
    if (!chooseGroup(p, base))
      continue;
    // Only tiles in the same group see the staged panel before it is replaced.
    bool reuse = ((mode & 1) && base.groupN > 1) || ((mode & 2) && base.groupM > 1);
    if (p.promotion == -1 && mode && !reuse)
      continue;
    for (int64_t split = p.split ? p.split : 1; split <= (p.split ? p.split : limit); ++split) {
      base.split = split;
      MatrixCost cyclic = base;
      scheduleGrid(p, cyclic, false);
      bool uneven = p.shrink && (p.m % bm || p.n % bn);
      if (p.balance && p.cores > 1 && (uneven || split > 1)) {
        MatrixCost greedy = base;
        scheduleGrid(p, greedy, true);
        if (greedy.makespan < cyclic.makespan)
          cyclic = greedy;
      }
      costs.push_back(cyclic);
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
