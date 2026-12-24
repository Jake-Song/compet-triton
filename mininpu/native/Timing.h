// Physical core numbering and dependency-aware timing for a directed mesh.
#pragma once

#include "Hardware.h"
#include "VectorPipeline.h"
#include "LocalMemory.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace npu {

struct FabricSpec {
  int64_t cols, home, hbm, link, hop, mapping;
  int64_t routing = 0; // -1: auto, 0: xy, 1: yx, 2: adaptive
  bool contendHBM = true, contendNoC = true;

  bool valid(int64_t cores) const {
    return cols > 0 && home >= 0 && home < cores && hbm >= 0 && link > 0 && hop >= 0 && mapping >= -1 &&
           mapping <= 2 && (hbm || !mapping) && routing >= -1 && routing <= 2 && (hbm || !routing) &&
           std::max({cols, hbm, link, hop}) <= INT32_MAX;
  }

  int64_t service(int64_t bytes) const { return bytes && hbm ? 1 + (bytes - 1) / hbm : 0; }
  int64_t packet(int64_t bytes) const { return bytes && hbm ? hop + 1 + (bytes - 1) / link : 0; }

  int64_t nextHop(int64_t src, int64_t dst, bool yFirst) const {
    if (yFirst ? src / cols != dst / cols : src % cols == dst % cols) return src + (src < dst ? cols : -cols);
    return src + (src % cols < dst % cols ? 1 : -1);
  }

  int64_t distance(int64_t src, int64_t dst) const {
    return std::abs(src / cols - dst / cols) + std::abs(src % cols - dst % cols);
  }

  int64_t transit(int64_t src, int64_t dst, int64_t bytes) const {
    return hbm ? distance(src, dst) * packet(bytes) : 0;
  }

  std::vector<int64_t> order(int64_t cores, int64_t mode) const {
    std::vector<int64_t> ids(cores);
    std::iota(ids.begin(), ids.end(), 0);
    if (mode == 1)
      std::stable_sort(ids.begin(), ids.end(),
                       [&](auto a, auto b) { return distance(home, a) < distance(home, b); });
    if (mode == 2)
      for (int64_t i = cols; i < cores; i += 2 * cols)
        std::reverse(ids.begin() + i, ids.begin() + std::min(cores, i + cols));
    return ids;
  }
};

// Local completions are known at issue. With a mesh, tickets are resolved in
// arrival order after submission. Both modes use the same per-core resources.
class Timing {
public:
  using Id = int64_t;
  enum Unit {
    Join,
    InputWait,
    OutputWait,
    Load,
    Shared,
    MXU,
    Peer,
    VPU,
    Scalar,
    Control,
    Store,
    QueueWait,
    HBMRead,
    HBMWrite,
    LinkHop
  };
  using Parents = std::vector<Id>;
  struct Event {
    Id tag;
    Unit unit;
    int64_t core, issue, start, end, ready, bytes, channel = 0, src = 0, dst = 0;
    Id id = 0;
    Parents parents{};
    PortDelay port{};
    Id issueBlocker = 0, issueRelease = 0;
    const char *issueReason = nullptr;
    bool pipelined = false;
    const SRAMService *service = nullptr;
    int64_t queueWait = 0, scoreboardWait = 0;
    bool reordered = false;
    std::vector<Admission> forwards{};
  };
  // Trace edges use emission IDs. A command may emit several events as it
  // crosses HBM, links and a local DMA channel, all with the same ISA tag.
  bool tracing = false, localHandles = false;
  PortUse ports;
  int64_t portStalls = 0;
  int64_t extraStore = 0, extraBias = 0, extraSpill = 0;
  SRAMService vpuService, matrixService, dmaService;
  LocalConfig localConfig;
  DMATraffic dmaTraffic;
  MatrixAccess matrixAccess;
  std::function<void(const Event &)> observe;
  Id tag = 0;

private:
  enum Phase { Issue, Admit, Read, Route, Hop, Local, Write, Done };
  struct Ticket {
    int64_t ready = -1;
    std::vector<Id> waiters;
    Parents sources{};
  };
  struct Task {
    Unit unit;
    int64_t core, cycles, bytes, direct;
    Id done, admitted = 0;
    std::vector<Id> deps;
    Id next = 0;
    Phase phase = Issue;
    int64_t start = 0, src = 0, dst = 0;
    bool yFirst = false;
    Id tag = 0, vectorIndex = -1, localIndex = -1;
    Id vectorEnd = 0;
    int64_t latency = 0;
    PortUse ports{};
    Parents sources{};
  };
  struct Core {
    Id tail = 0;
    int64_t done = 0;
    using Arrival = std::pair<Id, Id>;
    std::priority_queue<Arrival, std::vector<Arrival>, std::greater<Arrival>> arrivals;
    Parents sources, outstanding;
    std::map<Id, Id> byCycle;
    PortCalendar calendar;
    std::optional<Id> blocked;
    int64_t active = 0;
    std::vector<Id> pending, vectorResults;
    VectorPipeline pipeline;
    std::vector<int64_t> channels;
    int64_t free[Store + 1] = {};
  };
  struct Link {
    int64_t free = 0, busy = 0;
  };

  Id emitted = 0;
  BankLayout layout;
  int64_t bandwidth;
  FabricSpec spec;
  int64_t routing, depth, startup;
  std::vector<Core> cores;
  std::deque<Ticket> tickets{{0, {}}};
  // Keep indices stable and avoid copying large grids during graph growth.
  std::deque<Task> tasks;
  std::deque<VectorCommand> vectors;
  std::deque<MatrixAccess> matrices;
  std::deque<DMATraffic> transfers;
  std::map<std::pair<int64_t, int64_t>, Link> links;
  // Arrival order, including simultaneous wakeups, determines FIFO arbitration.
  using Wakeup = std::tuple<int64_t, Id, Id>;
  std::priority_queue<Wakeup, std::vector<Wakeup>, std::greater<Wakeup>> events;
  Id sequence = 0;
  int64_t hbmFree = 0, now = 0;

  Id ticket() {
    tickets.emplace_back();
    return tickets.size() - 1;
  }

  Task &append(Unit unit, int64_t core, int64_t cycles = 0, int64_t bytes = 0, int64_t direct = 0) {
    tasks.push_back({unit, core, cycles, bytes, direct, ticket()});
    tasks.back().tag = tag;
    return tasks.back();
  }

  void emit(Event e, Parents &sources) {
    if (tracing) {
      e.id = ++emitted;
      e.parents.swap(sources);
      sources.push_back(e.id);
    }
    if (observe) observe(e);
  }

  int64_t reserve(Core &c, Id label, int64_t core, Unit unit, int64_t issue, int64_t cycles, int64_t earliest,
                  int64_t bytes, bool chooseChannel, Parents &sources, const PortUse &use, Id localIndex = -1) {
    auto channel = c.channels.begin();
    if (unit == Load && chooseChannel) channel = std::min_element(channel, c.channels.end());
    auto &port = unit == Load ? *channel : c.free[unit];
    auto start = std::max(issue, port);
    PortDelay delay;
    SRAMService service;
    if (localIndex >= 0) {
      // With cross-command contention off the two MXU inputs still share
      // the bank bandwidth within one command.
      PortCalendar isolated;
      auto &calendar = layout.contend ? c.calendar : isolated;
      calendar.beginCommand(now);
      auto local = layout;
      local.contend = true;
      LocalMemory memory(calendar, local, start, tracing ? emitted + 1 : 0, delay, service);
      int64_t end;
      if (unit == MXU) {
        auto &matrix = matrices.at(localIndex);
        end = memory.matrix(matrix, localConfig);
        matrix.observe = {};
        matrixService.accumulate(service);
      } else {
        auto &dma = transfers.at(localIndex);
        end = memory.dma(dma, cycles, bytes, bandwidth, localConfig);
        auto extra = end - start - cycles;
        if (dma.spill) extraSpill += extra;
        if (dma.bias) extraBias += extra;
        if (unit == Store) extraStore += extra;
        dma = {};
        dmaService.accumulate(service);
      }
      cycles = end - start;
      portStalls += delay.cycles;
    } else if (layout.contend) {
      // DMA reserves ports only for data beats, not the latency floor.
      auto span = bandwidth && (unit == Load || unit == Store)
                      ? std::min(cycles, ceilRatio(bytes, bandwidth)) : cycles;
      delay = c.calendar.reserve(layout, use, spec.hbm ? now : c.tail, start, span, emitted + 1);
      start += delay.cycles;
      portStalls += delay.cycles;
    }
    port = start + cycles;
    auto ready = std::max(earliest, port);
    Event e{label, unit, core, issue, start, port, ready, bytes, channel - c.channels.begin()};
    e.port = delay;
    if (localIndex >= 0) e.service = &service;
    emit(std::move(e), sources);
    return ready;
  }

  void stall(Id label, int64_t core, Unit unit, int64_t start, int64_t end, Parents &sources) {
    auto &total = unit == QueueWait ? queueWait : unit == InputWait ? inputWait : outputWait;
    total += end - start;
    if (unit == InputWait || end > start)
      emit({label, unit, core, start, start, end, end, 0}, sources);
  }

public:
  VectorConfig vectorConfig;
  int64_t vectorQueueWait = 0, scoreboardWait = 0, reordered = 0;

  // Vector commands in the same region share its input ticket. Work outside
  // a bundle waits for the entire region, not just the last command issued.
  void issueVector(int64_t core, int64_t cycles, bool bundled, VectorCommand command) {
    auto &c = cores.at(core);
    auto &t = append(VPU, core, cycles);
    t.ports = ports;
    t.deps.push_back(c.tail);
    t.vectorIndex = vectors.size();
    vectors.push_back(std::move(command));
    (bundled ? c.pending : c.vectorResults).push_back(t.done);
  }

  void drainVectors(int64_t core) {
    auto &c = cores.at(core);
    if (c.vectorResults.empty()) return;
    if (c.vectorResults.size() == 1) {
      c.tail = c.vectorResults.front();
      c.vectorResults.clear();
    } else {
      auto &join = append(Join, core);
      join.deps.swap(c.vectorResults);
      c.tail = join.done;
    }
  }

  Id issue(int64_t core, Unit unit, int64_t cycles, int64_t bytes = 0, int64_t direct = 0, bool async = false,
           Id after = 0, int64_t peer = 0, int64_t latency = 0) {
    auto &c = cores.at(core);
    if (!spec.hbm) {
      // The interpreter can distinguish two async completions at the same
      // cycle by retaining their tickets. EventClock exposes numeric cycles.
      Id producer = 0;
      if (tracing && after) {
        if (localHandles) {
          const auto &dep = tickets.at(after);
          producer = dep.sources.front();
          after = dep.ready;
        } else if (auto it = c.byCycle.find(after); it != c.byCycle.end()) {
          producer = it->second;
        }
      }
      if (unit == InputWait || unit == OutputWait) {
        auto ready = std::max(c.tail, after);
        if (producer) c.sources.push_back(producer);
        stall(tag, core, unit, c.tail, ready, c.sources);
        c.done = std::max(c.done, ready);
        return c.tail = ready;
      }
      bool load = async && unit == Load;
      auto &pending = c.arrivals;
      if (depth && load) {
        while (!pending.empty() && pending.top().first <= c.tail)
          pending.pop();
        if (pending.size() == size_t(depth)) {
          auto [cycle, source] = pending.top();
          if (source) c.sources.push_back(source);
          stall(tag, core, QueueWait, c.tail, cycle, c.sources);
          c.tail = cycle;
          pending.pop();
        }
      }
      auto start = std::max(c.tail, after);
      Parents sources = c.sources;
      if (producer) sources.push_back(producer);
      auto ready = reserve(c, tag, core, unit, start, cycles, start + latency, bytes, load, sources, ports);
      if (depth && load) pending.emplace(ready, emitted);
      arrive(core, ready, async);
      if (tracing) {
        if (!async) c.sources = sources;
        else c.outstanding.push_back(emitted);
        if (localHandles) {
          auto id = ticket();
          tickets[id].ready = ready;
          tickets[id].sources = std::move(sources);
          return id;
        }
        c.byCycle[ready] = emitted;
      }
      return ready;
    }
    drainVectors(core);
    if (unit == Peer && (peer < 0 || peer >= Id(cores.size()))) throw std::invalid_argument("Invalid peer");
    if (after < 0 || after >= Id(tickets.size())) throw std::invalid_argument("Invalid completion ticket");
    auto &t = append(unit, core, cycles, bytes, direct);
    t.ports = ports;
    if (unit == MXU && layout.mxuCycle && matrixAccess.dim) {
      t.localIndex = matrices.size();
      matrices.push_back(std::move(matrixAccess));
      matrixAccess = {};
    } else if ((unit == Load || unit == Store) && layout.dmaCycle &&
               (!dmaTraffic.reads.empty() || !dmaTraffic.writes.empty())) {
      t.localIndex = transfers.size();
      transfers.push_back(std::move(dmaTraffic));
      dmaTraffic = {};
    }
    t.src = peer;
    t.dst = core;
    t.latency = latency;
    t.deps.push_back(c.tail);
    if (after) t.deps.push_back(after);
    if (async) {
      c.pending.push_back(t.done);
      if (unit == Load) c.tail = t.admitted = ticket();
    } else {
      c.tail = t.done;
    }
    return t.done;
  }

  Id load(int64_t core, const MatrixStep &s) {
    return issue(core, Load, s.transfer, s.bytes(), s.direct, true, 0, 0, s.direct ? startup : 0);
  }

  void barrier(const std::vector<int64_t> &ids, bool drain) {
    if (!spec.hbm) {
      int64_t ready = 0;
      for (auto id : ids)
        ready = std::max(ready, drain ? cores.at(id).done : cores.at(id).tail);
      Parents parents;
      if (tracing) {
        for (auto id : ids) {
          auto &c = cores[id];
          parents.insert(parents.end(), c.sources.begin(), c.sources.end());
          if (drain) {
            parents.insert(parents.end(), c.outstanding.begin(), c.outstanding.end());
            c.outstanding.clear();
          }
        }
        std::sort(parents.begin(), parents.end());
        parents.erase(std::unique(parents.begin(), parents.end()), parents.end());
      }
      for (auto id : ids) {
        cores[id].sources = parents;
        cores[id].tail = ready;
        cores[id].done = std::max(cores[id].done, ready);
      }
      return;
    }
    for (auto id : ids) drainVectors(id);
    auto &t = append(Join, 0);
    for (auto id : ids)
      t.deps.push_back(cores.at(id).tail);
    for (auto id : ids) {
      auto &c = cores[id];
      if (drain) {
        t.deps.insert(t.deps.end(), c.pending.begin(), c.pending.end());
        c.pending.clear();
      }
      c.tail = t.done;
    }
  }

private:
  void signal(Id id, const Parents &sources) {
    auto &token = tickets[id];
    token.ready = now;
    token.sources = sources;
    for (auto waiter : token.waiters)
      events.emplace(now, sequence++, waiter);
  }

  int64_t pathPeak(int64_t src, int64_t dst, bool yFirst) const {
    int64_t peak = 0;
    while (src != dst) {
      auto next = spec.nextHop(src, dst, yFirst);
      auto it = links.find({src, next});
      if (it != links.end()) peak = std::max(peak, it->second.free);
      src = next;
    }
    return peak;
  }

  void memory(Id id, int64_t bytes) {
    // An ideal port still services each transfer at its configured bandwidth.
    int64_t start = spec.contendHBM ? std::max(now, hbmFree) : now;
    int64_t end = start + spec.service(bytes);
    hbmWait += start - now;
    hbmService += end - start;
    if (spec.contendHBM) hbmFree = end;
    emit({tasks[id].tag, tasks[id].unit == Store ? HBMWrite : HBMRead, tasks[id].core, now, start,
          end, end, bytes}, tasks[id].sources);
    events.emplace(end, sequence++, id);
  }

  void dispatchVectors(Id head) {
    auto &first = tasks[head];
    auto &core = cores[first.core];
    core.pipeline.beginRegion();
    const auto &cfg = vectorConfig;
    const auto sources = first.sources;
    struct Entry {
      Id id;
      Admission admission;
    };
    std::deque<Entry> queue;
    Id next = head;
    while (next < first.vectorEnd && (!cfg.depth || Id(queue.size()) < cfg.depth))
      queue.push_back({next++, {now, 0}});
    while (!queue.empty()) {
      size_t choice = 0;
      if (cfg.reorder && queue.size() > 1) {
        int64_t best = INT64_MAX;
        for (size_t i = 0; i < queue.size(); ++i) {
          const auto &t = tasks[queue[i].id];
          const auto &candidate = vectors[t.vectorIndex];
          // RAW, WAR and WAW against older, unissued instructions cannot
          // be inferred from the live scoreboard. Check the queue itself.
          bool blocked = false;
          for (size_t j = 0; j < i && !blocked; ++j)
            for (auto a : vectors[tasks[queue[j].id].vectorIndex].accesses)
              for (auto b : candidate.accesses)
                if (a.conflicts(b)) blocked = true;
          if (blocked) continue;
          auto start = core.pipeline.preview(candidate, now, queue[i].admission, cfg).start;
          if (!layout.cycle && layout.contend && start < best) {
            auto trial = core.calendar;
            auto offset = candidate.latency - 1;
            start += trial.reserve(layout, t.ports, now, start, t.cycles - offset, 0, offset).cycles;
          }
          if (start < best) {
            best = start;
            choice = i;
          }
          if (best == now) break;
        }
      }
      auto [id, admission] = queue[choice];
      queue.erase(queue.begin() + choice);
      auto &t = tasks[id];
      t.next = t.deps.size();
      t.sources = sources;
      auto &cmd = vectors[t.vectorIndex];
      auto issue = core.pipeline.schedule(cmd, now, t.cycles, admission, cfg, tracing ? emitted + 1 : 0,
                                          core.calendar, layout, t.ports, t.sources);
      auto end = issue.start + t.cycles;
      Event e{t.tag, VPU, t.core, now, issue.start, end, end, 0};
      e.pipelined = true;
      if (layout.cycle) {
        e.service = &issue.service;
        vpuService.accumulate(issue.service);
      }
      e.queueWait = issue.queueWait;
      e.scoreboardWait = issue.scoreboardWait;
      e.reordered = choice != 0;
      e.forwards = std::move(issue.forwards);
      vectorQueueWait += e.queueWait;
      scoreboardWait += e.scoreboardWait;
      reordered += e.reordered;
      e.port = issue.port;
      e.issueBlocker = issue.blocker;
      e.issueRelease = issue.release;
      e.issueReason = issue.reason;
      portStalls += issue.port.cycles;
      emit(std::move(e), t.sources);
      t.phase = Done;
      events.emplace(end, sequence++, id);
      // Dispatch frees an entry at the next clock edge.
      if (next < first.vectorEnd) queue.push_back({next++, {issue.start + 1, emitted}});
    }
  }

  void resume(Id id) {
    auto &t = tasks[id];
    auto &c = cores[t.core];
    // Resolve joins in operand order. A wait starts counting only when the
    // core reaches it, even if its DMA completed before the preceding MXU.
    while (t.next < Id(t.deps.size())) {
      auto &dep = tickets[t.deps[t.next]];
      if (dep.ready < 0) {
        dep.waiters.push_back(id);
        return;
      }
      if (!t.next && (t.unit == InputWait || t.unit == OutputWait)) t.start = now;
      ++t.next;
      if (tracing) t.sources.insert(t.sources.end(), dep.sources.begin(), dep.sources.end());
    }
    if (t.unit == Join || t.unit == InputWait || t.unit == OutputWait) {
      if (tracing && t.unit == Join) {
        std::sort(t.sources.begin(), t.sources.end());
        t.sources.erase(std::unique(t.sources.begin(), t.sources.end()), t.sources.end());
      }
      if (t.unit != Join) stall(t.tag, t.core, t.unit, t.start, now, t.sources);
      signal(t.done, t.sources);
      return;
    }
    // Advance through zero-time transitions until a resource or a dependency
    // schedules a wakeup. Never reserve downstream links before arrival.
    for (;;) {
      switch (t.phase) {
      case Issue:
        t.start = now;
        t.phase = Admit;
        if (t.admitted && depth && c.active == depth) {
          c.blocked = id;
          return;
        }
        break;
      case Admit:
        if (t.admitted) {
          stall(t.tag, t.core, QueueWait, t.start, now, t.sources);
          ++c.active;
          signal(t.admitted, t.sources);
        }
        t.start = now;
        if (t.unit == Load || t.unit == Shared)
          t.phase = Read;
        else
          t.phase = t.unit == Peer ? Route : Local;
        break;
      case Read:
        t.src = spec.home;
        t.dst = t.unit == Load ? t.core : spec.home;
        t.phase = Route;
        if (t.direct) return memory(id, t.direct);
        break;
      case Route:
        // Choose once per packet, using availability at injection time.
        t.yFirst =
            routing == 1 || (routing == 2 && pathPeak(t.src, t.dst, true) < pathPeak(t.src, t.dst, false));
        t.phase = Hop;
        break;
      case Hop: {
        if (t.src == t.dst) {
          t.phase = t.unit == Store ? Write : Local;
          break;
        }
        int64_t next = spec.nextHop(t.src, t.dst, t.yFirst);
        auto &link = links[{t.src, next}];
        int64_t start = spec.contendNoC ? std::max(now, link.free) : now;
        int64_t end = start + spec.packet(t.bytes);
        linkWait += start - now;
        if (spec.contendNoC) link.free = end;
        link.busy += end - start;
        busiestLink = std::max(busiestLink, link.busy);
        nocBytes += t.bytes;
        emit({t.tag, LinkHop, t.core, now, start, end, end, t.bytes, 0, t.src, next}, t.sources);
        t.src = next;
        events.emplace(end, sequence++, id);
        return;
      }
      case Local: {
        if (t.vectorIndex >= 0) {
          dispatchVectors(id);
          return;
        }
        int64_t ready = reserve(c, t.tag, t.core, t.unit, now, t.cycles, t.start + t.latency, t.bytes, true, t.sources, t.ports, t.localIndex);
        t.phase = Done;
        if (t.unit == Store) {
          t.src = t.core;
          t.dst = spec.home;
          t.phase = Route;
        }
        events.emplace(ready, sequence++, id);
        return;
      }
      case Write:
        t.phase = Done;
        return memory(id, t.bytes);
      case Done:
        if (t.admitted) {
          --c.active;
          if (c.blocked) {
            if (tracing) tasks[*c.blocked].sources.push_back(t.sources.front());
            events.emplace(now, sequence++, *c.blocked);
            c.blocked.reset();
          }
        }
        signal(t.done, t.sources);
        return;
      }
    }
  }

public:
  int64_t inputWait = 0, outputWait = 0, queueWait = 0;
  int64_t hbmService = 0, hbmWait = 0, nocBytes = 0, linkWait = 0, busiestLink = 0;

  Timing(const FabricSpec &spec, int64_t routing, int64_t count, int64_t channels, int64_t depth,
         int64_t startup, BankLayout layout = {}, int64_t bandwidth = 0)
      : layout(layout), bandwidth(bandwidth), spec(spec), routing(routing), depth(depth), startup(startup), cores(count) {
    if (count < 1 || channels < 1 || channels > 256 || depth < 0)
      throw std::invalid_argument("Invalid number of cores, channels or queue entries");
    for (auto &c : cores)
      c.channels.resize(channels);
  }

  void stage(int64_t bytes, int64_t cycles, Id after = 0, int64_t latency = 0) {
    std::vector<int64_t> ids(cores.size());
    std::iota(ids.begin(), ids.end(), 0);
    barrier(ids, true);
    if (!spec.hbm) {
      auto start = std::max(cores[0].tail, after);
      auto ready = reserve(cores[0], tag, 0, Shared, start, cycles, start + latency, bytes, false,
                           cores[0].sources, {});
      for (auto &c : cores) {
        c.tail = c.done = ready;
        c.sources = cores[0].sources;
      }
      return;
    }
    auto &t = append(Shared, 0, cycles, bytes, bytes);
    t.deps.push_back(cores[0].tail);
    for (auto &c : cores)
      c.tail = t.done;
  }

  std::vector<int64_t> clocks() const {
    std::vector<int64_t> result;
    for (const auto &c : cores) {
      int64_t done = c.done;
      if (spec.hbm) {
        done = tickets[c.tail].ready;
        for (auto id : c.pending)
          done = std::max(done, tickets[id].ready);
      }
      result.push_back(done);
    }
    return result;
  }

  int64_t cursor(int64_t core) const { return cores.at(core).tail; }

protected:
  // Placement can account for propagation after a local port is released.
  Id arrive(int64_t core, Id ready, bool async) {
    auto &c = cores.at(core);
    c.done = std::max(c.done, ready);
    if (!async) c.tail = ready;
    return ready;
  }

public:
  int64_t finish() {
    if (!spec.hbm) {
      auto done = clocks();
      return *std::max_element(done.begin(), done.end());
    }
    // All initial submissions precede any zero-cycle wakeups.
    for (Id id = 0; id < Id(tasks.size());) {
      auto &t = tasks[id];
      Id end = id + 1;
      if (t.vectorIndex >= 0) {
        // Only consecutive VPU commands sharing the same input ticket may
        // reorder. A new bundle, a memory operation or a fence ends the window.
        while (end < Id(tasks.size()) && tasks[end].core == t.core &&
               tasks[end].vectorIndex >= 0 && tasks[end].deps == t.deps)
          ++end;
        t.vectorEnd = end;
      }
      resume(id);
      id = end;
    }
    while (!events.empty()) {
      auto [cycle, order, id] = events.top();
      events.pop();
      now = cycle;
      resume(id);
    }
    if (std::any_of(tickets.begin(), tickets.end(), [](const Ticket &t) { return t.ready < 0; }))
      throw std::runtime_error("Unresolved NPU fabric dependencies");
    return now;
  }
};

} // namespace npu
