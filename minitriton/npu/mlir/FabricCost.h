// Physical core numbering and dependency-aware timing for a directed mesh.
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <tuple>
#include <vector>

namespace npu {

struct FabricSpec {
  int64_t cols, home, hbm, link, hop, mapping;
  int64_t routing = 0; // -1: auto, 0: xy, 1: yx, 2: adaptive

  bool valid(int64_t cores) const {
    return cols > 0 && home >= 0 && home < cores && hbm >= 0 && link > 0 &&
           hop >= 0 && mapping >= -1 && mapping <= 2 && (hbm || !mapping) &&
           routing >= -1 && routing <= 2 && (hbm || !routing) &&
           std::max({cols, hbm, link, hop}) <= INT32_MAX;
  }

  int64_t service(int64_t bytes) const { return bytes && hbm ? 1 + (bytes - 1) / hbm : 0; }
  int64_t packet(int64_t bytes) const { return bytes && hbm ? hop + 1 + (bytes - 1) / link : 0; }

  int64_t distance(int64_t src, int64_t dst) const {
    return std::abs(src / cols - dst / cols) + std::abs(src % cols - dst % cols);
  }

  int64_t transit(int64_t src, int64_t dst, int64_t bytes) const {
    return distance(src, dst) * packet(bytes);
  }

  std::vector<int64_t> order(int64_t cores, int64_t mode) const {
    std::vector<int64_t> ids(cores);
    std::iota(ids.begin(), ids.end(), 0);
    if (mode == 1)
      std::stable_sort(ids.begin(), ids.end(), [&](auto a, auto b) {
        return distance(home, a) < distance(home, b);
      });
    if (mode == 2)
      for (int64_t i = cols; i < cores; i += 2 * cols)
        std::reverse(ids.begin() + i, ids.begin() + std::min(cores, i + cols));
    return ids;
  }
};

// A candidate supplies transfer sizes and local instruction costs, never data.
// Keep the DMA admission edge separate from its completion edge so independent
// loads can be in flight while the MXU waits for a particular K tile.
struct FabricStep {
  int64_t bytes, direct, transfer, compute;
};

struct OutputWork {
  int64_t outputBytes = 0, transfer = 0, vpu = 0, bias = 0, biasLoad = 0, store = 0;
};

class FabricCost {
  using Id = size_t;
  enum Unit { Join, InputWait, OutputWait, Load, Shared, MXU, Peer, VPU, Store };
  enum Phase { Issue, Admit, Read, Route, Hop, Local, Write, Done };
  struct Ticket {
    bool ready = false;
    std::vector<Id> waiters;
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
  };
  struct Core {
    Id tail = 0;
    std::optional<Id> blocked;
    int64_t active = 0;
    std::vector<Id> pending, releases;
    std::vector<int64_t> channels;
    int64_t free[Store + 1] = {};
  };
  struct Link {
    int64_t free = 0, busy = 0;
  };

  const FabricSpec &spec;
  int64_t routing, depth, startup;
  std::vector<Core> cores;
  std::deque<Ticket> tickets{{true, {}}};
  // Keep indices stable and avoid copying large grids during graph growth.
  std::deque<Task> tasks;
  std::map<std::pair<int64_t, int64_t>, Link> links;
  // Arrival order, including simultaneous wakeups, determines FIFO arbitration.
  using Event = std::tuple<int64_t, Id, Id>;
  std::priority_queue<Event, std::vector<Event>, std::greater<Event>> events;
  Id sequence = 0;
  int64_t hbmFree = 0, now = 0;

  Id ticket() {
    tickets.emplace_back();
    return tickets.size() - 1;
  }

  Task &append(Unit unit, int64_t core, int64_t cycles = 0, int64_t bytes = 0, int64_t direct = 0) {
    tasks.push_back({unit, core, cycles, bytes, direct, ticket()});
    return tasks.back();
  }

  Id issue(int64_t core, Unit unit, int64_t cycles, int64_t bytes = 0, int64_t direct = 0,
           bool async = false, Id after = 0) {
    auto &t = append(unit, core, cycles, bytes, direct);
    auto &c = cores[core];
    t.deps.push_back(c.tail);
    if (after)
      t.deps.push_back(after);
    if (async) {
      // Every input has an explicit wait. The store transitively covers
      // its epilogue, so only stores need an extra edge at a panel drain.
      if (unit == Store)
        c.pending.push_back(t.done);
      if (unit == Load)
        c.tail = t.admitted = ticket();
    } else {
      c.tail = t.done;
    }
    return t.done;
  }

  void barrier(const std::vector<int64_t> &ids, bool drain) {
    auto &t = append(Join, 0);
    for (auto id : ids)
      t.deps.push_back(cores[id].tail);
    for (auto id : ids) {
      auto &c = cores[id];
      if (drain) {
        t.deps.insert(t.deps.end(), c.pending.begin(), c.pending.end());
        c.pending.clear();
      }
      c.tail = t.done;
    }
  }

  void signal(Id id) {
    auto &token = tickets[id];
    token.ready = true;
    for (auto waiter : token.waiters)
      events.emplace(now, sequence++, waiter);
  }

  int64_t nextHop(int64_t src, int64_t dst, bool yFirst) const {
    auto cols = spec.cols;
    if (yFirst ? src / cols != dst / cols : src % cols == dst % cols)
      return src + (src < dst ? cols : -cols);
    return src + (src % cols < dst % cols ? 1 : -1);
  }

  int64_t pathPeak(int64_t src, int64_t dst, bool yFirst) const {
    int64_t peak = 0;
    while (src != dst) {
      auto next = nextHop(src, dst, yFirst);
      auto it = links.find({src, next});
      if (it != links.end())
        peak = std::max(peak, it->second.free);
      src = next;
    }
    return peak;
  }

  void memory(Id id, int64_t bytes) {
    int64_t start = std::max(now, hbmFree), cycles = spec.service(bytes);
    hbmWait += start - now;
    hbmService += cycles;
    hbmFree = start + cycles;
    events.emplace(hbmFree, sequence++, id);
  }

  void resume(Id id) {
    auto &t = tasks[id];
    auto &c = cores[t.core];
    // Resolve joins in operand order. A wait starts counting only when the
    // core reaches it, even if its DMA completed before the preceding MXU.
    while (t.next < t.deps.size()) {
      if (t.next == 1 && (t.unit == InputWait || t.unit == OutputWait))
        t.start = now;
      auto &dep = tickets[t.deps[t.next++]];
      if (!dep.ready) {
        dep.waiters.push_back(id);
        return;
      }
    }
    if (t.unit == Join || t.unit == InputWait || t.unit == OutputWait) {
      if (t.unit == InputWait)
        inputWait += now - t.start;
      if (t.unit == OutputWait)
        outputWait += now - t.start;
      signal(t.done);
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
          queueWait += now - t.start;
          ++c.active;
          signal(t.admitted);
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
        if (t.direct)
          return memory(id, t.direct);
        break;
      case Route:
        // Choose once per packet, using availability at injection time.
        t.yFirst = routing == 1 || (routing == 2 &&
                   pathPeak(t.src, t.dst, true) < pathPeak(t.src, t.dst, false));
        t.phase = Hop;
        break;
      case Hop: {
        if (t.src == t.dst) {
          t.phase = t.unit == Store ? Write : Local;
          break;
        }
        int64_t next = nextHop(t.src, t.dst, t.yFirst);
        auto &link = links[{t.src, next}];
        int64_t start = std::max(now, link.free), cycles = spec.packet(t.bytes);
        linkWait += start - now;
        link.free = start + cycles;
        link.busy += cycles;
        busiestLink = std::max(busiestLink, link.busy);
        nocBytes += t.bytes;
        t.src = next;
        events.emplace(link.free, sequence++, id);
        return;
      }
      case Local: {
        auto &port = t.unit == Load ? *std::min_element(c.channels.begin(), c.channels.end())
                                    : c.free[t.unit];
        port = std::max(now, port) + t.cycles;
        int64_t ready = t.admitted && t.direct ? std::max(port, t.start + startup) : port;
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
            events.emplace(now, sequence++, *c.blocked);
            c.blocked.reset();
          }
        }
        signal(t.done);
        return;
      }
    }
  }

public:
  int64_t inputWait = 0, outputWait = 0, queueWait = 0;
  int64_t hbmService = 0, hbmWait = 0, nocBytes = 0, linkWait = 0, busiestLink = 0;

  FabricCost(const FabricSpec &spec, int64_t routing, int64_t count, int64_t channels,
             int64_t depth, int64_t startup, int64_t slots)
      : spec(spec), routing(routing), depth(depth), startup(startup), cores(count) {
    for (auto &c : cores) {
      c.channels.resize(channels);
      c.releases.resize(slots);
    }
  }

  void stage(int64_t bytes, int64_t cycles) {
    std::vector<int64_t> ids(cores.size());
    std::iota(ids.begin(), ids.end(), 0);
    barrier(ids, true);
    auto &t = append(Shared, 0, cycles, bytes, bytes);
    t.deps.push_back(cores[0].tail);
    for (auto &c : cores)
      c.tail = t.done;
  }

  void partition(int64_t core, int64_t slot, const std::vector<FabricStep> &steps, int64_t prefetch) {
    auto &release = cores[core].releases[slot];
    if (release) {
      issue(core, OutputWait, 0, 0, 0, false, release);
      release = 0;
    }
    std::vector<Id> loads;
    loads.reserve(steps.size());
    for (Id i = 0; i < steps.size(); ++i) {
      while (loads.size() < steps.size() && loads.size() <= i + prefetch) {
        const auto &s = steps[loads.size()];
        loads.push_back(issue(core, Load, s.transfer, s.bytes, s.direct, true));
      }
      issue(core, InputWait, 0, 0, 0, false, loads[i]);
      issue(core, MXU, steps[i].compute);
    }
  }

  void output(const std::vector<int64_t> &ids, int64_t slot, const OutputWork &w, bool activation) {
    auto owner = ids.front();
    if (ids.size() > 1) {
      barrier(ids, false);
      for (Id i = 1; i < ids.size(); ++i) {
        issue(owner, Peer, w.transfer, w.outputBytes);
        tasks.back().src = ids[i];
        tasks.back().dst = owner;
        issue(owner, VPU, w.vpu);
      }
      barrier(ids, false);
    }
    bool overlap = cores[owner].releases.size() > 1;
    Id chain = 0;
    if (w.bias) {
      issue(owner, Load, w.biasLoad, w.bias, w.bias);
      chain = issue(owner, VPU, w.vpu, 0, 0, overlap);
    }
    if (activation)
      chain = issue(owner, VPU, w.vpu, 0, 0, overlap, chain);
    Id done = issue(owner, Store, w.store, w.outputBytes, 0, overlap, chain);
    if (overlap)
      cores[owner].releases[slot] = done;
  }

  int64_t finish() {
    // All initial submissions precede any zero-cycle wakeups.
    for (Id id = 0; id < tasks.size(); ++id)
      resume(id);
    while (!events.empty()) {
      auto [cycle, order, id] = events.top();
      events.pop();
      now = cycle;
      resume(id);
    }
    assert(std::all_of(tickets.begin(), tickets.end(), [](const Ticket &t) { return t.ready; }));
    return now;
  }
};

} // namespace npu
