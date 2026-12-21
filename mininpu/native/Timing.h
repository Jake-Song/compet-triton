// Physical core numbering and dependency-aware timing for a directed mesh.
#pragma once

#include "Hardware.h"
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
    Store,
    QueueWait,
    HBMRead,
    HBMWrite,
    LinkHop
  };
  struct Event {
    Id tag;
    Unit unit;
    int64_t core, issue, start, end, ready, bytes, channel = 0, src = 0, dst = 0;
  };
  std::function<void(const Event &)> observe;
  Id tag = 0;

private:
  enum Phase { Issue, Admit, Read, Route, Hop, Local, Write, Done };
  struct Ticket {
    int64_t ready = -1;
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
    Id tag = 0;
    int64_t latency = 0;
  };
  struct Core {
    Id tail = 0;
    int64_t done = 0;
    std::priority_queue<Id, std::vector<Id>, std::greater<Id>> arrivals;
    std::optional<Id> blocked;
    int64_t active = 0;
    std::vector<Id> pending;
    std::vector<int64_t> channels;
    int64_t free[Store + 1] = {};
  };
  struct Link {
    int64_t free = 0, busy = 0;
  };

  FabricSpec spec;
  int64_t routing, depth, startup;
  std::vector<Core> cores;
  std::deque<Ticket> tickets{{0, {}}};
  // Keep indices stable and avoid copying large grids during graph growth.
  std::deque<Task> tasks;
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

  int64_t reserve(Core &c, Id label, int64_t core, Unit unit, int64_t issue, int64_t cycles, int64_t earliest,
                  int64_t bytes, bool chooseChannel) {
    auto channel = c.channels.begin();
    if (unit == Load && chooseChannel) channel = std::min_element(channel, c.channels.end());
    auto &port = unit == Load ? *channel : c.free[unit];
    auto start = std::max(issue, port);
    port = start + cycles;
    auto ready = std::max(earliest, port);
    if (observe) observe({label, unit, core, issue, start, port, ready, bytes, channel - c.channels.begin()});
    return ready;
  }

  void stall(Id label, int64_t core, Unit unit, int64_t start, int64_t end) {
    auto &total = unit == QueueWait ? queueWait : unit == InputWait ? inputWait : outputWait;
    total += end - start;
    if (observe && (unit == InputWait || end > start))
      observe({label, unit, core, start, start, end, end, 0});
  }

public:
  Id issue(int64_t core, Unit unit, int64_t cycles, int64_t bytes = 0, int64_t direct = 0, bool async = false,
           Id after = 0, int64_t peer = 0, int64_t latency = 0) {
    auto &c = cores.at(core);
    if (!spec.hbm) {
      if (unit == InputWait || unit == OutputWait) {
        auto ready = std::max(c.tail, after);
        stall(tag, core, unit, c.tail, ready);
        c.done = std::max(c.done, ready);
        return c.tail = ready;
      }
      bool load = async && unit == Load;
      auto &pending = c.arrivals;
      if (depth && load) {
        while (!pending.empty() && pending.top() <= c.tail)
          pending.pop();
        if (pending.size() == size_t(depth)) {
          stall(tag, core, QueueWait, c.tail, pending.top());
          c.tail = pending.top();
          pending.pop();
        }
      }
      auto start = std::max(c.tail, after);
      auto ready = reserve(c, tag, core, unit, start, cycles, start + latency, bytes, load);
      if (depth && load) pending.push(ready);
      return arrive(core, ready, async);
    }
    if (unit == Peer && (peer < 0 || peer >= Id(cores.size()))) throw std::invalid_argument("Invalid peer");
    if (after < 0 || after >= Id(tickets.size())) throw std::invalid_argument("Invalid completion ticket");
    auto &t = append(unit, core, cycles, bytes, direct);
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
      for (auto id : ids) {
        cores[id].tail = ready;
        cores[id].done = std::max(cores[id].done, ready);
      }
      return;
    }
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
  void signal(Id id) {
    auto &token = tickets[id];
    token.ready = now;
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
    int64_t start = std::max(now, hbmFree), cycles = spec.service(bytes);
    hbmWait += start - now;
    hbmService += cycles;
    hbmFree = start + cycles;
    if (observe)
      observe({tasks[id].tag, tasks[id].unit == Store ? HBMWrite : HBMRead, tasks[id].core, now, start,
               hbmFree, hbmFree, bytes});
    events.emplace(hbmFree, sequence++, id);
  }

  void resume(Id id) {
    auto &t = tasks[id];
    auto &c = cores[t.core];
    // Resolve joins in operand order. A wait starts counting only when the
    // core reaches it, even if its DMA completed before the preceding MXU.
    while (t.next < Id(t.deps.size())) {
      if (t.next == 1 && (t.unit == InputWait || t.unit == OutputWait)) t.start = now;
      auto &dep = tickets[t.deps[t.next++]];
      if (dep.ready < 0) {
        dep.waiters.push_back(id);
        return;
      }
    }
    if (t.unit == Join || t.unit == InputWait || t.unit == OutputWait) {
      if (t.unit != Join) stall(t.tag, t.core, t.unit, t.start, now);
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
          stall(t.tag, t.core, QueueWait, t.start, now);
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
        int64_t start = std::max(now, link.free), cycles = spec.packet(t.bytes);
        linkWait += start - now;
        link.free = start + cycles;
        link.busy += cycles;
        busiestLink = std::max(busiestLink, link.busy);
        nocBytes += t.bytes;
        if (observe)
          observe({t.tag, LinkHop, t.core, now, start, link.free, link.free, t.bytes, 0, t.src, next});
        t.src = next;
        events.emplace(link.free, sequence++, id);
        return;
      }
      case Local: {
        int64_t ready = reserve(c, t.tag, t.core, t.unit, now, t.cycles, t.start + t.latency, t.bytes, true);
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

  Timing(const FabricSpec &spec, int64_t routing, int64_t count, int64_t channels, int64_t depth,
         int64_t startup)
      : spec(spec), routing(routing), depth(depth), startup(startup), cores(count) {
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
      auto ready = reserve(cores[0], tag, 0, Shared, start, cycles, start + latency, bytes, false);
      for (auto &c : cores)
        c.tail = c.done = ready;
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
    for (Id id = 0; id < Id(tasks.size()); ++id)
      resume(id);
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
