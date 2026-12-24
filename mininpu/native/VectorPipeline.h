// Per-core, in-order issue of independent vector instructions. Address ranges
// are physical VMEM bytes, so reuse and partial aliases survive ISA lowering.
#pragma once
#include "Ports.h"
#include <algorithm>
#include <cstdint>
#include <map>
#include <string_view>
#include <utility>
#include <vector>

namespace npu {
struct VectorAccess {
  int64_t lo, hi;
  bool write;
  bool conflicts(const VectorAccess &other) const {
    return (write || other.write) && lo < other.hi && other.lo < hi;
  }
};

struct VectorCommand {
  std::string_view unit;
  int64_t latency, interval;
  std::vector<VectorAccess> accesses;
};

struct VectorIssue {
  int64_t start, blocker = 0, release = 0;
  const char *reason = nullptr;
  PortDelay port{};
};

class VectorPipeline {
  struct Release {
    int64_t cycle = 0, event = 0;
  };
  struct Live {
    Release done;
    std::vector<VectorAccess> accesses;
  };
  std::vector<Live> active;
  std::map<std::string_view, Release> available;
  Release last;
  int64_t issued = 0;

public:
  VectorIssue schedule(VectorCommand &cmd, int64_t now, int64_t cycles, int64_t width,
                       int64_t event, PortCalendar &calendar, const BankLayout &layout,
                       const PortUse &ports, std::vector<int64_t> &parents) {
    VectorIssue result{now};
    auto wait = [&](Release until, const char *reason) {
      if (until.cycle <= result.start) return;
      result.start = result.release = until.cycle;
      result.blocker = until.event;
      result.reason = reason;
    };
    // A producer completing at the previous issue time may also feed a
    // second consumer in that cycle. Keep that edge for the critical path.
    active.erase(std::remove_if(active.begin(), active.end(), [&](const Live &op) {
      return op.done.cycle <= now || op.done.cycle < last.cycle;
    }), active.end());
    for (const auto &op : active) {
      for (auto access : cmd.accesses) {
        if (!std::any_of(op.accesses.begin(), op.accesses.end(),
                         [access](auto old) { return access.conflicts(old); }))
          continue;
        // RAW, WAR and WAW all wait for completion. Readers can share inputs.
        if (op.done.event) parents.push_back(op.done.event);
        wait(op.done, "vpu_dependency");
        break;
      }
    }
    wait(last, "vpu_issue_order");
    if (issued == width) wait({last.cycle + 1, last.event}, "vpu_issue_width");
    auto &pipe = available[cmd.unit];
    wait(pipe, "vpu_pipeline");
    if (layout.contend) {
      // Inputs enter first. Outputs reach the write ports after the initial
      // latency. Reserve both windows atomically, including any bank stalls.
      auto offset = cmd.latency - 1;
      result.port = calendar.reserve(layout, ports, now, result.start, cycles - offset, event, offset);
      result.start += result.port.cycles;
    }
    issued = result.start == last.cycle ? issued + 1 : 1;
    last = {result.start, event};
    // After accepting the final group, this unit can take another command
    // one initiation interval later, even if its last result is not ready.
    pipe = {result.start + cycles - cmd.latency + cmd.interval, event};
    active.push_back({{result.start + cycles, event}, std::move(cmd.accesses)});
    return result;
  }
};
} // namespace npu
