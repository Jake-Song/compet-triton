// Per-core, dependency-aware issue of independent vector instructions. Address ranges
// are physical VMEM bytes, so reuse and partial aliases survive ISA lowering.
#pragma once
#include "VectorMemory.h"
#include <algorithm>
#include <cstdint>
#include <map>
#include <string_view>
#include <utility>
#include <vector>

namespace npu {
struct VectorCommand {
  std::string_view unit;
  int64_t latency, interval;
  std::vector<VectorAccess> accesses;
  VectorTraffic traffic{};
};

struct Admission {
  int64_t cycle = 0, event = 0;
};

struct VectorIssue {
  int64_t start, blocker = 0, release = 0;
  const char *reason = nullptr;
  int64_t queueWait = 0, scoreboardWait = 0;
  std::vector<Admission> forwards{};
  PortDelay port{};
  SRAMService service{};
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
  std::map<std::string_view, VectorOutput> outputs;
  VectorRegisters registers;
  Release last, serial;
  int64_t issued = 0;

public:
  void beginRegion() { registers = {}; }

  VectorIssue preview(const VectorCommand &cmd, int64_t now, Admission admission, const VectorConfig &cfg,
                      std::vector<int64_t> *parents = nullptr) const {
    VectorIssue result{now};
    auto wait = [&](Release until, const char *reason) {
      if (until.cycle <= result.start) return;
      result.start = result.release = until.cycle;
      result.blocker = until.event;
      result.reason = reason;
    };
    if (admission.cycle > now) {
      result.queueWait = admission.cycle - now;
      wait({admission.cycle, admission.event}, "vpu_queue");
    }
    auto floor = std::max(now, last.cycle);
    for (const auto &op : active) {
      if (op.done.cycle <= now || op.done.cycle < floor) continue;
      int64_t release = 0;
      for (auto access : cmd.accesses)
        for (auto old : op.accesses)
          if (access.conflicts(old))
            release = std::max(release, registers.release(access, old, op.done.cycle));
      if (!release) continue;
      if (parents && op.done.event) {
        if (release == op.done.cycle) parents->push_back(op.done.event);
        else result.forwards.push_back({release, op.done.event});
      }
      wait({release, op.done.event}, release == op.done.cycle ? "vpu_dependency" : "vpu_forward");
    }
    if (cmd.traffic.serial) wait(serial, "resource_busy");
    wait(last, "vpu_issue_order");
    if (issued == cfg.width) wait({last.cycle + 1, last.event}, "vpu_issue_width");
    auto pipe = available.find(cmd.unit);
    if (pipe != available.end()) wait(pipe->second, "vpu_pipeline");
    if (cfg.scoreboard) {
      int64_t occupied = 0;
      Release first{INT64_MAX, 0};
      for (auto &op : active) {
        if (op.done.cycle <= result.start) continue;
        ++occupied;
        if (op.done.cycle < first.cycle) first = op.done;
      }
      if (occupied >= cfg.scoreboard) {
        result.scoreboardWait = first.cycle - result.start;
        wait(first, "vpu_scoreboard");
      }
    }
    return result;
  }

  VectorIssue schedule(VectorCommand &cmd, int64_t now, int64_t &cycles, Admission admission,
                       const VectorConfig &cfg, int64_t event, PortCalendar &calendar,
                       const BankLayout &layout, const PortUse &ports, std::vector<int64_t> &parents) {
    auto result = preview(cmd, now, admission, cfg, &parents);
    active.erase(std::remove_if(active.begin(), active.end(), [&](const Live &op) {
      return op.done.cycle <= now || op.done.cycle < result.start;
    }), active.end());
    auto &pipe = available[cmd.unit];
    int64_t next = 0;
    if (layout.cycle) {
      calendar.beginCommand(now);
      VectorMemory memory(calendar, layout, result.start, event, result.port, result.service);
      result.service.compute = cycles;
      auto end = memory.run(cmd.traffic, cmd.latency, cmd.interval, outputs[cmd.unit], next, registers, cfg);
      registers.publish(cmd.accesses.front(), result.service.resultReady, cfg, result.service.registerWait);
      cycles = end - result.start;
      if (cmd.traffic.serial) serial = {end, event};
      cmd.traffic = {};
    } else if (layout.contend) {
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
    pipe = {layout.cycle ? next : result.start + cycles - cmd.latency + cmd.interval, event};
    active.push_back({{result.start + cycles, event}, std::move(cmd.accesses)});
    return result;
  }
};
} // namespace npu
