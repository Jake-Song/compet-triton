// Low-level event API for callers submitting individual commands from Python.
#pragma once
#include "Machine.h"

namespace npu {
class EventClock {
  BankLayout layout;
  Timing clock;
  Timeline timeline;
  bool mesh, finished = false;

public:
  EventClock(Int cores, Int channels, Int depth, py::dict cfg, Int routing, bool trace)
      : layout(cfg.contains("sram") ? bankLayout(cfg["sram"].cast<py::dict>()) : BankLayout{}),
        clock(fabricSpec(cfg, cores), routing, cores, channels, depth, 0, layout), timeline(trace),
        mesh(cfg.contains("fabric")) {
    clock.tracing = trace;
    clock.observe = [this](const Timing::Event &e) { timeline.record(e); };
  }

  Int issue(Int core, string unit, Int cycles, bool async, Int latency, Int after, py::dict meta) {
    static const std::map<string, Timing::Unit> units{{"DMA_LD", Timing::Load},
                                                      {"DMA_ST", Timing::Store},
                                                      {"MXU", Timing::MXU},
                                                      {"VPU", Timing::VPU},
                                                      {"INTERCONNECT", Timing::Peer},
                                                      {"WAIT", Timing::InputWait},
                                                      {"WAIT_OUTPUT", Timing::OutputWait}};
    if (finished) throw std::invalid_argument("Clock already finished");
    if (layout.contend) {
      clock.ports = {};
      for (auto item : meta["accesses"]) {
        auto [mode, begin, end] = item.cast<std::tuple<string, Int, Int>>();
        if ((mode != "R" && mode != "W") || begin < 0 || end <= begin || begin % 4 || end % 4)
          throw std::invalid_argument("Expected R/W and an aligned nonempty VMEM byte range");
        clock.ports.add(layout, mode == "W", begin / 4, (end - begin) / 4);
      }
    }
    if (timeline.trace) timeline.mark(clock, meta);
    Int bytes = num(meta, "nbytes");
    if (core < 0) {
      clock.stage(bytes, cycles, after, latency);
      return clock.cursor(0);
    }
    auto op = units.at(unit);
    auto before = clock.cursor(core);
    auto id = clock.issue(core, op, cycles, bytes, bytes - num(meta, "shared_bytes"), async, after,
                          num(meta, "peer"), latency);
    if (op == Timing::InputWait || op == Timing::OutputWait) return mesh ? 0 : id - before;
    return id;
  }

  void barrier(const Shape &cores, bool drain) {
    if (finished) throw std::invalid_argument("Clock already finished");
    clock.barrier(cores, drain);
  }

  void finish() {
    if (!finished) clock.finish();
    finished = true;
  }

  static void expose(py::module_ &m) {
    py::class_<EventClock>(m, "EventClock")
        .def(py::init<Int, Int, Int, py::dict, Int, bool>())
        .def("issue", &EventClock::issue)
        .def("barrier", &EventClock::barrier)
        .def("finish", &EventClock::finish)
        .def_property_readonly("resources", [](EventClock &e) { return e.timeline.resources(); })
        .def_property_readonly("events", [](EventClock &e) { return e.timeline.events; })
        .def_property_readonly("core_cycles", [](EventClock &e) { return e.clock.clocks(); })
        .def_property_readonly("port_stalls", [](EventClock &e) { return e.clock.portStalls; })
        .def_property_readonly("queue_stalls", [](EventClock &e) { return e.clock.queueWait; })
        .def_property_readonly("input_wait", [](EventClock &e) { return e.clock.inputWait; })
        .def_property_readonly("output_wait", [](EventClock &e) { return e.clock.outputWait; })
        .def_property_readonly("hbm_wait", [](EventClock &e) { return e.clock.hbmWait; })
        .def_property_readonly("link_wait", [](EventClock &e) { return e.clock.linkWait; })
        .def_property_readonly("link_bytes", [](EventClock &e) { return e.clock.nocBytes; });
  }
};
} // namespace npu
