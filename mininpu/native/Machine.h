// MiniNPU v1 interpreter. Python supplies decoded ISA words and contiguous
// typed bindings. Timings are derived from issued instructions, never reports.
#pragma once
#include "MatrixEngine.h"
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <set>
#include <string>

namespace npu {
namespace py = pybind11;
using namespace pybind11::literals;
using Int = int64_t;
using Shape = std::vector<Int>;
using Array = py::array_t<float, py::array::c_style>;
using std::string;

struct Hazard : std::runtime_error {
  using runtime_error::runtime_error;
};
struct Overflow : std::runtime_error {
  using runtime_error::runtime_error;
};

inline Int num(const py::dict &d, const char *key, Int fallback = 0) {
  auto value = d.contains(key) ? d[key].cast<Int>() : fallback;
  if (value < INT32_MIN || value > UINT32_MAX)
    throw std::invalid_argument(string("Out-of-range descriptor field ") + key);
  return value;
}
inline string strval(const py::dict &d, const char *key, string fallback = {}) {
  return d.contains(key) ? d[key].cast<string>() : fallback;
}
inline Int elements(const Shape &shape) {
  Int size = 1;
  for (Int n : shape) {
    if (n <= 0 || n > INT32_MAX / size) throw std::invalid_argument("Invalid tensor shape");
    size *= n;
  }
  return size;
}
struct Instruction {
  string op;
  Int dst, a, b, c, token, imm, flags;
  py::dict d;
  explicit Instruction(py::handle i)
      : op(i.attr("op").cast<string>()), dst(i.attr("dst").cast<Int>()), a(i.attr("a").cast<Int>()),
        b(i.attr("b").cast<Int>()), c(i.attr("c").cast<Int>()), token(i.attr("token").cast<Int>()),
        imm(i.attr("imm").cast<Int>()), flags(i.attr("flags").cast<Int>()),
        d(i.attr("desc").cast<py::dict>()) {}
};

struct Span {
  Int lo, hi;
  bool overlaps(Span b) const { return lo < b.hi && b.lo < hi; }
};
struct Access {
  Span span;
  bool writer;
  Int pc;
  string unit;
};
struct Pending {
  Timing::Id ready;
  std::vector<Span> spans;
  std::function<void()> commit;
};
struct Core {
  std::vector<float> vmem;
  std::map<Int, long double> regs;
  std::map<Int, Pending> inputs, outputs;
  std::map<Int, Int> resident;
  std::vector<Access> bundle;
  Int bundleId = -1, chain = 0, count = 0, outputSlot = -1;
};

struct Counters {
  Int read = 0, written = 0, bank = 0, writeBank = 0, vectors = 0, vpu = 0;
  Int spillRead = 0, spillWritten = 0, spillCycles = 0, reread = 0;
  Int shared = 0, aLoads = 0, bLoads = 0;
  Int macs = 0, mxuIssued = 0, reduceBytes = 0;
};

// Trace metadata is indexed by issue order. Resource arbitration can complete
// much later, after the issuing core has moved on to a different PC or tile.
class Timeline {
  using Key = std::pair<Int, string>;
  std::map<Key, std::pair<Int, Int>> usage;
  std::vector<py::dict> metadata;
  std::map<Key, Int> previous;
  std::vector<Int> ready{0};
  std::map<Int, Int> lastVectorStart;

public:
  bool trace;
  Int vectorCoissues = 0, vectorOverlap = 0;
  py::list events, history;
  explicit Timeline(bool trace) : trace(trace) {}

  void mark(Timing &clock, py::dict meta) {
    clock.tag = metadata.size();
    metadata.push_back(std::move(meta));
  }

  void record(const Timing::Event &e) {
    using T = Timing;
    string unit, opcode;
    Int id = e.core;
    switch (e.unit) {
    case T::Load:
      unit = e.channel ? "DMA_LD." + std::to_string(e.channel) : "DMA_LD";
      break;
    case T::Store:
      unit = "DMA_ST";
      break;
    case T::Peer:
      unit = "INTERCONNECT";
      break;
    case T::Shared:
      unit = "SHARED_DMA";
      id = -1;
      break;
    case T::MXU:
      unit = "MXU";
      break;
    case T::VPU:
      unit = "VPU";
      break;
    case T::Scalar:
      unit = "SCALAR";
      break;
    case T::Control:
      unit = "CONTROL";
      break;
    case T::InputWait:
      unit = "CTRL";
      opcode = "npu.wait";
      break;
    case T::OutputWait:
      unit = "CTRL";
      opcode = "npu.wait_output";
      break;
    case T::QueueWait:
      unit = "CTRL";
      opcode = "npu.dma_queue_wait";
      break;
    case T::HBMRead:
    case T::HBMWrite:
      opcode = e.unit == T::HBMWrite ? "npu.hbm_write" : "npu.hbm_read";
      unit = "HBM";
      id = -1;
      break;
    case T::LinkHop:
      unit = "LINK." + std::to_string(e.src) + "->" + std::to_string(e.dst);
      opcode = "npu.noc";
      id = -1;
      break;
    default:
      throw std::logic_error("Unexpected resource");
    }
    auto &entry = usage[{id, unit}];
    auto released = entry.second;
    if (e.unit == T::VPU) {
      auto [it, first] = lastVectorStart.emplace(id, e.start);
      if (!first && it->second == e.start) ++vectorCoissues;
      it->second = e.start;
      vectorOverlap += std::max<Int>(0, std::min(released, e.end) - e.start);
    }
    // Vector instructions and shared transfers can overlap. Their events arrive
    // in start order, so accumulate the union of busy intervals.
    entry.first += std::max<Int>(0, e.end - std::max(e.start, released));
    entry.second = std::max(released, e.end);
    if (!trace) return;
    auto meta = py::dict(metadata.at(e.tag).attr("copy")());
    string name = meta.attr("pop")("opcode").cast<string>();
    if (e.unit == T::VPU && !meta.contains("execution_unit")) meta["execution_unit"] = "fp_alu";
    if (e.unit == T::VPU && name == "npu.reduce") meta.attr("pop")("peer", py::none());
    if (e.unit == T::HBMRead || e.unit == T::HBMWrite || e.unit == T::LinkHop || e.unit == T::QueueWait) {
      meta["peer"] = e.core;
      for (auto field : {"bank_stall_cycles", "shared_bytes", "reused_bytes"})
        meta.attr("pop")(field, py::none());
    }
    meta["nbytes"] = e.bytes;
    // A dependency can unblock at resource release (end) or data readiness
    // (ready). A WAIT observes its producer and does not add service time.
    std::map<Int, Int> edges;
    for (auto source : e.parents) edges[source] = ready.at(source);
    for (auto [cycle, source] : e.forwards) edges[source] = std::max(edges[source], cycle);
    auto &last = previous[{id, unit}];
    if (e.issueBlocker) edges[e.issueBlocker] = std::max(edges[e.issueBlocker], e.issueRelease);
    if (!e.pipelined && last && released > e.issue && released <= e.start)
      edges[last] = std::max(edges[last], released);
    if (e.pipelined) {
      meta["vpu_queue_stall_cycles"] = e.queueWait;
      meta["vpu_scoreboard_stall_cycles"] = e.scoreboardWait;
      meta["vpu_reordered"] = e.reordered;
    }
    if (e.service) {
      const auto &s = *e.service;
      meta["bank_stall_cycles"] = s.readBank + s.writeBank;
      if (e.unit == T::MXU) {
        meta["mxu_sram_read_bytes"] = 4 * s.readWords;
        meta["mxu_sram_write_bytes"] = 4 * s.writeWords;
        meta["mxu_input_stall_cycles"] = s.inputWait;
        meta["mxu_ticks"] = py::tuple(py::cast(s.ticks));
      } else if (e.unit == T::Load || e.unit == T::Store) {
        meta["dma_sram_read_bytes"] = 4 * s.readWords;
        meta["dma_sram_write_bytes"] = 4 * s.writeWords;
        meta["dma_fifo_stall_cycles"] = s.fifoWait;
      } else {
        meta["vpu_sram_read_bytes"] = 4 * s.readWords;
        meta["vpu_sram_write_bytes"] = 4 * s.writeWords;
        meta["vpu_input_wait_cycles"] = s.inputWait;
        meta["vpu_output_stall_cycles"] = s.outputStall;
        meta["vpu_compute_cycles"] = s.compute;
        meta["vpu_forwarded_bytes"] = s.forwarded;
        meta["vpu_register_stall_cycles"] = s.registerWait;
      }
      py::tuple groups(s.groups.size()), transfers(s.transfers.size());
      size_t index = 0;
      for (auto [fetch, compute, write, done] : s.groups)
        groups[index++] = py::make_tuple(fetch, compute, write, done);
      index = 0;
      for (auto &[tick, amounts] : s.transfers)
        transfers[index++] = py::make_tuple(tick, amounts[0], amounts[1]);
      meta["vpu_groups"] = groups;
      meta["sram_transfers"] = transfers;
    }
    if (e.port.cycles) {
      // In cycle mode arbitration can also stall an already issued group.
      if (e.port.blocker) edges[e.port.blocker] = std::max(edges[e.port.blocker], e.start);
      meta["port_stall_cycles"] = e.port.cycles;
      meta["port_bank"] = e.port.bank;
      meta["port_access"] = e.port.write ? "W" : "R";
    }
    last = e.id;
    ready.push_back(e.ready);
    py::tuple ids(edges.size()), times(edges.size());
    size_t index = 0;
    for (auto [parent, cycle] : edges) {
      ids[index] = parent;
      times[index++] = cycle;
    }
    meta["event_id"] = e.id;
    meta["dependency_ids"] = ids;
    meta["dependency_cycles"] = times;
    if (e.port.cycles) meta["stall_reason"] = "sram_port";
    else if (e.issueReason) meta["stall_reason"] = e.issueReason;
    else if (e.start > e.issue) meta["stall_reason"] = "resource_busy";
    else if (e.unit == T::InputWait && e.end > e.start) meta["stall_reason"] = "dma_input";
    else if (e.unit == T::OutputWait) meta["stall_reason"] = "output_slot";
    else if (e.unit == T::QueueWait) meta["stall_reason"] = "dma_queue";
    else if (num(meta, "bank_stall_cycles")) meta["stall_reason"] = "bank_conflict";
    else if (e.ready > e.end) meta["stall_reason"] = "latency";
    events.append(
        py::make_tuple(id, unit, opcode.empty() ? name : opcode, e.issue, e.start, e.end, e.ready, meta));
  }

  py::list resources() const {
    py::list out;
    for (auto &[key, v] : usage)
      out.append(py::make_tuple(key.first, key.second, v.first, v.second));
    return out;
  }
};

inline bool simulationFlag(const py::dict &cfg, const char *name) {
  return !cfg.contains("simulation") || num(cfg["simulation"].cast<py::dict>(), name, 1);
}

inline FabricSpec fabricSpec(const py::dict &cfg, Int count) {
  if (!cfg.contains("fabric") || cfg["fabric"].is_none()) return {};
  auto d = cfg["fabric"].cast<py::dict>();
  FabricSpec f{num(d, "mesh_cols"),           num(d, "memory_node"),
               num(d, "hbm_bytes_per_cycle"), num(d, "link_bytes_per_cycle"),
               num(d, "hop_cycles"),          0};
  if (!f.valid(count) || !f.hbm) throw std::invalid_argument("Invalid fabric configuration");
  f.contendHBM = simulationFlag(cfg, "hbm_contention");
  f.contendNoC = simulationFlag(cfg, "noc_contention");
  return f;
}

inline BankLayout bankLayout(const py::dict &d) {
  BankLayout layout{num(d, "banks"), num(d, "read_ports"), num(d, "write_ports"), num(d, "lanes")};
  layout.portWords = num(d, "port_width_bytes", 4) / 4;
  layout.readLatency = num(d, "read_latency", 1);
  layout.writeLatency = num(d, "write_latency", 1);
  if (!layout.valid() || !layout.banks || layout.portWords < 1 ||
      layout.readLatency < 1 || layout.writeLatency < 1) throw std::invalid_argument("Invalid SRAM layout");
  return layout;
}

inline BankLayout runtimeLayout(const py::dict &cfg) {
  if (!cfg.contains("sram") || cfg["sram"].is_none()) return {};
  auto layout = bankLayout(cfg["sram"].cast<py::dict>());
  layout.contend = simulationFlag(cfg, "sram_port_contention");
  layout.cycle = cfg.contains("simulation") &&
                 strval(cfg["simulation"].cast<py::dict>(), "sram_access_model") == "cycle";
  if (cfg.contains("simulation")) {
    auto options = cfg["simulation"].cast<py::dict>();
    layout.mxuCycle = strval(options, "mxu_input_model") == "cycle";
    layout.dmaCycle = strval(options, "dma_access_model") == "cycle";
  }
  layout.conflicts = simulationFlag(cfg, "sram_bank_conflicts");
  return layout;
}

inline Hardware hardware(const py::dict &cfg) {
  Hardware hw{num(cfg, "mxu_dim", 16),
              num(cfg, "vpu_width"),
              num(cfg, "dma_startup_cycles"),
              num(cfg, "dma_bytes_per_cycle"),
              num(cfg, "bank_conflict_penalty", 1),
              num(cfg, "shared_bytes_per_cycle", 256),
              num(cfg, "interconnect_startup_cycles", 20),
              num(cfg, "interconnect_bytes_per_cycle", 128),
              runtimeLayout(cfg)};
  auto flow = strval(cfg, "pe_dataflow", "throughput");
  if (flow == "output_stationary")
    hw.dataflow = PEDataflow::OutputStationary;
  else if (flow == "weight_stationary")
    hw.dataflow = PEDataflow::WeightStationary;
  else if (flow != "throughput")
    throw std::invalid_argument("Invalid pe_dataflow");
  auto mac = strval(cfg, "pe_mac", "mul_add");
  if (mac != "mul_add" && mac != "fma")
    throw std::invalid_argument("Invalid pe_mac");
  hw.fused = mac == "fma";
  hw.vpuLatency = num(cfg, "vpu_op_latency");
  if (cfg.contains("vpu_units")) {
    auto fp = cfg["vpu_units"]["fp_alu"].cast<py::dict>();
    hw.vpuInterval = num(fp, "initiation_interval");
  }
  if (hw.vpuLatency < 0 || hw.vpuLatency > INT32_MAX)
    throw std::invalid_argument("Invalid VPU latency");
  if (!hw.layout.valid() ||
      std::min({hw.mxu, hw.vpu, hw.bandwidth, hw.sharedBandwidth, hw.linkBandwidth}) < 1 ||
      std::max({hw.mxu, hw.vpu, hw.startup, hw.linkStartup, hw.bankPenalty}) > INT32_MAX ||
      std::min({hw.startup, hw.linkStartup, hw.bankPenalty}) < 0)
    throw std::invalid_argument("Invalid hardware configuration");
  return hw;
}

struct Operand;
class Machine {
  py::dict h, mem, packed;
  Hardware hw;
  MatrixEngine clock;
  Timeline timeline;
  py::object onPEUpdate, onResult, timedPE = py::none();
  Counters stats;
  std::map<string, VectorUnit> vectorUnits;
  bool vectorPipelining = false;
  Int branchLatency = 0, loopLatency = 0, aluLatency = 0, mulLatency = 0, divLatency = 0;
  std::vector<Instruction> code;
  std::vector<Core> cores;
  std::vector<float> scratch;
  std::map<std::tuple<Int, Int, Int>, std::vector<float>> messages;
  std::map<string, std::pair<Int, Array>> panels;
  std::map<std::tuple<string, Int, Int>, std::vector<float>> broadcasts;
  Int pc = 0, idx = 0, cid = 0, slot = 0, rank = 0, wave = -1, steps = 0;
  Int length, block, sharedCapacity;
  Shape ids, slots, tile, extent, origin, pid, gridSize;
  py::dict job;
  py::list accesses;
  Core &core() { return cores.at(cid); }

  // Only verification runs cross the Python boundary. Copy logical elements
  // before VMEM is recycled, omitting any physical padding between rows.
  void report(const float *src, Int rows, Int cols, Int pitch) {
    if (onResult.is_none()) return;
    Array out(rows * cols);
    for (Int r = 0; r < rows; ++r)
      std::copy_n(src + r * pitch, cols, out.mutable_data() + r * cols);
    onResult(cid, pc, out);
  }

  // All VMEM spans include physical row padding. Pending inputs prohibit any
  // access. Pending output stores prohibit overwriting their accumulator.
  float *view(Int owner, Int addr, Int count, bool write = false,
              std::vector<VectorAccess> *vectorAccesses = nullptr) {
    auto &c = cores.at(owner);
    if (addr < 0 || addr % 4 || count < 1 || count > Int(c.vmem.size()) - addr / 4)
      throw Overflow("VMEM out of bounds at PC " + std::to_string(pc));
    Span range{addr, addr + count * 4};
    if (owner == cid) clock.ports.add(hw.layout, write, addr / 4, count);
    if (vectorAccesses && (vectorPipelining || hw.layout.cycle)) vectorAccesses->push_back({range.lo, range.hi, write});
    if (timeline.trace) accesses.append(py::make_tuple(write ? "W" : "R", addr, range.hi));
    for (auto &[_, input] : c.inputs)
      for (auto span : input.spans)
        if (range.overlaps(span)) throw Hazard("Missing WAIT at PC " + std::to_string(pc));
    for (auto &[_, output] : c.outputs)
      if (write && range.overlaps(output.spans.front()))
        throw Hazard("Output slot still in flight at PC " + std::to_string(pc));
    if (c.bundleId >= 0) {
      auto &op = code.at(pc).op;
      // Typed vector operations (e.g. TRANSPOSE) also use the VPU scoreboard.
      auto unit = vectorAccesses ? "VPU" : (op.find("DMA.") == 0 ? op : op.substr(0, op.find('.')));
      for (auto &a : c.bundle)
        if (a.pc != pc && a.unit != unit && (a.writer || write) && range.overlaps(a.span))
          throw Hazard("Conflicting VLIW access at PC " + std::to_string(pc));
      c.bundle.push_back({range, write, pc, unit});
    }
    return c.vmem.data() + addr / 4;
  }

  float *acc(Int addr, const py::dict &d, Int part, bool write = false) {
    auto pitch = num(d, "pitch");
    if (pitch < extent.at(1)) throw Overflow("Invalid VMEM pitch");
    return view(ids.at(part), addr + slots.at(part) * num(d, "stride"), elements({extent.at(0), pitch}),
                write);
  }

  void mark(const string &op, Int bank = 0, Int shared = 0, Int reuse = 0, Int peer = -1,
            std::array<Int, 3> mxuShape = {}, const char *executionUnit = nullptr) {
    if (!timeline.trace) return;
    auto &i = code.at(pc);
    py::dict meta("opcode"_a = op, "pc"_a = pc, "instruction"_a = i.op,
                  "operands"_a = py::make_tuple(i.dst, i.a, i.b, i.c), "accesses"_a = py::tuple(accesses),
                  "bank_stall_cycles"_a = bank, "shared_bytes"_a = shared, "reused_bytes"_a = reuse);
    if (executionUnit) meta["execution_unit"] = executionUnit;
    if (i.d.contains("bundle")) {
      meta["block"] = idx;
      meta["bundle"] = i.d["bundle"];
    } else {
      meta["tile"] = py::cast(std::make_pair(tile.at(0), tile.at(1)));
      for (auto key : {"k_tile", "slot"})
        if (i.d.contains(key)) meta[key] = i.d[key];
      if (core().outputSlot >= 0 && op != "npu.stage") meta["output_slot"] = core().outputSlot;
    }
    if (peer >= 0) meta["peer"] = peer;
    if (mxuShape[0] && hw.dataflow != PEDataflow::Throughput) {
      meta["pe_shape"] = py::make_tuple(mxuShape[0], mxuShape[1], mxuShape[2]);
      meta["pe_dim"] = hw.mxu;
      meta["pe_index"] = stats.mxuIssued;
      meta["pe_dataflow"] = hw.dataflow == PEDataflow::OutputStationary ? "output_stationary"
                                                                      : "weight_stationary";
    }
    timeline.mark(clock, meta);
  }

  void linear(const Instruction &i);
  void stage(const Instruction &i);
  void pair(const Instruction &i);
  void dma(const Instruction &i);
  void indexed(const Instruction &i);
  void blocked(const Instruction &i);
  std::vector<Operand> operands(const Instruction &i, const Shape &shape, Int arity, Shape &sources,
                                std::vector<VectorAccess> *vectorAccesses = nullptr);
  void mxu(const Instruction &i);
  void network(const Instruction &i);
  void vector(const Instruction &i);
  void dispatch(Int limit);
  py::dict counters(const MatrixMetrics &matrix);

public:
  Machine(py::dict header, py::list instructions, py::dict cfg, py::dict mem, py::dict packed, Int length,
          bool trace, py::object onPEUpdate, py::object onResult);
  py::dict run(Shape grid, Int limit);
};
} // namespace npu
