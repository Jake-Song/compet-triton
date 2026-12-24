#include "Events.h"
#include "Units.h"

namespace npu {
static Int routing(const py::dict &h) {
  if (!h.contains("report")) return 0;
  auto mode = strval(h["report"].cast<py::dict>(), "noc_routing");
  return mode == "adaptive" ? 2 : mode == "yx" ? 1 : 0;
}

Machine::Machine(py::dict header, py::list instructions, py::dict cfg, py::dict mem, py::dict packed,
                 Int length, bool trace, py::object onPEUpdate, py::object onResult)
    : h(header), mem(mem), packed(packed), hw(hardware(cfg)),
      clock(hw, fabricSpec(cfg, num(cfg, "num_cores", 1)), routing(h), num(cfg, "num_cores", 1),
            num(cfg, "dma_channels", 1), num(cfg, "dma_queue_depth")),
      timeline(trace), onPEUpdate(std::move(onPEUpdate)), onResult(std::move(onResult)),
      cores(num(cfg, "num_cores", 1)),
      length(length), block(num(h, "block")),
      sharedCapacity(num(cfg, "shared_sram_bytes")) {
  for (auto item : cfg["vpu_units"].cast<py::dict>()) {
    auto d = item.second.cast<py::dict>();
    auto width = num(d, "width"), count = num(d, "count");
    if (width < 1 || count < 1 || width > INT32_MAX / count)
      throw std::invalid_argument("Invalid VPU lane count");
    VectorUnit unit{width * count, num(d, "latency"), num(d, "initiation_interval"),
                    num(d, "operand_buffer_depth", 1), num(d, "result_buffer_depth", 1)};
    if (std::min({unit.latency, unit.interval, unit.operands, unit.results}) < 1 ||
        std::max(unit.latency, unit.interval) > INT32_MAX)
      throw std::invalid_argument("Invalid VPU pipeline");
    vectorUnits.emplace(item.first.cast<string>(), unit);
  }
  auto control = cfg["control"].cast<py::dict>(), scalar = cfg["scalar"].cast<py::dict>();
  clock.localConfig = {num(cfg, "mxu_a_fifo_depth", 2), num(cfg, "mxu_b_fifo_depth", 2),
                       num(cfg, "dma_fifo_depth", 2), num(cfg, "dma_sram_bytes_per_cycle", 64) / 4,
                       num(cfg, "dma_burst_bytes", 256) / 4};
  if (cfg.contains("timed_pe")) timedPE = cfg["timed_pe"];
  vectorPipelining = simulationFlag(cfg, "vpu_pipelining");
  auto regs = cfg["register_file"].cast<py::dict>();
  auto options = cfg.contains("simulation") ? cfg["simulation"].cast<py::dict>() : py::dict();
  clock.vectorConfig = {num(control, "vpu_issue_width", 2), num(control, "vpu_queue_depth", 8),
                        num(control, "scoreboard_entries", 16), bool(num(options, "vpu_out_of_order")),
                        num(options, "vector_forwarding") ? num(regs, "vector_registers") : 0,
                        num(regs, "vector_register_bytes", 512), num(regs, "vector_read_ports", 2),
                        num(regs, "vector_write_ports", 1), num(regs, "forwarding_latency")};
  branchLatency = num(control, "branch_latency");
  loopLatency = num(control, "loop_latency");
  aluLatency = num(scalar, "alu_latency");
  mulLatency = num(scalar, "mul_latency");
  divLatency = num(scalar, "div_latency");
  auto bytes = num(h, "vmem"), spill = num(h, "spill");
  if (bytes < 0 || bytes > num(cfg, "vmem_size_bytes") || bytes % 4 || spill < 0 || spill % 4)
    throw Overflow("VMEM overflow or invalid spill size");
  for (auto &c : cores)
    c.vmem.resize(bytes / 4);
  scratch.resize(spill / 4);
  for (auto i : instructions)
    code.emplace_back(i);
  clock.tracing = clock.localHandles = trace;
  clock.observe = [this](const Timing::Event &e) { timeline.record(e); };
}

void Machine::dispatch(Int limit) {
  struct Loop {
    Int head, remaining, reg;
  };
  std::vector<Loop> loops;
  for (auto id : ids) {
    auto &state = cores.at(id);
    state.count++;
    state.regs.clear();
  }
  for (pc = 0;;) {
    if (++steps > limit) throw Hazard("Instruction budget exceeded (possible deadlock)");
    auto &i = code.at(pc);
    auto &d = i.d;
    auto &op = i.op;
    rank = num(d, "rank");
    if (rank < 0 || rank >= Int(ids.size()))
      throw std::invalid_argument("Invalid rank at PC " + std::to_string(pc));
    cid = ids[rank];
    slot = slots.at(rank);
    auto &c = core();
    auto &r = c.regs;
    if (d.contains("bundle")) {
      if (c.bundleId >= 0 && c.bundleId != num(d, "bundle"))
        throw Hazard("Missing bundle barrier at PC " + std::to_string(pc));
      c.bundleId = num(d, "bundle");
    }
    if (hw.layout.contend) clock.ports = {};
    if (hw.layout.dmaCycle) clock.dmaTraffic = {};
    if (timeline.trace) {
      accesses = py::list();
      timeline.history.append(py::make_tuple(cid, pc, op, py::make_tuple(i.dst, i.a, i.b, i.c)));
    }
    Int next = pc + 1;
    if (op == "HALT") break;
    auto service = [&](Timing::Unit unit, Int cycles) {
      clock.drainVectors(cid);
      if (!cycles) return;
      mark(unit == Timing::Control ? "npu.control" : "npu.scalar");
      clock.issue(cid, unit, cycles);
    };
    if (op == "LOOP") {
      service(Timing::Control, loopLatency);
      loops.push_back({next, i.imm, i.dst});
      r[i.dst] = num(d, "start");
    } else if (op == "ENDLOOP") {
      service(Timing::Control, loopLatency);
      if (loops.empty()) throw Hazard("Unmatched ENDLOOP");
      auto &loop = loops.back();
      if (--loop.remaining) {
        r[loop.reg] += num(code.at(loop.head - 1).d, "step", 1);
        next = loop.head;
      } else {
        loops.pop_back();
      }
    } else if (op == "BR") {
      service(Timing::Control, branchLatency);
      if (!i.flags || bool(r.at(i.a)) == (i.flags == 1)) next = i.imm;
    } else if (op == "GET_PID") {
      service(Timing::Scalar, aluLatency);
      r[i.dst] = pid.at(i.imm);
    } else if (op == "GET_GRID") {
      service(Timing::Scalar, aluLatency);
      r[i.dst] = gridSize.at(i.imm);
    } else if (op == "MOV") {
      service(Timing::Scalar, aluLatency);
      r[i.dst] = i.flags ? r.at(i.a) : d.contains("param") ? literal(mem[d["param"]])
                     : d.contains("value") ? literal(d["value"]) : i.imm;
    } else if (!d.contains("shape") && (op == "ADD" || op == "SUB" || op == "MUL" || op == "DIV" ||
                                        op == "REM" || op == "SHL" || op == "CMP" ||
                                        op == "AND" || op == "OR" || op == "XOR")) {
      service(Timing::Scalar, op == "MUL" ? mulLatency : (op == "DIV" || op == "REM") ? divLatency : aluLatency);
      r[i.dst] = scalar(op == "CMP" ? strval(d, "predicate", "cmplt") : op, r.at(i.a), r.at(i.b));
    } else if (op == "WAIT_OUTPUT" || op == "WAIT") {
      bool input = op == "WAIT";
      if (!input) {
        c.chain = 0;
        c.outputSlot = slot;
      }
      auto pending = (input ? c.inputs : c.outputs).extract(input ? i.token : slot);
      if (pending.empty() && input) throw Hazard("Unmatched WAIT at PC " + std::to_string(pc));
      if (!pending.empty()) {
        mark(input ? "npu.wait" : "npu.wait_output");
        clock.issue(cid, input ? Timing::InputWait : Timing::OutputWait, 0, 0, 0, false,
                    pending.mapped().ready);
        pending.mapped().commit();
      }
    } else if (op == "SYNC.BARRIER" || op == "FENCE") {
      clock.barrier(ids, !num(d, "group"));
      for (Int id : ids) {
        auto &state = cores.at(id);
        state.bundle.clear();
        state.bundleId = -1;
        if (op == "FENCE") {
          for (auto queue : {&state.inputs, &state.outputs}) {
            for (auto &[_, pending] : *queue)
              pending.commit();
            queue->clear();
          }
        }
      }
    } else if (op == "DMA.GATHER" || op == "DMA.SCATTER" || op.find("ATOMIC.") == 0) {
      indexed(i);
    } else if (op == "DMA.LD.BLOCK" || op == "DMA.ST.BLOCK") {
      blocked(i);
    } else if (op.find("DMA.") == 0) {
      dma(i);
    } else if (op.find("MXU.") == 0) {
      mxu(i);
    } else if (op == "REDUCE.ADD.F32" || op == "SEND" || op == "RECV") {
      network(i);
    } else if (op != "NOP") {
      if (num(d, "scalar_result")) service(Timing::Scalar, aluLatency);
      vector(i);
    }
    pc = next;
  }
  for (auto id : ids) clock.drainVectors(id);
  for (auto id : ids)
    if (!cores[id].inputs.empty() || !cores[id].bundle.empty())
      throw Hazard("HALT with unsynchronized DMA or bundle");
}

py::dict Machine::run(Shape grid, Int limit) {
  gridSize = grid;
  if (h.contains("jobs")) {
    for (auto item : h["jobs"].cast<py::list>()) {
      job = item.cast<py::dict>();
      ids = job["cores"].cast<Shape>();
      slots = job["slots"].cast<Shape>();
      tile = job["tile"].cast<Shape>();
      if (slots.size() != ids.size() ||
          std::any_of(slots.begin(), slots.end(), [](Int slot) { return slot < 0 || slot >= 16; }))
        throw std::invalid_argument("Invalid output slot");
      if (ids.empty() || std::set<Int>(ids.begin(), ids.end()).size() != ids.size() ||
          *std::min_element(ids.begin(), ids.end()) < 0 ||
          *std::max_element(ids.begin(), ids.end()) >= Int(cores.size()))
        throw std::invalid_argument("Invalid core mapping");
      pid = job.contains("pid") ? job["pid"].cast<Shape>() : Shape{tile.at(0), tile.at(1), 0};
      if (job.contains("extent")) {
        extent = job["extent"].cast<Shape>();
        origin = job["origin"].cast<Shape>();
        if (extent.size() != 2 || origin.size() != 2) throw std::invalid_argument("Expected a matrix tile");
        elements(extent);
      }
      if (num(job, "wave") != wave) {
        wave = num(job, "wave");
        broadcasts.clear();
      }
      dispatch(limit);
      ++idx;
    }
  } else {
    for (Int x = 0; x < grid.at(0); ++x)
      for (Int y = 0; y < grid.at(1); ++y)
        for (Int z = 0; z < grid.at(2); ++z) {
          ids = {idx % Int(cores.size())};
          slots = {0};
          tile = {x, y};
          pid = {x, y, z};
          dispatch(limit);
          ++idx;
        }
  }
  if (!messages.empty()) throw Hazard("Unmatched SEND");
  for (auto &c : cores)
    for (auto &[_, pending] : c.outputs)
      pending.commit();
  return counters(clock.complete());
}

py::dict Machine::counters(const MatrixMetrics &matrix) {
  Shape counts;
  for (auto &c : cores)
    counts.push_back(c.count);
  auto &s = stats;
  auto &vpu = clock.vpuService;
  auto &mxu = clock.matrixService;
  auto &dma = clock.dmaService;
  return py::dict(
      "history"_a = timeline.history, "events"_a = timeline.events, "resources"_a = timeline.resources(),
      "core_cycles"_a = clock.clocks(), "counts"_a = counts, "queue"_a = clock.queueWait,
      "port_stalls"_a = clock.portStalls,
      "vpu_forwarded_bytes"_a = vpu.forwarded, "vpu_register_stall_cycles"_a = vpu.registerWait,
      "vpu_queue_stall_cycles"_a = clock.vectorQueueWait, "vpu_scoreboard_stall_cycles"_a = clock.scoreboardWait,
      "vpu_reordered_instructions"_a = clock.reordered,
      "mxu_sram_read_bytes"_a = 4 * mxu.readWords, "mxu_sram_write_bytes"_a = 4 * mxu.writeWords,
      "mxu_input_stall_cycles"_a = mxu.inputWait, "dma_fifo_stall_cycles"_a = dma.fifoWait,
      "dma_sram_read_bytes"_a = 4 * dma.readWords, "dma_sram_write_bytes"_a = 4 * dma.writeWords,
      "vpu_read_words"_a = vpu.readWords, "vpu_write_words"_a = vpu.writeWords,
      "vpu_input_wait"_a = vpu.inputWait, "vpu_output_stall"_a = vpu.outputStall,
      "vpu_coissues"_a = timeline.vectorCoissues, "vpu_overlap"_a = timeline.vectorOverlap,
      "wait"_a = clock.inputWait, "output_wait"_a = clock.outputWait, "hbm_wait"_a = clock.hbmWait,
      "link_wait"_a = clock.linkWait, "link_bytes"_a = clock.nocBytes, "read"_a = (s.read + matrix.hbmRead),
      "written"_a = s.written, "compute"_a = hw.layout.mxuCycle ? mxu.compute : matrix.mxu,
      "bank"_a = (s.bank + matrix.bank + vpu.readBank + mxu.readBank + dma.readBank),
      "bank_write"_a = (s.writeBank + matrix.writeStalls + vpu.writeBank + mxu.writeBank + dma.writeBank), "vectors"_a = s.vectors, "vpu"_a = s.vpu,
      "spill_read"_a = s.spillRead, "spill_written"_a = s.spillWritten, "spill_cycles"_a = s.spillCycles + clock.extraSpill,
      "reread"_a = s.reread, "shared_read"_a = s.shared, "peak_shared"_a = matrix.sharedBytes,
      "stage"_a = matrix.staging, "multicast_saved"_a = matrix.multicastSaved, "reused"_a = matrix.reused,
      "a_loads"_a = s.aLoads, "b_loads"_a = s.bLoads, "macs"_a = s.macs, "microtiles"_a = matrix.peTiles,
      "pe_wavefront"_a = matrix.peWavefront, "pe_preload"_a = matrix.pePreload,
      "epilogue"_a = matrix.epilogue + clock.extraBias, "store"_a = matrix.store + clock.extraStore,
      "reduce"_a = matrix.reduction,
      "reduce_bytes"_a = s.reduceBytes);
}
} // namespace npu

PYBIND11_MODULE(_native, m) {
  using namespace npu;
  EventClock::expose(m);
  m.def("vector_unit", [](const string &name) { return vectorUnitName(name); });
  m.def("next_hop", [](Int cols, Int src, Int dst, bool yFirst) {
    if (cols < 1 || src < 0 || dst < 0 || src > UINT32_MAX || dst > UINT32_MAX)
      throw std::invalid_argument("Invalid mesh coordinates");
    FabricSpec spec{};
    spec.cols = cols;
    return spec.nextHop(src, dst, yFirst);
  });
  m.def("matrix_banks", [](const py::dict &sram, const py::list &layouts, Int a, Int b, Int rows, Int cols,
                           Int width, Int bk, Int bn, Int hit, bool packed) {
    auto d = py::dict("layout"_a = layouts);
    if (a < 0 || b < 0 || a % 4 || b % 4 || std::max({a, b, bk, bn}) > UINT32_MAX || std::min(bk, bn) < 1)
      throw std::invalid_argument("Invalid matrix bank addresses");
    auto cost = matrixBanks(bankLayout(sram), layout(d, 0, bk), layout(d, 1, bn), a / 4, b / 4, rows, cols,
                            width, bk, bn, hit, packed);
    return std::make_pair(cost.read, cost.write);
  });
  py::register_exception<Hazard>(m, "HazardError", PyExc_RuntimeError);
  py::register_exception<Overflow>(m, "MemoryError", PyExc_MemoryError);
  m.def("run", [](py::dict h, py::list code, py::dict cfg, py::dict mem, py::dict packed, Int length,
                  bool trace, Shape grid, Int limit, py::object onPEUpdate, py::object onResult) {
    if (num(cfg, "num_cores", 1) <= 0 || num(cfg, "dma_channels", 1) <= 0 ||
        num(cfg, "dma_channels", 1) > 256)
      throw std::invalid_argument("Invalid core or DMA channel count");
    return Machine(h, code, cfg, mem, packed, length, trace, std::move(onPEUpdate),
                   std::move(onResult)).run(grid, limit);
  });
}
