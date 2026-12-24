#pragma once
#include "Indexed.h"

namespace npu {
inline Int contiguous(const BankLayout &hw, const Shape &offsets, Int count, bool write, Int width = 256) {
  if (!hw.conflicts || !hw.banks) return 0;
  Int lanes = std::min(width, hw.lanes);
  auto rounds = [&](Int n) {
    BankGroup group;
    for (Int offset : offsets)
      for (Int j = 0; j < n; ++j)
        group.add(offset / 4 + j, hw.banks);
    return group.stalls(write ? hw.writes : hw.reads);
  };
  return count / lanes * rounds(lanes) + rounds(count % lanes);
}

inline Swizzle layout(const py::dict &d, Int operand, Int pitch) {
  if (!d.contains("layout")) return {};
  auto value = d["layout"][py::int_(operand)].cast<py::object>();
  if (value.is_none()) return {};
  auto cfg = value.cast<py::dict>();
  Swizzle s{num(cfg, "max_phase"), num(cfg, "per_phase"), num(cfg, "vec")};
  if (s.phase <= 0 || s.perPhase <= 0 || s.vec <= 0 || s.phase > pitch || s.vec > pitch)
    throw std::invalid_argument("Invalid swizzle");
  return s;
}

inline Int column(Swizzle sw, Int row, Int col, Int pitch) {
  Int index = sw.column(row, col);
  if (index < 0 || index >= pitch) throw Overflow("Swizzle exceeds VMEM pitch");
  return index;
}

void Machine::linear(const Instruction &i) {
  const auto &d = i.d;
  Int n = num(d, "tile_elems");
  bool load = i.op == "DMA.LD.ASYNC" || i.op == "DMA.RELOAD";
  auto local = view(cid, i.dst, n, load);
  Int start = (num(d, "repeat") ? 0 : idx * block) + num(d, "tile_offset");
  Int valid = length < 0 ? n : std::clamp(length - start, Int(0), n);
  float *external;
  Array buf;
  if (d.contains("spill_offset")) {
    Int offset = num(d, "spill_offset");
    if (offset < 0 || offset % 4 || offset / 4 + valid > Int(scratch.size()))
      throw Overflow("HBM spill buffer out of bounds");
    external = scratch.data() + offset / 4;
  } else {
    buf = mem[d["hbm_param"]].cast<Array>();
    if (num(d, "scalar") || num(d, "broadcast_row")) {
      start = num(d, "repeat") ? 0 : idx;
      valid = 1;
    }
    if (start < 0) throw std::invalid_argument("Negative linear offset");
    if (h.contains("dtypes") && valid && start + valid > buf.size())
      throw std::out_of_range("Active vector DMA exceeds HBM buffer " + strval(d, "hbm_param"));
    valid = std::min(valid, std::max<Int>(0, buf.size() - start));
    external = valid ? buf.mutable_data() + start : nullptr;
  }
  if (load) std::fill_n(local, n, d.contains("other") ? d["other"].cast<float>() : 0.f);
  if (valid) {
    if (load && num(d, "broadcast_row"))
      std::fill_n(local, n, *external);
    else if (load)
      std::copy_n(external, valid, local);
    else
      std::copy_n(local, valid, external);
  } else if (!load || !hw.layout.dmaCycle) {
    return;
  }
  auto bytes = 4 * valid;
  if (hw.layout.dmaCycle) {
    clock.dmaTraffic.spill = d.contains("spill_offset");
    clock.dmaTraffic.add(load, i.dst / 4, load ? n : valid, hw.layout.banks);
  }
  auto stall = hw.layout.dmaCycle ? 0 : hw.bankPenalty * contiguous(hw.layout, {i.dst}, valid, load);
  auto cycles = hw.dma(bytes) + stall;
  mark(num(d, "reread") ? "npu.reread" : strval(d, "event"), stall);
  clock.issue(cid, load ? Timing::Load : Timing::Store, cycles, bytes, load ? bytes : 0, true);
  if (load) {
    stats.writeBank += stall;
    stats.read += bytes;
    if (num(d, "reread")) stats.reread += bytes;
  } else {
    stats.bank += stall;
    stats.written += bytes;
  }
  if (d.contains("spill_offset")) {
    stats.spillCycles += cycles;
    (load ? stats.spillRead : stats.spillWritten) += bytes;
  }
}

void Machine::stage(const Instruction &i) {
  if (!num(job, "stage")) return;
  Int bytes = 0;
  for (Int axis : {0, 1}) {
    if (!num(i.d, axis ? "right" : "left")) continue;
    string name = axis ? "B" : "A";
    auto src = mem[py::str(name)].cast<Array>();
    Int start = origin.at(axis);
    if (src.ndim() != 2 || start < 0 || start >= src.shape(axis))
      throw std::invalid_argument("Invalid shared panel");
    Int size = std::min<Int>(num(i.d, axis ? "width" : "height"), src.shape(axis) - start);
    Shape shape{src.shape(0), src.shape(1)};
    shape[axis] = size;
    bytes += 4 * elements(shape);
    if (bytes > sharedCapacity) throw Overflow("Shared SRAM overflow");
    Array panel(shape);
    for (Int r = 0; r < shape[0]; ++r)
      std::copy_n(src.data() + (r + (axis ? 0 : start)) * src.shape(1) + (axis ? start : 0), shape[1],
                  panel.mutable_data() + r * shape[1]);
    panels[name] = {start, panel};
  }
  mark("npu.stage");
  clock.stagePanel(bytes);
}

void Machine::pair(const Instruction &i) {
  auto &d = i.d;
  auto &c = core();
  auto pitches = d["pitches"].cast<Shape>();
  auto names = d["sources"].cast<std::vector<string>>();
  auto shared = d["shared"].cast<Shape>();
  Int m = extent.at(0), n = extent.at(1), k = num(d, "width"), t = num(d, "k_tile");
  Int bk = pitches.at(0), bn = pitches.at(1);
  if (bk < k || bn < n || k <= 0) throw Overflow("Invalid DMA pitch");
  auto sa = layout(d, 0, bk), sb = layout(d, 1, bn);
  Int hit = 0;
  string keep = strval(d, "reuse", "none");
  if (keep != "none") {
    Int axis = keep == "a" ? 0 : 1;
    auto panel = tile.at(axis);
    if (c.resident.count(t) && c.resident.at(t) == panel) hit = axis + 1;
    c.resident[t] = panel;
  }
  Int promotion = bool(shared.at(0)) + 2 * bool(shared.at(1));
  Int mask = i.op == "DMA.MULTICAST" ? num(job, "mask") : 0;
  std::vector<Span> spans;
  std::vector<std::function<void()>> writes;
  for (Int j : {0, 1}) {
    if (hit == j + 1) continue;
    auto &name = names.at(j);
    Int addr = j ? i.a : i.dst, rows = j ? k : m, cols = j ? n : k, pitch = j ? bn : bk;
    Int size = elements({rows, pitch});
    auto dst = view(cid, addr, size, true);
    Span span{addr, addr + 4 * size};
    if (!spans.empty() && spans[0].overlaps(span)) throw Hazard("Overlapping DMA destinations");
    spans.push_back(span);
    auto sw = j ? sb : sa;
    if (hw.layout.dmaCycle)
      for (Int y = 0; y < rows; ++y)
        for (Int x = 0; x < cols; ++x)
          clock.dmaTraffic.add(true, addr / 4 + y * pitch + column(sw, y, x, pitch), 1, hw.layout.banks);
    auto key = std::make_tuple(name, origin.at(j), num(d, "origin"));
    bool broadcast = i.op == "DMA.MULTICAST" && !shared[j];
    std::vector<float> data(size);
    if (broadcast && (mask & (1 << j)) && broadcasts.count(key)) {
      data = broadcasts.at(key);
      if (Int(data.size()) < size) throw Hazard("Short multicast panel");
    } else {
      Int r = j ? num(d, "origin") : origin.at(0), col = j ? origin.at(1) : num(d, "origin");
      Array src;
      Int base = 0;
      if (shared[j]) {
        auto &panel = panels.at(name);
        (j ? col : r) -= panel.first;
        src = panel.second;
      } else if (j && packed.contains(py::str(name))) {
        src = packed[py::str(name)].cast<Array>();
        if (src.ndim() != 4 || t < 0 || t >= src.shape(0) || tile.at(1) < 0 || tile.at(1) >= src.shape(1))
          throw std::invalid_argument("Invalid packed tile");
        base = (t * src.shape(1) + tile[1]) * src.shape(2) * src.shape(3);
        r = col = 0;
      } else {
        src = mem[py::str(name)].cast<Array>();
      }
      if (src.ndim() < 2 || r < 0 || col < 0) throw std::invalid_argument("Invalid DMA source");
      Int height = src.shape(src.ndim() - 2), width = src.shape(src.ndim() - 1);
      for (Int y = 0; y < rows && y + r < height; ++y)
        for (Int x = 0; x < cols && x + col < width; ++x)
          data[y * pitch + column(sw, y, x, pitch)] = src.data()[base + (y + r) * width + x + col];
      if (broadcast) broadcasts[key] = data;
    }
    writes.emplace_back([dst, rows, cols, pitch, sw, data = std::move(data)] {
      for (Int y = 0; y < rows; ++y)
        for (Int x = 0; x < cols; ++x) {
          Int off = y * pitch + column(sw, y, x, pitch);
          dst[off] = data[off];
        }
    });
    ++(j ? stats.bLoads : stats.aLoads);
  }
  auto banks = matrixBanks(hw.layout, sa, sb, i.dst / 4, i.a / 4, m, n, k, bk, bn, hit, num(d, "packed"));
  if (hw.layout.dmaCycle) {
    clock.dmaTraffic.paired = true;
    banks = {};
  }
  auto work = hw.step(m, n, k, banks, promotion, hit, mask);
  stats.shared += work.shared;
  mark("npu.dma_load_2d", work.write, work.shared + work.multicast, work.reused);
  if (c.inputs.count(i.token)) throw Hazard("DMA token still in use");
  c.inputs[i.token] = {clock.loadPair(cid, work), std::move(spans), [writes = std::move(writes)] {
                         for (auto &write : writes)
                           write();
                       }};
}

// Explicit tiles charge live HBM elements. Padded matrix descriptors charge
// their physical transfer size, even on a partially masked edge.
void Machine::dma(const Instruction &i) {
  auto &d = i.d;
  if (d.contains("bundle")) return linear(i);
  if (i.op == "DMA.STAGE") return stage(i);
  if (d.contains("sources")) return pair(i);
  Type type = laneType(strval(d, "dtype", "f32"));
  Buffer buffer(mem[d["binding"]], type);
  auto &buf = buffer.array;
  bool load = i.op.find("DMA.LD") == 0, explicitTile = d.contains("shape");
  Shape shape = extent, coords = origin;
  if (explicitTile) {
    shape = d["shape"].cast<Shape>();
    if (d.contains("origin"))
      coords = d["origin"].cast<Shape>();
    else {
      coords.clear();
      for (Int reg : d["coords"].cast<Shape>()) {
        auto value = core().regs.at(reg);
        if (!std::isfinite(value) || value < INT32_MIN || value > INT32_MAX)
          throw std::invalid_argument("Invalid DMA coordinate");
        coords.push_back(Int(value));
      }
    }
  } else if (load && num(d, "column")) {
    shape = {extent.at(1)};
    coords = {origin.at(1)};
  }
  if (shape.empty() || shape.size() != coords.size() || Int(shape.size()) != buf.ndim() ||
      std::any_of(coords.begin(), coords.end(), [](Int v) { return v < INT32_MIN || v > INT32_MAX; }))
    throw std::invalid_argument("Invalid DMA shape");
  Int count = elements(shape), pitch = !explicitTile && !load ? num(d, "pitch") : shape.back();
  Int addr = i.dst + (explicitTile ? 0 : slot * num(d, "stride"));
  auto local = !explicitTile && !load ? acc(i.dst, d, 0) : view(cid, addr, count * words(type), load);
  std::vector<std::pair<Int, Number>> stores;
  Int live = 0;
  auto other = d.contains("other") ? literal(d["other"]) : 0;
  for (Int idx = 0; idx < count; ++idx) {
    Int rem = idx, offset = 0, stride = 1;
    bool valid = true;
    for (Int axis = shape.size() - 1; axis >= 0; --axis) {
      Int pos = coords[axis] + rem % shape[axis];
      if (pos < 0 || pos >= buf.shape(axis)) {
        valid = false;
        break;
      }
      offset += pos * stride;
      rem /= shape[axis];
      stride *= buf.shape(axis);
    }
    live += valid;
    if (hw.layout.dmaCycle && (load || valid || !explicitTile)) {
      auto index = load ? idx : idx / shape.back() * pitch + idx % shape.back();
      clock.dmaTraffic.add(load, addr / 4 + index * words(type), words(type), hw.layout.banks);
    }
    if (load)
      writeLane(local, idx, type, valid ? buffer.read(offset) : other);
    else if (valid)
      stores.emplace_back(offset, readLane(local, idx / shape.back() * pitch + idx % shape.back(), type));
  }
  Int bytes = byteWidth(type) * (explicitTile ? live : count), cycles = hw.dma(bytes);
  if (load) {
    mark(explicitTile ? "npu.dma_load_tile" : "npu.dma_load_bias");
    if (explicitTile) {
      stats.read += bytes;
      clock.issue(cid, Timing::Load, cycles, bytes, bytes);
    } else {
      clock.dmaTraffic.bias = true;
      clock.bias(cid, bytes);
    }
  } else {
    stats.written += bytes;
    mark("npu.dma_store_2d");
    bool async = i.op == "DMA.ST.2D.ASYNC";
    auto done = clock.store(cid, bytes, async, core().chain);
    auto commit = [buffer, stores = std::move(stores)]() mutable {
      for (auto [off, value] : stores)
        buffer.write(off, value);
    };
    if (async)
      core().outputs[slot] = {done, {{addr, addr + num(d, "stride")}}, std::move(commit)};
    else
      commit();
  }
}
} // namespace npu
