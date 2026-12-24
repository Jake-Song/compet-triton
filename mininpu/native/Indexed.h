#pragma once
#include "Lanes.h"

namespace npu {
// A flat index names an element. Axis indexing replaces one coordinate,
// while index_select inserts the index tensor's dimensions at that axis.
struct IndexMap {
  Shape base;
  Int axis, inner = 1, indices = 1;
  bool select;
  explicit IndexMap(const py::dict &d, const Shape &shape, Int size, const Operand &index)
      : axis(num(d, "axis", -1)), select(num(d, "select")) {
    if (axis < 0) return;
    base = d["base_shape"].cast<Shape>();
    if (axis >= Int(base.size()) || elements(base) != size)
      throw std::invalid_argument("Invalid indexed buffer shape");
    if (select) {
      for (Int i = axis+1; i < Int(base.size()); ++i) inner *= base[i];
      indices = elements(index.shape);
      if (elements(shape) != size / base[axis] * indices)
        throw std::invalid_argument("Invalid index selection shape");
    } else if (base.size() != shape.size()) {
      throw std::invalid_argument("Incompatible index rank");
    }
  }
  Int operator()(const Operand &index, Int j, const Shape &shape) const {
    if (axis < 0) return integer(index.get(j, shape));
    Int pos = integer(select ? index.at((j / inner) % indices) : index.get(j, shape));
    if (pos < 0 || pos >= base[axis]) throw std::out_of_range("Index outside selected axis");
    if (select) return (j / inner / indices * base[axis] + pos) * inner + j % inner;
    Int stride = 1, offset = 0;
    for (Int k = shape.size() - 1; k >= 0; --k) {
      Int coord = k == axis ? pos : j % shape[k];
      if (coord >= base[k]) throw std::out_of_range("Index outside tensor");
      offset += coord * stride;
      j /= shape[k];
      stride *= base[k];
    }
    return offset;
  }
};

inline Number atomicResult(const string &op, Type type, Number old, Number value, Number replacement) {
  if (op == "ATOMIC.ADD" && type == Type::F32) return fpResult(float(old) + float(value));
  if (op == "ATOMIC.ADD") return old + value;
  if (op == "ATOMIC.MIN") return std::min(old, value);
  if (op == "ATOMIC.MAX") return std::max(old, value);
  if (op == "ATOMIC.XCHG") return value;
  if (op == "ATOMIC.CAS") return old == value ? replacement : old;
  if (type != Type::I32 && type != Type::I64)
    throw std::invalid_argument("Bitwise atomics require integer operands");
  if (op == "ATOMIC.AND") return integer(old) & integer(value);
  if (op == "ATOMIC.OR") return integer(old) | integer(value);
  if (op == "ATOMIC.XOR") return integer(old) ^ integer(value);
  throw std::invalid_argument("Unknown atomic operation");
}

void Machine::indexed(const Instruction &i) {
  auto &d = i.d;
  auto type = laneType(strval(d, "dtype"));
  Buffer buffer(mem[d["binding"]], type);
  auto shape = d["shape"].cast<Shape>();
  Int count = elements(shape);
  bool load = i.op == "DMA.GATHER", atomic = i.op.find("ATOMIC.") == 0;
  bool indexed = num(d, "indexed"), masked = num(d, "masked"), cas = i.op == "ATOMIC.CAS";
  Int arity = py::len(d["inputs"]), data = indexed, mask = data + (!load) + cas;
  if (arity != mask + masked && !(load && masked && arity == mask + 2))
    throw std::invalid_argument("Invalid indexed memory descriptor");
  Shape sources;
  auto args = operands(i, shape, arity, sources);
  IndexMap locate(d, shape, buffer.array.size(), args[0]);
  if (hw.layout.dmaCycle) {
    for (auto &arg : args) {
      if (!arg.data) continue;
      arg.dma = &clock.dmaTraffic;
      arg.dmaBanks = hw.layout.banks;
    }
  }
  bool scalar = num(d, "scalar_result");
  if (scalar && count != 1) throw std::invalid_argument("Invalid scalar destination");
  auto dst = (load || atomic) && !scalar ? view(cid, i.dst, count * words(type), true) : nullptr;
  Int live = 0;
  // Programs execute in grid order. Resolve collisions in increasing lane
  // order, returning the old value before each indivisible update.
  for (Int j = 0; j < count; ++j) {
    bool valid = !masked || args.at(mask).get(j, shape) != 0;
    Number result = 0;
    if (valid) {
      Int offset = indexed ? locate(args[0], j, shape) : j;
      if (offset < 0 || offset >= buffer.array.size())
        throw std::out_of_range("Unmasked HBM index " + std::to_string(offset) + " outside " +
                                strval(d, "binding") + " at PC " + std::to_string(pc));
      if (load || atomic) result = buffer.read(offset);
      if (!load) {
        Number x = args.at(data).get(j, shape);
        if (atomic) x = atomicResult(i.op, type, result, x, cas ? args.at(data+1).get(j, shape) : 0);
        buffer.write(offset, x);
      }
      ++live;
    } else if (load && arity == mask + 2) {
      result = args.at(mask+1).get(j, shape);
    }
    if (dst) writeLane(dst, j, type, result);
    if (scalar) core().regs[i.dst] = result;
  }
  if (!live && !hw.layout.dmaCycle) return;
  if (dst && hw.layout.dmaCycle)
    clock.dmaTraffic.add(true, i.dst / 4, count * words(type), hw.layout.banks);
  Int bytes = live * byteWidth(type);
  if (load || atomic) {
    mark(atomic ? "npu.atomic_read" : "npu.dma_gather");
    stats.read += bytes;
    clock.issue(cid, Timing::Load, hw.dma(bytes), bytes, bytes);
  }
  if (!load) {
    mark(atomic ? "npu.atomic" : "npu.dma_scatter");
    stats.written += bytes;
    clock.store(cid, bytes, false, core().chain);
  }
}
void Machine::blocked(const Instruction &i) {
  auto &d = i.d;
  bool load = i.op == "DMA.LD.BLOCK";
  auto type = laneType(strval(d, "dtype"));
  Buffer buffer(mem[d["binding"]], type);
  Shape shape = d["shape"].cast<Shape>(), order = d["order"].cast<Shape>();
  Shape regs = d["coords"].cast<Shape>(), checks = d["boundary"].cast<Shape>();
  Int rank = shape.size(), count = elements(shape);
  if (Int(regs.size()) != 1 + 3 * rank || Int(order.size()) != rank)
    throw std::invalid_argument("Invalid block pointer rank");
  auto sorted = order;
  std::sort(sorted.begin(), sorted.end());
  Shape dims, strides, offsets, logical(rank, 1);
  auto reg = [&](Int j) { return integer(core().regs.at(regs.at(j)), Type::I32); };
  Int base = reg(0);
  for (Int k = 0; k < rank; ++k) {
    if (sorted[k] != k) throw std::invalid_argument("Invalid block pointer order");
    dims.push_back(reg(1+k));
    strides.push_back(reg(1+rank+k));
    offsets.push_back(reg(1+2*rank+k));
    if (k > 0) logical[rank-k-1] = logical[rank-k] * shape[rank-k];
  }
  elements(dims);
  auto local = view(cid, i.dst, count * words(type), load);
  Int live = 0;
  for (Int j = 0; j < count; ++j) {
    Int rest = j, lane = 0;
    Number address = base;
    bool valid = true;
    for (auto k : order) {
      Int coord = rest % shape[k];
      rest /= shape[k];
      lane += coord * logical[k];
      Int pos = offsets[k] + coord;
      if (pos < 0 || pos >= dims[k]) {
        if (std::find(checks.begin(), checks.end(), k) == checks.end())
          throw std::out_of_range("Unchecked block pointer axis outside shape");
        valid = false;
      }
      address += Number(pos) * strides[k];
    }
    if (hw.layout.dmaCycle && (valid || load))
      clock.dmaTraffic.add(load, i.dst / 4 + lane * words(type), words(type), hw.layout.banks);
    if (!valid) {
      if (load) writeLane(local, lane, type, num(d, "nan") ? NAN : 0);
      continue;
    }
    if (address < 0 || address >= buffer.array.size())
      throw std::out_of_range("Block pointer outside HBM buffer");
    if (load) writeLane(local, lane, type, buffer.read(Int(address)));
    else buffer.write(Int(address), readLane(local, lane, type));
    ++live;
  }
  if (!live && !(load && hw.layout.dmaCycle)) return;
  Int bytes = live * byteWidth(type);
  mark(load ? "npu.dma_load_block" : "npu.dma_store_block");
  if (load) {
    stats.read += bytes;
    clock.issue(cid, Timing::Load, hw.dma(bytes), bytes, bytes);
  } else {
    stats.written += bytes;
    clock.store(cid, bytes, false, core().chain);
  }
}
} // namespace npu
