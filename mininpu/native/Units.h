#pragma once
#include "Memory.h"
#include "Collectives.h"

namespace npu {
// Project the output batch coordinate into each operand's leading axes.
inline Int batchIndex(Int index, const Shape &batch, const Shape &source) {
  if (batch.size() < source.size()) throw std::invalid_argument("Invalid batch rank");
  Int offset = 0, stride = 1;
  for (size_t i = 0; i < source.size(); ++i) {
    Int size = source[source.size()-1-i], extent = batch[batch.size()-1-i];
    if (size != 1 && size != extent) throw std::invalid_argument("Invalid batch broadcast");
    if (size != 1) offset += stride * (index % extent);
    stride *= size;
    index /= extent;
  }
  return offset;
}

void Machine::mxu(const Instruction &i) {
  auto &d = i.d;
  bool matrix = d.contains("stride");
  auto shape = matrix ? extent : d["shape"].cast<Shape>();
  if (i.op == "MXU.BATCH") {
    if (matrix || shape.size() < 3) throw std::invalid_argument("Invalid batch product");
    elements(shape);
    Shape batch(shape.begin(), shape.end()-2);
    auto left = d["batch_a"].cast<Shape>(), right = d["batch_b"].cast<Shape>();
    Int m = shape[shape.size()-2], n = shape.back(), k = num(d, "width");
    Int ab = elements({m, k}), bb = elements({k, n}), cb = elements({m, n});
    if (elements(left)*ab > INT32_MAX || elements(right)*bb > INT32_MAX)
      throw std::invalid_argument("Batch product too large");
    auto part = i;
    part.op = "MXU.MATMUL";
    part.d = py::dict("shape"_a = Shape{m, n}, "width"_a = k);
    for (Int j = 0; j < elements(batch); ++j) {
      part.a = i.a + 4 * ab * batchIndex(j, batch, left);
      part.b = i.b + 4 * bb * batchIndex(j, batch, right);
      part.dst = i.dst + 4 * cb * j;
      if (hw.layout.contend) clock.ports = {};
      mxu(part);
    }
    return;
  }
  Int m = shape.at(0), n = shape.at(1), pitch = matrix ? num(d, "pitch") : n;
  auto dst = matrix ? acc(i.dst, d, rank, true) : view(cid, i.dst, elements({m, n}), true);
  if (i.op == "MXU.ZERO") {
    for (Int r = 0; r < m; ++r)
      std::fill_n(dst + r * pitch, n, 0.f);
    if (hw.layout.mxuCycle) {
      auto &p = clock.matrixAccess;
      p.dim = hw.mxu;
      p.m = m;
      p.n = n;
      p.pitch = pitch;
      p.dst = dst - core().vmem.data();
      mark("npu.mxu_zero");
      clock.issue(cid, Timing::MXU, 0);
    }
    return;
  }
  Int k = num(d, "width");
  auto strides = d.contains("pitches") ? d["pitches"].cast<Shape>() : Shape{k, n};
  Int bk = strides.at(0), bn = strides.at(1);
  if (k <= 0 || bk < k || bn < n) throw Overflow("Invalid MXU pitch");
  auto sa = layout(d, 0, bk), sb = layout(d, 1, bn);
  auto a = view(cid, i.a, elements({m, bk})), b = view(cid, i.b, elements({k, bn}));
  auto readA = [&](Int r, Int q) { return a[r * bk + column(sa, r, q, bk)]; };
  auto readB = [&](Int q, Int c) { return b[q * bn + column(sb, q, c, bn)]; };
  auto banks = matrixBanks(hw.layout, sa, sb, i.a / 4, i.b / 4, m, n, k, bk, bn, 0, num(d, "packed"));
  if (hw.layout.mxuCycle) {
    banks = {};
    auto &p = clock.matrixAccess;
    p = {hw.dataflow, hw.mxu, m, n, k, i.a / 4, i.b / 4, dst - core().vmem.data(),
         bk, bn, pitch, sa, sb, bool(i.flags & 1 || i.op == "MXU.MMA"), {}};
    // Retain edge operands only when a user asks for PE values. Replay the
    // arithmetic with the resolved tick map, without buffering every MAC.
    if (!timedPE.is_none()) {
      std::vector<float> left(m * k), right(k * n);
      for (Int r = 0; r < m; ++r)
        for (Int q = 0; q < k; ++q) left[r * k + q] = readA(r, q);
      for (Int q = 0; q < k; ++q)
        for (Int c = 0; c < n; ++c) right[q * n + c] = readB(q, c);
      p.observe = [this, left = std::move(left), right = std::move(right), m, n, k,
                   coreId = cid, address = pc, index = stats.mxuIssued](const Shape &ticks) {
        std::vector<float> output(m * n);
        auto a = [&](Int r, Int q) { return left[r * k + q]; };
        auto b = [&](Int q, Int c) { return right[q * n + c]; };
        auto notify = [&](Int t, auto... fields) { timedPE(coreId, address, index, ticks.at(t), fields...); };
        if (hw.dataflow == PEDataflow::WeightStationary)
          runPEArray<true>(hw.mxu, m, n, k, a, b, output.data(), hw.fused, notify);
        else
          runPEArray<false>(hw.mxu, m, n, k, a, b, output.data(), hw.fused, notify);
      };
    }
  }
  auto work = hw.step(m, n, k, banks, 0, 0, 0);
  // Accumulate each K tile in FP32 before adding the previous partial.
  std::vector<float> partial(elements({m, n}));
  if (hw.dataflow == PEDataflow::Throughput) {
    std::vector<float> row(n);
    for (Int t = 0; t < k; ++t) {
      for (Int col = 0; col < n; ++col)
        row[col] = readB(t, col);
      for (Int r = 0; r < m; ++r) {
        float x = readA(r, t);
        for (Int col = 0; col < n; ++col)
          partial[r * n + col] = mac32(x, row[col], partial[r * n + col], hw.fused);
      }
    }
  } else {
    auto execute = [&](auto observe) {
      if (hw.dataflow == PEDataflow::WeightStationary)
        return runPEArray<true>(hw.mxu, m, n, k, readA, readB, partial.data(), hw.fused, observe);
      return runPEArray<false>(hw.mxu, m, n, k, readA, readB, partial.data(), hw.fused, observe);
    };
    // Trace values only on explicit request. Normal instruction tracing has
    // constant space per MXU issue and no Python calls in the inner loop.
    if (onPEUpdate.is_none()) {
      work.pe = execute([](auto...) {});
    } else {
      work.pe = execute([&](auto... fields) { onPEUpdate(cid, pc, stats.mxuIssued, fields...); });
    }
  }
  for (Int r = 0; r < m; ++r)
    for (Int col = 0; col < n; ++col) {
      auto &v = dst[r * pitch + col];
      float part = partial[r * n + col];
      v = (i.flags & 1 || i.op == "MXU.MMA") ? fpResult(v + part) : part;
    }
  report(dst, m, n, pitch);
  stats.macs += m * n * k;
  mark("npu.mxu_matmul", work.bank, 0, 0, -1, {m, n, k});
  ++stats.mxuIssued;
  clock.compute(cid, work);
}

void Machine::network(const Instruction &i) {
  Int peer = num(i.d, "peer"), count;
  if (i.op == "REDUCE.ADD.F32") {
    auto src = acc(i.a, i.d, peer);
    auto dst = acc(i.dst, i.d, 0, true);
    peer = ids.at(peer);
    Int pitch = num(i.d, "pitch");
    for (Int r = 0; r < extent.at(0); ++r)
      for (Int j = 0; j < extent.at(1); ++j)
        dst[r * pitch + j] = fpResult(dst[r * pitch + j] + src[r * pitch + j]);
    report(dst, extent[0], extent[1], pitch);
    count = elements(extent);
  } else {
    count = elements(i.d["shape"].cast<Shape>());
    if (i.op == "SEND") {
      auto src = view(cid, i.a, count);
      if (!messages.emplace(std::make_tuple(cid, peer, i.token), std::vector<float>(src, src + count)).second)
        throw Hazard("Duplicate SEND");
      return;
    }
    auto msg = messages.extract({peer, cid, i.token});
    if (msg.empty() || Int(msg.mapped().size()) != count) throw Hazard("Deadlock: unmatched RECV");
    std::copy_n(msg.mapped().data(), count, view(cid, i.dst, count, true));
  }
  mark("npu.reduce", 0, 0, 0, peer);
  if (i.op == "REDUCE.ADD.F32") {
    clock.reduce(cid, peer, count);
    stats.reduceBytes += 4 * count;
  } else {
    clock.issue(cid, Timing::Peer, hw.peer(4 * count), 4 * count, 0, false, 0, peer);
  }
}

inline Number scalar(const string &op, Number x, Number y) {
  if (op == "ADD") return x + y;
  if (op == "SUB") return x - y;
  if (op == "MUL") return x * y;
  if (op == "AND") return integer(x) & integer(y);
  if (op == "OR") return integer(x) | integer(y);
  if (op == "XOR") return integer(x) ^ integer(y);
  if (op == "SHL") return y >= 0 && y < 32 ? std::ldexp(x, int(y)) : 0;
  if (op == "DIV" || op == "REM") {
    if (!y) throw std::invalid_argument("Division by zero");
    return op == "DIV" ? std::floor(x / y) : x - y * std::floor(x / y);
  }
  if (op == "cmplt") return x < y;
  if (op == "cmple") return x <= y;
  if (op == "cmpgt") return x > y;
  if (op == "cmpge") return x >= y;
  if (op == "cmpeq") return x == y;
  if (op == "cmpne") return x != y;
  throw std::invalid_argument("Unknown operation " + op);
}

inline float evaluate(const string &name, float x, float y, float z) {
  if (name == "add") return fpResult(x + y);
  if (name == "sub") return fpResult(x - y);
  if (name == "mul") return fpResult(x * y);
  if (name == "div") return fpResult(x / y);
  if (name == "fma") return mac32(x, y, z, true);
  if (name == "pow") return std::pow(x, y);
  if (name == "max") return fpResult(std::isnan(y) ? y : std::max(x, y));
  if (name == "maxnum") {
    if (x == 0 && y == 0) return std::signbit(x) ? y : x;
    return fpResult(std::fmax(x, y));
  }
  if (name == "min") return fpResult(std::isnan(y) ? y : std::min(x, y));
  if (name == "select") return x != 0 ? y : z;
  if (name == "abs") return std::abs(x);
  if (name == "neg") return -x;
  if (name == "sqrt") return fpResult(std::sqrt(x));
  if (name == "rsqrt") return fpResult(1.f / std::sqrt(x));
  if (name == "exp") return std::exp(x);
  if (name == "log") return std::log(x);
  if (name == "sin") return std::sin(x);
  if (name == "cos") return std::cos(x);
  if (name == "tan") return std::tan(x);
  if (name == "asin") return std::asin(x);
  if (name == "acos") return std::acos(x);
  if (name == "atan") return std::atan(x);
  if (name == "sinh") return std::sinh(x);
  if (name == "cosh") return std::cosh(x);
  if (name == "erf") return std::erf(x);
  if (name == "erfc") return std::erfc(x);
  if (name == "exp2") return std::exp2(x);
  if (name == "log2") return std::log2(x);
  if (name == "expm1") return std::expm1(x);
  if (name == "log1p") return std::log1p(x);
  if (name == "reciprocal") return fpResult(1.f / x);
  if (name == "floor") return fpResult(std::floor(x));
  if (name == "ceil") return fpResult(std::ceil(x));
  if (name == "round") return fpResult(std::nearbyint(x));
  if (name == "trunc") return fpResult(std::trunc(x));
  if (name == "sign") return std::isnan(x) ? fpResult(x) : float((x > 0) - (x < 0));
  if (name == "isinf") return std::isinf(x);
  if (name == "isnan") return std::isnan(x);
  if (name == "atan2") return std::atan2(x, y);
  if (name == "fmod") return fpResult(std::fmod(x, y));
  if (name == "tanh") return std::tanh(x);
  if (name == "sigmoid") {
    float mag = std::exp(-std::abs(x));
    return (x >= 0 ? 1.f : mag) / (1.f + mag);
  }
  if (name == "copy" || name == "vbroadcast") return x;
  return scalar(name, x, y);
}

void Machine::vector(const Instruction &i) {
  auto &d = i.d;
  string name = i.op;
  if (name.find("VPU.V") == 0) name = name.substr(5, name.size() - 9);
  std::transform(name.begin(), name.end(), name.begin(), ::tolower);
  if (num(d, "scalar_result")) {
    auto &regs = core().regs;
    Int arity = num(d, "arity");
    if (arity < 1 || arity > 3) throw std::invalid_argument("Invalid scalar operation");
    Type type = laneType(strval(d, "dtype", "f32"));
    float lane[2];
    if (i.op == "BITCAST") {
      if (type != Type::F32 && type != Type::I32) throw std::invalid_argument("Invalid scalar bitcast");
      writeLane(lane, 0, type == Type::I32 ? Type::F32 : Type::I32, regs.at(i.a));
    } else {
      Number value = regs.at(i.a);
      if (i.op != "CAST")
        value = evaluate(name, value, arity >= 2 ? regs.at(i.b) : 0, arity >= 3 ? regs.at(i.c) : 0);
      writeLane(lane, 0, type, value);
    }
    regs[i.dst] = readLane(lane, 0, type);
    if (type == Type::F32 || type == Type::BF16 || type == Type::F16) report(lane, 1, 1, 1);
    return;
  }
  if (d.contains("stride")) {
    auto dst = acc(i.dst, d, rank, true), src = acc(i.a, d, 0);
    bool bias = d.contains("rhs_stride"), column = num(d, "column");
    Int m = extent.at(0), n = extent.at(1), pitch = num(d, "pitch");
    auto y = bias ? view(cid, i.b + slot * num(d, "rhs_stride"), column ? n : m * n) : nullptr;
    float value = bias ? 0 : d["constants"]["1"].cast<float>();
    for (Int r = 0; r < m; ++r)
      for (Int j = 0; j < n; ++j)
        dst[r * pitch + j] = evaluate(name, src[r * pitch + j], bias ? y[column ? j : r * n + j] : value, 0);
    report(dst, m, n, pitch);
    mark(bias ? "npu.vpu_bias" : "npu.vpu_relu");
    core().chain = clock.epilogue(cid, m * n, num(d, "overlap"), core().chain);
    return;
  }
  auto shape = d["shape"].cast<Shape>();
  Int n = elements(shape);
  auto type = laneType(strval(d, "dtype", "f32"));
  std::vector<VectorAccess> vectorAccesses;
  auto dst = view(cid, i.dst, n * words(type), true, &vectorAccesses);
  Shape sources;
  auto args = operands(i, shape, num(d, "arity"), sources, &vectorAccesses);
  auto &x = args[0];
  // Comparison outputs are predicates, so classify them by input type.
  auto operandType = name.find("cmp") == 0 ? x.type : type;
  bool integerLane = operandType == Type::I1 || operandType == Type::I32 || operandType == Type::I64;
  auto unitName = vectorUnitName(name, integerLane);
  const auto &unit = vectorUnits.at(unitName);
  Int groups = unit.groups(n), tree = 0;
  VectorTraffic traffic;
  if (hw.layout.cycle) {
    traffic.banks = hw.layout.banks;
    traffic.lanes = unit.lanes;
    traffic.dst = i.dst / 4;
    traffic.words = words(type);
    traffic.elements = n;
    traffic.operandDepth = unit.operands;
    traffic.resultDepth = unit.results;
    traffic.serial = !vectorPipelining;
    traffic.reads.resize(groups);
    for (auto &arg : args)
      if (arg.data) arg.traffic = &traffic;
    // Overlapping remaps cannot write an early group over a future input.
    for (const auto &access : vectorAccesses)
      if (!access.write && access.conflicts(vectorAccesses.front()) &&
          (access.lo != i.dst || access.hi != i.dst + 4 * n * words(type) ||
           std::string_view(unitName) == "permutation"))
        traffic.deferredWrite = true;
  }
  std::vector<Number> result(n);
  if (name.find("reduce_") == 0 || i.op == "SCAN" || i.op == "SORT" ||
      i.op == "TOPK" || i.op == "ARGSORT") {
    Int valid = length < 0 ? -1 : std::max<Int>(0, length - idx * block);
    Lines lines(x, d, valid);
    if (hw.layout.cycle) {
      // Stage each source once in axis traversal order. Host sort/comparison
      // code may visit an element many times in its own scratch storage.
      x.traffic = nullptr;
      traffic.deferredWrite = true;
      groups = unit.groups(elements(x.shape));
      traffic.reads.resize(groups);
      for (Int g = 0; g < lines.outer * lines.inner; ++g)
        for (Int j = 0; j < lines.active; ++j) {
          traffic.select(g * lines.width + j);
          traffic.read(x.wordBase + lines.offset(g, lines.width, j) * words(x.type), words(x.type));
        }
    }
    collective(name, d, x, result, lines);
    // Typed collectives issue one vector per input group before the tree.
    // Legacy v1 reductions were billed by destination width.
    if (d.contains("input_types")) groups = unit.groups(elements(x.shape));
    for (Int t = std::min(lines.width, unit.lanes)-1; t; t >>= 1)
      ++tree;
  } else if (i.op == "GATHER" || i.op == "SCATTER") {
    auto indexShape = d["index_shape"].cast<Shape>();
    Int size = elements(x.shape), updates = elements(indexShape);
    bool scatter = i.op == "SCATTER";
    if (!x.data || n != (scatter ? size : updates))
      throw std::invalid_argument("Invalid gather/scatter shape");
    IndexMap locate(d, indexShape, size, args[1]);
    if (scatter) {
      traffic.deferredWrite = true;
      for (Int j = 0; j < size; ++j) {
        traffic.select(j);
        result[j] = x.at(j);
      }
    }
    for (Int j = 0; j < updates; ++j) {
      traffic.select(scatter ? j % size : j);
      Int pos = locate(args[1], j, indexShape);
      if (pos < 0 || pos >= size) throw std::out_of_range("Index outside tensor");
      if (scatter) result[pos] = args[2].get(j, indexShape);
      else result[j] = x.at(pos);
    }
  } else if (i.op == "REINDEX") {
    auto strides = d["strides"].cast<Shape>();
    auto period = d.contains("period") ? d["period"].cast<Shape>() : shape;
    Int start = num(d, "start"), size = elements(x.shape);
    if (!x.data || strides.size() != shape.size() || period.size() != shape.size())
      throw std::invalid_argument("Invalid reindex descriptor");
    elements(period);
    for (Int j = 0; j < n; ++j) {
      Int offset = start, rest = j;
      for (Int k = shape.size()-1; k >= 0; --k) {
        if (strides[k] < INT32_MIN || strides[k] > INT32_MAX)
          throw std::invalid_argument("Invalid reindex stride");
        offset += (rest % shape[k]) % period[k] * strides[k];
        rest /= shape[k];
      }
      if (offset < 0 || offset >= size) throw std::out_of_range("Slice outside tensor");
      traffic.select(j);
      result[j] = x.at(offset);
    }
  } else if (i.op == "CAT") {
    Int axis = num(d, "axis"), left = x.shape.at(axis), right = args[1].shape.at(axis);
    for (Int k = axis + 1; k < Int(shape.size()); ++k) {
      left *= shape[k];
      right *= shape[k];
    }
    if (!x.data || !args[1].data || n % (left+right) ||
        n/(left+right)*left != elements(x.shape) || n/(left+right)*right != elements(args[1].shape))
      throw std::invalid_argument("Incompatible concatenation");
    for (Int j = 0; j < n; ++j) {
      traffic.select(j);
      Int outer = j/(left+right), col = j%(left+right);
      result[j] = col < left ? x.at(outer*left+col) : args[1].at(outer*right+col-left);
    }
  } else if (i.op == "TRANSPOSE") {
    if (!x.data || x.shape.size() != 2 || shape != Shape{x.shape[1], x.shape[0]})
      throw std::invalid_argument("Invalid transpose");
    for (Int j = 0; j < n; ++j) {
      traffic.select(j);
      result[j] = x.at((j % shape[1]) * shape[0] + j / shape[1]);
    }
  } else if (i.op == "VFILL") {
    std::fill(result.begin(), result.end(), literal(d["value"]));
  } else if (i.op == "VRANGE") {
    std::iota(result.begin(), result.end(), num(d, "start", i.imm));
  } else if (i.op == "RESHAPE" || i.op == "FIRST") {
    Int size = elements(x.shape);
    if (!x.data || (i.op == "RESHAPE" ? size != n : size % n != 0))
      throw std::invalid_argument("Invalid reshape or reduction result");
    for (Int j = 0; j < n; ++j) {
      traffic.select(j);
      result[j] = x.at(j * (size / n));
    }
  } else {
    bool integer =
        i.op == "ADD" || i.op == "SUB" || i.op == "MUL" || i.op == "DIV" || i.op == "REM" ||
        i.op == "SHL" || i.op == "AND" || i.op == "OR" || i.op == "XOR";
    for (Int j = 0; j < n; ++j) {
      traffic.select(j);
      auto a = x.get(j, shape), b = args[1].get(j, shape);
      if (integer || name.find("cmp") == 0)
        result[j] = scalar(integer ? i.op : name, a, b);
      else if (name == "copy" || name == "vbroadcast" || i.op == "CAST" || i.op == "BITCAST")
        result[j] = a;
      else if (name == "select")
        result[j] = a != 0 ? b : args[2].get(j, shape);
      else if (name == "min" || name == "max")
        result[j] = combine(name, a, b, type);
      else
        result[j] = evaluate(name, a, b, args[2].get(j, shape));
    }
  }
  if (i.op == "BITCAST") {
    if (!x.data || x.shape != shape || words(type) != 1 || words(x.type) != 1)
      throw std::invalid_argument("Invalid bitcast");
    std::memmove(dst, x.data, n * sizeof(float));
  } else {
    for (Int j = 0; j < n; ++j) writeLane(dst, j, type, result[j]);
  }
  if (type == Type::F32 || type == Type::BF16 || type == Type::F16) report(dst, 1, n, n);
  auto read = hw.layout.cycle ? 0 : hw.bankPenalty * contiguous(hw.layout, sources, n, false, unit.lanes);
  auto write = hw.layout.cycle ? 0 : hw.bankPenalty * contiguous(hw.layout, {i.dst}, n, true, unit.lanes);
  auto cycles = unit.cycles(groups) + tree + read + write;
  stats.vectors += groups + tree;
  stats.bank += read;
  stats.writeBank += write;
  stats.vpu += cycles;
  mark("npu.vpu_" + name, read + write, 0, 0, -1, {}, unitName);
  traffic.tree = tree;
  if (vectorPipelining || hw.layout.cycle)
    clock.issueVector(cid, cycles, d.contains("bundle"),
                      {unitName, unit.latency, unit.interval, std::move(vectorAccesses), std::move(traffic)});
  else
    clock.issue(cid, Timing::VPU, cycles, 0, 0, d.contains("bundle"));
}
} // namespace npu
