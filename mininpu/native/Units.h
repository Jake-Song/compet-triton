#pragma once
#include "Memory.h"

namespace npu {
void Machine::mxu(const Instruction &i) {
  auto &d = i.d;
  bool matrix = d.contains("stride");
  auto shape = matrix ? extent : d["shape"].cast<Shape>();
  Int m = shape.at(0), n = shape.at(1), pitch = matrix ? num(d, "pitch") : n;
  auto dst = matrix ? acc(i.dst, d, rank, true) : view(cid, i.dst, elements({m, n}), true);
  if (i.op == "MXU.ZERO") {
    for (Int r = 0; r < m; ++r)
      std::fill_n(dst + r * pitch, n, 0.f);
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
          partial[r * n + col] += x * row[col];
      }
    }
  } else {
    auto execute = [&](auto observe) {
      if (hw.dataflow == PEDataflow::WeightStationary)
        return runPEArray<true>(hw.mxu, m, n, k, readA, readB, partial.data(), observe);
      return runPEArray<false>(hw.mxu, m, n, k, readA, readB, partial.data(), observe);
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
      v = (i.flags & 1 || i.op == "MXU.MMA" ? v : 0.f) + partial[r * n + col];
    }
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
        dst[r * pitch + j] += src[r * pitch + j];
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

inline double scalar(const string &op, double x, double y) {
  if (op == "ADD") return x + y;
  if (op == "SUB") return x - y;
  if (op == "MUL") return x * y;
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
  if (name == "add") return x + y;
  if (name == "sub") return x - y;
  if (name == "mul") return x * y;
  if (name == "div") return x / y;
  if (name == "fma") return x * y + z;
  if (name == "pow") return std::pow(x, y);
  if (name == "max") return std::isnan(y) ? y : std::max(x, y);
  if (name == "maxnum") return std::fmax(x, y);
  if (name == "min") return std::isnan(y) ? y : std::min(x, y);
  if (name == "select") return x != 0 ? y : z;
  if (name == "abs") return std::abs(x);
  if (name == "neg") return -x;
  if (name == "sqrt") return std::sqrt(x);
  if (name == "rsqrt") return 1.f / std::sqrt(x);
  if (name == "exp") return std::exp(x);
  if (name == "log") return std::log(x);
  if (name == "tanh") return std::tanh(x);
  if (name == "sigmoid") {
    float mag = std::exp(-std::abs(x));
    return (x >= 0 ? 1.f : mag) / (1.f + mag);
  }
  if (name == "copy" || name == "vbroadcast") return x;
  return scalar(name, x, y);
}

struct Operand {
  float constant = 0;
  const float *data = nullptr;
  Shape shape;
  float get(Int index, const Shape &out) const {
    if (!data) return constant;
    if (shape == out) return data[index];
    Int offset = 0, stride = 1;
    for (size_t j = 0; j < shape.size(); ++j) {
      Int n = shape[shape.size() - 1 - j], size = out.at(out.size() - 1 - j);
      if (n != size && n != 1) throw std::invalid_argument("Incompatible broadcast");
      if (n > 1) offset += index % size * stride;
      index /= size;
      stride *= n;
    }
    return data[offset];
  }
};

void Machine::vector(const Instruction &i) {
  auto &d = i.d;
  string name = i.op;
  if (name.find("VPU.V") == 0) name = name.substr(5, name.size() - 9);
  std::transform(name.begin(), name.end(), name.begin(), ::tolower);
  if (d.contains("stride")) {
    auto dst = acc(i.dst, d, rank, true), src = acc(i.a, d, 0);
    bool bias = d.contains("rhs_stride"), column = num(d, "column");
    Int m = extent.at(0), n = extent.at(1), pitch = num(d, "pitch");
    auto y = bias ? view(cid, i.b + slot * num(d, "rhs_stride"), column ? n : m * n) : nullptr;
    float value = bias ? 0 : d["constants"]["1"].cast<float>();
    for (Int r = 0; r < m; ++r)
      for (Int j = 0; j < n; ++j)
        dst[r * pitch + j] = evaluate(name, src[r * pitch + j], bias ? y[column ? j : r * n + j] : value, 0);
    mark(bias ? "npu.vpu_bias" : "npu.vpu_relu");
    core().chain = clock.epilogue(cid, m * n, num(d, "overlap"), core().chain);
    return;
  }
  auto shape = d["shape"].cast<Shape>();
  Int n = elements(shape);
  auto dst = view(cid, i.dst, n, true);
  Shape sources, addrs{i.a, i.b, i.c};
  Operand args[3];
  auto constants = d.contains("constants") ? d["constants"].cast<py::dict>() : py::dict();
  auto regs = d.contains("registers") ? d["registers"].cast<py::dict>() : py::dict();
  for (Int j = 0; j < num(d, "arity"); ++j) {
    Int addr = addrs.at(j);
    auto key = py::str(std::to_string(j));
    if (constants.contains(key))
      args[j].constant = constants[key].cast<float>();
    else if (regs.contains(key))
      args[j].constant = core().regs.at(addr);
    else {
      sources.push_back(addr);
      auto &s = args[j].shape;
      s = d.contains("inputs") ? d["inputs"][py::int_(j)].cast<Shape>() : shape;
      args[j].data = view(cid, addr, elements(s));
    }
  }
  auto &x = args[0];
  Int count = hw.vector(n);
  std::vector<float> result(n);
  if (name.find("reduce_") == 0) {
    if (!x.data || x.shape.empty()) throw std::invalid_argument("Invalid reduction shape");
    Int width = x.shape.back(), active = length < 0 ? width : std::clamp(length - idx * block, Int(0), width);
    // A vector bundle can consume the row result in every lane, while a
    // tensor reduction can have a single destination element per row.
    Int rows = elements(x.shape) / width;
    if (n % rows) throw std::invalid_argument("Invalid reduction destination");
    for (Int r = 0; r < rows && active; ++r) {
      auto row = x.data + r * width;
      float value = row[0];
      for (Int j = 1; j < active; ++j)
        value = name == "reduce_max"   ? evaluate("max", value, row[j], 0)
                : name == "reduce_min" ? evaluate("min", value, row[j], 0)
                                       : value + row[j];
      std::fill_n(result.begin() + r * (n / rows), n / rows, name == "reduce_mean" ? value / active : value);
    }
    for (Int t = std::min(width, hw.vpu) - 1; t; t >>= 1)
      ++count;
  } else if (i.op == "TRANSPOSE") {
    if (!x.data || x.shape.size() != 2 || shape != Shape{x.shape[1], x.shape[0]})
      throw std::invalid_argument("Invalid transpose");
    for (Int j = 0; j < n; ++j)
      result[j] = x.data[(j % shape[1]) * shape[0] + j / shape[1]];
  } else if (i.op == "VFILL") {
    std::fill(result.begin(), result.end(), d["value"].cast<float>());
  } else if (i.op == "VRANGE") {
    std::iota(result.begin(), result.end(), i.imm);
  } else {
    bool integer =
        i.op == "ADD" || i.op == "SUB" || i.op == "MUL" || i.op == "DIV" || i.op == "REM" || i.op == "SHL";
    for (Int j = 0; j < n; ++j) {
      auto a = x.get(j, shape), b = args[1].get(j, shape);
      result[j] = integer ? scalar(i.op, a, b) : evaluate(name, a, b, args[2].get(j, shape));
    }
  }
  std::copy_n(result.data(), n, dst);
  auto read = hw.bankPenalty * contiguous(hw.layout, sources, n, false, hw.vpu);
  auto write = hw.bankPenalty * contiguous(hw.layout, {i.dst}, n, true, hw.vpu);
  auto cycles = vpuLatency + count + read + write;
  stats.vectors += count;
  stats.bank += read;
  stats.writeBank += write;
  stats.vpu += cycles;
  mark("npu.vpu_" + name, read + write);
  clock.issue(cid, Timing::VPU, cycles, 0, 0, d.contains("bundle"));
}
} // namespace npu
