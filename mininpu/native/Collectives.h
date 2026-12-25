#pragma once
#include "Lanes.h"
#include <numeric>

namespace npu {
// Each group visits one line along the selected axis. Elements in the same
// line are separated by the product of the trailing dimensions.
struct Lines {
  Int outer, width, inner = 1, active;
  Lines(const Operand &x, const py::dict &d, Int valid) {
    if (!x.data || x.shape.empty()) throw std::invalid_argument("Expected a tensor for a collective");
    Int rank = x.shape.size(), axis = num(d, "axis", rank-1);
    if (axis < 0 || axis >= rank) throw std::invalid_argument("Invalid collective axis");
    width = x.shape[axis];
    for (Int i = axis+1; i < rank; ++i) inner *= x.shape[i];
    outer = elements(x.shape) / (width * inner);
    active = valid < 0 || rank != 1 ? width : std::min(width, valid);
  }
  Int offset(Int group, Int size, Int j) const {
    return (group / inner * size + j) * inner + group % inner;
  }
};

inline bool before(Number a, Number b, bool descending) {
  if (std::isnan(a) || std::isnan(b))
    return descending ? std::isnan(a) && !std::isnan(b) : !std::isnan(a) && std::isnan(b);
  return descending ? a > b : a < b;
}

inline Number identity(const string &op, Type type) {
  if (op == "sum" || op == "any") return 0;
  if (op == "prod" || op == "all") return 1;
  if (op != "min" && op != "max") throw std::invalid_argument("Unsupported scan operator");
  bool high = op == "min";
  if (type == Type::I1) return high;
  if (type == Type::I32) return high ? INT32_MAX : INT32_MIN;
  if (type == Type::I64) return high ? INT64_MAX : INT64_MIN;
  return high ? INFINITY : -INFINITY;
}

inline Number combine(const string &op, Number a, Number b, Type type) {
  if ((op == "min" || op == "max") && (std::isnan(a) || std::isnan(b)))
    return std::numeric_limits<float>::quiet_NaN();
  if (op == "min") return std::min(a, b);
  if (op == "max") return std::max(a, b);
  if (op == "any") return a || b;
  if (op == "all") return a && b;
  if (type == Type::I32 || type == Type::I64) {
    // Keep low bits even for products wider than the host floating register.
    uint64_t left = Int(a), right = Int(b);
    uint64_t word = op == "prod" ? left * right : left + right;
    uint64_t sign = uint64_t(1) << (type == Type::I32 ? 31 : 63);
    return Number(word & (sign - 1)) - Number(word & sign);
  }
  return fpResult(float(op == "prod" ? a*b : a+b));
}

inline void collective(const string &name, const py::dict &d, const Operand &x,
                       std::vector<Number> &out, const Lines &lines) {
  auto [outer, width, inner, active] = lines;
  Int groups = outer * inner, n = out.size(), k = n / groups;
  bool scan = name == "scan", order = name == "sort" || name == "topk" || name == "argsort";
  if (n % groups || k < 1 || k > width || (!order && k != width && (scan || k != 1)))
    throw std::invalid_argument("Invalid collective output shape");
  if (!active) return;
  string op = scan ? strval(d, "operation") : order ? name : name.substr(7);
  bool descending = num(d, "descending"), sorted = num(d, "sorted", 1);
  bool reverse = num(d, "reverse"), exclusive = num(d, "exclusive");
  Int correction = num(d, "correction");
  std::vector<Int> indices(order ? active : 0);
  for (Int g = 0; g < groups; ++g) {
    auto get = [&](Int j) { return x.at(lines.offset(g, width, j)); };
    auto put = [&](Int j, Number z) { out[lines.offset(g, k, j)] = z; };
    if (order) {
      std::iota(indices.begin(), indices.end(), 0);
      Int chosen = std::min(k, active);
      std::partial_sort(indices.begin(), indices.begin()+chosen, indices.end(), [&](Int a, Int b) {
        auto left = get(a), right = get(b);
        if (left == right || (std::isnan(left) && std::isnan(right))) return a < b;
        return before(left, right, descending);
      });
      if (!sorted) std::sort(indices.begin(), indices.begin()+chosen);
      for (Int j = 0; j < chosen; ++j)
        put(j, name == "argsort" ? indices[j] : get(indices[j]));
      for (Int j = chosen; j < k; ++j) put(j, name == "argsort" ? -1 : 0);
      continue;
    }
    if (scan) {
      Number acc = identity(op, x.type);
      for (Int t = 0; t < active; ++t) {
        Int j = reverse ? active-1-t : t;
        if (exclusive) put(j, acc);
        acc = combine(op, acc, get(j), x.type);
        if (!exclusive) put(j, acc);
      }
      continue;
    }
    Number result = 0;
    if (op == "argmax" || op == "argmin") {
      Int best = 0;
      for (Int j = 1; j < active; ++j) {
        Number a = get(j), b = get(best);
        if (!std::isnan(b) && (std::isnan(a) || before(a, b, op == "argmax"))) best = j;
      }
      result = best;
    } else if (op == "var" || op == "std") {
      // Welford accumulation avoids subtracting two large squared means.
      double avg = 0, m2 = 0;
      for (Int j = 0; j < active; ++j) {
        double a = get(j), delta = a - avg;
        avg += delta/(j+1);
        m2 += delta * (a-avg);
      }
      result = active > correction ? m2 / (active-correction) : NAN;
      if (op == "std") result = std::sqrt(result);
    } else if (op == "logsumexp") {
      auto peak = get(0);
      for (Int j = 1; j < active; ++j) peak = combine("max", peak, get(j), x.type);
      result = peak;
      if (std::isfinite(peak)) {
        double sum = 0;
        for (Int j = 0; j < active; ++j) sum += std::exp(double(get(j)-peak));
        result += std::log(sum);
      }
    } else {
      auto reduce = op == "mean" ? string("sum") : op;
      result = identity(reduce, x.type);
      for (Int j = 0; j < active; ++j)
        result = combine(reduce, result, get(j), op == "mean" ? Type::F32 : x.type);
      if (op == "mean") result = float(result) / active;
    }
    for (Int j = 0; j < k; ++j) put(j, result);
  }
}
} // namespace npu
