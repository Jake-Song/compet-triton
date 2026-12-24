// Unit selection shared by the FP32 compiler and typed ISA execution.
#pragma once
#include <cstdint>
#include <string_view>

namespace npu {

struct VectorUnit {
  int64_t lanes, latency, interval;
  int64_t operands = 1, results = 1;
  int64_t groups(int64_t elements) const { return elements ? 1 + (elements - 1) / lanes : 0; }
  int64_t cycles(int64_t groups) const { return groups ? latency + (groups - 1) * interval : 0; }
};

// Names are normalized after stripping the MLIR or ISA prefix.
inline const char *vectorUnitName(std::string_view op, bool integer = false) {
  if (op.substr(0, 7) == "reduce_" || op == "scan" || op == "sort" || op == "argsort" || op == "topk")
    return "reduction";
  if (op == "transpose" || op == "gather" || op == "scatter" || op == "reindex" || op == "cat" ||
      op == "reshape" || op == "first" || op == "copy" || op == "vbroadcast" || op == "bitcast")
    return "permutation";
  if (integer) return "int_alu";
  if (op == "fma") return "fma";
  if (op == "div" || op == "pow" || op == "exp" || op == "log" || op == "sqrt" || op == "rsqrt" ||
      op == "tanh" || op == "sigmoid" || op == "sin" || op == "cos" || op == "tan" || op == "asin" ||
      op == "acos" || op == "atan" || op == "sinh" || op == "cosh" || op == "erf" || op == "erfc" ||
      op == "exp2" || op == "log2" || op == "expm1" || op == "log1p" || op == "reciprocal" ||
      op == "atan2" || op == "fmod")
    return "sfu";
  return "fp_alu";
}
} // namespace npu
