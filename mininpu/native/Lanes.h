// VMEM holds unpacked floating-point lanes or integer words. HBM traffic
// is billed at the binding's element width, including narrow float formats.
#pragma once
#include "Machine.h"
#include <cstring>
#include <limits>

namespace npu {
using Number = long double;
enum class Type { F32, F16, BF16, I1, I32, I64 };

// Python floats use double. Route integers directly to Int so IDs above
// 2^53 keep their low bits through register and immediate operands.
inline Number literal(py::handle value) {
  if (py::isinstance<py::int_>(value)) return value.cast<Int>();
  return value.cast<double>();
}

inline Type laneType(const string &name) {
  if (name == "f32") return Type::F32;
  if (name == "f16") return Type::F16;
  if (name == "bf16") return Type::BF16;
  if (name == "i1") return Type::I1;
  if (name == "i32") return Type::I32;
  if (name == "i64") return Type::I64;
  throw std::invalid_argument("Unsupported element type " + name);
}

inline Int words(Type type) { return type == Type::I64 ? 2 : 1; }
inline Int byteWidth(Type type) {
  if (type == Type::F16 || type == Type::BF16) return 2;
  if (type == Type::I1) return 1;
  return words(type) * 4;
}

// Typed numerical transfers use a wider register representation. Set the
// quiet bit explicitly before widening an sNaN to preserve its sign/payload.
// Raw DMA and vector bitcasts operate on the original storage bits.
inline Number numericLane(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, 4);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    bits |= 0x00400000u;
    std::memcpy(&x, &bits, 4);
  }
  return x;
}

inline float narrow(float x, Type type) {
  if (std::isnan(x) && (type == Type::F16 || type == Type::BF16)) return fpResult(x);
  if (!std::isfinite(x) || x == 0) return x;
  if (type == Type::BF16) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&x, &bits, 4);
  } else if (type == Type::F16) {
    if (std::abs(x) >= 65520.f)
      return std::copysign(std::numeric_limits<float>::infinity(), x);
    // Binary16 has 10 fraction bits and subnormals spaced by 2^-24.
    int exponent = std::max(-24, std::ilogb(x) - 10);
    x = std::ldexp(std::nearbyint(std::ldexp(x, -exponent)), exponent);
  }
  return x;
}

inline Int integer(Number x, Type type = Type::I64) {
  Number limit = type == Type::I32 ? 0x1p31L : 0x1p63L;
  if (!std::isfinite(x) || x < -limit || x >= limit)
    throw std::invalid_argument("Integer lane out of range");
  return Int(x);
}

inline Number readLane(const float *data, Int n, Type type) {
  if (type == Type::I64) {
    Int value;
    std::memcpy(&value, data + 2 * n, sizeof(value));
    return value;
  }
  if (type == Type::I32) {
    int32_t value;
    std::memcpy(&value, data + n, sizeof(value));
    return value;
  }
  return numericLane(data[n]);
}

inline void writeLane(float *data, Int n, Type type, Number x) {
  if (type == Type::I64) {
    Int value = integer(x, type);
    std::memcpy(data + 2 * n, &value, sizeof(value));
  } else if (type == Type::I32) {
    int32_t value = integer(x, type);
    std::memcpy(data + n, &value, sizeof(value));
  } else {
    data[n] = type == Type::I1 ? float(x != 0) : narrow(float(x), type);
  }
}

struct Buffer {
  py::array array;
  Type type;
  explicit Buffer(py::handle source, Type type) : array(py::cast<py::array>(source)), type(type) {
    bool valid = type == Type::I64 ? py::isinstance<py::array_t<Int>>(array)
                : type == Type::I32 ? py::isinstance<py::array_t<int32_t>>(array)
                : type == Type::I1 ? py::isinstance<py::array_t<bool>>(array)
                                   : py::isinstance<Array>(array);
    if (!valid || !(array.flags() & py::array::c_style))
      throw std::invalid_argument("Invalid HBM element type or layout");
  }
  Number read(Int n) const {
    if (type == Type::I64) return static_cast<const Int *>(array.data())[n];
    if (type == Type::I32) return static_cast<const int32_t *>(array.data())[n];
    if (type == Type::I1) return static_cast<const bool *>(array.data())[n];
    return numericLane(static_cast<const float *>(array.data())[n]);
  }
  void write(Int n, Number x) {
    if (type == Type::I64) static_cast<Int *>(array.mutable_data())[n] = integer(x, type);
    else if (type == Type::I32) static_cast<int32_t *>(array.mutable_data())[n] = integer(x, type);
    else if (type == Type::I1) static_cast<bool *>(array.mutable_data())[n] = x != 0;
    else static_cast<float *>(array.mutable_data())[n] = narrow(float(x), type);
  }
};

struct Operand {
  Number constant = 0;
  const float *data = nullptr;
  Shape shape;
  Type type = Type::F32;
  VectorTraffic *traffic = nullptr;
  Int wordBase = 0, dmaBanks = 0;
  DMATraffic *dma = nullptr;
  Number at(Int index) const {
    if (dma) dma->add(false, wordBase + index * words(type), words(type), dmaBanks);
    if (traffic) traffic->read(wordBase + index * words(type), words(type));
    return data ? readLane(data, index, type) : constant;
  }
  Number get(Int index, const Shape &out) const {
    if (!data) return constant;
    if (shape == out) return at(index);
    Int offset = 0, stride = 1;
    for (size_t j = 0; j < shape.size(); ++j) {
      Int n = shape[shape.size() - 1 - j], size = j < out.size() ? out[out.size() - 1 - j] : 1;
      if (n != size && n != 1) throw std::invalid_argument("Incompatible broadcast");
      if (n > 1) offset += index % size * stride;
      index /= size;
      stride *= n;
    }
    return at(offset);
  }
};

inline std::vector<Operand> Machine::operands(const Instruction &i, const Shape &shape, Int arity,
                                              Shape &sources, std::vector<VectorAccess> *vectorAccesses) {
  auto &d = i.d;
  Shape addrs{i.a, i.b, i.c, i.token};
  std::vector<Operand> args(4);
  auto constants = d.contains("constants") ? d["constants"].cast<py::dict>() : py::dict();
  auto regs = d.contains("registers") ? d["registers"].cast<py::dict>() : py::dict();
  for (Int j = 0; j < arity; ++j) {
    Int addr = addrs.at(j);
    auto &arg = args.at(j);
    auto key = py::str(std::to_string(j));
    if (d.contains("input_types")) arg.type = laneType(d["input_types"][py::int_(j)].cast<string>());
    if (constants.contains(key))
      arg.constant = literal(constants[key]);
    else if (regs.contains(key))
      arg.constant = core().regs.at(addr);
    else {
      sources.push_back(addr);
      arg.shape = d.contains("inputs") ? d["inputs"][py::int_(j)].cast<Shape>() : shape;
      arg.wordBase = addr / 4;
      arg.data = view(cid, addr, elements(arg.shape) * words(arg.type), false, vectorAccesses);
    }
  }
  return args;
}
} // namespace npu
