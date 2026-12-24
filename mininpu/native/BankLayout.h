// Service rounds for simultaneous FP32 accesses to interleaved SRAM.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace npu {
struct BankLayout {
  int64_t banks = 0, reads = 1, writes = 1, lanes = 16;
  bool optimize = false, contend = false, conflicts = true;
  int64_t portWords = 1, readLatency = 1, writeLatency = 1;
  bool cycle = false, mxuCycle = false, dmaCycle = false;

  bool valid() const {
    return banks >= 0 && banks <= 256 && std::min({reads, writes, lanes}) > 0 &&
           std::max({reads, writes, lanes}) <= 256;
  }
};

struct BankGroup {
  std::array<int, 256> hits{};
  int64_t worst = 0;
  void add(int64_t word, int64_t banks) { worst = std::max<int64_t>(worst, ++hits[word % banks]); }
  int64_t stalls(int64_t ports) const { return std::max<int64_t>(0, worst - 1) / ports; }
};

struct BankCost {
  int64_t read, write;
};

struct Swizzle {
  int64_t phase = 1, perPhase = 1, vec = 1;
  int64_t column(int64_t row, int64_t col = 0) const { return col ^ ((row / perPhase % phase) * vec); }
};

// All offsets are FP32 words. The physical stride survives shrinking the tail.
inline BankCost matrixBanks(const BankLayout &hw, Swizzle sa, Swizzle sb, int64_t a, int64_t b, int64_t m,
                            int64_t n, int64_t k, int64_t bk, int64_t bn, int64_t hit, bool packB = false) {
  if (!hw.conflicts) return {};
  // Legacy low-level callers without a layout use independent operand memories.
  BankGroup read, write;
  auto operand = [&](int64_t base, int64_t rows, int64_t cols, int64_t stride, Swizzle sw) {
    int64_t lanes = hw.banks ? hw.lanes : 16;
    for (int64_t r = 0; r < std::min(rows, lanes); ++r)
      read.add(base + r * stride + sw.column(r), hw.banks ? hw.banks : 32);
    if (hw.banks)
      for (int64_t i = 0; i < std::min(cols, lanes); ++i)
        write.add(base + i, hw.banks);
  };
  operand(a, m, hit == 1 ? 0 : k, bk, sa);
  int64_t separate = 0;
  if (!hw.banks) {
    separate = read.stalls(1);
    read = {};
  }
  if (!packB) operand(b, k, hit == 2 ? 0 : n, bn, sb);
  return {separate + read.stalls(hw.reads), write.stalls(hw.writes)};
}
} // namespace npu
