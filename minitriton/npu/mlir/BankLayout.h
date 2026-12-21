// Static estimates for simultaneous FP32 accesses to interleaved SRAM.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace npu {
struct BankLayout {
  int64_t banks = 0, reads = 1, writes = 1, lanes = 16;
  bool optimize = false;

  bool valid() const {
    return banks >= 0 && banks <= 256 && std::min({reads, writes, lanes}) > 0 &&
           std::max({reads, writes, lanes}) <= 256;
  }
};

struct BankGroup {
  std::array<int, 256> hits{};
  int64_t worst = 0;
  void add(int64_t word, int64_t banks) {
    worst = std::max<int64_t>(worst, ++hits[word % banks]);
  }
  int64_t stalls(int64_t ports) const { return std::max<int64_t>(0, worst - 1) / ports; }
};

struct BankCost {
  int64_t read, write;
};

// All offsets are FP32 words. The physical stride survives shrinking the tail.
inline BankCost matrixBanks(const BankLayout &hw, bool swizzle, int64_t a, int64_t b,
                            int64_t m, int64_t n, int64_t k, int64_t bk, int64_t bn, int64_t hit,
                            bool packB = false) {
  BankGroup read, write;
  auto operand = [&](int64_t base, int64_t rows, int64_t cols, int64_t stride) {
    for (int64_t r = 0; r < std::min(rows, hw.lanes); ++r) {
      int64_t col = swizzle ? r % std::min<int64_t>(16, stride) : 0;
      read.add(base + r * stride + col, hw.banks);
    }
    for (int64_t i = 0; i < std::min(cols, hw.lanes); ++i)
      write.add(base + i, hw.banks);
  };
  operand(a, m, hit == 1 ? 0 : k, bk);
  if (!packB)
    operand(b, k, hit == 2 ? 0 : n, bn);
  return {read.stalls(hw.reads), write.stalls(hw.writes)};
}
} // namespace npu
