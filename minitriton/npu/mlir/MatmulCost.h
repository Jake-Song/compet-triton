// Static cost of the single-core FP32 schedule emitted by npu.pipeline.
#pragma once

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <vector>

namespace npu {

struct MatrixProblem {
  int64_t m, n, k, biasRank;
  bool activation;
  int64_t capacity, mxu, vpu, startup, bandwidth, bankPenalty;
};

struct MatrixCost {
  int64_t bm, bn, bk, stages;
  bool swizzle;
  int64_t bytes, mxu, bank, wait, epilogue, store;

  int64_t cycles() const { return mxu + bank + wait + epilogue + store; }
  auto rank() const {
    return std::make_tuple(cycles(), bytes, stages, bm, bn, bk, swizzle);
  }
};

inline int64_t ceilRatio(int64_t n, int64_t d) { return 1 + (n - 1) / d; }

// The accumulator stays live while bias reuses the dead A/B rings.
inline int64_t availableSlots(int64_t capacity, int64_t acc, int64_t pair, int64_t bias) {
  int64_t space = capacity / 4 - acc;
  return space >= bias ? space / pair : 0;
}

inline bool validXorWidth(int64_t cols) {
  int64_t phase = std::min<int64_t>(16, cols);
  return (phase & (phase - 1)) == 0 && cols % phase == 0;
}

// One simultaneous column read, 32 FP32 banks and at most 16 rows.
inline int64_t bankWays(int64_t rows, int64_t cols, bool swizzle) {
  int hits[32] = {}, worst = 0;
  for (int64_t r = 0; r < std::min<int64_t>(rows, 16); ++r) {
    int64_t col = swizzle ? r % std::min<int64_t>(16, cols) : 0;
    worst = std::max(worst, ++hits[(r * cols + col) % 32]);
  }
  return worst;
}

// DMA t can issue as soon as MXU t-stages releases its slot. Transfers
// serialize on the bus, but startup can overlap both the bus and the core.
inline int64_t inputWait(int64_t count, int64_t stages, int64_t compute,
                         int64_t transfer, int64_t startup) {
  std::vector<int64_t> release(std::min(count, stages), 0);
  int64_t core = 0, bus = 0;
  for (int64_t t = 0; t < count; ++t) {
    int64_t &issue = release[t % stages];
    bus = std::max(bus, issue) + transfer;
    core = std::max({core, issue + startup, bus}) + compute;
    issue = core;
  }
  return core - count * compute;
}

inline void scoreTile(const MatrixProblem &p, int64_t bm, int64_t bn, int64_t bk,
                      int64_t stages, bool swizzle, std::vector<MatrixCost> &costs) {
  int64_t acc = bm * bn, pair = (bm + bn) * bk;
  int64_t bias = p.biasRank == 2 ? acc : (p.biasRank == 1 ? bn : 0);
  if (availableSlots(p.capacity, acc, pair, bias) < stages)
    return;
  int64_t bytes = 4 * (acc + std::max(bias, stages * pair));
  int64_t outputs = ceilRatio(p.m, bm) * ceilRatio(p.n, bn);
  int64_t count = ceilRatio(p.k, bk);
  int64_t transfer = ceilRatio(4 * pair, p.bandwidth);
  int64_t bank = (bankWays(bm, bk, swizzle) + bankWays(bk, bn, swizzle) - 2) * p.bankPenalty;
  int64_t vpu = ceilRatio(acc, p.vpu);
  int64_t epilogue = bias ? p.startup + ceilRatio(4 * bias, p.bandwidth) + vpu : 0;
  if (p.activation)
    epilogue += vpu;
  int64_t store = p.startup + ceilRatio(4 * acc, p.bandwidth);
  // Charge padded tiles in full. Bound the serial time before using i64 clocks.
  int64_t mxu = ceilRatio(acc * bk, p.mxu * p.mxu);
  if ((__int128(mxu) + bank + std::max(transfer, p.startup)) * count + epilogue + store >
      INT64_MAX / outputs)
    return;
  int64_t wait = inputWait(count, stages, mxu + bank, transfer, p.startup);
  costs.push_back({bm, bn, bk, stages, swizzle, bytes, outputs * count * mxu,
                   outputs * count * bank, outputs * wait, outputs * epilogue, outputs * store});
}

inline std::vector<MatrixCost> rankTiles(const MatrixProblem &p, int64_t bm, int64_t bn,
                                         int64_t bk, int64_t stages, int64_t swizzle) {
  std::vector<MatrixCost> costs;
  // Zero marks an unspecified dimension. Descend to sub-MXU sizes only if nothing fits.
  for (int64_t d = p.mxu; d && costs.empty(); d /= 2) {
    auto sizes = [d](int64_t fixed, bool reduction = false) {
      if (fixed)
        return std::vector<int64_t>{fixed};
      std::vector<int64_t> values;
      for (int64_t factor = 1; factor <= (reduction ? 2 : 4); factor *= 2)
        if (d * factor <= INT32_MAX)
          values.push_back(d * factor);
      return values;
    };
    auto ms = sizes(bm), ns = sizes(bn), ks = sizes(bk, true);
    for (int64_t m : ms)
      for (int64_t n : ns)
        for (int64_t k : ks) {
          int64_t limit = stages ? stages : std::min<int64_t>(3, ceilRatio(p.k, k));
          for (int64_t s = stages ? stages : 1; s <= limit; ++s)
            for (bool xorLayout : {false, true}) {
              if (swizzle != -1 && swizzle != xorLayout)
                continue;
              if (xorLayout && (!validXorWidth(n) || !validXorWidth(k)))
                continue;
              scoreTile(p, m, n, k, s, xorLayout, costs);
            }
        }
  }
  std::sort(costs.begin(), costs.end(), [](const auto &a, const auto &b) {
    return a.rank() < b.rank();
  });
  return costs;
}

} // namespace npu
