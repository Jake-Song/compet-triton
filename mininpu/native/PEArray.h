// One square array per MXU. Microtiles run serially and drain before reuse.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace npu {
inline int64_t ceilRatio(int64_t n, int64_t d) { return n ? 1 + (n - 1) / d : 0; }

enum class PEDataflow : int64_t { Throughput, OutputStationary, WeightStationary };

// Arithmetic NaNs have a fixed encoding. Raw copies and vector bitcasts retain their bits.
inline float fpResult(float x) {
  return std::isnan(x) ? std::numeric_limits<float>::quiet_NaN() : x;
}

// The simulator is built with -ffp-contract=off. Only an explicit FMA may
// carry extra product bits across the adder.
inline float mac32(float x, float y, float sum, bool fused) {
  return fpResult(fused ? std::fma(x, y, sum) : x * y + sum);
}

struct PEWork {
  int64_t cycles, tiles, wavefront, preload;
};

// Closed form for the scheduler. Each r x c rectangle streams L items in
// L + (r-1) + (c-1) cycles. Only the live rows/columns delay the last MAC.
inline PEWork peWork(PEDataflow flow, int64_t dim, int64_t m, int64_t n, int64_t k) {
  bool weights = flow == PEDataflow::WeightStationary;
  int64_t rows = weights ? k : m, stream = weights ? m : k;
  int64_t nr = ceilRatio(rows, dim), nc = ceilRatio(n, dim);
  if (flow == PEDataflow::Throughput)
    return {ceilRatio(m * n * k, dim * dim), nr * nc, 0, 0};
  int64_t wave = (rows - nr) * nc + (n - nc) * nr;
  int64_t preload = weights ? k * nc : 0;
  return {stream * nr * nc + wave + preload, nr * nc, wave, preload};
}

struct PE {
  float a, b, sum;
};

// The left and top edges are skewed by the PE row and column. Visiting
// south-east first leaves both upstream registers at their previous tick.
// A valid item with stream index s reaches (i,j) on tick s+i+j. Skip bubbles.
template <class Tick>
inline int64_t streamPEs(int64_t rows, int64_t cols, int64_t length, Tick tick) {
  int64_t t = 0;
  for (; t < length + rows + cols - 2; ++t)
    for (int64_t i = std::min(rows - 1, t); i >= std::max<int64_t>(0, t - length - cols + 2); --i)
      for (int64_t j = std::min(cols - 1, t - i); j >= std::max<int64_t>(0, t - i - length + 1); --j)
        tick(t, i, j, t - i - j);
  return t;
}

// readA/readB resolve the physical VMEM pitches and swizzles at the edges.
// The result buffer is private to one ISA instruction, including all its
// K fragments. MXU.MMA adds the old VMEM accumulator once after draining.
template <bool Weights, class ReadA, class ReadB, class Observe>
PEWork runPEArray(int64_t dim, int64_t m, int64_t n, int64_t k, ReadA readA, ReadB readB,
                  float *result, bool fused, Observe observe) {
  int64_t height = Weights ? k : m, length = Weights ? m : k;
  std::vector<PE> cells(std::min(dim, height) * std::min(dim, n));
  PEWork work{};
  for (int64_t y = 0; y < height; y += dim)
    for (int64_t x = 0; x < n; x += dim) {
      int64_t rows = std::min(dim, height - y), cols = std::min(dim, n - x);
      if constexpr (Weights) {
        // Shift B south, feeding the bottom row first. The valid prefix
        // grows by one row each cycle, overwriting all old weights.
        for (int64_t t = 0; t < rows; ++t) {
          for (int64_t i = t; i >= 0; --i)
            for (int64_t j = 0; j < cols; ++j) {
              int64_t p = i * cols + j, q = y + rows - 1 - t + i;
              cells[p].b = i ? cells[p - cols].b : readB(q, x + j);
              observe(work.cycles, i, j, -1, x + j, q, 0.f, cells[p].b, 0.f, 0.f);
            }
          ++work.cycles;
          ++work.preload;
        }
      } else {
        std::fill_n(cells.begin(), rows * cols, PE{});
      }
      auto ticks = streamPEs(rows, cols, length, [&](int64_t t, int64_t i, int64_t j, int64_t s) {
        int64_t r = Weights ? s : y + i, c = x + j, q = Weights ? y + i : s;
        int64_t p = i * cols + j;
        auto &pe = cells[p];
        pe.a = j ? cells[p - 1].a : readA(r, q);
        if constexpr (Weights) {
          // The top edge resumes the previous K fragment in FP32 order.
          pe.sum = i ? cells[p - cols].sum : result[r * n + c];
        } else {
          pe.b = i ? cells[p - cols].b : readB(q, c);
        }
        float before = pe.sum;
        pe.sum = mac32(pe.a, pe.b, before, fused);
        observe(work.cycles + t, i, j, r, c, q, pe.a, pe.b, before, pe.sum);
        if (Weights ? i == rows - 1 : s == length - 1) result[r * n + c] = pe.sum;
      });
      work.cycles += ticks;
      work.wavefront += ticks - length;
      ++work.tiles;
    }
  return work;
}
} // namespace npu
