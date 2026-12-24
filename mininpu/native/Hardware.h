// FP32 unit service costs shared by ISA execution and data-free scheduling.
#pragma once
#include "BankLayout.h"
#include "PEArray.h"
#include "VectorUnit.h"

namespace npu {
struct MatrixStep {
  int64_t direct, shared, multicast, reused, transfer, write, bank;
  PEWork pe;
  int64_t bytes() const { return direct + shared + multicast; }
  int64_t compute() const { return pe.cycles + bank; }
};

struct Hardware {
  int64_t mxu, vpu, startup, bandwidth, bankPenalty, sharedBandwidth, linkStartup, linkBandwidth;
  BankLayout layout;
  PEDataflow dataflow = PEDataflow::Throughput;
  bool fused = false;
  int64_t vpuLatency = 0, vpuInterval = 1;

  int64_t dma(int64_t bytes) const { return bytes ? startup + ceilRatio(bytes, bandwidth) : 0; }
  // Bias, ReLU and element-wise additions of Split-K partials all use the FP ALU.
  int64_t vector(int64_t count) const {
    VectorUnit fp{vpu, 1 + vpuLatency, vpuInterval};
    return fp.cycles(fp.groups(count));
  }
  int64_t peer(int64_t bytes) const { return linkStartup + ceilRatio(bytes, linkBandwidth); }

  MatrixStep step(int64_t m, int64_t n, int64_t k, BankCost stalls, int64_t promotion, int64_t hit,
                  int64_t mask) const {
    int64_t a = hit == 1 ? 0 : 4 * m * k, b = hit == 2 ? 0 : 4 * k * n;
    int64_t shared = (promotion & 1 ? a : 0) + (promotion & 2 ? b : 0);
    mask &= ~promotion;
    int64_t multicast = (mask & 1 ? a : 0) + (mask & 2 ? b : 0);
    int64_t direct = a + b - shared - multicast;
    int64_t write = stalls.write * bankPenalty;
    int64_t transfer = ceilRatio(direct, bandwidth) + ceilRatio(shared, sharedBandwidth) +
                       ceilRatio(multicast, linkBandwidth) + write;
    return {direct,
            shared,
            multicast,
            4 * (m + n) * k - a - b,
            transfer,
            write,
            stalls.read * bankPenalty,
            peWork(dataflow, mxu, m, n, k)};
  }
};
} // namespace npu
