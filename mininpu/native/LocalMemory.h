// Local memory timing for DMA channels and the systolic array. All engines
// submit physical bank requests to the same per-core calendar.
#pragma once
#include "Hardware.h"
#include "VectorMemory.h"
#include <functional>

namespace npu {
struct LocalConfig {
  int64_t aDepth = 2, bDepth = 2, dmaDepth = 2;
  int64_t dmaWords = 16, burstWords = 64;
};

struct MatrixAccess {
  PEDataflow flow = PEDataflow::Throughput;
  int64_t dim = 0, m = 0, n = 0, k = 0;
  int64_t a = 0, b = 0, dst = 0, bk = 0, bn = 0, pitch = 0;
  Swizzle sa{}, sb{};
  bool accumulate = false;
  std::function<void(const std::vector<int64_t>&)> observe;
};

struct DMATraffic {
  std::vector<uint8_t> reads, writes;
  bool spill = false, bias = false, paired = false;
  void add(bool write, int64_t base, int64_t count, int64_t banks) {
    auto &stream = write ? writes : reads;
    for (int64_t j = 0; j < count; ++j) stream.push_back((base + j) % banks);
  }
};

class LocalMemory : public SRAMStream {
  // One FIFO entry is one injection packet, including all live edge lanes
  // for that logical array tick. Pipelined reads may overlap their latency.
  struct Input {
    int64_t next;
    std::deque<int64_t> consumed;
    std::vector<uint8_t> banks;
    explicit Input(int64_t start) : next(start) {}
  };

  int64_t fetch(Input &input, int64_t depth) {
    if (input.banks.empty()) return start;
    if (int64_t(input.consumed.size()) == depth) {
      input.next = std::max(input.next, input.consumed.front());
      input.consumed.pop_front();
    }
    auto ready = transfer(false, input.next, input.banks.size(),
                          [&](int64_t j) { return input.banks[j]; });
    input.next = ready - layout.readLatency + 1;
    return ready;
  }

public:
  using SRAMStream::SRAMStream;

  int64_t matrix(const MatrixAccess &p, const LocalConfig &config) {
    auto output = [&](int64_t j) { return (p.dst + j / p.n * p.pitch + j % p.n) % layout.banks; };
    if (!p.k) return transfer(true, start, p.m * p.n, output);
    auto tick = p.accumulate ? transfer(false, start, p.m * p.n, output) : start;
    auto rowsB = p.flow == PEDataflow::WeightStationary;
    auto skew = p.flow != PEDataflow::Throughput;
    int64_t height = rowsB ? p.k : p.m, length = rowsB ? p.m : p.k;
    auto record = [&](int64_t actual) {
      if (event || p.observe) service.ticks.push_back(actual - start);
      ++service.compute;
    };
    for (int64_t y = 0; y < height; y += p.dim)
      for (int64_t x = 0; x < p.n; x += p.dim) {
        auto rows = std::min(p.dim, height - y), cols = std::min(p.dim, p.n - x);
        Input a(tick), b(tick);
        auto edgeB = [&](int64_t k, int64_t c) {
          b.banks.push_back((p.b + k * p.bn + p.sb.column(k, c)) % layout.banks);
        };
        auto steps = length + (skew ? rows + cols - 2 : 0);
        for (int64_t t = rowsB ? -rows : 0; t < steps; ++t) {
          a.banks.clear();
          b.banks.clear();
          if (t < 0) {
            for (int64_t j = 0; j < cols; ++j) edgeB(y - 1 - t, x + j);
          } else {
            for (int64_t i = 0; i < rows; ++i) {
              auto s = skew ? t - i : t;
              if (s < 0 || s >= length) continue;
              auto r = rowsB ? s : y + i, k = rowsB ? y + i : s;
              a.banks.push_back((p.a + r * p.bk + p.sa.column(r, k)) % layout.banks);
            }
            if (!rowsB)
              for (int64_t j = 0; j < cols; ++j) {
                auto k = skew ? t - j : t;
                if (k >= 0 && k < length) edgeB(k, x + j);
              }
          }
          // A and B can use disjoint banks in parallel. Missing operands
          // hold all PE registers, including the weight preload pipeline.
          if (!layout.conflicts) {
            // Stripe both operands together so that ideal A and B requests
            // share the aggregate bandwidth without aliasing one another.
            int64_t lane = 0;
            for (auto &bank : a.banks) bank = lane++ % layout.banks;
            for (auto &bank : b.banks) bank = lane++ % layout.banks;
          }
          auto ra = fetch(a, config.aDepth);
          auto rb = fetch(b, config.bDepth);
          auto actual = std::max({tick, ra, rb});
          if (!a.banks.empty()) a.consumed.push_back(actual);
          if (!b.banks.empty()) b.consumed.push_back(actual);
          service.inputWait += actual - tick;
          record(actual);
          tick = actual + 1;
        }
      }
    if (p.observe) p.observe(service.ticks);
    return transfer(true, tick, p.m * p.n, output);
  }

  // Each beat carries a fraction of the logical transfer. Narrow HBM
  // values expand to VMEM words, masked loads can also generate local fills.
  int64_t dma(const DMATraffic &data, int64_t cycles, int64_t bytes, int64_t bandwidth, const LocalConfig &cfg) {
    auto beats = std::max<int64_t>(1, ceilRatio(bytes, bandwidth));
    // Paired loads can combine direct, shared and multicast paths. Their
    // combined service time already accounts for the source bandwidths.
    if (data.paired && cycles != beats && cycles > 0) {
      bytes = cycles;
      bandwidth = 1;
      beats = cycles;
    }
    auto setup = std::max<int64_t>(0, cycles - beats);
    auto tick = start + setup;
    for (bool write : {false, true}) {
      const auto &words = write ? data.writes : data.reads;
      if (words.empty()) continue;
      auto latency = write ? layout.writeLatency : layout.readLatency;
      int64_t next = tick, done = tick, pos = 0;
      std::deque<int64_t> credits;
      // A burst drains its outstanding SRAM beats before the next burst.
      // A sub-word external path must supply the complete word first.
      auto count = int64_t(words.size());
      while (pos < count) {
        auto burstEnd = std::min(count, pos + cfg.burstWords);
        while (pos < burstEnd) {
          auto stop = std::min(burstEnd, pos + cfg.dmaWords);
          if (bytes) {
            auto beat = ceilRatio((pos + 1) * bytes, count * bandwidth);
            stop = std::min(stop, std::min(bytes, beat * bandwidth) * count / bytes);
            next = std::max(next, tick + beat - 1);
          }
          if (int64_t(credits.size()) == cfg.dmaDepth) {
            auto stalled = std::max<int64_t>(0, credits.front() - next);
            service.fifoWait += stalled;
            next += stalled;
            credits.pop_front();
          }
          done = transfer(write, next, stop - pos, [&](int64_t j) { return words[pos + j]; });
          next = done - latency + 1;
          credits.push_back(done);
          pos = stop;
        }
        if (pos < count) service.fifoWait += done - next;
        next = done;
        credits.clear();
      }
      tick = done;
    }
    return std::max(tick, start + cycles);
  }
};
} // namespace npu
