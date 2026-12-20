// Physical core numbering and per-resource service bounds for the XY mesh.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <numeric>
#include <tuple>
#include <vector>

namespace npu {

struct FabricSpec {
  int64_t cols, home, hbm, link, hop, mapping;

  bool valid(int64_t cores) const {
    return cols > 0 && home >= 0 && home < cores && hbm >= 0 && link > 0 &&
           hop >= 0 && mapping >= -1 && mapping <= 2 && (hbm || !mapping) &&
           std::max({cols, hbm, link, hop}) <= INT32_MAX;
  }

  int64_t service(int64_t bytes) const { return bytes && hbm ? 1 + (bytes - 1) / hbm : 0; }
  int64_t packet(int64_t bytes) const { return bytes && hbm ? hop + 1 + (bytes - 1) / link : 0; }

  std::vector<int64_t> order(int64_t cores, int64_t mode) const {
    std::vector<int64_t> ids(cores);
    std::iota(ids.begin(), ids.end(), 0);
    auto distance = [&](int64_t id) {
      return std::abs(id / cols - home / cols) + std::abs(id % cols - home % cols);
    };
    if (mode == 1)
      std::stable_sort(ids.begin(), ids.end(), [&](auto a, auto b) {
        return distance(a) < distance(b);
      });
    if (mode == 2)
      for (int64_t i = cols; i < cores; i += 2 * cols)
        std::reverse(ids.begin() + i, ids.begin() + std::min(cores, i + cols));
    return ids;
  }
};

struct FabricCost {
  const FabricSpec &spec;
  std::map<std::pair<int64_t, int64_t>, int64_t> load;
  int64_t hbm = 0, busiest = 0, bytes = 0;

  // Many K packets can take the same route. Sum rounded packet costs before
  // charging each directed link, keeping the opposite direction independent.
  int64_t route(int64_t src, int64_t dst, int64_t size, int64_t cycles) {
    int64_t hops = 0;
    auto step = [&](int64_t delta) {
      auto &busy = load[{src, src + delta}];
      busy += cycles;
      busiest = std::max(busiest, busy);
      bytes += size;
      ++hops;
      src += delta;
    };
    if (spec.hbm) {
      while (src % spec.cols != dst % spec.cols)
        step(src % spec.cols < dst % spec.cols ? 1 : -1);
      while (src != dst)
        step(src < dst ? spec.cols : -spec.cols);
    }
    return hops;
  }

  int64_t transfer(int64_t src, int64_t dst, int64_t size) {
    int64_t packet = spec.packet(size);
    return route(src, dst, size, packet) * packet;
  }

  int64_t memory(int64_t size) {
    int64_t cycles = spec.service(size);
    hbm += cycles;
    return cycles;
  }
};

} // namespace npu
