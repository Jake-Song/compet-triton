// A write-through register file for a straight-line region. Values are
// identified by physical VMEM spans. A miss always has a backing SRAM copy.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <vector>

namespace npu {
struct VectorAccess {
  int64_t lo, hi;
  bool write;
  bool conflicts(const VectorAccess &other) const {
    return (write || other.write) && lo < other.hi && other.lo < hi;
  }
};

struct VectorConfig {
  int64_t width = 2, depth = 8, scoreboard = 16;
  bool reorder = false;
  int64_t registers = 0, bytes = 512, reads = 2, writes = 1, latency = 0;
};

class VectorRegisters {
  struct Value {
    VectorAccess span;
    int64_t ready, slots, lastRead;
  };
  std::deque<Value> file;
  std::map<int64_t, int64_t> readPorts, writePorts;
  int64_t used = 0;

  static int64_t reserve(std::map<int64_t, int64_t> &ports, int64_t start, int64_t limit) {
    while (ports[start] >= limit) ++start;
    ++ports[start];
    return start;
  }

public:
  // A dependency can bypass writeback only for a completely resident RAW.
  // WAR, WAW and partial misses retain the original completion constraint.
  int64_t release(const VectorAccess &read, const VectorAccess &writer, int64_t done) const {
    if (read.write || !writer.write) return done;
    for (auto &v : file)
      if (v.span.lo == writer.lo && v.span.hi == writer.hi &&
          v.span.lo <= read.lo && read.hi <= v.span.hi) return std::min(done, v.ready);
    return done;
  }

  // One read serves all references to a register within the lane group.
  int64_t fetch(std::vector<uint32_t> &words, int64_t start, const VectorConfig &cfg,
                int64_t &forwarded, int64_t &wait) {
    if (file.empty()) return start;
    int64_t ready = start;
    std::vector<int64_t> fetched;
    auto miss = [&](uint32_t word) {
      auto address = int64_t(word) * 4;
      for (auto &value : file) {
        if (address < value.span.lo || address >= value.span.hi || value.ready > start) continue;
        auto id = value.span.lo + (address - value.span.lo) / cfg.bytes * cfg.bytes;
        if (std::find(fetched.begin(), fetched.end(), id) == fetched.end()) {
          fetched.push_back(id);
          auto tick = reserve(readPorts, start, cfg.reads);
          value.lastRead = std::max(value.lastRead, tick);
          ready = std::max(ready, tick);
        }
        forwarded += 4;
        return true;
      }
      return false;
    };
    words.erase(std::remove_if(words.begin(), words.end(), miss), words.end());
    wait += ready - start;
    return ready;
  }

  // Register writes never suppress architectural writeback. Use FIFO
  // replacement; do not reclaim a slot before its last scheduled read.
  void publish(VectorAccess dst, int64_t finish, const VectorConfig &cfg, int64_t &wait) {
    if (!cfg.registers) return;
    int64_t first = finish;
    for (auto it = file.begin(); it != file.end();) {
      if (!it->span.conflicts(dst)) { ++it; continue; }
      first = std::max(first, it->lastRead + 1);
      used -= it->slots;
      it = file.erase(it);
    }
    auto slots = (dst.hi - dst.lo + cfg.bytes - 1) / cfg.bytes;
    if (slots > cfg.registers) return;
    while (used + slots > cfg.registers) {
      first = std::max(first, file.front().lastRead + 1);
      used -= file.front().slots;
      file.pop_front();
    }
    int64_t last = first;
    for (int64_t i = 0; i < slots; ++i) last = reserve(writePorts, last, cfg.writes);
    wait += last - finish;
    used += slots;
    file.push_back({dst, last + cfg.latency, slots, last});
  }
};
} // namespace npu
