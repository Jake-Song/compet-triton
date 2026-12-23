// Local SRAM arbitration is separate from the service rounds within an instruction.
#pragma once
#include "BankLayout.h"
#include <bitset>
#include <vector>

namespace npu {
struct PortUse {
  using Mask = std::bitset<256>;
  Mask read, write;

  // VMEM spans are physical FP32 words (including the pitch of padded rows).
  void add(const BankLayout &layout, bool store, int64_t base, int64_t words) {
    if (!layout.contend) return;
    auto &mask = store ? write : read;
    for (int64_t i = 0; i < std::min(words, layout.banks); ++i)
      mask.set((base + i) % layout.banks);
  }
};

struct PortDelay {
  int64_t cycles = 0, blocker = 0, bank = -1;
  bool write = false;
};

// Each participating unit reserves one port per bank and direction for its
// service window. Older reservations win ties. An asynchronous output can
// reserve a future interval; another unit may still fit in the gap before it.
class PortCalendar {
  struct Window {
    int64_t begin, end, event;
    PortUse use;
  };
  std::vector<Window> windows;

public:
  PortDelay reserve(const BankLayout &layout, const PortUse &use, int64_t floor,
                    int64_t start, int64_t duration, int64_t event) {
    PortDelay delay;
    if (!duration || (use.read.none() && use.write.none())) return delay;
    windows.erase(std::remove_if(windows.begin(), windows.end(),
                                 [floor](auto &w) { return w.end <= floor; }), windows.end());
    const auto initial = start;
    for (;;) {
      const Window *blocked = nullptr;
      // Occupancy can only increase at the candidate start or another start.
      for (const auto &w : windows) {
        if (w.begin >= start + duration) break;
        if (w.end <= start) continue;
        auto tick = std::max(start, w.begin);
        for (bool write : {false, true}) {
          auto common = write ? use.write & w.use.write : use.read & w.use.read;
          if (common.none()) continue;
          auto limit = write ? layout.writes : layout.reads;
          if (limit > int64_t(windows.size())) continue;
          for (int64_t bank = 0; bank < layout.banks; ++bank) {
            if (!common[bank]) continue;
            int64_t busy = 0;
            const Window *first = nullptr;
            for (const auto &other : windows) {
              if (other.begin > tick) break;
              if (other.end <= tick || !(write ? other.use.write : other.use.read)[bank]) continue;
              ++busy;
              if (!first || first->end > other.end) first = &other;
            }
            if (busy >= limit) {
              blocked = first;
              delay.bank = bank;
              delay.write = write;
              break;
            }
          }
          if (blocked) break;
        }
        if (blocked) break;
      }
      if (!blocked) break;
      start = blocked->end;
      delay.blocker = blocked->event;
    }
    delay.cycles = start - initial;
    auto pos = std::upper_bound(windows.begin(), windows.end(), start,
                                [](int64_t t, auto &w) { return t < w.begin; });
    windows.insert(pos, {start, start + duration, event, use});
    return delay;
  }
};
} // namespace npu
