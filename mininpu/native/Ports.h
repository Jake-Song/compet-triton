// Local SRAM arbitration is separate from the service rounds within an instruction.
#pragma once
#include "BankLayout.h"
#include <bitset>
#include <map>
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
  // Cycle-mode SRAM grants are in words. An interval reservation (e.g. DMA)
  // consumes a whole physical port on each selected bank.
  struct Grant {
    int64_t words = 0, event = 0, command = 0;
  };
  using Cycle = std::array<std::vector<std::pair<int64_t, Grant>>, 2>;
  std::map<int64_t, Cycle> grants;
  int64_t command = 0;

  void retire(int64_t floor) {
    windows.erase(std::remove_if(windows.begin(), windows.end(),
                                 [floor](auto &w) { return w.end <= floor; }), windows.end());
    grants.erase(grants.begin(), grants.lower_bound(floor));
  }

  // A DMA request arriving after a cycle-level issue must honor its future grants.
  bool grantConflict(const BankLayout &layout, const PortUse::Mask &mask, bool write,
                      int64_t start, int64_t duration, PortDelay &delay) const {
    if (mask.none()) return false;
    auto capacity = (write ? layout.writes : layout.reads) * layout.portWords;
    for (auto it = grants.lower_bound(start); it != grants.end() && it->first < start + duration; ++it) {
      for (const auto &[b, grant] : it->second[write]) {
        if (!mask[b]) continue;
        auto used = grant.words;
        for (const auto &w : windows) {
          if (w.begin > it->first) break;
          if (w.end > it->first && (write ? w.use.write : w.use.read)[b]) used += layout.portWords;
        }
        if (used + layout.portWords > capacity) {
          delay = {it->first + 1, grant.event, b, write};
          return true;
        }
      }
    }
    return false;
  }

  // Return the first port conflict for this direction, if any.
  const Window *conflict(const BankLayout &layout, const PortUse::Mask &mask, bool write,
                         int64_t start, int64_t duration, PortDelay &delay) const {
    auto limit = write ? layout.writes : layout.reads;
    if (mask.none() || limit > int64_t(windows.size())) return nullptr;
    for (const auto &w : windows) {
      if (w.begin >= start + duration) break;
      if (w.end <= start) continue;
      auto tick = std::max(start, w.begin);
      auto common = mask & (write ? w.use.write : w.use.read);
      if (common.none()) continue;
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
          delay.bank = bank;
          delay.write = write;
          return first;
        }
      }
    }
    return nullptr;
  }

  void insert(int64_t start, int64_t duration, int64_t event, PortUse use) {
    auto pos = std::upper_bound(windows.begin(), windows.end(), start,
                                [](int64_t t, auto &w) { return t < w.begin; });
    windows.insert(pos, {start, start + duration, event, use});
  }

public:
  void beginCommand(int64_t now) { ++command; retire(now); }

  // Grant one bank at a time. Previously accepted requests have priority.
  // Return the earliest tick worth retrying if the bank is saturated.
  int64_t grant(const BankLayout &layout, bool write, int64_t tick, int64_t bank,
                int64_t requested, int64_t event, int64_t &retry, bool &external) {
    auto capacity = (write ? layout.writes : layout.reads) * layout.portWords;
    if (!layout.contend) return std::min(requested, capacity);
    for (const auto &w : windows) {
      if (w.begin > tick) break;
      if (w.end <= tick || !(write ? w.use.write : w.use.read)[bank]) continue;
      capacity -= layout.portWords;
      retry = std::min(retry, w.end);
    }
    if (capacity <= 0) {
      external = true;
      return 0;
    }
    auto &slots = grants[tick][write];
    auto pos = std::lower_bound(slots.begin(), slots.end(), bank,
                                [](const auto &p, int64_t b) { return p.first < b; });
    if (pos == slots.end() || pos->first != bank) pos = slots.emplace(pos, bank, Grant{});
    auto &slot = pos->second;
    auto served = std::min(requested, capacity - slot.words);
    if (served < std::min(requested, (write ? layout.writes : layout.reads) * layout.portWords) &&
        (slot.command != command || capacity < (write ? layout.writes : layout.reads) * layout.portWords))
      external = true;
    if (served) {
      if (!slot.words) slot.command = command;
      slot.words += served;
      slot.event = event;
    }
    retry = tick + 1;
    return served;
  }

  PortDelay reserve(const BankLayout &layout, const PortUse &use, int64_t floor,
                    int64_t start, int64_t duration, int64_t event, int64_t writeOffset = 0) {
    PortDelay delay;
    if (!duration || (use.read.none() && use.write.none())) return delay;
    retire(floor);
    const auto initial = start;
    for (;;) {
      auto blocked = conflict(layout, use.read, false, start, duration, delay);
      if (!blocked) blocked = conflict(layout, use.write, true, start + writeOffset, duration, delay);
      if (blocked) {
        start = blocked->end - (delay.write ? writeOffset : 0);
        delay.blocker = blocked->event;
      } else if (!grants.empty() &&
                 (grantConflict(layout, use.read, false, start, duration, delay) ||
                  grantConflict(layout, use.write, true, start + writeOffset, duration, delay))) {
        start = delay.cycles - (delay.write ? writeOffset : 0);
      } else break;
    }
    delay.cycles = start - initial;
    if (!writeOffset) {
      insert(start, duration, event, use);
    } else {
      if (use.read.any()) insert(start, duration, event, {use.read, {}});
      if (use.write.any()) insert(start + writeOffset, duration, event, {{}, use.write});
    }
    return delay;
  }
};
} // namespace npu
