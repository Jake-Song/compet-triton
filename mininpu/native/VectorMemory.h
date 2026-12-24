// Cycle model for the core-local VPU operand and result paths.
#pragma once
#include "Ports.h"
#include "VectorUnit.h"
#include "VectorRegisters.h"
#include <deque>

namespace npu {

// Record physical word addresses in lane order while evaluating the instruction.
// This retains repeated reads, indexed addresses, broadcasts and both i64 words.
struct VectorTraffic {
  int64_t banks = 0, lanes = 0, tree = 0, dst = 0, elements = 0, words = 0;
  int64_t group = 0, operandDepth = 1, resultDepth = 1;
  bool deferredWrite = false, serial = false;
  std::vector<std::vector<uint32_t>> reads;

  void select(int64_t index) {
    if (banks) group = index / lanes;
  }
  void read(int64_t word, int64_t count) {
    auto &request = reads.at(group);
    for (int64_t i = 0; i < count; ++i) request.push_back(word + i);
  }
};

struct SRAMService {
  int64_t readWords = 0, writeWords = 0, inputWait = 0, outputStall = 0;
  int64_t readBank = 0, writeBank = 0, compute = 0;
  int64_t forwarded = 0, registerWait = 0, resultReady = 0, fifoWait = 0;
  std::vector<int64_t> ticks;
  std::vector<std::array<int64_t, 4>> groups;
  std::map<int64_t, std::array<int64_t, 2>> transfers;

  void accumulate(const SRAMService &s) {
    compute += s.compute;
    forwarded += s.forwarded;
    registerWait += s.registerWait;
    fifoWait += s.fifoWait;
    readWords += s.readWords;
    writeWords += s.writeWords;
    inputWait += s.inputWait;
    outputStall += s.outputStall;
    readBank += s.readBank;
    writeBank += s.writeBank;
  }
};

// Output FIFO credits survive instruction boundaries on the same unit.
struct VectorOutput {
  int64_t drain = 0;
  std::deque<int64_t> ready;
};

class SRAMStream {
protected:
  PortCalendar &calendar;
  const BankLayout &layout;
  int64_t start, event;
  PortDelay &delay;
  SRAMService &service;

public:
  SRAMStream(PortCalendar &calendar, const BankLayout &layout, int64_t start, int64_t event,
             PortDelay &delay, SRAMService &service)
      : calendar(calendar), layout(layout), start(start), event(event), delay(delay), service(service) {}

  // A group can partially advance on any bank. Only unserved words retry.
  // When conflicts are disabled, redistribute only excess bank demand.
  template<class Bank>
  int64_t transfer(bool write, int64_t tick, int64_t words, Bank bank) {
    if (!words) return tick;
    auto capacity = (write ? layout.writes : layout.reads) * layout.portWords;
    auto peak = capacity * layout.banks;
    std::array<int64_t, 256> pending{};
    auto ideal = (words + peak - 1) / peak;
    auto limit = ideal * capacity;
    int64_t worst = 0, spare = 0;
    for (int64_t i = 0; i < words; ++i) {
      int64_t b = bank(i);
      if (!layout.conflicts && pending[b] == limit) {
        while (pending[spare] == limit) ++spare;
        b = spare;
      }
      worst = std::max(worst, ++pending[b]);
    }
    auto base = (worst + capacity - 1) / capacity;
    (write ? service.writeBank : service.readBank) += base - ideal;
    (write ? service.writeWords : service.readWords) += words;
    auto begin = tick;
    int64_t remaining = words, blocked = -1;
    bool external = false;
    while (remaining) {
      auto retry = INT64_MAX;
      int64_t moved = 0;
      for (int64_t bank = 0; bank < layout.banks; ++bank) {
        auto &count = pending[bank];
        if (!count) continue;
        auto served = calendar.grant(layout, write, tick, bank, count, event, retry, external);
        if (served < std::min(count, capacity)) blocked = bank;
        count -= served;
        moved += served;
      }
      if (event && moved) service.transfers[tick - start][write] += moved;
      remaining -= moved;
      tick = moved ? tick + 1 : retry;
    }
    if (tick - begin > base) {
      auto extra = tick - begin - base;
      if (external) {
        delay.bank = blocked;
        delay.write = write;
        delay.cycles += extra;
      } else if (layout.conflicts) {
        // Both streams can belong to one MXU. This is intra-command demand.
        (write ? service.writeBank : service.readBank) += extra;
      }
    }
    // Ports accept a new word each cycle, regardless of response latency.
    return tick - 1 + (write ? layout.writeLatency : layout.readLatency);
  }

};

class VectorMemory : public SRAMStream {
public:
  using SRAMStream::SRAMStream;

  // Model an in-order stream of lane groups. FIFO credits are returned when
  // operands enter the pipeline and when writes become visible respectively.
  int64_t run(VectorTraffic &traffic, int64_t latency, int64_t interval,
              VectorOutput &output, int64_t &next, VectorRegisters &registers, const VectorConfig &config) {
    int64_t fetch = start, execute = start, end = start;
    std::deque<int64_t> operands;
    auto &results = output.ready;
    while (!results.empty() && results.front() <= start) results.pop_front();
    for (int64_t i = 0; i < int64_t(traffic.reads.size()); ++i) {
      auto &reads = traffic.reads[i];
      if (int64_t(operands.size()) == traffic.operandDepth) {
        fetch = std::max(fetch, operands.front());
        operands.pop_front();
      }
      auto regReady = registers.fetch(reads, fetch, config, service.forwarded, service.registerWait);
      auto received = transfer(false, fetch, reads.size(), [&](int64_t j) { return reads[j] % layout.banks; });
      auto compute = std::max({execute, received, regReady});
      service.inputWait += compute - execute;
      auto first = i * traffic.lanes;
      auto count = std::min(traffic.lanes, traffic.elements - first);
      if (traffic.deferredWrite) {
        first = 0;
        count = i + 1 == int64_t(traffic.reads.size()) ? traffic.elements : 0;
      }
      auto finished = compute + latency;
      if (traffic.tree && i + 1 == int64_t(traffic.reads.size())) finished += traffic.tree;
      if (count && int64_t(results.size()) == traffic.resultDepth) {
        auto stall = std::max<int64_t>(0, results.front() - finished);
        service.outputStall += stall;
        finished += stall;
        results.pop_front();
      }
      service.resultReady = finished;
      auto write = count ? std::max(output.drain, finished) : finished;
      auto ready = finished;
      if (count) {
        ready = transfer(true, write, count * traffic.words, [&](int64_t j) {
          return (traffic.dst + first * traffic.words + j) % traffic.banks;
        });
        results.push_back(ready);
        output.drain = ready - layout.writeLatency + 1;
      }
      if (event) service.groups.push_back({fetch - start, compute - start, write - start, ready - start});
      operands.push_back(compute);
      fetch = reads.empty() ? fetch + 1 : received - layout.readLatency + 1;
      execute = finished - latency + interval;
      end = std::max(end, ready);
    }
    next = std::max(execute, fetch);
    return end;
  }
};
} // namespace npu
