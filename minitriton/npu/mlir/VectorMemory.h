// Liveness on the actual VLIW timeline, shared by placement and the verifier.
#pragma once

#include "NPU.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/DenseMap.h"
#include <algorithm>
#include <map>
#include <set>
#include <vector>

namespace npu {

inline int64_t vectorStep(mlir::Operation *op) {
  return number(op, "tile_index") + (mlir::isa<LoadOp>(op) ? 0 : mlir::isa<StoreOp>(op) ? 2 : 1);
}

inline std::vector<mlir::Operation *> vectorOrder(mlir::Block &body, bool serial) {
  std::vector<mlir::Operation *> ops;
  for (auto &op : body.without_terminator())
    if (!mlir::isa<mlir::arith::ConstantOp>(op))
      ops.push_back(&op);
  if (!serial)
    std::stable_sort(ops.begin(), ops.end(), [](auto a, auto b) {
      return vectorStep(a) < vectorStep(b);
    });
  return ops;
}

struct Lifetime {
  mlir::Operation *op;
  int64_t begin, end; // inclusive ticks, not clock cycles
  bool external() const { return mlir::isa<SpillOp>(op); }
};

// Reserve an asynchronous DMA destination at issue and its source through
// the barrier. The VPU executes sequentially and reads before writing.
inline std::vector<Lifetime> vectorLifetimes(mlir::Block &body, bool serial, bool compactInputs) {
  auto ops = vectorOrder(body, serial);
  std::vector<Lifetime> intervals;
  llvm::DenseMap<mlir::Value, size_t> definitions;
  int64_t tick = 0;
  for (size_t first = 0; first < ops.size();) {
    size_t last = first + 1;
    while (!serial && last < ops.size() && vectorStep(ops[first]) == vectorStep(ops[last]))
      ++last;
    int64_t issue = tick++, barrier = tick + 2 * (last - first);
    for (size_t i = first; i < last; ++i) {
      auto *op = ops[i];
      bool dma = mlir::isa<LoadOp, StoreOp, SpillOp, ReloadOp>(op);
      for (auto value : op->getOperands()) {
        auto it = definitions.find(value);
        if (it == definitions.end())
          continue; // scalar immediate
        auto &def = intervals[it->second];
        // By default keep ping-pong inputs separate. Under pressure the
        // VPU may overwrite an earlier bundle's input after its final read.
        bool reserveInput = !compactInputs && mlir::isa<LoadOp>(def.op);
        int64_t read = dma || reserveInput ? barrier : tick;
        def.end = std::max(def.end, read);
      }
      if (op->getNumResults()) {
        definitions[op->getResult(0)] = intervals.size();
        intervals.push_back({op, dma ? issue : tick + 1, dma ? barrier : tick + 1});
      }
      tick += 2;
    }
    tick = barrier + 1;
    first = last;
  }
  std::stable_sort(intervals.begin(), intervals.end(), [](auto &a, auto &b) {
    return a.begin < b.begin;
  });
  return intervals;
}

// Equal-sized intervals: the lowest free aligned slot gives the minimum
// number of slots. No rounding is needed after the final buffer.
struct SlotPool {
  std::multimap<int64_t, int64_t> active;
  std::set<int64_t> free;
  int64_t slots = 0, peakLive = 0;

  int64_t acquire(const Lifetime &life) {
    while (!active.empty() && active.begin()->first < life.begin) {
      free.insert(active.begin()->second);
      active.erase(active.begin());
    }
    int64_t index = free.empty() ? slots++ : *free.begin();
    free.erase(index);
    active.emplace(life.end, index);
    peakLive = std::max<int64_t>(peakLive, active.size());
    return index;
  }
};

} // namespace npu
