#include "VectorMemory.h"
#include "BankLayout.h"
#include "VectorUnit.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"
#include <numeric>

using namespace mlir;

namespace npu {

// Fall back to single-issue execution only under pressure. Original SSA values
// remain the keys even when a use has been redirected to a reload.
static LogicalResult insertSpills(Block &body, int64_t capacity) {
  auto ops = vectorOrder(body, true);
  llvm::DenseMap<Value, SmallVector<int64_t>> uses;
  for (int64_t i = ops.size(); i-- > 0;)
    for (Value v : ops[i]->getOperands())
      if (!v.getType().isF32())
        uses[v].push_back(i);

  SmallVector<Value> resident;
  llvm::DenseSet<Value> issued;
  llvm::DenseMap<Value, Value> current, backing;
  for (int64_t i = 0; i < ops.size(); ++i) {
    Operation *op = ops[i];
    // With the DMA pipeline disabled, defer inputs until their first read.
    if (isa<LoadOp>(op)) {
      if (op->use_empty())
        op->erase();
      continue;
    }
    OpBuilder b(op);
    auto loc = op->getLoc();
    int64_t tile = number(op, "tile_index");
    SmallVector<Value> inputs(op->getOperands());

    auto makeRoom = [&](bool protectInputs) -> LogicalResult {
      if (resident.size() < capacity)
        return success();
      Value victim;
      std::pair<int64_t, int64_t> best{-1, -1};
      for (Value v : resident) {
        if (protectInputs && llvm::is_contained(inputs, v))
          continue;
        // Prefer a distant next use per transfer. Clean inputs and previously
        // spilled values only need one read, dirty temporaries also need a write.
        bool clean = v.getDefiningOp<LoadOp>() || backing.count(v);
        int64_t distance = uses[v].back() - i;
        auto score = std::make_pair(distance * (clean ? 2 : 1), distance);
        if (score > best) {
          victim = v;
          best = score;
        }
      }
      if (!victim)
        return op->emitError("NPU VMEM overflow: simultaneous operands do not fit");
      if (!victim.getDefiningOp<LoadOp>() && !backing.count(victim)) {
        auto ty = MemRefType::get(shape(victim), b.getF32Type());
        auto spill = b.create<SpillOp>(loc, ty, current.lookup(victim));
        set(spill, "tile_index", tile);
        backing[victim] = spill.getStorage();
      }
      resident.erase(llvm::find(resident, victim));
      current.erase(victim);
      return success();
    };

    // Reload all missing operands before any input slot can be overwritten.
    for (Value v : inputs) {
      if (v.getType().isF32() || current.count(v))
        continue;
      if (failed(makeRoom(true)))
        return failure();
      Value loaded;
      if (auto load = v.getDefiningOp<LoadOp>()) {
        if (issued.insert(v).second) {
          load->moveBefore(op);
          loaded = v;
        } else {
          loaded = b.create<LoadOp>(loc, v.getType(), load.getHbm());
          set(loaded.getDefiningOp(), "reread", 1);
          if (number(load, "repeat"))
            set(loaded.getDefiningOp(), "repeat", 1);
          if (number(load, "broadcast_row"))
            set(loaded.getDefiningOp(), "broadcast_row", 1);
          if (auto other = load->getAttr("other"))
            loaded.getDefiningOp()->setAttr("other", other);
        }
      } else {
        loaded = b.create<ReloadOp>(loc, v.getType(), backing.lookup(v));
      }
      set(loaded.getDefiningOp(), "tile_index", tile);
      current[v] = loaded;
      resident.push_back(v);
    }
    for (size_t j = 0; j < inputs.size(); ++j) {
      Value v = inputs[j];
      if (v.getType().isF32())
        continue;
      op->setOperand(j, current.lookup(v));
      uses[v].pop_back();
      if (uses[v].empty()) {
        resident.erase(llvm::find(resident, v));
        current.erase(v);
      }
    }
    if (op->getNumResults()) {
      if (failed(makeRoom(false)))
        return failure();
      Value v = op->getResult(0);
      if (!uses[v].empty()) {
        resident.push_back(v);
        current[v] = v;
      }
    }
  }
  return success();
}

// Keep the liveness coloring fixed and vary only the aligned slot stride.
static int64_t bankStride(ModuleOp module, Block &body, int64_t slots,
                          int64_t bytes, int64_t stride) {
  int64_t banks = number(module, "npu.banks"), ports = number(module, "npu.read_ports");
  int64_t bankLanes = number(module, "npu.bank_lanes"), width = number(module, "npu.vpu_width");
  int64_t sfu = number(module, "npu.sfu_width", width), fma = number(module, "npu.fma_width", width);
  int64_t reduction = number(module, "npu.reduction_width", width);
  if (!number(module, "npu.bank_aware") || !number(module, "npu.bank_conflict_penalty") ||
      banks < 1 || banks > 256 || bankLanes < 1 || bankLanes > 256 || ports < 1 ||
      std::min({width, sfu, fma, reduction}) < 1 || slots <= 1)
    return stride;
  int64_t best = INT64_MAX, chosen = stride;
  int64_t period = banks / std::gcd<int64_t>(banks, 16);
  for (int64_t step = stride; step < stride + 64 * period; step += 64) {
    if ((slots - 1) * step + bytes > number(module, "npu.capacity"))
      break;
    int64_t stalls = 0;
    for (auto &op : body.without_terminator()) {
      if (isa<StoreOp, SpillOp, ReloadOp>(op))
        continue;
      auto name = op.getName().getStringRef();
      name.consume_front("npu.vpu_");
      std::string_view unit = vectorUnitName({name.data(), name.size()});
      int64_t lanes = width;
      if (unit == "sfu") lanes = sfu;
      if (unit == "fma") lanes = fma;
      if (unit == "reduction") lanes = reduction;
      lanes = std::min(bankLanes, lanes);
      auto cost = [&](int64_t n) {
        BankGroup group;
        for (auto v : op.getOperands())
          if (!v.getType().isF32()) {
            int64_t base = number(v.getDefiningOp(), "offset") / stride * step / 4;
            for (int64_t j = 0; j < n; ++j)
              group.add(base + j, banks);
          }
        return group.stalls(ports);
      };
      stalls += (bytes / 4 / lanes) * cost(lanes) + cost(bytes / 4 % lanes);
    }
    if (stalls < best) {
      best = stalls;
      chosen = step;
    }
    if (!best)
      break;
  }
  return chosen;
}

static int64_t place(ModuleOp module, Block &body, bool serial, bool compactInputs) {
  bool reuse = number(module, "npu.reuse");
  int64_t tiles = number(module, "npu.tiles");
  int64_t bytes = 4 * (number(module, "npu.block") / tiles);
  int64_t stride = llvm::alignTo(bytes, 64);
  SlotPool vmem, hbm;
  // The no-reuse baseline dedicates a ring to each definition. A direct
  // load-to-store copy stays live across all three pipeline stages.
  llvm::DenseMap<Operation *, int64_t> dedicated;
  if (!reuse) {
    int64_t base = 0;
    for (auto *op : vectorOrder(body, true)) {
      if (isa<StoreOp>(op)) {
        base = 0;
        continue;
      }
      bool copy = isa<LoadOp>(op) && llvm::any_of(op->getUsers(), [](auto *u) { return isa<StoreOp>(u); });
      int64_t count = std::min<int64_t>(tiles, copy ? 3 : 2);
      dedicated[op] = base + number(op, "tile_index") % count;
      base += count;
    }
  }
  int64_t slots = 0;
  for (const auto &life : vectorLifetimes(body, serial, compactInputs)) {
    Operation *op = life.op;
    set(op, "live_begin", life.begin);
    set(op, "live_end", life.end);
    if (life.external()) {
      set(op, "hbm_offset", hbm.acquire(life) * bytes);
      continue;
    }
    int64_t index = vmem.acquire(life);
    if (!reuse)
      index = dedicated.lookup(op);
    slots = std::max(slots, index + 1);
    set(op, "offset", index * stride);
  }
  int64_t chosen = bankStride(module, body, slots, bytes, stride);
  if (chosen != stride)
    for (Operation &op : body.without_terminator())
      if (op.hasAttr("offset"))
        set(&op, "offset", number(&op, "offset") / stride * chosen);
  int64_t used = (slots - 1) * chosen + bytes;
  set(module, "npu.bytes", used);
  set(module, "npu.padding_bytes", used - slots * bytes);
  set(module, "npu.peak_live_bytes", vmem.peakLive * bytes);
  set(module, "npu.spill_bytes", hbm.slots * bytes);
  set(module, "npu.serial", serial);
  set(module, "npu.compact_inputs", compactInputs);
  return used;
}

// L7: Sethi-Ullman live-range-minimizing DAG scheduler per vector tile.
// Evaluates heavier intermediate subtrees first to minimize simultaneous live
// VMEM slots while preserving every SSA dependency and tile boundary.
static void reorderVPU(Block &body, int64_t tiles) {
  for (int64_t t = 0; t < tiles; ++t) {
    SmallVector<Operation *> vpuOps;
    StoreOp tileStore;
    llvm::DenseMap<Operation *, int64_t> origIndex;
    for (Operation &op : body.without_terminator()) {
      if (isa<arith::ConstantOp>(op) || number(&op, "tile_index", -1) != t)
        continue;
      if (auto st = dyn_cast<StoreOp>(op)) {
        tileStore = st;
        continue;
      }
      if (!isa<LoadOp, SpillOp, ReloadOp>(op)) {
        origIndex[&op] = vpuOps.size();
        vpuOps.push_back(&op);
      }
    }
    if (!tileStore || vpuOps.size() <= 1)
      continue;

    llvm::DenseMap<Operation *, int64_t> need;
    std::function<int64_t(Operation *)> computeNeed = [&](Operation *op) -> int64_t {
      auto it = need.find(op);
      if (it != need.end())
        return it->second;
      SmallVector<int64_t> childNeeds;
      llvm::DenseSet<Operation *> seenChild;
      for (Value v : op->getOperands()) {
        Operation *def = v.getDefiningOp();
        if (def && origIndex.count(def) && seenChild.insert(def).second)
          childNeeds.push_back(computeNeed(def));
      }
      std::sort(childNeeds.begin(), childNeeds.end(), std::greater<int64_t>());
      int64_t result = 1;
      for (size_t i = 0; i < childNeeds.size(); ++i)
        result = std::max<int64_t>(result, childNeeds[i] + int64_t(i));
      return need[op] = result;
    };
    for (Operation *op : vpuOps)
      computeNeed(op);

    SmallVector<Operation *> ordered;
    llvm::DenseSet<Operation *> emitted;
    std::function<void(Operation *)> emitPostOrder = [&](Operation *op) {
      if (!emitted.insert(op).second)
        return;
      SmallVector<Operation *> deps;
      llvm::DenseSet<Operation *> seenDep;
      for (Value v : op->getOperands()) {
        Operation *def = v.getDefiningOp();
        if (def && origIndex.count(def) && seenDep.insert(def).second)
          deps.push_back(def);
      }
      std::stable_sort(deps.begin(), deps.end(), [&](Operation *a, Operation *b) {
        return std::make_pair(need[a], -origIndex[a]) > std::make_pair(need[b], -origIndex[b]);
      });
      for (Operation *dep : deps)
        emitPostOrder(dep);
      ordered.push_back(op);
    };
    if (Operation *root = tileStore.getInput().getDefiningOp())
      if (origIndex.count(root))
        emitPostOrder(root);
    for (Operation *op : vpuOps)
      emitPostOrder(op);
    for (Operation *op : ordered)
      op->moveBefore(tileStore);
  }
}

LogicalResult allocateVector(ModuleOp module) {
  auto &body = (*module.getOps<func::FuncOp>().begin()).front();
  int64_t cap = number(module, "npu.capacity");
  int64_t tiles = number(module, "npu.tiles");
  int64_t bytes = 4 * (number(module, "npu.block") / tiles);
  bool reuse = number(module, "npu.reuse");
  if (number(module, "npu.reorder_vpu"))
    reorderVPU(body, tiles);
  if (place(module, body, false, false) <= cap)
    return success();
  if (!reuse || !number(module, "npu.allow_spill") || cap < bytes)
    return module.emitError("NPU VMEM overflow during vector allocation");
  if (place(module, body, false, true) <= cap)
    return success();
  int64_t slots = 1 + (cap - bytes) / llvm::alignTo(bytes, 64);
  if (failed(insertSpills(body, slots)))
    return failure();
  if (place(module, body, true, true) > cap)
    return module.emitError("NPU VMEM overflow after spill allocation");
  return success();
}

LogicalResult scheduleVector(ModuleOp module) {
  auto &body = (*module.getOps<func::FuncOp>().begin()).front();
  bool serial = number(module, "npu.serial");
  int64_t step = 0;
  for (Operation *op : vectorOrder(body, serial)) {
    set(op, "step", serial ? step++ : vectorStep(op));
    op->moveBefore(body.getTerminator());
  }
  return success();
}

} // namespace npu
