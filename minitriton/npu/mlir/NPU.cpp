// Standalone driver keeps the upstream MLIR ABI isolated from IREE.
#include "NPU.h"
#include "MatmulCost.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

using namespace mlir;

namespace npu {
static MatmulOp matmul(ModuleOp module) {
  MatmulOp mm;
  module.walk([&](MatmulOp op) { mm = op; });
  return mm;
}

// The IREE importer marks only whole functions matched by structural equivalence,
// including affine maps, body SSA, FP semantics, and argument order. Consume the
// matched MLIR, including its original argument and result types, in this pass.
static LogicalResult convertLinalg(ModuleOp m) {
  auto fn = *m.getOps<func::FuncOp>().begin();
  auto pattern = m->getAttrOfType<StringAttr>("npu.pattern");
  auto ret = dyn_cast<func::ReturnOp>(fn.front().getTerminator());
  if (!pattern || !ret || ret.getNumOperands() != 1)
    return fn.emitError("expected a matched single-output Linalg function");
  auto kind = pattern.getValue();
  Location loc = fn.getLoc();
  OpBuilder b(fn);
  auto args = fn.getArguments();
  if (args.size() != 2 && args.size() != 3)
    return fn.emitError("expected two inputs and optional bias");
  for (Value v : args)
    if (!validShape(v))
      return fn.emitError("expected static FP32 arguments");

  if (kind == "add" || kind == "affine_relu") {
    bool affine = kind == "affine_relu";
    int64_t width = number(m, "npu.block");
    auto root = ret.getOperand(0).getDefiningOp<linalg::GenericOp>();
    if (!root || width <= 0 || args.size() != (affine ? 3 : 2) ||
        shape(args[0]).size() != 1 || root.getNumDpsInputs() != args.size() ||
        !llvm::equal(root.getDpsInputs(), args))
      return fn.emitError("invalid vector Linalg pattern");
    // Block-local ABI. Input/output names identify the masked HBM parameters.
    auto kernel = b.create<func::FuncOp>(loc, "vector", b.getFunctionType({}, {}));
    b.setInsertionPointToStart(kernel.addEntryBlock());
    auto ty = RankedTensorType::get({width}, b.getF32Type());
    Value x = b.create<LoadOp>(loc, ty, "x");
    Value y = b.create<LoadOp>(loc, ty, "y");
    Value out;
    if (affine) {
      Value bias = b.create<LoadOp>(loc, ty, "bias");
      Value fma = b.create<FmaOp>(loc, ty, x, y, bias);
      Value zero = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.0));
      out = b.create<MaxOp>(loc, ty, fma, zero);
    } else {
      out = b.create<AddOp>(loc, ty, x, y);
    }
    b.create<StoreOp>(loc, out, "out");
    b.create<func::ReturnOp>(loc);
    fn.erase();
  } else {
    Value root = ret.getOperand(0);
    Value product = root;
    if (auto generic = root.getDefiningOp<linalg::GenericOp>()) {
      if (generic.getInputs().empty())
        return fn.emitError("missing Linalg input");
      product = generic.getInputs().front();
    }
    auto mm = product.getDefiningOp<linalg::MatmulOp>();
    if (!mm || mm.getInputs().size() != 2 || mm.getOutputs().size() != 1 ||
        mm.getInputs()[0] != args[0] || mm.getInputs()[1] != args[1] ||
        !mm.getOutputs()[0].getDefiningOp<linalg::FillOp>())
      return fn.emitError("invalid Linalg matmul pattern");
    b.setInsertionPoint(ret);
    auto fused = b.create<MatmulOp>(loc, root.getType(), args[0], args[1],
                                   args.size() == 3 ? args[2] : Value(),
                                   kind, DenseI64ArrayAttr(), IntegerAttr());
    ret->setOperand(0, fused.getResult());
    while (Operation *old = fused->getPrevNode()) {
      if (!old->use_empty())
        return old->emitError("unexpected live operation in matched function");
      old->erase();
    }
  }
  m->removeAttr("npu.pattern");
  return success();
}

// Preserve the legal search space and raw cycle estimates. A hint can only
// reorder the near-optimal prefix, never relax a hard resource constraint.
static void preferSchedules(ModuleOp m, std::vector<MatrixCost> &costs) {
  if (costs.empty() || !m->hasAttr("npu.hint_slack"))
    return;
  int64_t slack = std::clamp<int64_t>(number(m, "npu.hint_slack"), 0, 100);
  auto limit = __int128(costs.front().makespan) * (100 + slack);
  auto end = std::find_if(costs.begin(), costs.end(), [&](const auto &c) {
    return __int128(c.makespan) * 100 > limit;
  });
  auto misses = [&](const MatrixCost &c) {
    auto miss = [&](llvm::StringRef key, int64_t value) {
      return number(m, key, value) != value;
    };
    bool tile = miss("npu.hint_bm", c.bm) || miss("npu.hint_bn", c.bn) ||
                miss("npu.hint_bk", c.bk);
    return tile + miss("npu.hint_stages", c.stages) + miss("npu.hint_swizzle", c.swizzle) +
           miss("npu.hint_retain", c.retain) + miss("npu.hint_promotion", c.promotion) +
           miss("npu.hint_split", c.split) + miss("npu.hint_mapping", c.mapping) +
           miss("npu.hint_outputs", c.outputs) + miss("npu.hint_routing", c.routing) +
           miss("npu.hint_prefetch", c.stages > 1);
  };
  std::stable_sort(costs.begin(), end, [&](const auto &a, const auto &b) {
    return misses(a) < misses(b);
  });
}

static LogicalResult tileMatrix(ModuleOp module, std::vector<MatrixCost> &costs,
                                std::vector<Assignment> &grid) {
  MatmulOp mm = matmul(module);
  int64_t bm = number(module, "npu.bm"), bn = number(module, "npu.bn");
  int64_t bk = number(module, "npu.bk"), stages = number(module, "npu.stages");
  int64_t budget = number(module, "npu.capacity"), k = shape(mm.getA())[1];
  bool search = number(module, "npu.cost_model");
  bool autoTile = number(module, "npu.auto_tile");
  if (std::min({bm, bn, bk}) < (search ? 0 : 1) || stages < 0 ||
      std::max({bm, bn, bk, stages}) > INT32_MAX)
    return mm.emitOpError("invalid tile or stage count");

  MatrixProblem problem{
      shape(mm.getA())[0], shape(mm.getB())[1], k,
      mm.getBias() ? int64_t(shape(mm.getBias()).size()) : 0,
      mm.getActivation() != "none", budget, number(module, "npu.mxu_dim", 16),
      number(module, "npu.vpu_width", 128), number(module, "npu.dma_startup_cycles", 100),
      number(module, "npu.dma_bytes_per_cycle", 64), number(module, "npu.bank_conflict_penalty", 4),
      number(module, "npu.num_cores", 1), number(module, "npu.split_k", 1),
      number(module, "npu.shared_sram_bytes"), number(module, "npu.shared_bytes_per_cycle", 256),
      number(module, "npu.interconnect_startup_cycles", 20), number(module, "npu.interconnect_bytes_per_cycle", 128),
      bool(number(module, "npu.shrink")), bool(number(module, "npu.load_balance")),
      number(module, "npu.promotion", number(module, "npu.shared_sram_bytes") ? 3 : 0),
      {number(module, "npu.banks"), number(module, "npu.read_ports", 1),
       number(module, "npu.write_ports", 1), number(module, "npu.bank_lanes", 16),
       bool(number(module, "npu.bank_aware"))},
      number(module, "npu.dma_channels", 1), number(module, "npu.dma_queue_depth"),
      number(module, "npu.retain"), number(module, "npu.output_stages", 1),
      {number(module, "npu.mesh_cols", 1), number(module, "npu.memory_node"),
       number(module, "npu.hbm_bytes_per_cycle"), number(module, "npu.link_bytes_per_cycle", 1),
       number(module, "npu.hop_cycles"), number(module, "npu.core_mapping"),
       number(module, "npu.noc_routing")},
      number(module, "npu.weight_packing"), number(module, "npu.multicast"),
      number(module, "npu.prefetch_distance", -1)};
  int64_t swizzle = number(module, "npu.swizzle");
  if (!problem.layout.valid() || budget <= 0 || problem.mxu <= 0 || problem.vpu <= 0 || problem.bandwidth <= 0 ||
      problem.startup < 0 || problem.bankPenalty < 0 || swizzle < (search ? -1 : 0) || swizzle > 1 ||
      problem.promotion < -1 || problem.promotion > 3 ||
      problem.weightPacking < -1 || problem.weightPacking > 1 ||
      problem.multicast < -1 || problem.multicast > 1 ||
      problem.prefetch < -2 || problem.prefetch > 16 ||
      problem.channels < 1 || problem.channels > 256 || problem.depth < 0 ||
      problem.retain < -1 || problem.retain > 2 ||
      problem.outputs < 0 || problem.outputs > 16 || !problem.fabric.valid(problem.cores) ||
      problem.shared < 0 || problem.sharedBandwidth <= 0 || problem.linkStartup < 0 ||
      problem.linkBandwidth <= 0 || problem.cores <= 0 ||
      std::max({problem.m, problem.n, k, problem.mxu, problem.startup, problem.linkStartup,
                problem.bankPenalty, budget, problem.cores, problem.shared}) > INT32_MAX)
    return mm.emitOpError("invalid cost model parameters");
  if (problem.split < (search ? 0 : 1) || problem.split > problem.cores ||
      problem.split > ceilRatio(k, bk && !autoTile ? bk : 1))
    return mm.emitOpError("split_k must fit the core count and number of K tiles");
  if (!autoTile && swizzle == 1 && ((bn && !validXorWidth(bn)) || (bk && !validXorWidth(bk))))
    return mm.emitOpError("XOR tile widths must be powers of two or multiples of 16");

  if (search) {
    costs = rankTiles(problem, bm, bn, bk, stages, swizzle);
    // Also score a requested tile outside the default MXU multiples.
    int64_t hm = number(module, "npu.hint_bm"), hn = number(module, "npu.hint_bn");
    int64_t hk = number(module, "npu.hint_bk");
    if (!bm && !bn && !bk && std::min({hm, hn, hk}) > 0 &&
        std::max({hm, hn, hk}) <= INT32_MAX &&
        llvm::none_of(costs, [&](const auto &c) { return c.bm == hm && c.bn == hn && c.bk == hk; })) {
      auto extra = rankTiles(problem, hm, hn, hk, stages, swizzle);
      costs.insert(costs.end(), extra.begin(), extra.end());
      std::sort(costs.begin(), costs.end(), [](const auto &a, const auto &b) {
        return a.rank() < b.rank();
      });
    }
    preferSchedules(module, costs);
    if (costs.empty())
      return mm.emitOpError("no legal tile within VMEM, shared SRAM or cycle range (overflow)");
    const auto &best = costs.front();
    bm = best.bm;
    bn = best.bn;
    bk = best.bk;
    stages = best.stages;
    swizzle = best.swizzle;
  } else {
    while (true) {
      int64_t panel = (problem.promotion & 1 ? std::min(problem.m, bm) : 0) +
                      (problem.promotion & 2 ? std::min(problem.n, bn) : 0);
      bool fitsPanel = problem.promotion < 1 || panel <= problem.shared / 4 / k;
      // Retained panels, output slots and live bias buffers consume VMEM too.
      // Let the cost model check the complete layout before accepting a depth.
      int64_t depth = stages ? stages : std::min<int64_t>(3, ceilRatio(k, bk));
      if (fitsPanel && (!swizzle || (validXorWidth(bn) && validXorWidth(bk))))
        for (; depth >= (stages ? stages : 1) && costs.empty(); --depth)
          scoreTile(problem, bm, bn, bk, depth, swizzle, costs);
      if (!costs.empty()) {
        stages = costs.front().stages;
        break;
      }
      if (!autoTile || bk == 1) {
        if (!fitsPanel)
          return mm.emitOpError("shared SRAM overflow: insufficient capacity for an A/B panel");
        return mm.emitOpError("MultiBufferPass SRAM overflow: selected schedule exceeds VMEM or cycle range");
      }
      bk /= 2;
      bm = bn = 2 * bk;
    }
    std::sort(costs.begin(), costs.end(), [](const auto &a, const auto &b) {
      return a.rank() < b.rank();
    });
  }
  const auto &best = costs.front();
  if (problem.cores > 1 || best.promotion || best.retain) {
    MatrixCost selected{bm, bn, bk, stages, bool(swizzle), best.bytes,
                        best.split, best.groupM, best.groupN, best.promotion};
    selected.padding = best.padding;
    selected.retain = best.retain;
    selected.outputs = best.outputs;
    selected.mapping = best.mapping;
    selected.routing = best.routing;
    selected.weightPacking = best.weightPacking;
    selected.multicast = best.multicast;
    selected.prefetch = best.prefetch;
    selected.panelAffinity = best.panelAffinity;
    scheduleGrid(problem, selected, best.balanced, &grid);
  }
  set(module, "npu.num_cores", problem.cores);
  set(module, "npu.mxu_dim", problem.mxu);
  set(module, "npu.swizzle", swizzle);
  set(module, "npu.split_k", best.split);
  set(module, "npu.group_m", best.groupM);
  set(module, "npu.group_n", best.groupN);
  set(module, "npu.balanced", best.balanced);
  set(module, "npu.panel_affinity", best.panelAffinity);
  set(module, "npu.promotion", best.promotion);
  set(module, "npu.shared_bytes", best.sharedBytes);
  set(module, "npu.bank_padding", best.padding);
  set(module, "npu.retain", best.retain);
  set(module, "npu.a_slots", ringSlots(problem, best, 1));
  set(module, "npu.b_slots", ringSlots(problem, best, 2));
  set(module, "npu.output_stages", best.outputs);
  set(module, "npu.core_mapping", best.mapping);
  set(module, "npu.noc_routing", best.routing);
  set(module, "npu.weight_packing", best.weightPacking);
  set(module, "npu.multicast", best.multicast);
  set(module, "npu.prefetch_distance", best.prefetch);
  if (problem.fabric.hbm)
    module->setAttr("npu.core_order", Builder(module).getDenseI64ArrayAttr(
                    problem.fabric.order(problem.cores, best.mapping)));
  if (search || problem.promotion == -1 || problem.retain == -1 || !problem.outputs ||
      problem.fabric.mapping == -1 || problem.fabric.routing == -1 ||
      problem.weightPacking == -1 || problem.multicast == -1 || problem.prefetch == -2)
    set(module, "npu.estimated_cycles", best.makespan);
  else
    costs.clear();
  mm.setTile(ArrayRef<int64_t>{bm, bn, bk});
  mm.setStages(stages);
  // After selection, identical programs carry identical physical parameters.
  module->removeAttr("npu.auto_tile");
  set(module, "npu.bm", bm);
  set(module, "npu.bn", bn);
  set(module, "npu.bk", bk);
  set(module, "npu.stages", stages);
  return success();
}

static LogicalResult layoutMatrix(ModuleOp module) {
  auto mm = matmul(module);
  auto tile = *mm.getTile();
  bool swizzle = number(module, "npu.swizzle");
  bool packed = number(module, "npu.weight_packing");
  for (int i : {1, 2}) {
    bool useXor = swizzle && !(i == 1 && packed);
    int64_t cols = tile[i], phase = useXor ? std::min<int64_t>(16, cols) : 1;
    if (useXor && !validXorWidth(cols))
      return mm.emitOpError("XOR tile widths must be powers of two or multiples of 16");
    set(mm, i == 2 ? "phase_a" : "phase_b", phase);
  }
  return success();
}

static LogicalResult allocateMatrix(ModuleOp module) {
  auto mm = matmul(module);
  auto dims = *mm.getTile();
  int64_t bm = dims[0], bn = dims[1], bk = dims[2], outputs = number(module, "npu.output_stages");
  OpBuilder b(mm);
  int64_t cursor = 0;
  auto alloc = [&](int64_t slots, int64_t rows, int64_t cols, int64_t phase) {
    auto ty = MemRefType::get({slots, rows, cols}, b.getF32Type());
    b.create<AllocOp>(mm.getLoc(), ty, cursor, phase);
    cursor += 4 * slots * rows * cols;
  };
  alloc(number(module, "npu.a_slots"), bm, bk, number(mm, "phase_a"));
  cursor += number(module, "npu.bank_padding");
  alloc(number(module, "npu.b_slots"), bk, bn, number(mm, "phase_b"));
  int64_t biasOffset = (number(module, "npu.retain") || outputs > 1) ? cursor : 0;
  set(module, "npu.bias_offset", biasOffset);
  if (mm.getBias())
    cursor = std::max(cursor, biasOffset + outputs * 4 * (shape(mm.getBias()).size() == 2 ? bm * bn : bn));
  alloc(outputs, bm, bn, 1);
  set(module, "npu.bytes", cursor);
  return success();
}

// L7: Eliminate duplicate waits on the same DMA completion token within a block.
static void eliminateRedundantWaits(Block &body) {
  llvm::DenseMap<Value, WaitOp> firstWait;
  SmallVector<WaitOp> redundant;
  for (auto wait : body.getOps<WaitOp>()) {
    auto [it, inserted] = firstWait.try_emplace(wait.getTicket(), wait);
    if (!inserted) {
      wait.getLhs().replaceAllUsesWith(it->second.getLhs());
      wait.getRhs().replaceAllUsesWith(it->second.getRhs());
      redundant.push_back(wait);
    }
  }
  for (auto wait : redundant)
    wait.erase();
}

// Schedule one output tile. Each DMA ticket is consumed by a single wait.
// The accumulator SSA chain serializes the K reduction, including the tail.
static LogicalResult pipelineMatrix(ModuleOp module) {
  auto mm = matmul(module);
  auto dims = *mm.getTile();
  int64_t bm = dims[0], bn = dims[1], bk = dims[2], stages = *mm.getStages();
  int64_t prefetch = std::clamp<int64_t>(number(module, "npu.prefetch_distance", stages - 1), 0, stages - 1);
  int64_t count = (shape(mm.getA())[1] - 1) / bk + 1;
  SmallVector<Value> buffers;
  for (auto op : mm->getBlock()->getOps<AllocOp>())
    buffers.push_back(op.getBuffer());
  if (buffers.size() != 3)
    return mm.emitOpError("expected A/B rings and C accumulator");
  OpBuilder b(mm);
  auto loc = mm.getLoc();
  auto aTy = RankedTensorType::get({bm, bk}, b.getF32Type());
  auto bTy = RankedTensorType::get({bk, bn}, b.getF32Type());
  auto cTy = RankedTensorType::get({bm, bn}, b.getF32Type());
  int64_t split = number(module, "npu.split_k");
  SmallVector<Value> partials;
  for (int64_t part = 0; part < split; ++part) {
    int64_t begin = splitStart(count, split, part), end = splitStart(count, split, part + 1);
    // VMEM addresses are private to each logical core.
    Value acc = b.create<ZeroOp>(loc, cTy, buffers[2]);
    SmallVector<Value> tickets;
    auto issue = [&](int64_t t) {
      auto load = b.create<Load2DOp>(loc, TokenType::get(b.getContext()), mm.getA(), mm.getB(),
                                     buffers[0], buffers[1], t, t % stages);
      set(load, "sync_id", t % stages);
      tickets.push_back(load.getTicket());
    };
    for (int64_t t = begin; t < std::min(end, begin + prefetch); ++t)
      issue(t);
    for (int64_t t = begin; t < end; ++t) {
      if (t + prefetch < end)
        issue(t + prefetch);
      auto wait = b.create<WaitOp>(loc, aTy, bTy, tickets[t - begin]);
      set(wait, "sync_id", t % stages);
      acc = b.create<MXUOp>(loc, cTy, wait.getLhs(), wait.getRhs(), acc);
    }
    partials.push_back(acc);
  }
  Value acc = partials.front();
  if (split > 1)
    acc = b.create<ReduceOp>(loc, cTy, partials);
  if (mm.getBias())
    acc = b.create<BiasOp>(loc, cTy, acc, mm.getBias());
  if (mm.getActivation() != "none")
    acc = b.create<ReluOp>(loc, cTy, acc, mm.getActivation());
  auto store = b.create<Store2DOp>(loc, mm.getResult().getType(), acc);
  set(store, "release_slots", number(module, "npu.output_stages"));
  mm.getResult().replaceAllUsesWith(store.getResult());
  mm.erase();
  eliminateRedundantWaits(*store->getBlock());
  return success();
}

static bool isVPU(Operation *op) {
  return isa<AddOp, SubOp, MulOp, DivOp, MaxOp, MinOp, PowOp, FmaOp, SelectOp,
             CmpLtOp, CmpLeOp, CmpGtOp, CmpGeOp, CmpEqOp, CmpNeOp,
             NegOp, AbsOp, ExpOp, LogOp, SqrtOp, RsqrtOp, TanhOp, SigmoidOp,
             ReduceSumOp, ReduceMaxOp, ReduceMinOp, ReduceMeanOp>(op);
}

static LogicalResult tileVector(ModuleOp module) {
  auto &body = (*module.getOps<func::FuncOp>().begin()).front();
  int64_t block = number(module, "npu.block");
  int64_t width = std::min(block, number(module, "npu.width"));
  if (llvm::any_of(body.without_terminator(), [](Operation &op) {
        return isa<ReduceSumOp, ReduceMaxOp, ReduceMinOp, ReduceMeanOp>(op);
      }))
    width = block; // Never split a block reduction across independent tiles.
  if (width <= 0 || block > INT32_MAX || block % width)
    return module.emitError("block_size must be divisible by NPU tile_elems");
  SmallVector<Operation *> ops;
  for (Operation &op : body.without_terminator()) {
    if (isa<arith::ConstantOp>(op))
      continue;
    if (!isa<LoadOp, StoreOp>(op) && !isVPU(&op))
      return op.emitError("unsupported vector operation");
    if (op.getNumResults() && shape(op.getResult(0))[0] != block)
      return op.emitError("block size mismatch");
    ops.push_back(&op);
  }
  if (ops.empty() || !isa<StoreOp>(ops.back()) ||
      llvm::count_if(ops, [](Operation *op) { return isa<StoreOp>(op); }) != 1)
    return module.emitError("expected a single final vector store");
  OpBuilder b(body.getTerminator());
  auto ty = RankedTensorType::get({width}, b.getF32Type());
  for (int64_t t = 0; t < block / width; ++t) {
    IRMapping map;
    for (Operation *op : ops) {
      auto *clone = b.clone(*op, map);
      if (clone->getNumResults())
        clone->getResult(0).setType(ty);
      set(clone, "tile_index", t);
    }
  }
  for (Operation *op : llvm::reverse(ops))
    op->erase();
  set(module, "npu.tiles", block / width);
  return success();
}

} // namespace npu

namespace {
using namespace npu;
using namespace llvm::json;

template <LogicalResult (*Run)(ModuleOp)>
struct NPUPass : PassWrapper<NPUPass<Run>, OperationPass<ModuleOp>> {
  void runOnOperation() override {
    if (failed(Run(this->getOperation())))
      this->signalPassFailure();
  }
};

// Keep the full ranking out of the lowered IR and the pass snapshots.
struct TilePass : PassWrapper<TilePass, OperationPass<ModuleOp>> {
  std::vector<MatrixCost> &costs;
  std::vector<Assignment> &grid;
  TilePass(std::vector<MatrixCost> &costs, std::vector<Assignment> &grid) : costs(costs), grid(grid) {}
  void runOnOperation() override {
    if (failed(tileMatrix(getOperation(), costs, grid)))
      signalPassFailure();
  }
};

std::string printIR(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream os(text);
  module.print(os);
  return text;
}

// Export only verified operations. IDs refer to SSA definitions in this block.
// Python consumes this structured form rather than parsing pretty-printed MLIR.
Object exportPlan(ModuleOp module) {
  Object plan;
  plan["bytes"] = number(module, "npu.bytes");
  plan["tiles"] = number(module, "npu.tiles");
  if (number(module, "npu.tiles")) {
    plan["serial"] = bool(number(module, "npu.serial"));
    plan["compact_inputs"] = bool(number(module, "npu.compact_inputs"));
    plan["peak_live_bytes"] = number(module, "npu.peak_live_bytes");
    plan["spill_bytes"] = number(module, "npu.spill_bytes");
    plan["padding_bytes"] = number(module, "npu.padding_bytes");
  }
  Array ops;
  llvm::DenseMap<mlir::Value, int64_t> ids;
  for (Operation &op : (*module.getOps<func::FuncOp>().begin()).front().without_terminator()) {
    Object node;
    node["op"] = op.getName().getStringRef();
    Array inputs;
    for (auto operand : op.getOperands())
      if (ids.count(operand))
        inputs.push_back(ids.lookup(operand));
    node["inputs"] = std::move(inputs);
    for (auto result : op.getResults())
      ids[result] = ops.size();
    if (auto alloc = dyn_cast<AllocOp>(op)) {
      Array dims;
      for (int64_t d : shape(alloc.getBuffer()))
        dims.push_back(d);
      node["shape"] = std::move(dims);
    }
    if (auto bias = dyn_cast<BiasOp>(op))
      node["bias"] = shape(bias.getBias()).size() == 1 ? "column" : "matrix";
    for (auto attr : op.getAttrs()) {
      auto key = attr.getName().getValue();
      if (auto v = dyn_cast<IntegerAttr>(attr.getValue()))
        node[key] = v.getInt();
      else if (auto v = dyn_cast<StringAttr>(attr.getValue()))
        node[key] = v.getValue();
      else if (auto v = dyn_cast<FloatAttr>(attr.getValue()))
        node[key] = v.getValueAsDouble();
    }
    ops.push_back(std::move(node));
  }
  plan["ops"] = std::move(ops);
  return plan;
}

LogicalResult compile(ModuleOp m) {
  if (!llvm::hasSingleElement(m.getOps<func::FuncOp>()) ||
      !llvm::hasSingleElement((*m.getOps<func::FuncOp>().begin()).getBody()))
    return m.emitError("expected one single-block kernel");
  Array snapshots;
  std::vector<MatrixCost> costs;
  std::vector<Assignment> grid;
  auto run = [&](std::unique_ptr<Pass> pass) {
    PassManager pm(m.getContext());
    pm.enableVerifier(true);
    pm.addPass(std::move(pass));
    if (failed(pm.run(m)))
      return failure();
    snapshots.push_back(printIR(m));
    return success();
  };
  if (m->hasAttr("npu.pattern")) {
    if (failed(run(std::make_unique<NPUPass<convertLinalg>>())))
      return failure();
  } else {
    snapshots.push_back(printIR(m));
  }
  if (matmul(m)) {
    auto &body = (*m.getOps<func::FuncOp>().begin()).front();
    if (!llvm::hasSingleElement(body.getOps<MatmulOp>()) ||
        !llvm::hasSingleElement(body.without_terminator()))
      return m.emitError("expected a single matmul");
    if (failed(run(std::make_unique<TilePass>(costs, grid))) ||
        failed(run(std::make_unique<NPUPass<layoutMatrix>>())) ||
        failed(run(std::make_unique<NPUPass<allocateMatrix>>())) ||
        failed(run(std::make_unique<NPUPass<pipelineMatrix>>())))
      return failure();
  } else {
    if (failed(run(std::make_unique<NPUPass<tileVector>>())) ||
        failed(run(std::make_unique<NPUPass<allocateVector>>())) ||
        failed(run(std::make_unique<NPUPass<scheduleVector>>())))
      return failure();
  }
  Object plan = exportPlan(m);
  if (m->hasAttr("npu.split_k")) {
    Array assignments;
    for (const auto &job : grid) {
      Array entry{job.row, job.col};
      for (auto id : job.cores)
        entry.push_back(id);
      assignments.push_back(std::move(entry));
    }
    plan["grid"] = std::move(assignments);
    plan["group"] = Array{number(m, "npu.group_m"), number(m, "npu.group_n")};
    plan["balanced"] = bool(number(m, "npu.balanced"));
    plan["panel_affinity"] = bool(number(m, "npu.panel_affinity"));
    plan["shrink"] = bool(number(m, "npu.shrink"));
    plan["promotion"] = number(m, "npu.promotion");
    plan["retain"] = number(m, "npu.retain");
    plan["stages"] = number(m, "npu.stages");
    plan["mapping"] = number(m, "npu.core_mapping");
    plan["routing"] = number(m, "npu.noc_routing");
    plan["weight_packing"] = bool(number(m, "npu.weight_packing"));
    plan["multicast"] = bool(number(m, "npu.multicast"));
    plan["prefetch_distance"] = number(m, "npu.prefetch_distance");
    if (auto order = m->getAttrOfType<DenseI64ArrayAttr>("npu.core_order")) {
      Array sequence;
      for (auto id : order.asArrayRef())
        sequence.push_back(id);
      plan["core_order"] = std::move(sequence);
    }
    plan["bias_offset"] = number(m, "npu.bias_offset");
  }
  if (!costs.empty()) {
    Array ranking;
    for (const auto &c : costs)
      ranking.push_back(Object{{"tile", Array{c.bm, c.bn, c.bk}},
                               {"num_stages", c.stages}, {"swizzle", c.swizzle},
                               {"vmem_bytes", c.bytes}, {"mxu_compute_cycles", c.mxu},
                               {"bank_conflict_stall_cycles", c.bank},
                               {"bank_padding_bytes", c.padding}, {"bank_write_stall_cycles", c.writeStalls},
                               {"retain", c.retain}, {"vmem_reused_bytes", c.reused}, {"dma_queue_stall_cycles", c.queue},
                               {"output_stages", c.outputs}, {"output_wait_cycles", c.outputWait},
                               {"mapping", c.mapping}, {"routing", c.routing},
                               {"weight_packing", c.weightPacking}, {"multicast", c.multicast},
                               {"multicast_saved_bytes", c.multicastSaved}, {"prefetch_distance", c.prefetch},
                               {"hbm_service_cycles", c.hbmService},
                               {"hbm_wait_cycles", c.hbmWait}, {"link_wait_cycles", c.linkWait},
                               {"noc_bytes", c.nocBytes}, {"busiest_link_cycles", c.busiestLink},
                               {"dma_wait_stall_cycles", c.wait},
                               {"epilogue_cycles", c.epilogue}, {"store_cycles", c.store},
                               {"split_k", c.split}, {"reduction_cycles", c.reduction},
                               {"promotion", c.promotion}, {"shared_sram_bytes", c.sharedBytes},
                               {"hbm_bytes_read", c.hbmRead}, {"shared_load_cycles", c.staging}, {"makespan", c.makespan}});
    plan["costs"] = std::move(ranking);
  }
  plan["snapshots"] = std::move(snapshots);
  llvm::outs() << llvm::json::Value(std::move(plan)) << "\n";
  return success();
}
} // namespace

int main(int argc, char **argv) {
  MLIRContext ctx;
  ctx.getOrLoadDialect<npu::NPUDialect>();
  ctx.getOrLoadDialect<func::FuncDialect>();
  ctx.getOrLoadDialect<arith::ArithDialect>();
  ctx.getOrLoadDialect<linalg::LinalgDialect>();
  ctx.getOrLoadDialect<math::MathDialect>();
  ctx.getOrLoadDialect<scf::SCFDialect>();
  ctx.getOrLoadDialect<tensor::TensorDialect>();
  auto input = llvm::MemoryBuffer::getSTDIN();
  if (!input)
    return 1;
  auto module = parseSourceString<ModuleOp>((*input)->getBuffer(), &ctx);
  if (!module || failed(verify(*module)))
    return 1;
  if (argc == 2 && StringRef(argv[1]) == "--select-tiles")
    return failed(npu::selectTiles(*module));
  if (argc == 2 && StringRef(argv[1]) == "--compile")
    return failed(compile(*module));
  if (argc == 2 && StringRef(argv[1]) == "--lower-graph") {
    PassManager pm(&ctx);
    pm.addPass(std::make_unique<NPUPass<npu::lowerGraph>>());
    if (failed(pm.run(*module)) || failed(verify(*module)))
      return 1;
    return failed(npu::exportGraph(*module));
  } else if (argc != 1) {
    llvm::errs() << "usage: npu-opt [--compile|--lower-graph|--select-tiles] < kernel.mlir\n";
    return 1;
  }
  module->print(llvm::outs());
  return 0;
}
