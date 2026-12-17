// Standalone driver keeps the upstream MLIR ABI isolated from IREE and Triton.
#include "NPU.h"
#include "MatmulCost.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

using namespace mlir;

namespace npu {
static int64_t number(Operation *op, StringRef key) {
  auto attr = op->getAttrOfType<IntegerAttr>(key);
  return attr ? attr.getInt() : 0;
}

static void set(Operation *op, StringRef key, int64_t value) {
  op->setAttr(key, Builder(op->getContext()).getI64IntegerAttr(value));
}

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

static LogicalResult tileMatrix(ModuleOp module, std::vector<MatrixCost> &costs) {
  MatmulOp mm = matmul(module);
  int64_t bm = number(module, "npu.bm"), bn = number(module, "npu.bn");
  int64_t bk = number(module, "npu.bk"), stages = number(module, "npu.stages");
  int64_t budget = number(module, "npu.capacity"), k = shape(mm.getA())[1];
  bool search = number(module, "npu.cost_model");
  if (std::min({bm, bn, bk}) < (search ? 0 : 1) || stages < 0 ||
      std::max({bm, bn, bk, stages}) > INT32_MAX)
    return mm.emitOpError("invalid tile or stage count");

  if (search) {
    MatrixProblem problem{
        shape(mm.getA())[0], shape(mm.getB())[1], k,
        mm.getBias() ? int64_t(shape(mm.getBias()).size()) : 0,
        mm.getActivation() != "none", budget, number(module, "npu.mxu_dim"),
        number(module, "npu.vpu_width"), number(module, "npu.dma_startup_cycles"),
        number(module, "npu.dma_bytes_per_cycle"), number(module, "npu.bank_conflict_penalty")};
    int64_t swizzle = number(module, "npu.swizzle");
    if (budget <= 0 || problem.mxu <= 0 || problem.vpu <= 0 || problem.bandwidth <= 0 ||
        problem.startup < 0 || problem.bankPenalty < 0 || swizzle < -1 || swizzle > 1 ||
        std::max({problem.m, problem.n, k, problem.mxu, problem.startup,
                  problem.bankPenalty, budget}) > INT32_MAX)
      return mm.emitOpError("invalid cost model parameters");
    if (swizzle == 1 && ((bn && !validXorWidth(bn)) || (bk && !validXorWidth(bk))))
      return mm.emitOpError("XOR tile widths must be powers of two or multiples of 16");
    costs = rankTiles(problem, bm, bn, bk, stages, swizzle);
    if (costs.empty())
      return mm.emitOpError("no legal tile within VMEM capacity or cycle range (overflow)");
    const auto &best = costs.front();
    bm = best.bm;
    bn = best.bn;
    bk = best.bk;
    stages = best.stages;
    set(module, "npu.swizzle", best.swizzle);
    set(module, "npu.estimated_cycles", best.cycles());
  } else {
    while (true) {
      int64_t acc = bm * bn, pair = (bm + bn) * bk;
      int64_t bias = !mm.getBias() ? 0 : (shape(mm.getBias()).size() == 1 ? bn : acc);
      int64_t slots = availableSlots(budget, acc, pair, bias);
      if (slots >= std::max<int64_t>(1, stages)) {
        if (!stages)
          stages = std::min<int64_t>({3, slots, ceilRatio(k, bk)});
        break;
      }
      if (!number(module, "npu.auto_tile") || bk == 1)
        return mm.emitOpError("MultiBufferPass SRAM overflow: insufficient VMEM for rings and accumulator");
      bk /= 2;
      bm = bn = 2 * bk;
    }
  }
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
  for (int i : {1, 2}) {
    int64_t cols = tile[i], phase = swizzle ? std::min<int64_t>(16, cols) : 1;
    if (swizzle && !validXorWidth(cols))
      return mm.emitOpError("XOR tile widths must be powers of two or multiples of 16");
    set(mm, i == 2 ? "phase_a" : "phase_b", phase);
  }
  return success();
}

static LogicalResult allocateMatrix(ModuleOp module) {
  auto mm = matmul(module);
  auto dims = *mm.getTile();
  int64_t bm = dims[0], bn = dims[1], bk = dims[2], stages = *mm.getStages();
  OpBuilder b(mm);
  int64_t cursor = 0;
  auto alloc = [&](int64_t slots, int64_t rows, int64_t cols, int64_t phase) {
    auto ty = MemRefType::get({slots, rows, cols}, b.getF32Type());
    b.create<AllocOp>(mm.getLoc(), ty, cursor, phase);
    cursor += 4 * slots * rows * cols;
  };
  alloc(stages, bm, bk, number(mm, "phase_a"));
  alloc(stages, bk, bn, number(mm, "phase_b"));
  if (mm.getBias() && shape(mm.getBias()).size() == 2)
    cursor = std::max(cursor, 4 * bm * bn);
  alloc(1, bm, bn, 1);
  set(module, "npu.bytes", cursor);
  return success();
}

// Schedule one output tile. Each DMA ticket is consumed by a single wait.
// The accumulator SSA chain serializes the K reduction, including the tail.
static LogicalResult pipelineMatrix(ModuleOp module) {
  auto mm = matmul(module);
  auto dims = *mm.getTile();
  int64_t bm = dims[0], bn = dims[1], bk = dims[2], stages = *mm.getStages();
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
  Value acc = b.create<ZeroOp>(loc, cTy, buffers[2]);
  SmallVector<Value> tickets;
  auto issue = [&](int64_t t) {
    tickets.push_back(b.create<Load2DOp>(loc, TokenType::get(b.getContext()), mm.getA(), mm.getB(),
                                         buffers[0], buffers[1], t, t % stages));
  };
  for (int64_t t = 0; t < std::min(count, stages - 1); ++t)
    issue(t);
  for (int64_t t = 0; t < count; ++t) {
    if (t + stages - 1 < count)
      issue(t + stages - 1);
    auto wait = b.create<WaitOp>(loc, aTy, bTy, tickets[t]);
    acc = b.create<MXUOp>(loc, cTy, wait.getLhs(), wait.getRhs(), acc);
  }
  if (mm.getBias())
    acc = b.create<BiasOp>(loc, cTy, acc, mm.getBias());
  if (mm.getActivation() != "none")
    acc = b.create<ReluOp>(loc, cTy, acc, mm.getActivation());
  auto store = b.create<Store2DOp>(loc, mm.getResult().getType(), acc);
  mm.getResult().replaceAllUsesWith(store.getResult());
  mm.erase();
  return success();
}

static bool isVPU(Operation *op) {
  return isa<AddOp, SubOp, MulOp, DivOp, MaxOp, FmaOp>(op);
}

static LogicalResult tileVector(ModuleOp module) {
  auto &body = (*module.getOps<func::FuncOp>().begin()).front();
  int64_t block = number(module, "npu.block");
  int64_t width = std::min(block, number(module, "npu.width"));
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

static LogicalResult allocateVector(ModuleOp module) {
  auto &body = (*module.getOps<func::FuncOp>().begin()).front();
  int64_t tiles = number(module, "npu.tiles");
  int64_t bytes = 4 * (number(module, "npu.block") / tiles);
  int64_t slots = std::min<int64_t>(tiles, 2), cursor = 0;
  bool reuse = number(module, "npu.reuse");
  SmallVector<std::pair<int64_t, int64_t>> allocations;
  // An intermediate may share the output only through a single-use,
  // consecutive SSA chain ending at the store.
  auto output = (*body.getOps<StoreOp>().begin()).getInput().getDefiningOp();
  llvm::SmallPtrSet<Operation *, 8> chain;
  for (auto *op = output; op && isVPU(op);) {
    chain.insert(op);
    auto *prev = op->getPrevNode();
    if (!reuse || !prev || !isVPU(prev) || !prev->hasOneUse() ||
        *prev->getUsers().begin() != op)
      break;
    op = prev;
  }
  int64_t stride = llvm::alignTo(bytes, 64);
  int64_t index = 0, outBase = -1;
  for (Operation &op : body.without_terminator()) {
    if (isa<arith::ConstantOp, StoreOp>(op))
      continue;
    int64_t tile = number(&op, "tile_index");
    if (!tile) {
      int64_t count = reuse && isVPU(&op) && !chain.contains(&op) ? 1 : slots;
      if (chain.contains(&op) && outBase >= 0) {
        allocations.emplace_back(outBase, count);
      } else {
        allocations.emplace_back(cursor, count);
        if (chain.contains(&op))
          outBase = cursor;
        cursor += count * stride;
      }
    }
    // Every tile is an SSA clone of the first. Reuse its placement by ordinal.
    auto [base, count] = allocations[index % allocations.size()];
    set(&op, "slots", count);
    set(&op, "offset", base + (tile % count) * stride);
    ++index;
  }
  int64_t used = cursor - stride + bytes;
  if (used > number(module, "npu.capacity"))
    return module.emitError("NPU VMEM overflow during vector allocation");
  set(module, "npu.bytes", used);
  return success();
}

static LogicalResult scheduleVector(ModuleOp module) {
  auto &body = (*module.getOps<func::FuncOp>().begin()).front();
  SmallVector<Operation *> work;
  for (Operation &op : body.without_terminator()) {
    if (isa<arith::ConstantOp>(op))
      continue;
    int64_t delay = isa<LoadOp>(op) ? 0 : isa<StoreOp>(op) ? 2 : 1;
    set(&op, "step", number(&op, "tile_index") + delay);
    work.push_back(&op);
  }
  llvm::stable_sort(work, [](Operation *a, Operation *b) {
    return number(a, "step") < number(b, "step");
  });
  for (Operation *op : work)
    op->moveBefore(body.getTerminator());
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
  explicit TilePass(std::vector<MatrixCost> &costs) : costs(costs) {}
  void runOnOperation() override {
    if (failed(tileMatrix(getOperation(), costs)))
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
    if (failed(run(std::make_unique<TilePass>(costs))) ||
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
  if (!costs.empty()) {
    Array ranking;
    for (const auto &c : costs)
      ranking.push_back(Object{{"tile", Array{c.bm, c.bn, c.bk}},
                               {"num_stages", c.stages}, {"swizzle", c.swizzle},
                               {"vmem_bytes", c.bytes}, {"mxu_compute_cycles", c.mxu},
                               {"bank_conflict_stall_cycles", c.bank},
                               {"dma_wait_stall_cycles", c.wait},
                               {"epilogue_cycles", c.epilogue}, {"store_cycles", c.store}});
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
  ctx.getOrLoadDialect<tensor::TensorDialect>();
  auto input = llvm::MemoryBuffer::getSTDIN();
  if (!input)
    return 1;
  auto module = parseSourceString<ModuleOp>((*input)->getBuffer(), &ctx);
  if (!module || failed(verify(*module)))
    return 1;
  if (argc == 2 && StringRef(argv[1]) == "--compile")
    return failed(compile(*module));
  if (argc != 1) {
    llvm::errs() << "usage: npu-opt [--compile] < kernel.mlir\n";
    return 1;
  }
  module->print(llvm::outs());
  return 0;
}
