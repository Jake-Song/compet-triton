// Lower tensor contractions in place, preserving the imported SSA graph and
// function results. Other Linalg regions remain available to VPU selection.
#include "NPU.h"
#include "NPUPass.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/JSON.h"

using namespace mlir;
namespace npu {

// Torch embedding is a gather captured inside a Linalg region. Preserve
// the lifted table as a real SSA operand. The gather ISA bounds-checks
// each selected row, so only the exact index guards below can be replaced.
static void selectEmbedding(linalg::GenericOp op) {
  if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1 || op.getNumReductionLoops() ||
      op.getNumLoops() < 2 || op.getNumLoops() > 4)
    return;
  auto maps = op.getIndexingMapsArray();
  auto &block = op.getRegion().front();
  Value ids = op.getInputs().front(), id = block.getArgument(0);
  if (!maps.back().isIdentity() || maps.front() != maps.back().dropResult(op.getNumLoops() - 1) ||
      !(id.getType().isInteger(32) || id.getType().isInteger(64)))
    return;
  auto extract = block.getTerminator()->getOperand(0).getDefiningOp<tensor::ExtractOp>();
  if (!extract || extract.getIndices().size() != 2)
    return;
  Value table = extract.getTensor(), index = extract.getIndices()[0];
  auto castId = index.getDefiningOp<arith::IndexCastOp>();
  auto col = extract.getIndices()[1].getDefiningOp<linalg::IndexOp>();
  if (!castId || castId.getIn() != id || !col || col.getDim() + 1 != op.getNumLoops() ||
      !graphTensor(table) || !graphFloat(element(table)))
    return;
  bool lower = false, upper = false;
  for (Operation &inst : block.without_terminator()) {
    if (isa<arith::IndexCastOp, linalg::IndexOp, arith::CmpIOp, tensor::ExtractOp>(inst))
      continue;
    auto check = dyn_cast<cf::AssertOp>(inst);
    auto cmp = check ? check.getArg().getDefiningOp<arith::CmpIOp>() : nullptr;
    if (!cmp)
      return;
    auto bound = cmp.getRhs().getDefiningOp<arith::ConstantOp>();
    auto n = bound ? dyn_cast<IntegerAttr>(bound.getValue()) : IntegerAttr();
    if (!n)
      return;
    if (cmp.getPredicate() == arith::CmpIPredicate::sge && cmp.getLhs() == id && n.getInt() == 0)
      lower = true;
    else if (cmp.getPredicate() == arith::CmpIPredicate::slt && cmp.getLhs() == index &&
             n.getInt() == shape(table).front())
      upper = true;
    else
      return;
  }
  if (!lower || !upper)
    return;
  auto result = OpBuilder(op).create<EmbeddingOp>(op.getLoc(), op->getResult(0).getType(), table, ids);
  op->getResult(0).replaceAllUsesWith(result.getResult());
  op.erase();
}

// The generic Linalg fusion pass also expands reshapes into iteration
// domains. That can combine a permutation and a broadcast into one affine
// map which is neither a row DMA nor a tile permutation. Keep views explicit.
LogicalResult fuseRows(ModuleOp module) {
  module.walk(selectEmbedding);
  RewritePatternSet patterns(module.getContext());
  auto singleUse = [](OpOperand *operand) {
    auto *producer = operand->get().getDefiningOp();
    return producer && producer->hasOneUse() && isa<linalg::GenericOp>(producer);
  };
  linalg::populateElementwiseOpsFusionPatterns(patterns, singleUse);
  GreedyRewriteConfig config;
  config.useTopDownTraversal = true;
  return applyPatternsGreedily(module, std::move(patterns), config);
}

static bool zero(Value v) {
  auto c = v.getDefiningOp<arith::ConstantFloatOp>();
  return c && c.value().isZero();
}

static bool isRelu(arith::SelectOp sel) {
  auto cmp = sel.getCondition().getDefiningOp<arith::CmpFOp>();
  return cmp && cmp.getPredicate() == arith::CmpFPredicate::UGT &&
         cmp.getLhs() == sel.getTrueValue() && zero(cmp.getRhs()) &&
         zero(sel.getFalseValue());
}

// Match the *scalar SSA* of an optional bias and Torch's NaN-preserving
// ReLU. A second consumer of the original product forbids this rewrite.
static bool epilogue(linalg::GenericOp op, Value product, Value &bias, bool &relu) {
  if (!op || op.getNumResults() != 1 || op.getNumLoops() != 2 ||
      op.getNumParallelLoops() != 2 || op.getInputs().empty() ||
      op.getInputs().front() != product || op.getNumDpsInputs() > 2)
    return false;
  auto maps = op.getIndexingMapsArray();
  if (!maps.front().isIdentity() || !maps.back().isIdentity())
    return false;
  auto &body = op.getRegion().front();
  Value x = body.getArgument(0);
  auto y = body.getTerminator()->getOperand(0);
  if (auto sel = y.getDefiningOp<arith::SelectOp>()) {
    if (!isRelu(sel))
      return false;
    y = sel.getTrueValue();
    relu = true;
  }
  if (op.getNumDpsInputs() == 1)
    return y == x && relu;
  auto add = y.getDefiningOp<arith::AddFOp>();
  if (!add || add.getLhs() != x || add.getRhs() != body.getArgument(1))
    return false;
  auto col = AffineMap::get(2, 0, getAffineDimExpr(1, op.getContext()));
  if (!maps[1].isIdentity() && maps[1] != col)
    return false;
  bias = op.getInputs()[1];
  return true;
}

static void selectExclusiveScan(ConcatOp concat);

LogicalResult lowerGraph(ModuleOp module) {
  if (!llvm::hasSingleElement(module.getOps<func::FuncOp>()))
    return module.emitError("expected one exported function");
  auto fn = *module.getOps<func::FuncOp>().begin();
  if (!llvm::hasSingleElement(fn.getBody()))
    return fn.emitError("expected a static single-block model");
  // npu-opt can also receive the pre-fusion Linalg snapshot directly.
  module.walk(selectEmbedding);
  module.walk(selectExclusiveScan);
  auto &block = fn.front();
  for (auto mm : llvm::make_early_inc_range(block.getOps<linalg::MatmulOp>())) {
    auto init = mm.getOutputs()[0].getDefiningOp<linalg::FillOp>();
    auto maps = mm.getIndexingMapsArray();
    auto *ctx = module.getContext();
    AffineExpr m, n, k;
    bindDims(ctx, m, n, k);
    if (!init || !zero(init.getInputs()[0]) ||
        maps[0] != AffineMap::get(3, 0, {m, k}, ctx) ||
        maps[1] != AffineMap::get(3, 0, {k, n}, ctx) ||
        maps[2] != AffineMap::get(3, 0, {m, n}, ctx))
      return mm.emitError("expected a zero-initialized standard GEMM");
    Value product = mm->getResult(0), bias;
    if (!productTypes(mm.getInputs()[0], mm.getInputs()[1], product))
      return mm.emitError("expected floating matrix operands and accumulator");
    // Narrow inputs use the typed MXU tile path. The specialized GEMM
    // dialect deliberately has a separate FP32-only scheduling contract.
    if (!element(mm.getInputs()[0]).isF32())
      continue;
    Operation *root = mm;
    bool relu = false;
    if (product.hasOneUse()) {
      auto user = dyn_cast<linalg::GenericOp>(*product.getUsers().begin());
      if (epilogue(user, product, bias, relu))
        root = user;
      else
        relu = false;
    }
    OpBuilder b(root);
    auto fused = b.create<MatmulOp>(root->getLoc(), product.getType(),
        mm.getInputs()[0], mm.getInputs()[1], bias, relu ? "relu" : "none",
        DenseI64ArrayAttr(), IntegerAttr());
    root->getResult(0).replaceAllUsesWith(fused.getResult());
    if (root != mm.getOperation())
      root->erase();
    mm.erase();
  }
  for (Operation &op : llvm::make_early_inc_range(llvm::reverse(block)))
    if (isOpTriviallyDead(&op))
      op.erase();
  return success();
}

using llvm::json::Array;
using llvm::json::Object;

static Array dimensions(ArrayRef<int64_t> shape) {
  Array result;
  for (int64_t dim : shape)
    result.push_back(dim);
  return result;
}

static std::string dtype(Type type) {
  std::string name;
  llvm::raw_string_ostream os(name);
  type.print(os);
  return name;
}

// Torch-MLIR can replace a unit loop index with a constant zero. Only
// accept that equivalent spelling when the referenced extent really is one.
static bool matchesIndex(AffineExpr expr, unsigned axis, int64_t extent) {
  return expr == getAffineDimExpr(axis, expr.getContext()) ||
         (extent == 1 && expr == getAffineConstantExpr(0, expr.getContext()));
}

static bool directMap(AffineMap map, ArrayRef<int64_t> dims) {
  if (map.getNumDims() != dims.size() || map.getNumResults() != dims.size())
    return false;
  for (auto [axis, size] : llvm::enumerate(dims))
    if (!matchesIndex(map.getResult(axis), axis, size))
      return false;
  return true;
}

// A one-input copy that only replicates leading axes can be read directly
// by the MXU tile loader. Do not bypass a transpose or any scalar arithmetic.
static Value batchSource(Value v) {
  auto op = v.getDefiningOp<linalg::GenericOp>();
  if (!op || op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1 ||
      op.getNumReductionLoops() || !op.getIndexingMapsArray().back().isIdentity())
    return v;
  auto &body = op.getRegion().front();
  Value src = op.getInputs().front();
  auto in = shape(src), out = shape(v);
  if (!body.without_terminator().empty() || body.getTerminator()->getOperand(0) != body.getArgument(0) ||
      in.size() < 2 || in.size() > out.size() || in.take_back(2) != out.take_back(2))
    return v;
  auto map = op.getIndexingMapsArray().front();
  for (auto [i, dim] : llvm::enumerate(in)) {
    unsigned axis = out.size() - in.size() + i;
    if (dim == out[axis] && matchesIndex(map.getResult(i), axis, dim))
      continue;
    if (dim != 1 || map.getResult(i) != getAffineConstantExpr(0, op.getContext()))
      return v;
  }
  return src;
}

LogicalResult selectBatchMatmul(ModuleOp module) {
  auto *ctx = module.getContext();
  AffineExpr batch, m, n, k;
  bindDims(ctx, batch, m, n, k);
  const SmallVector<ReassociationIndices, 4> mergeBatch{{0, 1}, {2}, {3}};
  for (auto fn : module.getOps<func::FuncOp>()) {
    if (!llvm::hasSingleElement(fn.getBody()))
      continue;
    for (auto mm : llvm::make_early_inc_range(fn.front().getOps<linalg::BatchMatmulOp>())) {
      auto maps = mm.getIndexingMapsArray();
      auto init = mm.getOutputs().front().getDefiningOp<linalg::FillOp>();
      if (!init || !zero(init.getInputs().front()) ||
          maps[0] != AffineMap::get(4, 0, {batch, m, k}, ctx) ||
          maps[1] != AffineMap::get(4, 0, {batch, k, n}, ctx) ||
          maps[2] != AffineMap::get(4, 0, {batch, m, n}, ctx))
        return mm.emitError("expected a zero-initialized standard batched product");
      Value a = mm.getInputs()[0], b = mm.getInputs()[1], result = mm->getResult(0);
      // Torch folds batch and heads into a single dimension for Linalg.
      // Recover them only when both operands and the result agree.
      auto lhs = a.getDefiningOp<tensor::CollapseShapeOp>();
      auto rhs = b.getDefiningOp<tensor::CollapseShapeOp>();
      if (lhs && rhs && result.hasOneUse()) {
        auto expand = dyn_cast<tensor::ExpandShapeOp>(*result.getUsers().begin());
        if (expand && lhs.getReassociationIndices() == mergeBatch &&
            rhs.getReassociationIndices() == mergeBatch && expand.getReassociationIndices() == mergeBatch &&
            shape(lhs.getSrc()).take_front(2) == shape(expand.getResult()).take_front(2) &&
            shape(rhs.getSrc()).take_front(2) == shape(expand.getResult()).take_front(2)) {
          a = lhs.getSrc();
          b = rhs.getSrc();
          result = expand.getResult();
        }
      }
      Value x = batchSource(a), y = batchSource(b);
      auto out = shape(result);
      // An explicit expand may create a batch axis absent from both inputs.
      // In that case keep the original broadcast stage.
      for (size_t d = 3; d <= out.size(); ++d) {
        int64_t dx = d > shape(x).size() ? 1 : shape(x)[shape(x).size() - d];
        int64_t dy = d > shape(y).size() ? 1 : shape(y)[shape(y).size() - d];
        if (std::max(dx, dy) != out[out.size() - d] || std::max(shape(x).size(), shape(y).size()) < d)
          x = a;
      }
      auto product = OpBuilder(mm).create<BatchMatmulOp>(mm.getLoc(), result.getType(), x, y);
      result.replaceAllUsesWith(product.getResult());
      if (result.getDefiningOp() != mm.getOperation())
        result.getDefiningOp()->erase();
      mm.erase();
    }
  }
  return success();
}

// A keepdim max may use an input-free generic for the -inf initializer.
static Value fillValue(Value v) {
  if (auto fill = v.getDefiningOp<linalg::FillOp>())
    return fill.getInputs().front();
  auto gen = v.getDefiningOp<linalg::GenericOp>();
  if (gen && !gen.getNumDpsInputs() && gen.getNumDpsInits() == 1 &&
      gen.getIndexingMapsArray().back().isIdentity() &&
      gen.getRegion().front().without_terminator().empty()) {
    Value init = gen.getRegion().front().getTerminator()->getOperand(0);
    if (init.getDefiningOp<arith::ConstantFloatOp>() || init.getDefiningOp<arith::ConstantIntOp>())
      return init;
  }
  return {};
}

static Attribute splatValue(Value v) {
  if (Value scalar = fillValue(v))
    v = scalar;
  // A full_like literal may be narrowed from Torch's f64 scalar inside
  // an input-free generic. Round it to the actual fill type before use.
  if (auto gen = v.getDefiningOp<linalg::GenericOp>(); gen && !gen.getNumDpsInputs() &&
      gen.getNumDpsInits() == 1 && gen.getIndexingMapsArray().back().isIdentity()) {
    auto &body = gen.getRegion().front();
    auto castOp = body.getTerminator()->getOperand(0).getDefiningOp<arith::TruncFOp>();
    if (castOp && llvm::hasSingleElement(body.without_terminator()))
      if (auto literal = castOp.getIn().getDefiningOp<arith::ConstantFloatOp>()) {
        auto type = cast<FloatType>(castOp.getType());
        APFloat value = literal.value();
        bool inexact;
        value.convert(type.getFloatSemantics(), APFloat::rmNearestTiesToEven, &inexact);
        return FloatAttr::get(type, value);
      }
  }
  auto constant = v.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return {};
  auto attr = constant.getValue();
  if (auto dense = dyn_cast<DenseElementsAttr>(attr))
    return dense.isSplat() ? dense.getSplatValue<Attribute>() : Attribute();
  return attr;
}

// cat([zero, cumsum(x)[:-1]]) or the multiplicative/reverse counterpart.
// Check the identity, the exact shifted slice and all non-scan axes.
static void selectExclusiveScan(ConcatOp concat) {
  auto inputs = concat.getInputs();
  if (concat.getStack() || inputs.size() != 2)
    return;
  for (bool reverse : {false, true}) {
    auto slice = inputs[!reverse].getDefiningOp<TensorSliceOp>();
    auto init = splatValue(inputs[reverse]);
    if (!slice || !init || !slice->hasOneUse() || shape(inputs[reverse])[concat.getAxis()] != 1)
      continue;
    auto scan = slice.getInput().getDefiningOp<PrefixScanOp>();
    if (!scan || !scan->hasOneUse() || scan.getAxis() != concat.getAxis() ||
        scan.getReverse() != reverse || scan.getExclusive() ||
        scan.getResult().getType() != concat.getResult().getType() ||
        (scan.getKind() != "sum" && scan.getKind() != "prod"))
      continue;
    int64_t identity = scan.getKind() == "prod";
    if (auto f = dyn_cast<FloatAttr>(init)) {
      if (f.getValueAsDouble() != identity || f.getValue().isNegative())
        continue;
    } else if (auto i = dyn_cast<IntegerAttr>(init)) {
      if (i.getInt() != identity)
        continue;
    } else {
      continue;
    }
    for (auto [i, start] : llvm::enumerate(slice.getStarts()))
      if (slice.getSteps()[i] != 1 || start != (reverse && i == scan.getAxis()))
        return;
    scan.setExclusive(true);
    concat.getResult().replaceAllUsesWith(scan.getResult());
    concat.erase();
    return;
  }
}

static LogicalResult exportFill(Attribute init, Object &node, StringRef key) {
  if (auto f = dyn_cast<FloatAttr>(init); f && f.getValue().isFinite())
    node[key] = f.getValueAsDouble();
  else if (auto i = dyn_cast<IntegerAttr>(init))
    node[key] = i.getInt();
  else
    return failure();
  return success();
}

static bool reductionOutput(AffineMap map, ArrayRef<int64_t> dims) {
  unsigned rank = dims.size();
  if (map.getNumResults() != rank - 1 &&
      !(map.getNumResults() == rank && map.getResult(rank - 1) ==
                                          getAffineConstantExpr(0, map.getContext())))
    return false;
  for (unsigned i = 0; i + 1 < rank; ++i)
    if (!matchesIndex(map.getResult(i), i, dims[i]))
      return false;
  return true;
}

// Decode the scalar block of a row-parallel map. IDs start with the input
// block arguments. The destination is deliberately unbound for pointwise ops.
static LogicalResult exportMap(linalg::GenericOp op, Object &node) {
  unsigned rank = op.getNumLoops(), count = op.getNumDpsInputs();
  bool reduce = op.getNumReductionLoops() != 0;
  // A keepdim reduction can introduce one extra unit axis.
  if (rank > (reduce ? 5u : 4u) || op.getNumDpsInits() != 1 || (reduce && !count))
    return op.emitError("Unsupported Linalg map rank or arity");
  auto maps = op.getIndexingMapsArray();
  auto *ctx = op.getContext();
  auto dims = shape(reduce ? op.getInputs().front() : op->getResult(0));
  if (rank != dims.size())
    return op.emitError("Unsupported Linalg iteration domain");
  if (reduce) {
    if (op.getNumReductionLoops() != 1 ||
        op.getIteratorTypesArray().back() != utils::IteratorType::reduction ||
        !directMap(maps.front(), dims) || !reductionOutput(maps.back(), dims))
      return op.emitError("Unsupported Linalg reduction, expected last axis");
  } else if (!maps.back().isIdentity()) {
    return op.emitError("Unsupported Linalg output map");
  }
  // Pointwise operations on a scalar reduction use a one-lane buffer.
  node["width"] = rank ? dims.back() : 1;
  node["domain"] = rank ? dimensions(dims) : Array{1};
  node["rows"] = rank ? ShapedType::getNumElements(dims.drop_back()) : 1;
  node["reduce"] = reduce;
  Array loads, body;
  auto &block = op.getRegion().front();
  llvm::DenseMap<Value, int64_t> ids;
  for (unsigned i = 0; i < count; ++i) {
    auto input = shape(op.getInputs()[i]);
    auto map = maps[i];
    if (input.size() > rank)
      return op.emitError("Unsupported Linalg input rank");
    bool repeat = input.empty() || ShapedType::getNumElements(input.drop_back()) == 1;
    bool scalar = input.empty();
    for (auto [j, size] : llvm::enumerate(input)) {
      unsigned axis = rank - input.size() + j;
      if (size == dims[axis] && matchesIndex(map.getResult(j), axis, size))
        continue;
      if (size != 1 || map.getResult(j) != getAffineConstantExpr(0, ctx))
        return op.emitError("Unsupported Linalg broadcast");
      if (axis == rank - 1)
        scalar = true;
    }
    loads.push_back(scalar ? (repeat ? "scalar" : "row") : (repeat ? "repeat" : "direct"));
    ids[block.getArgument(i)] = i;
  }
  auto result = block.getTerminator()->getOperand(0);
  if (reduce) {
    auto *combiner = result.getDefiningOp();
    Value acc = block.getArgument(count);
    if (!combiner || !isa<arith::AddFOp, arith::MaximumFOp, arith::MinimumFOp,
                          arith::AddIOp, arith::MaxSIOp, arith::MinSIOp>(combiner) ||
        !acc.hasOneUse() || !llvm::is_contained(combiner->getOperands(), acc))
      return op.emitError("Unsupported Linalg reduction body");
    auto seed = fillValue(op.getOutputs().front());
    bool sum = isa<arith::AddFOp, arith::AddIOp>(combiner);
    bool max = isa<arith::MaximumFOp, arith::MaxSIOp>(combiner);
    bool valid = false;
    if (auto c = seed ? seed.getDefiningOp<arith::ConstantFloatOp>() : nullptr)
      valid = sum ? c.value().isZero() : c.value().isInfinity() && c.value().isNegative() == max;
    if (auto c = seed ? seed.getDefiningOp<arith::ConstantIntOp>() : nullptr) {
      auto value = cast<IntegerAttr>(c.getValue()).getValue();
      valid = sum ? value.isZero() : max ? value.isMinSignedValue() : value.isMaxSignedValue();
    }
    if (!valid)
      return op.emitError("Unsupported Linalg reduction initializer");
    node["reduction"] = sum ? "sum" : max ? "max" : "min";
    result = combiner->getOperand(combiner->getOperand(0) == acc ? 1 : 0);
  }
  for (Operation &inst : block.without_terminator()) {
    if (reduce && &inst == block.getTerminator()->getOperand(0).getDefiningOp())
      continue;
    if (auto idx = dyn_cast<linalg::IndexOp>(inst)) {
      ids[idx.getResult()] = count + body.size();
      body.push_back(Object{{"op", "linalg.index"}, {"axis", int64_t(idx.getDim())}, {"dtype", "i32"}});
      continue;
    }
    // A shared product may feed both ReLU and a raw output. Keep ReLU
    // in the VPU region in that case. Never discard an arbitrary predicate.
    if (auto cmp = dyn_cast<arith::CmpFOp>(inst)) {
      if (cmp.getResult().hasOneUse()) {
        auto sel = dyn_cast<arith::SelectOp>(*cmp.getResult().getUsers().begin());
        if (sel && isRelu(sel))
          continue;
      }
    }
    if (inst.getNumResults() != 1 || !graphLane(inst.getResult(0).getType()))
      return inst.emitError("Unsupported Linalg scalar result");
    StringRef opcode = inst.getName().getStringRef();
    auto operands = inst.getOperands();
    if (auto intrinsic = dyn_cast<ScalarMathOp>(inst))
      opcode = intrinsic.getKind();
    if (opcode == "math.roundeven")
      opcode = "math.round";
    if (auto sel = dyn_cast<arith::SelectOp>(inst); sel && isRelu(sel)) {
      opcode = "arith.maximumf";
      operands = operands.drop_front();
    }
    Object instruction{{"op", opcode}, {"dtype", dtype(inst.getResult(0).getType())}};
    if (auto cmp = dyn_cast<arith::CmpIOp>(inst))
      instruction["predicate"] = arith::stringifyCmpIPredicate(cmp.getPredicate());
    if (auto cmp = dyn_cast<arith::CmpFOp>(inst))
      instruction["predicate"] = arith::stringifyCmpFPredicate(cmp.getPredicate());
    Array args;
    for (Value v : operands) {
      if (ids.count(v))
        args.push_back(ids.lookup(v));
      else if (auto c = v.getDefiningOp<arith::ConstantFloatOp>()) {
        if (!c.value().isFinite())
          return inst.emitError("Unsupported non-finite scalar input");
        args.push_back(Object{{"constant", c.value().convertToDouble()}, {"dtype", dtype(v.getType())}});
      } else if (auto c = v.getDefiningOp<arith::ConstantIntOp>())
        args.push_back(Object{{"constant", c.value()}, {"dtype", dtype(v.getType())}});
      else
        return inst.emitError("Unsupported Linalg scalar input");
    }
    ids[inst.getResult(0)] = count + body.size();
    instruction["args"] = std::move(args);
    body.push_back(std::move(instruction));
  }
  if (!ids.count(result))
    return op.emitError("Unsupported Linalg yield");
  node["yield"] = ids.lookup(result);
  node["loads"] = std::move(loads);
  node["body"] = std::move(body);
  return success();
}

// The simulator consumes this flat ABI directly from verified MLIR SSA. No
// parallel TTIR model graph or parsing of human-readable MLIR is required.
LogicalResult exportGraph(ModuleOp module, llvm::raw_ostream &out) {
  auto fn = *module.getOps<func::FuncOp>().begin();
  llvm::DenseMap<Value, int64_t> ids;
  Array dtypes;
  for (Value arg : fn.getArguments()) {
    if (!graphTensor(arg))
      return fn.emitError("expected static inputs of a supported NPU dtype");
    ids.try_emplace(arg, ids.size());
    dtypes.push_back(dtype(element(arg)));
  }
  Array stages, outputs, views;
  // Fill initializers consumed inside a reduction, scatter or concat need
  // no separate allocation. Materialize a constant only when it escapes.
  auto ensureSource = [&](Value v) {
    if (ids.count(v))
      return true;
    auto init = splatValue(v);
    Object fill;
    if (!init || !graphTensor(v) || failed(exportFill(init, fill, "value")))
      return false;
    fill["op"] = "linalg.fill";
    fill["dtype"] = dtype(element(v));
    fill["shape"] = dimensions(shape(v));
    fill["inputs"] = Array{};
    ids.try_emplace(v, fn.getNumArguments() + stages.size());
    stages.push_back(std::move(fill));
    return true;
  };
  for (Operation &op : fn.front().without_terminator()) {
    if (isa<tensor::EmptyOp, linalg::FillOp, arith::ConstantOp>(op))
      continue;
    if (op.getNumResults() != 1 || !graphTensor(op.getResult(0)))
      return op.emitError("Unsupported Linalg result");
    if (splatValue(op.getResult(0)))
      continue;
    // Stage outputs are contiguous, including the result of a permutation.
    // Keep each reshape distinct if both a view and its source escape.
    if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op)) {
      auto src = op.getOperand(0);
      if (!ensureSource(src))
        return op.emitError("Unsupported reshape source");
      views.push_back(Object{{"source", ids.lookup(src)}, {"shape", dimensions(shape(op.getResult(0)))}});
      ids[op.getResult(0)] = -int64_t(views.size());
      continue;
    }
    Object node;
    node["op"] = op.getName().getStringRef();
    ValueRange operands = op.getOperands();
    SmallVector<Value> sources;
    if (auto mm = dyn_cast<MatmulOp>(op)) {
      node["activation"] = mm.getActivation();
    } else if (auto concat = dyn_cast<ConcatOp>(op)) {
      node["axis"] = int64_t(concat.getAxis());
      node["stack"] = concat.getStack();
      Array parts;
      for (Value v : concat.getInputs()) {
        Object part;
        if (auto init = splatValue(v)) {
          if (failed(exportFill(init, part, "fill")))
            return op.emitError("expected a finite scalar concat initializer");
          part["dtype"] = dtype(element(v));
          if (!concat.getStack())
            part["width"] = shape(v)[concat.getAxis()];
        } else {
          sources.push_back(v);
        }
        parts.push_back(std::move(part));
      }
      node["parts"] = std::move(parts);
      operands = sources;
    } else if (auto slice = dyn_cast<TensorSliceOp>(op)) {
      node["starts"] = dimensions(slice.getStarts());
      node["steps"] = dimensions(slice.getSteps());
    } else if (auto scan = dyn_cast<PrefixScanOp>(op)) {
      node["kind"] = scan.getKind();
      node["axis"] = int64_t(scan.getAxis());
      node["indices"] = scan.getIndices();
      node["reverse"] = scan.getReverse();
      node["exclusive"] = scan.getExclusive();
    } else if (auto indexed = dyn_cast<IndexedOp>(op)) {
      node["axis"] = int64_t(indexed.getAxis());
      node["kind"] = indexed.getKind();
      // Fold zeros_like / full_like into the local functional update.
      // No intermediate HBM buffer or mutation of an input is needed.
      if (indexed.getKind() == "scatter") {
        if (auto init = splatValue(indexed.getInput())) {
          if (failed(exportFill(init, node, "initial")))
            return op.emitError("expected a finite scalar scatter initializer");
          operands = operands.drop_front();
        }
      }
      if (auto attr = indexed.getFillAttr()) {
        if (auto f = dyn_cast<FloatAttr>(attr))
          node["fill"] = f.getValueAsDouble();
        else
          node["fill"] = cast<IntegerAttr>(attr).getInt();
      }
    } else if (auto order = dyn_cast<OrderOp>(op)) {
      node["axis"] = int64_t(order.getAxis());
      node["topk"] = order.getTopk();
      node["descending"] = order.getDescending();
      node["sorted"] = order.getSorted();
      node["indices"] = order.getIndices();
    } else if (auto reduction = dyn_cast<TensorReduceOp>(op)) {
      node["kind"] = reduction.getKind();
      node["axes"] = dimensions(reduction.getAxes());
      node["correction"] = int64_t(reduction.getCorrection());
    } else if (auto attention = dyn_cast<AttentionSoftmaxOp>(op)) {
      node["causal"] = attention.getCausal();
    } else if (auto trans = dyn_cast<linalg::TransposeOp>(op)) {
      node["permutation"] = dimensions(trans.getPermutation());
      operands = op.getOperands().take_front(1);
    } else if (auto generic = dyn_cast<linalg::GenericOp>(op)) {
      if (failed(exportMap(generic, node)))
        return failure();
      operands = op.getOperands().take_front(generic.getNumDpsInputs());
    } else if (isa<linalg::MatmulOp>(op)) {
      operands = op.getOperands().take_front(2);
    } else if (!isa<BatchMatmulOp, EmbeddingOp>(op)) {
      return op.emitError("Unsupported Linalg operation");
    }
    Array inputs;
    for (Value v : operands) {
      if (!ensureSource(v))
        return op.emitError("Unsupported Linalg data source");
      inputs.push_back(ids.lookup(v));
    }
    node["inputs"] = std::move(inputs);
    node["shape"] = dimensions(shape(op.getResult(0)));
    node["dtype"] = dtype(element(op.getResult(0)));
    ids.try_emplace(op.getResult(0), fn.getNumArguments() + stages.size());
    stages.push_back(std::move(node));
  }
  for (Value v : fn.front().getTerminator()->getOperands()) {
    if (!ensureSource(v))
      return fn.emitError("Unsupported Linalg output");
    outputs.push_back(ids.lookup(v));
  }
  std::string ir;
  llvm::raw_string_ostream os(ir);
  module.print(os);
  Object plan{{"ir", os.str()}, {"dtypes", std::move(dtypes)}, {"views", std::move(views)},
              {"stages", std::move(stages)}, {"outputs", std::move(outputs)}};
  out << llvm::json::Value(std::move(plan)) << "\n";
  return success();
}
} // namespace npu
