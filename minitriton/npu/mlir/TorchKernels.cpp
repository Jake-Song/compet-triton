// Select native tensor operations on typed Torch SSA before decomposition
// into general loops. No Python or FX callbacks occur in this pass.
#include "TorchKernels.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "torch-mlir/Dialect/TorchConversion/IR/TorchConversionOps.h"
#include "llvm/ADT/StringSwitch.h"
#include <cmath>

using namespace mlir;
using namespace mlir::torch::Torch;

namespace npu {
namespace TC = mlir::torch::TorchConversion;
namespace torch_kernel {
// Match the pinned TorchConversion ABI, including signed Torch integers
// which become signless MLIR integer lanes at the tensor boundary.
RankedTensorType builtinType(Value v) {
  auto type = dyn_cast<ValueTensorType>(v.getType());
  if (!type || !type.hasDtype() || !type.hasSizes() || !graphLane(type.getDtype()))
    return {};
  Type elem = type.getDtype();
  if (elem.isInteger())
    elem = IntegerType::get(v.getContext(), elem.getIntOrFloatBitWidth());
  if (llvm::any_of(type.getSizes(), [](int64_t n) { return n <= 0; }))
    return {};
  return RankedTensorType::get(type.getSizes(), elem);
}

Value builtin(OpBuilder &b, Value v) {
  return b.create<TC::ToBuiltinTensorOp>(v.getLoc(), builtinType(v), v);
}

void replace(OpBuilder &b, Value old, Value tensor) {
  Value result = b.create<TC::FromBuiltinTensorOp>(old.getLoc(), old.getType(), tensor);
  old.replaceAllUsesWith(result);
}

bool none(Value v) { return isa<mlir::torch::Torch::NoneType>(v.getType()); }

static bool axisOf(int64_t &axis, int64_t rank) {
  if (axis < 0)
    axis += rank;
  return axis >= 0 && axis < rank;
}

static LogicalResult reduce(Operation *op, StringRef name, StringRef kind) {
  auto x = op->getOperand(0);
  auto type = builtinType(x);
  if (!type)
    return op->emitError("expected a static reduction input");
  int64_t rank = type.getRank();
  SmallVector<int64_t> axes;
  bool hasDim = name.contains(".dim") || name.ends_with(".correction") ||
                name == "amax" || name == "amin" || name == "logsumexp" ||
                kind == "argmax" || kind == "argmin";
  if (hasDim && !none(op->getOperand(1))) {
    Value dim = op->getOperand(1);
    int64_t d;
    if (matchPattern(dim, m_TorchConstantInt(&d)))
      axes.push_back(d);
    else if (!matchPattern(dim, m_TorchListOfConstantInts(axes)))
      return op->emitError("expected constant reduction axes");
  }
  if (axes.empty())
    for (int64_t i = 0; i < rank; ++i)
      axes.push_back(i);
  for (auto &axis : axes)
    if (!axisOf(axis, rank))
      return op->emitError("reduction axis out of range");
  llvm::sort(axes);
  // Preserve row fusion and the specialized VLIW lowering for conventional
  // last-axis arithmetic (including mean's sum and division).
  if (axes.size() == 1 && axes.front() == rank - 1 &&
      (name == "sum.dim_IntList" || name == "amax" || name == "amin") &&
      !type.getElementType().isInteger(1))
    return success();
  int64_t correction = 0;
  if (kind == "var" || kind == "std") {
    Value arg = op->getOperand(hasDim ? 2 : 1);
    bool unbiased;
    if (none(arg))
      correction = 1;
    else if (matchPattern(arg, m_TorchConstantBool(&unbiased)))
      correction = unbiased;
    else if (!matchPattern(arg, m_TorchConstantInt(&correction)) || correction < 0)
      return op->emitError("expected a nonnegative integer correction");
  }
  OpBuilder b(op);
  Value input = builtin(b, x);
  for (auto [i, result] : llvm::enumerate(op->getResults())) {
    if (result.use_empty())
      continue;
    auto out = builtinType(result);
    if (!out)
      return op->emitError("unsupported reduction result type");
    StringRef operation = i ? (kind == "max" ? "argmax" : "argmin") : kind;
    auto value = b.create<TensorReduceOp>(op->getLoc(), out, input, b.getStringAttr(operation),
                                    b.getDenseI64ArrayAttr(axes), b.getI64IntegerAttr(correction));
    replace(b, result, value);
  }
  op->erase();
  return success();
}

static LogicalResult order(Operation *op, StringRef name) {
  Value x = op->getOperand(0);
  auto type = builtinType(x);
  bool topk = name == "topk", stable = name.ends_with(".stable");
  unsigned dim = topk || stable ? 2 : 1;
  int64_t axis, k = 0;
  bool descending, sorted = true;
  if (!type || !matchPattern(op->getOperand(dim), m_TorchConstantInt(&axis)) ||
      !axisOf(axis, type.getRank()) ||
      !matchPattern(op->getOperand(dim + 1), m_TorchConstantBool(&descending)))
    return op->emitError("expected a static sort axis and direction");
  if (topk && (!matchPattern(op->getOperand(1), m_TorchConstantInt(&k)) ||
               k < 1 || k > type.getDimSize(axis) ||
               !matchPattern(op->getOperand(4), m_TorchConstantBool(&sorted))))
    return op->emitError("expected a positive topk count within the selected axis");
  OpBuilder b(op);
  Value input = builtin(b, x);
  for (auto [i, result] : llvm::enumerate(op->getResults())) {
    if (result.use_empty())
      continue;
    auto out = builtinType(result);
    if (!out || out.getRank() != type.getRank() || (topk && out.getDimSize(axis) != k))
      return op->emitError("unexpected sort result shape");
    bool indices = i == 1 || name.starts_with("argsort");
    auto value = b.create<OrderOp>(op->getLoc(), out, input, axis, topk, descending, sorted, indices);
    replace(b, result, value);
  }
  op->erase();
  return success();
}

static LogicalResult indexed(Operation *op, StringRef name) {
  Value x = op->getOperand(0), ids = op->getOperand(2), out = op->getResult(0);
  auto type = builtinType(x);
  int64_t axis;
  if (!type || !builtinType(ids) || !builtinType(out) ||
      !matchPattern(op->getOperand(1), m_TorchConstantInt(&axis)) ||
      !axisOf(axis, type.getRank()))
    return op->emitError("expected static tensors and axis for indexed access");
  OpBuilder b(op);
  Value updates;
  Attribute fill;
  if (name == "scatter.src") {
    Value src = op->getOperand(3);
    if (!builtinType(src))
      return op->emitError("expected static scatter source");
    updates = builtin(b, src);
  } else if (name == "scatter.value") {
    Value scalar = op->getOperand(3);
    if (auto cast = scalar.getDefiningOp<AtenIntBoolOp>())
      scalar = cast->getOperand(0);
    double f;
    int64_t i;
    bool flag;
    if (matchPattern(scalar, m_TorchConstantFloat(&f)) && std::isfinite(f))
      fill = b.getF64FloatAttr(f);
    else if (matchPattern(scalar, m_TorchConstantInt(&i)))
      fill = b.getI64IntegerAttr(i);
    else if (matchPattern(scalar, m_TorchConstantBool(&flag)))
      fill = b.getI64IntegerAttr(flag);
    else
      return op->emitError("expected a finite constant scatter value");
  }
  auto value = b.create<IndexedOp>(op->getLoc(), builtinType(out), builtin(b, x), builtin(b, ids),
                                   updates, b.getStringAttr(name.split('.').first),
                                   b.getI64IntegerAttr(axis), fill);
  replace(b, out, value);
  op->erase();
  return success();
}

static bool flipsAxis(AtenFlipOp flip, int64_t axis, int64_t rank) {
  SmallVector<int64_t> dims;
  return flip && matchPattern(flip->getOperand(1), m_TorchListOfConstantInts(dims)) &&
         dims.size() == 1 && axisOf(dims[0], rank) && dims[0] == axis;
}

static LogicalResult prefixScan(Operation *op, StringRef kind) {
  Value x = op->getOperand(0), values = op->getResult(0);
  auto type = builtinType(x);
  int64_t axis;
  if (!type || !matchPattern(op->getOperand(1), m_TorchConstantInt(&axis)) ||
      !axisOf(axis, type.getRank()))
    return op->emitError("expected a constant scan axis and static input");

  // A reversed value scan needs no additional buffers for the two flips.
  // Indices returned by cummax/min refer to positions in the flipped input.
  auto before = x.getDefiningOp<AtenFlipOp>();
  auto after = values.hasOneUse() ? dyn_cast<AtenFlipOp>(*values.user_begin()) : AtenFlipOp();
  bool reverse = flipsAxis(before, axis, type.getRank()) && flipsAxis(after, axis, type.getRank()) &&
                 (op->getNumResults() == 1 || op->getResult(1).use_empty());
  OpBuilder b(op);
  Value input = builtin(b, reverse ? before->getOperand(0) : x);
  for (auto [i, result] : llvm::enumerate(op->getResults())) {
    if (result.use_empty())
      continue;
    Value dest = reverse ? after->getResult(0) : result;
    auto out = builtinType(dest);
    if (!out)
      return op->emitError("expected a static scan result");
    auto value = b.create<PrefixScanOp>(op->getLoc(), out, input, kind, axis, i == 1, reverse, false);
    replace(b, dest, value);
  }
  if (reverse)
    after.erase();
  op->erase();
  if (reverse && before->use_empty())
    before.erase();
  return success();
}

static LogicalResult concatenate(Operation *op, bool stack) {
  auto list = op->getOperand(0).getDefiningOp<PrimListConstructOp>();
  Value result = op->getResult(0);
  auto out = builtinType(result);
  int64_t axis;
  if (!list || !out || !matchPattern(op->getOperand(1), m_TorchConstantInt(&axis)) ||
      !axisOf(axis, out.getRank()))
    return op->emitError("expected a static tensor list and concatenation axis");
  OpBuilder b(op);
  SmallVector<Value> inputs;
  for (Value v : list->getOperands()) {
    if (!builtinType(v))
      return op->emitError("expected a static concatenation input");
    inputs.push_back(builtin(b, v));
  }
  replace(b, result, b.create<ConcatOp>(op->getLoc(), out, inputs, axis, stack));
  op->erase();
  return success();
}

static LogicalResult sliceTensor(Operation *op) {
  Value x = op->getOperand(0), result = op->getResult(0);
  auto type = builtinType(x), out = builtinType(result);
  if (!type || !out)
    return op->emitError("expected a nonempty static slice");
  int64_t rank = type.getRank();
  SmallVector<int64_t> starts(rank, 0), steps(rank, 1);
  if (isa<AtenFlipOp>(op)) {
    SmallVector<int64_t> axes;
    if (!matchPattern(op->getOperand(1), m_TorchListOfConstantInts(axes)))
      return op->emitError("expected constant flip axes");
    for (auto axis : axes) {
      if (!axisOf(axis, rank) || steps[axis] < 0)
        return op->emitError("invalid or repeated flip axis");
      starts[axis] = type.getDimSize(axis) - 1;
      steps[axis] = -1;
    }
  } else {
    int64_t axis, start = 0, step = 1;
    if (!matchPattern(op->getOperand(1), m_TorchConstantInt(&axis)) || !axisOf(axis, rank) ||
        (!none(op->getOperand(2)) && !matchPattern(op->getOperand(2), m_TorchConstantInt(&start))))
      return op->emitError("expected constant slice axis and start");
    int64_t width = type.getDimSize(axis);
    if (start < 0)
      start += width;
    if (isa<AtenSliceTensorOp>(op)) {
      start = std::max(start, int64_t(0));
      if (!matchPattern(op->getOperand(4), m_TorchConstantInt(&step)) || step <= 0)
        return op->emitError("expected a positive static slice step");
      if (out.getDimSize(axis) == 1)
        step = 1;
    } else if (isa<AtenSelectIntOp>(op)) {
      step = 0;
    }
    starts[axis] = start;
    steps[axis] = step;
  }
  OpBuilder b(op);
  replace(b, result, b.create<TensorSliceOp>(op->getLoc(), out, builtin(b, x), starts, steps));
  op->erase();
  return success();
}

static LogicalResult unpackSlices(PrimListUnpackOp unpack) {
  Operation *op = unpack->getOperand(0).getDefiningOp();
  if (!op || !isa<AtenSplitTensorOp, AtenSplitWithSizesOp, AtenUnbindIntOp,
                  AtenChunkOp, AtenTensorSplitSectionsOp>(op))
    return success();
  Value x = op->getOperand(0);
  auto type = builtinType(x);
  bool drop = isa<AtenUnbindIntOp>(op);
  int64_t axis;
  if (!type || !matchPattern(op->getOperand(drop ? 1 : 2), m_TorchConstantInt(&axis)) ||
      !axisOf(axis, type.getRank()))
    return op->emitError("expected a constant split axis and static tensor");
  OpBuilder b(unpack);
  Value input = builtin(b, x);
  SmallVector<int64_t> starts(type.getRank(), 0), steps(type.getRank(), 1);
  steps[axis] = drop ? 0 : 1;
  // ListUnpack has exact result extents, including uneven chunks. Count
  // unused pieces in the offset without reading them into a separate buffer.
  for (Value result : unpack->getResults()) {
    auto out = builtinType(result);
    if (!out || out.getRank() + drop != type.getRank())
      return unpack.emitError("expected nonempty split results");
    int64_t count = drop ? 1 : out.getDimSize(axis);
    if (count > type.getDimSize(axis) - starts[axis])
      return unpack.emitError("split results exceed the input");
    if (!result.use_empty())
      replace(b, result, b.create<TensorSliceOp>(op->getLoc(), out, input, starts, steps));
    starts[axis] += count;
  }
  if (starts[axis] != type.getDimSize(axis))
    return unpack.emitError("split results must cover the input");
  unpack.erase();
  if (op->use_empty())
    op->erase();
  return success();
}

static LogicalResult selectKernel(Operation *op) {
  if (auto unpack = dyn_cast<PrimListUnpackOp>(op))
    return unpackSlices(unpack);
  StringRef name = op->getName().getStringRef();
  // Operators newer than this Torch-MLIR snapshot use torch.operator with
  // their qualified name in an attribute (for example aten.any.dims).
  if (auto external = dyn_cast<OperatorOp>(op))
    name = external.getName();
  if (!name.consume_front("torch.aten."))
    return success();
  if (name == "cat" || name == "stack")
    return concatenate(op, name == "stack");
  if (name == "slice.Tensor" || name == "narrow" || name == "select.int")
    return sliceTensor(op);
  if (name == "cumsum" || name == "cumprod" || name == "cummax" || name == "cummin")
    return prefixScan(op, name.drop_front(3));
  if (name == "gather" || name == "scatter.src" || name == "scatter.value" || name == "index_select")
    return indexed(op, name);
  if (name == "topk" || name == "sort" || name == "argsort" ||
      name == "sort.stable" || name == "argsort.stable")
    return order(op, name);
  auto kind = llvm::StringSwitch<StringRef>(name)
      .Cases("sum", "sum.dim_IntList", "sum")
      .Cases("prod", "prod.dim_int", "prod")
      .Cases("max", "max.dim", "amax", "max")
      .Cases("min", "min.dim", "amin", "min")
      .Cases("argmin", "argmax", "logsumexp", name)
      .Cases("all", "all.dim", "all.dims", "all")
      .Cases("any", "any.dim", "any.dims", "any")
      .Cases("var", "var.dim", "var.correction", "var")
      .Cases("std", "std.dim", "std.correction", "std")
      .Default("");
  if (!kind.empty())
    return reduce(op, name, kind);
  return selectMath(op, name);
}
} // namespace torch_kernel

LogicalResult selectTorchKernels(ModuleOp module) {
  module.getContext()->getOrLoadDialect<TC::TorchConversionDialect>();
  // A scan may consume neighboring flip operations as well as its own root.
  SmallVector<Operation *> roots;
  module.walk([&](Operation *op) {
    if (!isa<AtenFlipOp>(op) && op->getName().getDialectNamespace() == "torch")
      roots.push_back(op);
  });
  for (Operation *root : roots)
    if (failed(torch_kernel::selectKernel(root)))
      return failure();
  // Keep potential reversed scans intact until all scan roots have run.
  auto flips = module.walk([](AtenFlipOp flip) -> WalkResult {
    return failed(torch_kernel::sliceTensor(flip)) ? WalkResult::interrupt() : WalkResult::advance();
  });
  return failure(flips.wasInterrupted());
}
} // namespace npu
