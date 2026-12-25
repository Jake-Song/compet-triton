// Legalize imported Torch operations on the MLIR module, keeping FX immutable.
#include "NPU.h"
#include "NPUPass.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "torch-mlir-dialects/Dialect/TMTensor/IR/TMTensorOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include <cmath>
#include <limits>

using namespace mlir;
using namespace mlir::torch::Torch;

namespace npu {
namespace Torch = mlir::torch::Torch;

static BaseTensorType tensorType(Value v) { return cast<BaseTensorType>(v.getType()); }

static bool none(Value v) { return isa<Torch::NoneType>(v.getType()); }

static bool cpu(Value device) {
  std::string name;
  return none(device) || (matchPattern(device, m_TorchConstantDevice(name)) && name == "cpu");
}

static bool zeroOrNone(Value value) {
  int64_t n;
  return none(value) || (matchPattern(value, m_TorchConstantInt(&n)) && n == 0);
}

// Tensor.to() inserts a metadata guard that the pinned backend pipeline
// cannot legalize safely. Discharge only predicates proven by the static
// tensor type and the contiguous, strided CPU ABI. A stride assertion on
// an intermediate view cannot be proven from its value type.
static LogicalResult checkMetadata(Aten_AssertTensorMetadataOp op) {
  auto type = tensorType(op.getA());
  int64_t dtype;
  SmallVector<int64_t> size;
  if (!type.hasDtype() || !graphLane(type.getDtype()) ||
      (!none(op.getSize()) && (!type.hasSizes() || !matchPattern(op.getSize(), m_TorchListOfConstantInts(size)) ||
                               ArrayRef<int64_t>(size) != type.getSizes())) ||
      !none(op.getStride()) || !cpu(op.getDevice()) || !zeroOrNone(op.getLayout()) ||
      (!none(op.getDtype()) && (!matchPattern(op.getDtype(), m_TorchConstantInt(&dtype)) ||
                                dtype != int64_t(getScalarTypeForType(type.getDtype())))))
    return op.emitError("cannot prove tensor metadata assertion for the static CPU input");
  op.erase();
  return success();
}

static Value convert(OpBuilder &b, Location loc, Value value, Type dtype) {
  auto type = tensorType(value);
  if (type.getDtype() == dtype)
    return value;
  auto target = type.getWithSizesAndDtype(type.getSizes(), dtype);
  Value id = b.create<ConstantIntOp>(loc, b.getI64IntegerAttr(int64_t(getScalarTypeForType(dtype))));
  Value off = b.create<ConstantBoolOp>(loc, false);
  return b.create<AtenToDtypeOp>(loc, target, value, id, off, off, b.create<ConstantNoneOp>(loc));
}

static Type shaped(Value x, ArrayRef<int64_t> shape) {
  auto type = tensorType(x);
  return type.getWithSizesAndDtype(shape, type.getOptionalDtype());
}

static Value integers(OpBuilder &b, Location loc, ArrayRef<int64_t> dims) {
  SmallVector<Value> values;
  for (int64_t d : dims)
    values.push_back(b.create<ConstantIntOp>(loc, b.getI64IntegerAttr(d)));
  return b.create<PrimListConstructOp>(loc, Torch::ListType::get(Torch::IntType::get(b.getContext())), values);
}

static Value reshape(OpBuilder &b, Location loc, Value x, ArrayRef<int64_t> dims) {
  if (tensorType(x).getSizes() == dims)
    return x;
  return b.create<AtenViewOp>(loc, shaped(x, dims), x, integers(b, loc, dims));
}

static Value broadcast(OpBuilder &b, Location loc, Value x, ArrayRef<int64_t> dims) {
  if (tensorType(x).getSizes() == dims)
    return x;
  if (ShapedType::getNumElements(tensorType(x).getSizes()) == ShapedType::getNumElements(dims))
    return reshape(b, loc, x, dims);
  return b.create<AtenBroadcastToOp>(loc, shaped(x, dims), x, integers(b, loc, dims));
}

static LogicalResult broadcastList(PrimListUnpackOp unpack) {
  auto op = unpack->getOperand(0).getDefiningOp<OperatorOp>();
  if (!op || op.getName() != "torch.aten.broadcast_tensors")
    return success();
  auto list = op->getOperand(0).getDefiningOp<PrimListConstructOp>();
  if (!list || list->getNumOperands() != unpack->getNumResults())
    return unpack.emitError("expected one broadcast result per tensor");
  OpBuilder b(unpack);
  for (auto [x, result] : llvm::zip(list->getOperands(), unpack->getResults())) {
    if (!tensorType(x).hasSizes() || !tensorType(result).hasSizes())
      return unpack.emitError("expected static broadcast shapes");
    if (!result.use_empty())
      result.replaceAllUsesWith(broadcast(b, unpack.getLoc(), x, tensorType(result).getSizes()));
  }
  unpack.erase();
  if (op->use_empty())
    op.erase();
  return success();
}

static LogicalResult rmsNorm(OperatorOp op) {
  if (op->getNumOperands() != 4 || op->getNumResults() != 1)
    return op.emitError("expected rms_norm(input, normalized_shape, weight, eps)");
  Value x = op->getOperand(0), weight = op->getOperand(2), eps = op->getOperand(3);
  SmallVector<int64_t> normalized;
  if (!tensorType(x).hasSizes() || !matchPattern(op->getOperand(1), m_TorchListOfConstantInts(normalized)) ||
      normalized.empty())
    return op.emitError("expected a static RMSNorm shape");
  auto dims = tensorType(x).getSizes();
  if (normalized.size() > dims.size() || dims.take_back(normalized.size()) != ArrayRef<int64_t>(normalized))
    return op.emitError("RMSNorm shape must match the trailing input dimensions");
  OpBuilder b(op);
  auto loc = op.getLoc();
  x = convert(b, loc, x, b.getF32Type());
  Value none = b.create<ConstantNoneOp>(loc);
  if (isa<Torch::NoneType>(eps.getType()))
    eps = b.create<ConstantFloatOp>(loc, b.getF64FloatAttr(std::numeric_limits<float>::epsilon()));
  // Flatten just the normalized suffix. This keeps mean a last-axis
  // reduction even for modules such as nn.RMSNorm((heads, head_dim)).
  SmallVector<int64_t> row(dims.drop_back(normalized.size()));
  row.push_back(ShapedType::getNumElements(normalized));
  x = reshape(b, loc, x, row);
  auto square = b.create<AtenMulTensorOp>(loc, x.getType(), x, x);
  row.back() = 1;
  Type reduced = shaped(x, row);
  Value keep = b.create<ConstantBoolOp>(loc, true);
  Value mean = b.create<AtenMeanDimOp>(loc, reduced, square, integers(b, loc, {-1}), keep, none);
  Value one = b.create<ConstantIntOp>(loc, b.getI64IntegerAttr(1));
  Value shifted = b.create<AtenAddScalarOp>(loc, reduced, mean, eps, one);
  Value inv = b.create<AtenRsqrtOp>(loc, reduced, shifted);
  Value result = b.create<AtenMulTensorOp>(loc, x.getType(), x, inv);
  result = reshape(b, loc, result, dims);
  if (!isa<Torch::NoneType>(weight.getType())) {
    weight = convert(b, loc, weight, b.getF32Type());
    result = b.create<AtenMulTensorOp>(loc, result.getType(), result, weight);
  }
  result = convert(b, loc, result, tensorType(op->getResult(0)).getDtype());
  op->getResult(0).replaceAllUsesWith(result);
  op.erase();
  return success();
}

// The pinned TMTensor conversion requires equal batch axes, rank >= 3,
// unit scaling and a mask with the same rank as Q. Normalize those aspects
// in Torch IR before the stock backend pipeline runs.
static LogicalResult attention(AtenScaledDotProductAttentionOp op) {
  double dropout, scale;
  bool causal, gqa;
  if (!matchPattern(op.getDropoutP(), m_TorchConstantFloat(&dropout)) || dropout != 0.0)
    return op.emitError("MiniNPU attention requires dropout_p=0 for inference");
  if (!matchPattern(op.getIsCausal(), m_TorchConstantBool(&causal)) ||
      !matchPattern(op.getEnableGqa(), m_TorchConstantBool(&gqa)))
    return op.emitError("expected static attention options");
  Value q = op.getQuery(), k = op.getKey(), v = op.getValue(), mask = op.getAttnMask();
  if (!isa<Torch::NoneType>(mask.getType()) && causal)
    return op.emitError("causal attention cannot also specify an explicit mask");
  for (Value x : {q, k, v, Value(op->getResult(0))}) {
    auto ty = tensorType(x);
    if (!ty.hasSizes() || ty.getSizes().size() < 2 || ty.getSizes().size() > 4 ||
        llvm::any_of(ty.getSizes(), [](int64_t n) { return n <= 0; }))
      return op.emitError("expected static rank 2 to 4 attention tensors");
  }
  auto original = tensorType(op->getResult(0)).getSizes();
  SmallVector<int64_t> output(original);
  if (output.size() == 2)
    output.insert(output.begin(), 1);
  auto rank = output.size();
  auto qDims = tensorType(q).getSizes(), kDims = tensorType(k).getSizes();
  if (isa<Torch::NoneType>(op.getScale().getType()))
    scale = 1.0 / std::sqrt(double(qDims.back()));
  else if (!matchPattern(op.getScale(), m_TorchConstantFloat(&scale)) || !std::isfinite(scale))
    return op.emitError("expected a finite attention scale");
  OpBuilder b(op);
  auto loc = op.getLoc();
  auto expand = [&](Value x, bool kv) -> Value {
    auto dims = tensorType(x).getSizes();
    SmallVector<int64_t> target(output.begin(), output.end() - 2);
    target.append(dims.end() - 2, dims.end());
    if (kv && gqa && dims.size() >= 3) {
      int64_t heads = dims[dims.size() - 3], groups = target[rank - 3] / heads;
      if (target[rank - 3] % heads != 0)
        return {};
      if (groups > 1 && heads != 1) {
        // Split the head axis into KV head and query group. A batch
        // broadcast then repeats each KV head in consecutive positions.
        auto batches = ShapedType::getNumElements(dims.drop_back(2));
        SmallVector<int64_t> split{batches, 1, dims[dims.size() - 2], dims.back()};
        x = reshape(b, loc, x, split);
        split[1] = groups;
        x = broadcast(b, loc, x, split);
        SmallVector<int64_t> repeated(dims);
        repeated[dims.size() - 3] *= groups;
        x = reshape(b, loc, x, repeated);
      }
    }
    return broadcast(b, loc, x, target);
  };
  q = expand(q, false);
  k = expand(k, true);
  v = expand(v, true);
  if (!k || !v)
    return op.emitError("query heads must be divisible by key and value heads");
  q = convert(b, loc, q, b.getF32Type());
  k = convert(b, loc, k, b.getF32Type());
  v = convert(b, loc, v, b.getF32Type());
  if (scale != 1.0) {
    Value factor = b.create<ConstantFloatOp>(loc, b.getF64FloatAttr(scale));
    q = b.create<AtenMulScalarOp>(loc, q.getType(), q, factor);
  }
  if (!isa<Torch::NoneType>(mask.getType())) {
    if (!tensorType(mask).getDtype().isInteger(1))
      mask = convert(b, loc, mask, b.getF32Type());
    auto dims = output;
    dims.back() = kDims[kDims.size() - 2];
    mask = broadcast(b, loc, mask, dims);
  }
  Value unit = b.create<ConstantFloatOp>(loc, b.getF64FloatAttr(1.0));
  Value disabled = b.create<ConstantBoolOp>(loc, false);
  Value result = b.create<AtenScaledDotProductAttentionOp>(
      loc, shaped(q, output), q, k, v, mask, op.getDropoutP(), op.getIsCausal(), unit, disabled);
  result = reshape(b, loc, result, original);
  result = convert(b, loc, result, tensorType(op->getResult(0)).getDtype());
  op->getResult(0).replaceAllUsesWith(result);
  op.erase();
  return success();
}

// Torch-MLIR decomposes these operators into multiple scalar regions.
// Keep intermediate products, sums and divisions in FP32. Rounding a
// partial sum to FP16 can overflow even though its mean is representable.
static void promoteMath(Operation *op) {
  auto result = tensorType(op->getResult(0));
  if (!result.hasDtype() || !result.hasSizes() ||
      !(result.getDtype().isF16() || result.getDtype().isBF16()))
    return;
  OpBuilder b(op);
  auto loc = op->getLoc();
  auto input = convert(b, loc, op->getOperand(0), b.getF32Type());
  auto *wide = b.clone(*op);
  wide->setOperand(0, input);
  if (isa<AtenLayerNormOp>(op)) {
    OpBuilder before(wide);
    for (unsigned i : {2, 3}) {
      Value param = op->getOperand(i);
      if (!none(param))
        wide->setOperand(i, convert(before, loc, param, b.getF32Type()));
    }
  } else if (!isa<AtenSiluOp>(op) && !none(op->getOperands().back())) {
    OpBuilder before(wide);
    wide->setOperand(op->getNumOperands() - 1, before.create<ConstantNoneOp>(loc));
  }
  wide->getResult(0).setType(result.getWithSizesAndDtype(result.getSizes(), b.getF32Type()));
  auto value = convert(b, loc, wide->getResult(0), result.getDtype());
  op->getResult(0).replaceAllUsesWith(value);
  op->erase();
}

// The Python operators and torch.bitwise_* have distinct Torch IR names.
// Canonicalize the former before the stock Linalg conversion.
template <typename T>
static void bitwise(Operation *op) {
  auto result = OpBuilder(op).create<T>(op->getLoc(), op->getResult(0).getType(),
                                        op->getOperand(0), op->getOperand(1));
  op->getResult(0).replaceAllUsesWith(result->getResult(0));
  op->erase();
}

LogicalResult prepareTorch(ModuleOp module) {
  auto result = module.walk([](Operation *op) -> WalkResult {
    if (auto unpack = dyn_cast<PrimListUnpackOp>(op))
      return failed(broadcastList(unpack)) ? WalkResult::interrupt() : WalkResult::advance();
    if (auto check = dyn_cast<Aten_AssertTensorMetadataOp>(op))
      return failed(checkMetadata(check)) ? WalkResult::interrupt() : WalkResult::advance();
    if (isa<AtenToDeviceOp, AtenToDtypeLayoutOp, AtenToDtypeOp>(op)) {
      auto device = dyn_cast<AtenToDeviceOp>(op);
      auto layout = dyn_cast<AtenToDtypeLayoutOp>(op);
      auto result = tensorType(op->getResult(0));
      if (!result.hasDtype() || !graphLane(result.getDtype())) {
        op->emitError("unsupported NPU conversion dtype");
        return WalkResult::interrupt();
      }
      if ((device && !cpu(device.getDevice())) ||
          (layout && (!cpu(layout.getDevice()) || !zeroOrNone(layout.getLayout()) || !none(layout.getPinMemory()))) ||
          !zeroOrNone(op->getOperands().back())) {
        op->emitError("only contiguous strided CPU dtype conversions are supported");
        return WalkResult::interrupt();
      }
      if (device || layout) {
        OpBuilder b(op);
        Value replacement = convert(b, op->getLoc(), op->getOperand(0), result.getDtype());
        op->getResult(0).replaceAllUsesWith(replacement);
        op->erase();
      }
      return WalkResult::advance();
    }
    if (isa<AtenSiluOp, AtenMeanOp, AtenMeanDimOp, AtenSoftmaxIntOp,
            AtenLogSoftmaxIntOp, AtenLayerNormOp>(op)) {
      promoteMath(op);
      return WalkResult::advance();
    }
    if (auto external = dyn_cast<OperatorOp>(op)) {
      if (external.getName() == "torch.aten.rms_norm")
        return failed(rmsNorm(external)) ? WalkResult::interrupt() : WalkResult::advance();
      if (external.getName() == "torch.aten.__xor__.Tensor" &&
          op->getNumOperands() == 2 && op->getNumResults() == 1)
        bitwise<AtenBitwiseXorTensorOp>(op);
      return WalkResult::advance();
    }
    if (auto sdpa = dyn_cast<AtenScaledDotProductAttentionOp>(op))
      return failed(attention(sdpa)) ? WalkResult::interrupt() : WalkResult::advance();
    if (isa<Aten__And__TensorOp>(op))
      bitwise<AtenBitwiseAndTensorOp>(op);
    else if (isa<Aten__Or__TensorOp>(op))
      bitwise<AtenBitwiseOrTensorOp>(op);
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();

  // Torch-MLIR lowers two rank-3 operands straight to strict batch_matmul.
  // Squeeze a broadcast-only batch axis so matmul can infer the other batch.
  module.walk([](AtenMatmulOp op) {
    auto a = cast<BaseTensorType>(op->getOperand(0).getType());
    auto b = cast<BaseTensorType>(op->getOperand(1).getType());
    if (!a.hasSizes() || !b.hasSizes() || a.getSizes().size() != 3 ||
        b.getSizes().size() != 3 || a.getSizes()[0] == b.getSizes()[0])
      return;
    unsigned index = a.getSizes()[0] == 1 ? 0 : 1;
    auto src = index ? b : a;
    if (src.getSizes()[0] != 1)
      return;
    OpBuilder builder(op);
    auto type = src.getWithSizesAndDtype(src.getSizes().drop_front(), src.getOptionalDtype());
    Value dim = builder.create<ConstantIntOp>(op.getLoc(), builder.getI64IntegerAttr(0));
    Value squeezed = builder.create<AtenSqueezeDimOp>(op.getLoc(), type, op->getOperand(index), dim);
    op->setOperand(index, squeezed);
  });
  return success();
}

// Match the precise upper-left mask emitted by TorchToTMTensor. Its two
// linalg.index operations can be regenerated from the tile PID and lanes.
static bool causalMask(Value mask) {
  if (auto collapse = mask.getDefiningOp<tensor::CollapseShapeOp>())
    mask = collapse.getSrc();
  auto op = mask.getDefiningOp<linalg::GenericOp>();
  if (!op || op.getNumDpsInputs() || op.getNumDpsInits() != 1 ||
      op.getNumReductionLoops() || !op.getIndexingMapsArray().back().isIdentity())
    return false;
  auto &block = op.getRegion().front();
  auto select = block.getTerminator()->getOperand(0).getDefiningOp<arith::SelectOp>();
  if (!select)
    return false;
  auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
  auto yes = select.getTrueValue().getDefiningOp<arith::ConstantFloatOp>();
  auto no = select.getFalseValue().getDefiningOp<arith::ConstantFloatOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::sge || !yes || !no ||
      !yes.value().isZero() || !no.value().isInfinity() || !no.value().isNegative())
    return false;
  auto i = cmp.getLhs().getDefiningOp<linalg::IndexOp>();
  auto j = cmp.getRhs().getDefiningOp<linalg::IndexOp>();
  return i && j && i.getDim() + 2 == op.getNumLoops() && j.getDim() + 1 == op.getNumLoops();
}

LogicalResult lowerAttention(ModuleOp module) {
  auto status = module.walk([](torch::TMTensor::AttentionOp op) -> WalkResult {
    OpBuilder b(op);
    auto loc = op.getLoc();
    Value q = op.getQuery(), k = op.getKey(), v = op.getValue();
    Value mask = op.getAttnMask().value_or(Value{});
    if (!validShape(q) || !validShape(k) || !validShape(v) ||
        shape(q).size() != 3 || shape(k).size() != 3 || shape(v).size() != 3) {
      op.emitError("expected static batched FP32 attention");
      return WalkResult::interrupt();
    }
    bool causal = mask && causalMask(mask);
    auto ks = shape(k), qs = shape(q);
    Value init = b.create<tensor::EmptyOp>(loc, ArrayRef<int64_t>{ks[0], ks[2], ks[1]}, b.getF32Type());
    Value kt = b.create<linalg::TransposeOp>(loc, k, init, ArrayRef<int64_t>{0, 2, 1})->getResult(0);
    auto type = RankedTensorType::get({qs[0], qs[1], ks[1]}, b.getF32Type());
    Value scores = b.create<BatchMatmulOp>(loc, type, q, kt);
    Value weights = b.create<AttentionSoftmaxOp>(loc, type, scores, causal ? Value{} : mask, causal);
    Value out = b.create<BatchMatmulOp>(loc, op->getResult(0).getType(), weights, v);
    op->getResult(0).replaceAllUsesWith(out);
    op.erase();
    return WalkResult::advance();
  });
  return failure(status.wasInterrupted());
}
} // namespace npu
