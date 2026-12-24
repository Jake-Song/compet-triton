// Legalize imported Torch operations on the MLIR module, keeping FX immutable.
#include "NPU.h"
#include "NPUPass.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "torch-mlir-dialects/Dialect/TMTensor/IR/TMTensorOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include <cmath>
#include <limits>

using namespace mlir;
using namespace mlir::torch::Torch;

namespace npu {
namespace Torch = mlir::torch::Torch;

static BaseTensorType tensorType(Value v) { return cast<BaseTensorType>(v.getType()); }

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
  if (!isa<Torch::NoneType>(weight.getType()))
    result = b.create<AtenMulTensorOp>(loc, op->getResult(0).getType(), result, weight);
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
  if (scale != 1.0) {
    Value factor = b.create<ConstantFloatOp>(loc, b.getF64FloatAttr(scale));
    q = b.create<AtenMulScalarOp>(loc, q.getType(), q, factor);
  }
  if (!isa<Torch::NoneType>(mask.getType())) {
    auto dims = output;
    dims.back() = kDims[kDims.size() - 2];
    mask = broadcast(b, loc, mask, dims);
  }
  Value unit = b.create<ConstantFloatOp>(loc, b.getF64FloatAttr(1.0));
  Value disabled = b.create<ConstantBoolOp>(loc, false);
  Value result = b.create<AtenScaledDotProductAttentionOp>(
      loc, shaped(op->getResult(0), output), q, k, v, mask, op.getDropoutP(), op.getIsCausal(), unit, disabled);
  result = reshape(b, loc, result, original);
  op->getResult(0).replaceAllUsesWith(result);
  op.erase();
  return success();
}

LogicalResult prepareTorch(ModuleOp module) {
  auto result = module.walk([](Operation *op) -> WalkResult {
    if (auto rms = dyn_cast<OperatorOp>(op); rms && rms.getName() == "torch.aten.rms_norm")
      return failed(rmsNorm(rms)) ? WalkResult::interrupt() : WalkResult::advance();
    if (auto sdpa = dyn_cast<AtenScaledDotProductAttentionOp>(op))
      return failed(attention(sdpa)) ? WalkResult::interrupt() : WalkResult::advance();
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
