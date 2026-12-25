// Keep scalar math inside parallel Linalg maps. This lets the existing
// fusion pass combine activations, masks and their surrounding arithmetic.
#include "TorchKernels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/StringSwitch.h"
#include <cmath>
#include <optional>

using namespace mlir;
using namespace mlir::torch::Torch;

namespace npu::torch_kernel {
namespace {
using Predicate = arith::CmpFPredicate;

static bool scalar(Value v, double &value) {
  int64_t i;
  if (matchPattern(v, m_TorchConstantInt(&i)))
    value = double(i);
  else if (!matchPattern(v, m_TorchConstantFloat(&value)))
    return false;
  return std::isfinite(float(value));
}

struct Function {
  StringRef name;
  std::optional<Predicate> compare;
  std::optional<double> lower, upper;
  double rhs = 0, beta = 1, threshold = 20;
  bool tanh = false;

  LogicalResult configure(Operation *op) {
    if (name == "gelu") {
      std::string mode;
      if (!matchPattern(op->getOperand(1), m_TorchConstantStr(mode)) ||
          (mode != "none" && mode != "tanh"))
        return op->emitError("expected GELU approximation none or tanh");
      tanh = mode == "tanh";
    } else if (name == "softplus") {
      if (!scalar(op->getOperand(1), beta) || !scalar(op->getOperand(2), threshold) || float(beta) <= 0)
        return op->emitError("expected finite softplus parameters and positive beta");
    } else if (name.starts_with("clamp") || name == "clip") {
      double v;
      if (name != "clamp_max" && !none(op->getOperand(1))) {
        if (!scalar(op->getOperand(1), v))
          return op->emitError("expected a finite clamp minimum");
        lower = v;
      }
      if (name != "clamp_min" && !none(op->getOperands().back())) {
        if (!scalar(op->getOperands().back(), v))
          return op->emitError("expected a finite clamp maximum");
        upper = v;
      }
      if (!lower && !upper)
        return op->emitError("expected at least one clamp bound");
    } else if ((compare || name == "fmod.Scalar") && !scalar(op->getOperand(1), rhs)) {
      return op->emitError("expected a finite scalar operand");
    }
    return success();
  }

  Value apply(OpBuilder &b, Location loc, Value x) const {
    auto f32 = b.getF32Type();
    auto c = [&](double n) -> Value { return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(n)); };
    auto add = [&](Value a, Value d) -> Value { return b.create<arith::AddFOp>(loc, a, d); };
    auto mul = [&](Value a, Value d) -> Value { return b.create<arith::MulFOp>(loc, a, d); };
    auto intrinsic = [&](StringRef kind, Type result) -> Value {
      return b.create<ScalarMathOp>(loc, result, x, kind);
    };
    if (name == "erfc" || name == "special_erfc")
      return intrinsic("math.erfc", f32);
    if (name == "special_erf")
      return b.create<math::ErfOp>(loc, x);
    if (name == "special_exp2")
      return b.create<math::Exp2Op>(loc, x);
    if (name == "special_expm1")
      return b.create<math::ExpM1Op>(loc, x);
    if (name == "special_log1p")
      return b.create<math::Log1pOp>(loc, x);
    if (name == "reciprocal")
      return intrinsic("math.reciprocal", f32);
    if (name == "isinf")
      return intrinsic("math.isinf", b.getI1Type());
    if (name == "isnan")
      return intrinsic("math.isnan", b.getI1Type());
    if (name == "isfinite") {
      Value inf = intrinsic("math.isinf", b.getI1Type());
      Value nan = intrinsic("math.isnan", b.getI1Type());
      Value either = b.create<arith::OrIOp>(loc, inf, nan);
      return b.create<arith::XOrIOp>(loc, either, b.create<arith::ConstantIntOp>(loc, 1, 1));
    }
    if (name == "signbit") {
      Value bits = b.create<arith::BitcastOp>(loc, b.getI32Type(), x);
      return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, bits,
                                    b.create<arith::ConstantIntOp>(loc, 0, 32));
    }
    if (name == "log10")
      return mul(b.create<math::LogOp>(loc, x), c(0.4342944819032518));
    if (name == "fmod.Scalar")
      return b.create<arith::RemFOp>(loc, x, c(rhs));
    if (compare)
      return b.create<arith::CmpFOp>(loc, *compare, x, c(rhs));
    if (lower || upper) {
      if (lower)
        x = b.create<arith::MaximumFOp>(loc, x, c(*lower));
      if (upper)
        x = b.create<arith::MinimumFOp>(loc, x, c(*upper));
      return x;
    }
    if (name == "gelu") {
      Value z;
      if (tanh) {
        Value cube = mul(mul(x, x), x);
        Value t = mul(c(0.7978845608028654), add(x, mul(c(0.044715), cube)));
        z = b.create<math::TanhOp>(loc, t);
      } else {
        z = b.create<math::ErfOp>(loc, mul(x, c(0.7071067811865476)));
      }
      return mul(mul(x, c(0.5)), add(c(1), z));
    }
    assert(name == "softplus" || name == "mish");
    // log(1 + exp(t)) = max(t, 0) + log1p(exp(-abs(t))).
    Value t = mul(x, c(beta));
    Value neg = b.create<arith::NegFOp>(loc, b.create<math::AbsFOp>(loc, t));
    Value delta = b.create<math::Log1pOp>(loc, b.create<math::ExpOp>(loc, neg));
    Value raw = add(b.create<arith::MaximumFOp>(loc, t, c(0)), delta);
    Value linear = b.create<arith::CmpFOp>(loc, Predicate::OGT, t, c(threshold));
    Value result = b.create<arith::SelectOp>(loc, linear, x, b.create<arith::DivFOp>(loc, raw, c(beta)));
    if (name == "mish")
      result = mul(x, b.create<math::TanhOp>(loc, result));
    return result;
  }
};
} // namespace

LogicalResult selectMath(Operation *op, StringRef name) {
  auto compare = llvm::StringSwitch<std::optional<Predicate>>(name)
      .Case("eq.Scalar", Predicate::OEQ).Case("ne.Scalar", Predicate::UNE)
      .Case("lt.Scalar", Predicate::OLT).Case("le.Scalar", Predicate::OLE)
      .Case("gt.Scalar", Predicate::OGT).Case("ge.Scalar", Predicate::OGE)
      .Default(std::nullopt);
  if (!compare && !llvm::StringSwitch<bool>(name)
      .Cases("erfc", "special_erfc", "reciprocal", "isinf", "isfinite", "isnan", "signbit", true)
      .Cases("special_erf", "special_exp2", "special_expm1", "special_log1p", "view.dtype", true)
      .Cases("log10", "fmod.Scalar", "clamp", "clamp_min", "clamp_max", "clip", true)
      .Cases("softplus", "gelu", "mish", true).Default(false))
    return success();
  Value x = op->getOperand(0), result = op->getResult(0);
  auto in = builtinType(x), out = builtinType(result);
  bool bitcast = name == "view.dtype";
  if (!in || !out || (!bitcast && !graphFloat(in.getElementType())))
    return success();
  if (bitcast && !((in.getElementType().isF32() && out.getElementType().isInteger(32)) ||
                   (in.getElementType().isInteger(32) && out.getElementType().isF32())))
    return success();
  if (in.getShape() != out.getShape())
    return op->emitError("expected matching pointwise shapes");
  Function fn{name, compare};
  if (failed(fn.configure(op)))
    return failure();
  if (compare && !in.getElementType().isF32()) {
    // A Python scalar in a Torch comparison takes the tensor's precision.
    APFloat rhs(fn.rhs);
    bool inexact;
    rhs.convert(cast<mlir::FloatType>(in.getElementType()).getFloatSemantics(),
                APFloat::rmNearestTiesToEven, &inexact);
    if (!rhs.isFinite())
      return op->emitError("comparison constant outside the tensor dtype range");
    fn.rhs = rhs.convertToDouble();
  }
  auto *ctx = op->getContext();
  ctx->getOrLoadDialect<linalg::LinalgDialect>();
  ctx->getOrLoadDialect<tensor::TensorDialect>();
  ctx->getOrLoadDialect<math::MathDialect>();
  ctx->getOrLoadDialect<arith::ArithDialect>();
  OpBuilder b(op);
  auto loc = op->getLoc();
  Value input = builtin(b, x);
  Value init = b.create<tensor::EmptyOp>(loc, out.getShape(), out.getElementType());
  SmallVector<AffineMap> maps(2, b.getMultiDimIdentityMap(out.getRank()));
  SmallVector<utils::IteratorType> loops(out.getRank(), utils::IteratorType::parallel);
  auto map = b.create<linalg::GenericOp>(loc, TypeRange{out}, ValueRange{input}, ValueRange{init}, maps, loops,
      [&](OpBuilder &body, Location l, ValueRange args) {
        Value value = args.front();
        if (bitcast) {
          value = body.create<arith::BitcastOp>(l, out.getElementType(), value);
        } else {
          if (!value.getType().isF32())
            value = body.create<arith::ExtFOp>(l, body.getF32Type(), value);
          value = fn.apply(body, l, value);
          if (value.getType() != out.getElementType())
            value = body.create<arith::TruncFOp>(l, out.getElementType(), value);
        }
        body.create<linalg::YieldOp>(l, value);
      });
  replace(b, result, map->getResult(0));
  op->erase();
  return success();
}
} // namespace npu::torch_kernel
