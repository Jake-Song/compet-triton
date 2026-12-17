#include "NPU.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

#include "dialect-defs.inc"
#define GET_TYPEDEF_CLASSES
#include "typedef-defs.inc"
#define GET_OP_CLASSES
#include "op-defs.inc"

namespace npu {
void NPUDialect::initialize() {
  addTypes<TokenType>();
  addOperations<
#define GET_OP_LIST
#include "op-defs.inc"
      >();
}

static bool gemmShapes(Value a, Value b, Value c) {
  return validShape(a) && validShape(b) && validShape(c) &&
         shape(a)[1] == shape(b)[0] && shape(a)[0] == shape(c)[0] &&
         shape(b)[1] == shape(c)[1];
}

LogicalResult MatmulOp::verify() {
  if (!gemmShapes(getA(), getB(), getResult()))
    return emitOpError("expected static [M,K] x [K,N] -> [M,N]");
  if (Value bias = getBias()) {
    auto out = shape(getResult());
    if (!validShape(bias) || (shape(bias) != out && shape(bias) != out.drop_front()))
      return emitOpError("bias must be FP32 [N] or [M,N]");
  }
  if (getActivation() != "relu" && getActivation() != "maxnum" &&
      getActivation() != "none")
    return emitOpError("unknown activation");
  if (auto tile = getTile())
    if (tile->size() != 3 || llvm::any_of(*tile, [](int64_t d) { return d <= 0; }))
      return emitOpError("expected three positive tile dimensions");
  return success();
}

static bool ring(Value v) {
  auto ty = cast<MemRefType>(v.getType());
  return ty.getRank() == 3 && llvm::all_of(ty.getShape(), [](int64_t d) { return d > 0; });
}

LogicalResult AllocOp::verify() {
  if (!ring(getBuffer()) || getOffset() % 4)
    return emitOpError("expected aligned static VMEM [slots,rows,cols]");
  auto phase = getPhase();
  if (!llvm::isPowerOf2_64(phase) || shape(getBuffer()).back() % phase)
    return emitOpError("XOR phase must divide the tile width");
  auto module = (*this)->getParentOfType<ModuleOp>();
  auto capacity = module->getAttrOfType<IntegerAttr>("npu.capacity");
  if (!capacity || capacity.getInt() <= 0)
    return emitOpError("invalid VMEM capacity");
  if (getOffset() >= capacity.getInt())
    return emitOpError("allocation exceeds VMEM capacity");
  uint64_t size = 4;
  for (int64_t dim : shape(getBuffer())) {
    if (dim > (capacity.getInt() - getOffset()) / size)
      return emitOpError("allocation exceeds VMEM capacity");
    size *= dim;
  }
  for (auto prev : (*this)->getBlock()->getOps<AllocOp>()) {
    if (prev == *this)
      break;
    if (prev.getOffset() < getOffset() + size &&
        getOffset() < prev.getOffset() + prev.getBuffer().getType().getNumElements() * 4)
      return emitOpError("overlapping VMEM allocations");
  }
  return success();
}

LogicalResult ZeroOp::verify() {
  if (!ring(getDest()) || shape(getDest()).drop_front() != shape(getResult()))
    return emitOpError("accumulator shape mismatch");
  return success();
}

LogicalResult Load2DOp::verify() {
  if (!ring(getARing()) || !ring(getBRing()))
    return emitOpError("expected two static VMEM rings");
  auto a = shape(getARing()), b = shape(getBRing());
  if (a[0] != b[0] || a[2] != b[1] || getSlot() != getKTile() % a[0])
    return emitOpError("ring dimensions or slot mismatch");
  if (!validShape(getA()) || !validShape(getB()) || shape(getA())[1] != shape(getB())[0] ||
      getKTile() > (shape(getA())[1] - 1) / a[2])
    return emitOpError("invalid K tile");
  return success();
}

LogicalResult WaitOp::verify() {
  auto load = getTicket().getDefiningOp<Load2DOp>();
  if (!load || shape(getLhs()) != shape(load.getARing()).drop_front() ||
      shape(getRhs()) != shape(load.getBRing()).drop_front())
    return emitOpError("expected a matching DMA ticket and tile types");
  return success();
}

LogicalResult MXUOp::verify() {
  if (!gemmShapes(getLhs(), getRhs(), getAcc()) || getAcc().getType() != getResult().getType())
    return emitOpError("incompatible MXU operands");
  return success();
}

LogicalResult BiasOp::verify() {
  if (!validShape(getBias()) || (shape(getBias()).size() != 1 && shape(getBias()).size() != 2) ||
      getAcc().getType() != getResult().getType())
    return emitOpError("expected a vector or matrix bias and matching accumulator");
  return success();
}

LogicalResult ReluOp::verify() {
  if ((getMode() != "relu" && getMode() != "maxnum") ||
      getInput().getType() != getResult().getType())
    return emitOpError("invalid activation mode or result");
  return success();
}

// Validate the entire K reduction once at the store, including the lifetime
// between issue and the MXU's last read of each slot.
LogicalResult Store2DOp::verify() {
  llvm::DenseMap<uint64_t, Value> live;
  Value acc;
  int64_t issued = 0, consumed = 0, expected = 0;
  for (Operation &op : *(*this)->getBlock()) {
    if (&op == getOperation())
      break;
    if (auto zero = dyn_cast<ZeroOp>(op)) {
      acc = zero.getResult();
    } else if (auto load = dyn_cast<Load2DOp>(op)) {
      if (load.getKTile() != issued++ || live.count(load.getSlot()))
        return emitOpError("out-of-order DMA or reuse of a live slot");
      live[load.getSlot()] = load.getTicket();
      expected = (shape(load.getA())[1] - 1) / shape(load.getARing())[2] + 1;
      if (shape(getResult())[0] != shape(load.getA())[0] ||
          shape(getResult())[1] != shape(load.getB())[1])
        return emitOpError("incorrect output shape");
    } else if (auto mxu = dyn_cast<MXUOp>(op)) {
      auto wait = mxu.getLhs().getDefiningOp<WaitOp>();
      if (!wait || mxu.getLhs() != wait.getLhs() || mxu.getRhs() != wait.getRhs() ||
          mxu.getAcc() != acc)
        return emitOpError("expected a waited pair and the previous accumulator");
      auto load = wait.getTicket().getDefiningOp<Load2DOp>();
      if (!load || load.getKTile() != consumed++ ||
          live.lookup(load.getSlot()) != wait.getTicket())
        return emitOpError("MXU consumes an unexpected DMA ticket");
      live.erase(load.getSlot());
      acc = mxu.getResult();
    } else if (isa<BiasOp, ReluOp>(op)) {
      if (op.getOperand(0) != acc || consumed != expected)
        return emitOpError("premature or disconnected epilogue");
      acc = op.getResult(0);
    }
  }
  if (!expected || consumed != expected || !live.empty() || getInput() != acc)
    return emitOpError("incomplete K reduction");
  return success();
}

static LogicalResult verifyVector(Operation *op, Value tile, int delay) {
  if (!validShape(tile))
    return op->emitOpError("expected a positive static vector width");
  auto step = op->getAttrOfType<IntegerAttr>("step");
  auto index = op->getAttrOfType<IntegerAttr>("tile_index");
  if (step && (!index || step.getInt() != index.getInt() + delay))
    return op->emitOpError("invalid pipeline step for tile");
  if (auto offset = op->getAttrOfType<IntegerAttr>("offset")) {
    auto m = op->getParentOfType<ModuleOp>();
    auto cap = m->getAttrOfType<IntegerAttr>("npu.capacity");
    if (!cap || offset.getInt() < 0 || offset.getInt() % 64 ||
        cap.getInt() < offset.getInt() || shape(tile)[0] > (cap.getInt() - offset.getInt()) / 4)
      return op->emitOpError("misaligned or out-of-bounds VMEM offset");
  }
  return success();
}

LogicalResult LoadOp::verify() { return verifyVector(*this, getResult(), 0); }
LogicalResult StoreOp::verify() { return verifyVector(*this, getInput(), 2); }

static LogicalResult verifyVPU(Operation *op) {
  Type result = op->getResult(0).getType();
  for (Value v : op->getOperands())
    if (v.getType() != result && !v.getType().isF32())
      return op->emitOpError("expected equal tile widths or scalar immediates");
  return verifyVector(op, op->getResult(0), 1);
}
LogicalResult AddOp::verify() { return verifyVPU(*this); }
LogicalResult SubOp::verify() { return verifyVPU(*this); }
LogicalResult MulOp::verify() { return verifyVPU(*this); }
LogicalResult DivOp::verify() { return verifyVPU(*this); }
LogicalResult MaxOp::verify() { return verifyVPU(*this); }
LogicalResult FmaOp::verify() { return verifyVPU(*this); }

} // namespace npu
