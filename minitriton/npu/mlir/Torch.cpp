// Legalize imported Torch operations on the MLIR module, keeping FX immutable.
#include "NPUPass.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"

using namespace mlir;
using namespace mlir::torch::Torch;

namespace npu {
LogicalResult prepareTorch(ModuleOp module) {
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
} // namespace npu
