#pragma once

#include "NPU.h"
#include "mlir/Pass/Pass.h"

namespace npu {
template <mlir::LogicalResult (*Run)(mlir::ModuleOp)>
struct NPUPass : mlir::PassWrapper<NPUPass<Run>, mlir::OperationPass<mlir::ModuleOp>> {
  // A text snapshot may contain only upstream dialects. Load the target
  // before creating the first NPU operation in a fresh pass manager.
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<NPUDialect>();
  }

  void runOnOperation() override {
    if (mlir::failed(Run(this->getOperation())))
      this->signalPassFailure();
  }
};

mlir::LogicalResult fuseRows(mlir::ModuleOp module);
mlir::LogicalResult lowerAttention(mlir::ModuleOp module);
mlir::LogicalResult prepareTorch(mlir::ModuleOp module);
mlir::LogicalResult selectTorchKernels(mlir::ModuleOp module);
mlir::LogicalResult selectBatchMatmul(mlir::ModuleOp module);
} // namespace npu
