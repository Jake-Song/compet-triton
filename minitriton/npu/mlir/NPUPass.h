#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace npu {
template <mlir::LogicalResult (*Run)(mlir::ModuleOp)>
struct NPUPass : mlir::PassWrapper<NPUPass<Run>, mlir::OperationPass<mlir::ModuleOp>> {
  void runOnOperation() override {
    if (mlir::failed(Run(this->getOperation())))
      this->signalPassFailure();
  }
};

mlir::LogicalResult fuseRows(mlir::ModuleOp module);
mlir::LogicalResult lowerAttention(mlir::ModuleOp module);
mlir::LogicalResult prepareTorch(mlir::ModuleOp module);
mlir::LogicalResult selectBatchMatmul(mlir::ModuleOp module);
} // namespace npu
