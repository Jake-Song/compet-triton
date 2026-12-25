#pragma once

#include "NPUPass.h"

namespace npu::torch_kernel {
mlir::RankedTensorType builtinType(mlir::Value v);
mlir::Value builtin(mlir::OpBuilder &b, mlir::Value v);
void replace(mlir::OpBuilder &b, mlir::Value old, mlir::Value tensor);
bool none(mlir::Value v);
mlir::LogicalResult selectMath(mlir::Operation *op, llvm::StringRef name);
} // namespace npu::torch_kernel
