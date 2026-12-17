#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

#include "dialect-decls.inc"
#define GET_TYPEDEF_CLASSES
#include "typedef-decls.inc"
#define GET_OP_CLASSES
#include "op-decls.inc"

namespace npu {
inline llvm::ArrayRef<int64_t> shape(mlir::Value v) {
  return mlir::cast<mlir::ShapedType>(v.getType()).getShape();
}

inline bool validShape(mlir::Value v) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  return type && type.getElementType().isF32() &&
         llvm::all_of(type.getShape(), [](int64_t d) { return d > 0; });
}

} // namespace npu
