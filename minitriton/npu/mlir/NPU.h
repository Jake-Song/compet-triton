#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

#include "dialect-decls.inc"
#define GET_TYPEDEF_CLASSES
#include "typedef-decls.inc"
#define GET_OP_CLASSES
#include "op-decls.inc"

namespace npu {
void registerDialects(mlir::DialectRegistry &registry);
mlir::LogicalResult run(mlir::ModuleOp module, llvm::StringRef mode, llvm::raw_ostream &out);
mlir::LogicalResult selectTiles(mlir::ModuleOp module, llvm::raw_ostream &out);
mlir::LogicalResult lowerGraph(mlir::ModuleOp module);
mlir::LogicalResult exportGraph(mlir::ModuleOp module, llvm::raw_ostream &out);
mlir::LogicalResult allocateVector(mlir::ModuleOp module);
mlir::LogicalResult scheduleVector(mlir::ModuleOp module);

inline int64_t number(mlir::Operation *op, llvm::StringRef key, int64_t fallback = 0) {
  auto attr = op->getAttrOfType<mlir::IntegerAttr>(key);
  return attr ? attr.getInt() : fallback;
}

inline void set(mlir::Operation *op, llvm::StringRef key, int64_t value) {
  op->setAttr(key, mlir::Builder(op->getContext()).getI64IntegerAttr(value));
}

inline llvm::ArrayRef<int64_t> shape(mlir::Value v) {
  return mlir::cast<mlir::ShapedType>(v.getType()).getShape();
}

inline bool validShape(mlir::Value v) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  return type && type.getElementType().isF32() &&
         llvm::all_of(type.getShape(), [](int64_t d) { return d > 0; });
}

} // namespace npu
