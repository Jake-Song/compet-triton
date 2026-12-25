#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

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

inline mlir::Type element(mlir::Value v) {
  return mlir::cast<mlir::ShapedType>(v.getType()).getElementType();
}

inline bool graphFloat(mlir::Type type) {
  return type.isF32() || type.isF16() || type.isBF16();
}

inline bool graphLane(mlir::Type type) {
  return graphFloat(type) || type.isInteger(1) || type.isInteger(32) || type.isInteger(64);
}

inline bool graphTensor(mlir::Value v) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  return type && graphLane(type.getElementType()) &&
         llvm::all_of(type.getShape(), [](int64_t d) { return d > 0; });
}

inline bool productTypes(mlir::Value a, mlir::Value b, mlir::Value result) {
  return graphTensor(a) && graphTensor(b) && graphTensor(result) &&
         graphFloat(element(a)) && element(a) == element(b) &&
         (element(result).isF32() || element(a) == element(result));
}

} // namespace npu
