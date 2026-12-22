// Physical placement for static tile SSA. Values captured by nested regions
// remain live until the enclosing operation has completed all iterations.
#include "NPU.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
namespace npu {
namespace {
struct Span {
  int64_t offset, end, until;
};
struct Allocator {
  DenseMap<Value, int64_t> loc;
  DenseMap<Operation *, int64_t> position;
  SmallVector<Span> live;
  int64_t peak = 0, reg = 0, tick = 0;
  llvm::json::Array plan;

  void index(Block &block) {
    for (auto &op : block) {
      for (auto &region : op.getRegions())
        for (auto &b : region)
          index(b);
      position[&op] = ++tick;
    }
  }

  LogicalResult reserve(Value value, Operation *def, int64_t until) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type) {
      loc[value] = reg++;
      return success();
    }
    if (!type.hasStaticShape() || type.getNumElements() <= 0 || type.getNumElements() > INT32_MAX)
      return def->emitError("invalid static tile");
    for (Operation *user : value.getUsers()) {
      auto outer = def->getBlock()->findAncestorOpInBlock(*user);
      if (!outer) return def->emitError("unscoped tile use");
      until = std::max(until, position[outer]);
    }
    // Narrow floats are unpacked to FP32 in VMEM. A 64-bit index consumes
    // two words so distinct large indices never alias through FP32 rounding.
    int64_t size = type.getNumElements() * (type.getElementType().isInteger(64) ? 8 : 4), offset = 0;
    llvm::sort(live, [](Span a, Span b) { return a.offset < b.offset; });
    for (Span s : live) {
      if (offset + size <= s.offset) break;
      offset = llvm::alignTo(s.end, 64);
    }
    live.push_back({offset, offset + size, until});
    peak = std::max(peak, offset + size);
    loc[value] = offset;
    return success();
  }

  LogicalResult select(Block &block) {
    for (Operation &op : block) {
      if (isa<func::ReturnOp, scf::YieldOp>(op)) continue;
      if (!op.getNumRegions())
        llvm::erase_if(live, [&](Span s) { return s.until < position[&op]; });
      llvm::json::Array dst, src;
      for (Value v : op.getOperands()) {
        if (!loc.count(v)) return op.emitError("unallocated operand");
        src.push_back(loc[v]);
      }
      for (Value v : op.getResults()) {
        if (failed(reserve(v, &op, position[&op]))) return failure();
        dst.push_back(loc[v]);
      }
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        // Dedicated iter slots: writes at yield cannot clobber a captured value.
        loc[loop.getInductionVar()] = reg++;
        for (auto [arg, result] : llvm::zip(loop.getRegionIterArgs(), loop.getResults()))
          loc[arg] = loc[result];
      }
      if (auto mm = dyn_cast<TileProductOp>(op)) {
        auto a = shape(mm.getLhs()), b = shape(mm.getRhs()), c = shape(mm.getResult());
        if (a[1] != b[0] || a[0] != c[0] || b[1] != c[1])
          return op.emitError("incompatible tile product");
      }
      auto kind = op.getAttrOfType<StringAttr>("kind");
      if (kind) {
        StringRef opcode = kind.getValue();
        std::string selected;
        if (opcode.starts_with("npu.vpu_")) {
          selected = "VPU.V" + opcode.drop_front(8).upper() + ".F32";
          opcode = selected;
        }
        if (isa<TileProductOp>(op)) opcode = "MXU.MATMUL";
        if (isa<TileLoadOp>(op)) opcode = "DMA.LD.2D";
        if (isa<TileStoreOp>(op)) opcode = "DMA.ST.2D";
        if (isa<TileTransposeOp>(op)) opcode = "TRANSPOSE";
        if (isa<GatherOp>(op)) opcode = "DMA.GATHER";
        if (isa<ScatterOp>(op)) opcode = "DMA.SCATTER";
        if (isa<BatchProductOp>(op)) opcode = "MXU.BATCH";
        if (op.getNumResults())
          set(&op, "npu.location", loc[op.getResult(0)]);
        plan.push_back(llvm::json::Object{{"id", number(&op, "npu.id")},
              {"op", opcode.str()}, {"src", std::move(src)}, {"dst", std::move(dst)}});
      } else if (isa<scf::ForOp, scf::IfOp>(op)) {
        bool loop = isa<scf::ForOp>(op);
        plan.push_back(llvm::json::Object{{"op", loop ? "LOOP" : "IF"},
              {"src", std::move(src)}, {"dst", std::move(dst)},
              {"iv", loop ? loc[cast<scf::ForOp>(op).getInductionVar()] : -1}});
        for (Region &region : op.getRegions()) {
          if (region.empty()) return op.emitError("missing branch");
          Block &b = region.front();
          if (failed(select(b))) return failure();
          llvm::json::Array yields;
          for (Value v : b.getTerminator()->getOperands())
            yields.push_back(loc[v]);
          plan.push_back(llvm::json::Object{{"op", "YIELD"}, {"src", std::move(yields)}});
        }
      } else if (!isa<arith::ConstantOp, arith::IndexCastOp>(op)) {
        return op.emitError("unsupported tile instruction");
      } else if (isa<arith::IndexCastOp>(op)) {
        loc[op.getResult(0)] = loc[op.getOperand(0)];
      }
    }
    return success();
  }
};
} // namespace

LogicalResult selectTiles(ModuleOp m, llvm::raw_ostream &out) {
  Allocator a;
  auto functions = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(functions)) return m.emitError("expected one tile program");
  auto fn = *functions.begin();
  if (!llvm::hasSingleElement(fn.getBody())) return fn.emitError("expected one entry block");
  a.index(fn.front());
  if (failed(a.select(fn.front()))) return failure();
  if (a.peak > number(m, "npu.capacity")) return m.emitError("Explicit tile program VMEM overflow");
  set(m, "npu.bytes", a.peak);
  std::string text;
  llvm::raw_string_ostream os(text);
  m.print(os);
  out << llvm::json::Value(llvm::json::Object{
      {"ops", std::move(a.plan)}, {"bytes", a.peak}, {"ir", os.str()}}) << "\n";
  return success();
}
} // namespace npu
