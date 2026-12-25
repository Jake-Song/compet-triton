#include "NPU.h"
#include "MatmulCost.h"
#include "VectorMemory.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/ADT/StringSwitch.h"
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

LogicalResult BatchMatmulOp::verify() {
  auto a = shape(getA()), b = shape(getB()), c = shape(getResult());
  if (!productTypes(getA(), getB(), getResult()) ||
      a.size() < 2 || b.size() < 2 || c.size() < 3 || c.size() > 4 ||
      c.size() != std::max(a.size(), b.size()) ||
      a.back() != b[b.size()-2] || a[a.size()-2] != c[c.size()-2] || b.back() != c.back())
    return emitOpError("expected static [...,M,K] x [...,K,N] -> [...,M,N]");
  for (size_t d = 3; d <= c.size(); ++d) {
    int64_t lhs = d > a.size() ? 1 : a[a.size()-d];
    int64_t rhs = d > b.size() ? 1 : b[b.size()-d];
    if ((lhs != rhs && lhs != 1 && rhs != 1) || c[c.size()-d] != std::max(lhs, rhs))
      return emitOpError("incompatible batch dimensions");
  }
  return success();
}

LogicalResult AttentionSoftmaxOp::verify() {
  if (!validShape(getScores()) || getScores().getType() != getResult().getType() ||
      shape(getScores()).size() != 3)
    return emitOpError("expected FP32 [batch, queries, keys] scores and result");
  if (Value mask = getMask()) {
    if (getCausal() || shape(mask) != shape(getScores()) ||
        !(element(mask).isInteger(1) || element(mask).isF32()))
      return emitOpError("expected a matching non-causal attention mask");
  }
  return success();
}

LogicalResult EmbeddingOp::verify() {
  auto table = shape(getTable()), ids = shape(getIds()), result = shape(getResult());
  if (!graphTensor(getTable()) || !graphFloat(element(getTable())) || table.size() != 2 ||
      !graphTensor(getIds()) || !(element(getIds()).isInteger(32) || element(getIds()).isInteger(64)) ||
      element(getResult()) != element(getTable()) || result.empty() ||
      result.drop_back() != ids || result.back() != table.back())
    return emitOpError("expected a floating table [V,D] and integer indices [...] -> [...,D]");
  return success();
}

LogicalResult TensorReduceOp::verify() {
  auto input = shape(getInput()), result = shape(getResult()), axes = getAxes();
  if (!graphTensor(getInput()) || !graphTensor(getResult()) || axes.empty() ||
      !llvm::is_sorted(axes) || axes.front() < 0 || axes.back() >= int64_t(input.size()) ||
      std::adjacent_find(axes.begin(), axes.end()) != axes.end())
    return emitOpError("expected sorted, unique reduction axes and static tensors");
  bool keep = input.size() == result.size();
  SmallVector<int64_t> expected;
  for (auto [i, extent] : llvm::enumerate(input)) {
    if (!llvm::is_contained(axes, int64_t(i)))
      expected.push_back(extent);
    else if (keep)
      expected.push_back(1);
  }
  if (result != ArrayRef<int64_t>(expected))
    return emitOpError("reduction axes do not match output shape");
  auto kind = getKind();
  auto type = element(getResult());
  bool legal = llvm::StringSwitch<bool>(kind)
      .Cases("argmax", "argmin", type.isInteger(64) && (axes.size() == 1 || axes.size() == input.size()))
      .Cases("any", "all", type.isInteger(1))
      .Cases("min", "max", type == element(getInput()))
      .Cases("sum", "prod", !type.isInteger(1))
      .Cases("mean", "var", "std", "logsumexp", graphFloat(type))
      .Default(false);
  if (!legal || (getCorrection() && kind != "std" && kind != "var"))
    return emitOpError("invalid reduction kind, correction or result type");
  return success();
}

LogicalResult OrderOp::verify() {
  auto in = shape(getInput()), out = shape(getResult());
  auto axis = getAxis();
  if (!graphTensor(getInput()) || !graphTensor(getResult()) ||
      axis >= in.size() || in.size() != out.size() ||
      (getIndices() ? !element(getResult()).isInteger(64) : element(getResult()) != element(getInput())))
    return emitOpError("expected matching ranks and value or int64 index type");
  for (unsigned i = 0; i < in.size(); ++i)
    if ((getTopk() && i == axis) ? out[i] > in[i] : out[i] != in[i])
      return emitOpError("ordering output may only shrink the selected topk axis");
  if (!getTopk() && !getSorted())
    return emitOpError("sort requires ordered results");
  return success();
}

LogicalResult PrefixScanOp::verify() {
  if (!graphTensor(getInput()) || !graphTensor(getResult()) ||
      shape(getInput()) != shape(getResult()) || getAxis() >= shape(getInput()).size())
    return emitOpError("expected equal static scan shapes and a valid axis");
  Type out = element(getResult());
  if (getKind() == "max" || getKind() == "min") {
    if (getExclusive() || (getIndices() ? (!out.isInteger(64) || getReverse()) : out != element(getInput())))
      return emitOpError("expected matching scan values or forward int64 indices");
  } else if ((getKind() != "sum" && getKind() != "prod") || getIndices() || out.isInteger(1)) {
    return emitOpError("invalid prefix scan operation or result type");
  }
  return success();
}

LogicalResult ScalarMathOp::verify() {
  auto name = getKind();
  bool mask = name == "math.isinf" || name == "math.isnan";
  if ((!mask && name != "math.erfc" && name != "math.reciprocal") ||
      mask != getResult().getType().isInteger(1))
    return emitOpError("invalid scalar math intrinsic or result type");
  return success();
}

LogicalResult ConcatOp::verify() {
  auto out = shape(getResult());
  auto axis = getAxis();
  if (!graphTensor(getResult()) || out.size() > 4 || axis >= out.size() || getInputs().empty())
    return emitOpError("expected nonempty concat inputs and a valid axis in rank 1 through 4");
  int64_t remaining = out[axis];
  for (Value v : getInputs()) {
    auto in = shape(v);
    if (!graphTensor(v) || in.size() + getStack() != out.size())
      return emitOpError("invalid concat input rank");
    for (auto [i, n] : llvm::enumerate(out))
      if (i != axis && in[i - (getStack() && i > axis)] != n)
        return emitOpError("non-concatenated dimensions must match");
    remaining -= getStack() ? 1 : in[axis];
    if (remaining < 0)
      return emitOpError("concat inputs exceed the output dimension");
  }
  if (remaining)
    return emitOpError("concat inputs do not fill the output dimension");
  return success();
}

LogicalResult TensorSliceOp::verify() {
  auto in = shape(getInput()), out = shape(getResult());
  if (!graphTensor(getInput()) || !graphTensor(getResult()) || in.empty() || in.size() > 4 ||
      element(getInput()) != element(getResult()) || getStarts().size() != in.size() ||
      getSteps().size() != in.size())
    return emitOpError("expected static slice tensors and one offset and step per input axis");
  size_t axis = 0;
  for (auto [n, start, step] : llvm::zip(in, getStarts(), getSteps())) {
    if (start < 0 || start >= n || step < -1)
      return emitOpError("invalid slice offset or stride");
    if (!step)
      continue;
    int64_t last = step == -1 ? start : (n - start - 1) / step;
    if (axis >= out.size() || out[axis++] - 1 > last)
      return emitOpError("slice extends beyond the input");
  }
  if (axis != out.size())
    return emitOpError("slice output rank does not match the retained axes");
  return success();
}

LogicalResult IndexedOp::verify() {
  auto in = shape(getInput()), ids = shape(getIds()), out = shape(getResult());
  auto axis = getAxis();
  if (!graphTensor(getInput()) || !graphTensor(getIds()) || !graphTensor(getResult()) ||
      !(element(getIds()).isInteger(32) || element(getIds()).isInteger(64)) ||
      element(getInput()) != element(getResult()) || axis >= in.size())
    return emitOpError("expected a valid axis, integer indices and matching value types");
  bool scatter = getKind() == "scatter";
  if (scatter != (bool(getUpdates()) || bool(getFillAttr())) || (getUpdates() && getFillAttr()))
    return emitOpError("only scatter accepts a tensor or scalar update");
  if (getKind() == "index_select") {
    if (ids.size() != 1 || out.size() != in.size())
      return emitOpError("expected vector indices for index_select");
    for (unsigned i = 0; i < in.size(); ++i)
      if (out[i] != (i == axis ? ids.front() : in[i]))
        return emitOpError("invalid index_select output shape");
    return success();
  }
  if ((!scatter && getKind() != "gather") || ids.size() != in.size() ||
      out != (scatter ? in : ids))
    return emitOpError("invalid gather or scatter shape");
  if (getFillAttr() && !isa<IntegerAttr, FloatAttr>(getFillAttr()))
    return emitOpError("expected a scalar scatter fill");
  Value updates = getUpdates();
  if (updates && (!graphTensor(updates) || element(updates) != element(getInput()) ||
                  shape(updates).size() != in.size()))
    return emitOpError("expected scatter updates of matching rank and type");
  for (unsigned i = 0; i < in.size(); ++i)
    if ((i != axis && ids[i] > in[i]) || (updates && ids[i] > shape(updates)[i]))
      return emitOpError("indices exceed the corresponding tensor dimensions");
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
  int64_t outputs = number((*this)->getParentOfType<ModuleOp>(), "npu.output_stages", 1);
  if (outputs < 1 || outputs > 16 || shape(getDest())[0] != outputs)
    return emitOpError("invalid accumulator ring depth");
  return success();
}

LogicalResult Load2DOp::verify() {
  if (!ring(getARing()) || !ring(getBRing()))
    return emitOpError("expected two static VMEM rings");
  auto a = shape(getARing()), b = shape(getBRing());
  if (!validShape(getA()) || !validShape(getB()) || shape(getA())[1] != shape(getB())[0] ||
      getKTile() > (shape(getA())[1] - 1) / a[2])
    return emitOpError("invalid K tile");
  auto module = (*this)->getParentOfType<ModuleOp>();
  int64_t stages = number(module, "npu.stages", a[0]), keep = number(module, "npu.retain");
  int64_t full = std::max(stages, ceilRatio(shape(getA())[1], a[2]));
  if (stages < 1 || keep < 0 || keep > 2 || a[0] != (keep == 1 ? full : stages) ||
      b[0] != (keep == 2 ? full : stages) || a[2] != b[1] || getSlot() != getKTile() % stages)
    return emitOpError("ring dimensions or slot mismatch");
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

LogicalResult ReduceOp::verify() {
  if (getPartials().size() < 2)
    return emitOpError("expected multiple Split-K partials");
  for (Value partial : getPartials())
    if (!partial.getDefiningOp<MXUOp>() || partial.getType() != getResult().getType())
      return emitOpError("expected matching MXU partials");
  return success();
}

LogicalResult BiasOp::verify() {
  if (!validShape(getBias()) || (shape(getBias()).size() != 1 && shape(getBias()).size() != 2) ||
      getAcc().getType() != getResult().getType())
    return emitOpError("expected a vector or matrix bias and matching accumulator");
  auto module = (*this)->getParentOfType<ModuleOp>();
  int64_t outputs = number(module, "npu.output_stages", 1);
  if (number(module, "npu.retain") || outputs > 1) {
    SmallVector<AllocOp> allocs((*this)->getBlock()->getOps<AllocOp>());
    int64_t offset = number(module, "npu.bias_offset", -1);
    __int128 bytes = __int128(outputs) * 4 * shape(getAcc())[1] *
                     (shape(getBias()).size() == 2 ? shape(getAcc())[0] : 1);
    if (allocs.size() != 3 || offset < 0 || offset % 4 ||
        offset < allocs[1].getOffset() + 4 * allocs[1].getBuffer().getType().getNumElements() ||
        allocs[2].getOffset() < bytes || offset > allocs[2].getOffset() - bytes)
      return emitOpError("bias overlaps retained VMEM or accumulator");
  }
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
  auto module = (*this)->getParentOfType<ModuleOp>();
  if (number(*this, "release_slots", 1) != number(module, "npu.output_stages", 1))
    return emitOpError("store must release the matching accumulator ring");
  auto attr = [&](StringRef key) -> int64_t {
    auto value = module->getAttrOfType<IntegerAttr>(key);
    return value ? value.getInt() : 0;
  };
  // Legacy single-core programs carry no dispatch attributes.
  bool hasGrid = module->hasAttr("npu.num_cores") || module->hasAttr("npu.split_k");
  int64_t split = hasGrid ? attr("npu.split_k") : 1;
  if (split < 1 || (hasGrid && split > attr("npu.num_cores")))
    return emitOpError("invalid Split-K core count");
  if (attr("npu.hbm_bytes_per_cycle")) {
    int64_t cores = attr("npu.num_cores");
    FabricSpec fabric{attr("npu.mesh_cols"), attr("npu.memory_node"), attr("npu.hbm_bytes_per_cycle"),
                      attr("npu.link_bytes_per_cycle"), attr("npu.hop_cycles"), attr("npu.core_mapping"),
                      attr("npu.noc_routing")};
    auto order = module->getAttrOfType<DenseI64ArrayAttr>("npu.core_order");
    if (!fabric.valid(cores) || fabric.mapping < 0 || fabric.routing < 0 || !order || order.size() != cores ||
        !llvm::equal(order.asArrayRef(), fabric.order(cores, fabric.mapping)))
      return emitOpError("invalid physical core mapping");
  }
  llvm::DenseMap<uint64_t, Value> live;
  llvm::DenseMap<int64_t, Value> liveSync;
  SmallVector<Value> partials;
  bool reduced = split == 1, biased = false, activated = false;
  Value acc;
  int64_t issued = 0, consumed = 0, expected = 0;
  for (Operation &op : *(*this)->getBlock()) {
    if (&op == getOperation())
      break;
    if (auto zero = dyn_cast<ZeroOp>(op)) {
      if (acc) {
        partials.push_back(acc);
        if (!live.empty() || reduced || partials.size() >= split ||
            consumed != splitStart(expected, split, partials.size()))
          return emitOpError("invalid Split-K partition boundary");
      }
      acc = zero.getResult();
    } else if (auto load = dyn_cast<Load2DOp>(op)) {
      if (load.getKTile() != issued++ || live.count(load.getSlot()))
        return emitOpError("out-of-order DMA or reuse of a live slot");
      live[load.getSlot()] = load.getTicket();
      if (auto sid = load->getAttrOfType<IntegerAttr>("sync_id")) {
        if (sid.getInt() < 0 || liveSync.count(sid.getInt()))
          return emitOpError("duplicate or negative live hardware sync_id");
        liveSync[sid.getInt()] = load.getTicket();
      }
      expected = (shape(load.getA())[1] - 1) / shape(load.getARing())[2] + 1;
      if (hasGrid && issued == 1) {
        if (module->hasAttr("npu.bank_padding")) {
          int64_t pad = attr("npu.bank_padding"), banks = attr("npu.banks");
          auto a = load.getARing().getDefiningOp<AllocOp>();
          auto b = load.getBRing().getDefiningOp<AllocOp>();
          if (!a || !b || pad < 0 || pad % 4 || banks < 0 || banks > 256 ||
              (pad && (!attr("npu.bank_aware") || pad / 4 >= banks)) ||
              b.getOffset() != a.getOffset() + 4 * a.getBuffer().getType().getNumElements() + pad)
            return emitOpError("invalid bank padding or ring offsets");
        }
        int64_t gm = attr("npu.group_m"), gn = attr("npu.group_n");
        int64_t m = shape(load.getA())[0], n = shape(load.getB())[1], k = shape(load.getA())[1];
        int64_t bm = shape(load.getARing())[1], bn = shape(load.getBRing())[2];
        if (split > expected || gm < 1 || gn < 1 || gm > ceilRatio(m, bm) ||
            gn > ceilRatio(n, bn) || attr("npu.mxu_dim") < 1)
          return emitOpError("invalid tile grid or Split-K partition count");
        if (attr("npu.pe_dataflow") < 0 || attr("npu.pe_dataflow") > 2)
          return emitOpError("invalid PE dataflow");
        int64_t shared = attr("npu.shared_sram_bytes");
        int64_t mode = number(module, "npu.promotion", shared ? 3 : 0);
        __int128 panel = (mode & 1 ? std::min<__int128>(m, __int128(gm) * bm) : 0) +
                         (mode & 2 ? std::min<__int128>(n, __int128(gn) * bn) : 0);
        if (mode < 0 || mode > 3 || shared < 0 || panel > shared / 4 / k)
          return emitOpError("group exceeds shared SRAM capacity");
        if (module->hasAttr("npu.shared_bytes") && panel * k * 4 != attr("npu.shared_bytes"))
          return emitOpError("shared SRAM allocation does not match promoted panels");
      }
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
      if (auto sid = load->getAttrOfType<IntegerAttr>("sync_id")) {
        auto wsid = wait->getAttrOfType<IntegerAttr>("sync_id");
        if (!wsid || wsid.getInt() != sid.getInt() || liveSync.lookup(sid.getInt()) != wait.getTicket())
          return emitOpError("mismatched hardware sync_id between dma_load_2d and wait");
        liveSync.erase(sid.getInt());
      }
      live.erase(load.getSlot());
      acc = mxu.getResult();
    } else if (auto reduce = dyn_cast<ReduceOp>(op)) {
      partials.push_back(acc);
      if (reduced || consumed != expected || partials.size() != split ||
          !llvm::equal(partials, reduce.getPartials()))
        return emitOpError("expected all Split-K partials in order");
      reduced = true;
      acc = reduce.getResult();
    } else if (isa<BiasOp, ReluOp>(op)) {
      if (!reduced || op.getOperand(0) != acc || consumed != expected)
        return emitOpError("premature or disconnected epilogue");
      if (activated || (biased && isa<BiasOp>(op)))
        return emitOpError("duplicate or out-of-order epilogue");
      biased |= isa<BiasOp>(op);
      activated |= isa<ReluOp>(op);
      acc = op.getResult(0);
    }
  }
  if (!reduced || !expected || consumed != expected || !live.empty() || getInput() != acc)
    return emitOpError("incomplete K reduction");
  return success();
}

static LogicalResult verifyVector(Operation *op, Value tile, int delay) {
  if (!validShape(tile))
    return op->emitOpError("expected a positive static vector width");
  auto step = op->getAttrOfType<IntegerAttr>("step");
  auto index = op->getAttrOfType<IntegerAttr>("tile_index");
  auto module = op->getParentOfType<ModuleOp>();
  if (index) {
    int64_t tiles = number(module, "npu.tiles"), block = number(module, "npu.block");
    if (tiles <= 0 || block <= 0 || block % tiles || shape(tile)[0] != block / tiles ||
        index.getInt() < 0 || index.getInt() >= tiles)
      return op->emitOpError("invalid vector tile shape or index");
  }
  if (step && (!index || (!number(module, "npu.serial") && step.getInt() != index.getInt() + delay)))
    return op->emitOpError("invalid pipeline step for tile");
  if (auto offset = op->getAttrOfType<IntegerAttr>("offset")) {
    auto cap = module->getAttrOfType<IntegerAttr>("npu.capacity");
    if (!cap || offset.getInt() < 0 || offset.getInt() % 64 ||
        cap.getInt() < offset.getInt() || shape(tile)[0] > (cap.getInt() - offset.getInt()) / 4)
      return op->emitOpError("misaligned or out-of-bounds VMEM offset");
  }
  return success();
}

LogicalResult LoadOp::verify() { return verifyVector(*this, getResult(), 0); }
LogicalResult SpillOp::verify() {
  if (!validShape(getInput()) || shape(getStorage()) != shape(getInput()))
    return emitOpError("expected a matching FP32 spill buffer");
  return success();
}

LogicalResult ReloadOp::verify() {
  auto spill = getStorage().getDefiningOp<SpillOp>();
  if (!spill || spill.getInput().getType() != getResult().getType() ||
      number(spill, "tile_index") != number(*this, "tile_index"))
    return emitOpError("expected a matching spill in the same tile");
  return verifyVector(*this, getResult(), 0);
}

// Check allocation independently of the allocator's choice of physical slot.
// The last store in the block sees the entire schedule, including its drain.
LogicalResult StoreOp::verify() {
  if (failed(verifyVector(*this, getInput(), 2)))
    return failure();
  auto module = (*this)->getParentOfType<ModuleOp>();
  auto &body = *(*this)->getBlock();
  // Untiled input and legacy programs have no liveness annotations.
  if (!module->hasAttr("npu.serial") && !module->hasAttr("npu.peak_live_bytes"))
    return success();
  if (!isa<StoreOp>(body.getTerminator()->getPrevNode()))
    return emitOpError("expected a final vector store");
  if ((*this)->getNextNode() != body.getTerminator())
    return success();

  bool serial = number(module, "npu.serial");
  bool compactInputs = number(module, "npu.compact_inputs");
  if ((serial || compactInputs) && (!number(module, "npu.allow_spill") || !number(module, "npu.reuse")))
    return emitOpError("unexpected vector memory fallback");
  int64_t last = -1, ordinal = 0, stores = 0;
  bool scheduled = (*this)->hasAttr("step");
  for (auto *op : vectorOrder(body, true)) {
    int64_t tile = number(op, "tile_index", -1);
    if (tile < 0 || tile >= number(module, "npu.tiles") || (isa<StoreOp>(op) && tile != stores++))
      return op->emitError("invalid vector tile index or store order");
    for (auto input : op->getOperands())
      if (!input.getType().isF32() &&
          (!input.getDefiningOp() || number(input.getDefiningOp(), "tile_index", -1) != tile))
        return op->emitError("unexpected cross-tile vector operand");
    if (!serial && isa<SpillOp, ReloadOp>(op))
      return op->emitError("spill transfers require serial steps");
    if (scheduled != op->hasAttr("step"))
      return op->emitError("incomplete vector schedule");
    if (scheduled) {
      int64_t step = number(op, "step");
      if (step < last || (serial && step != ordinal++))
        return op->emitError("invalid pipeline step order");
      last = step;
    }
  }
  if (stores != number(module, "npu.tiles"))
    return emitOpError("missing vector tile store");

  int64_t bytes = shape(getInput())[0] * 4;
  std::map<int64_t, int64_t> vmem, scratch;
  std::multiset<int64_t> liveEnds;
  int64_t peak = 0;
  for (const auto &life : vectorLifetimes(body, serial, compactInputs)) {
    auto *op = life.op;
    if (number(op, "live_begin", -1) != life.begin || number(op, "live_end", -1) != life.end)
      return op->emitError("invalid buffer lifetime");
    bool hbm = life.external();
    int64_t offset = number(op, hbm ? "hbm_offset" : "offset", -1);
    int64_t cap = number(module, hbm ? "npu.spill_bytes" : "npu.bytes");
    if (offset < 0 || offset % (hbm ? 4 : 64) || cap < offset || bytes > cap - offset)
      return op->emitError("misaligned or out-of-bounds buffer");
    if (!hbm) {
      liveEnds.erase(liveEnds.begin(), liveEnds.lower_bound(life.begin));
      liveEnds.insert(life.end);
      peak = std::max<int64_t>(peak, liveEnds.size());
    }
    auto &occupied = hbm ? scratch : vmem;
    // All tiles have the same width. Retain the most recent end for each address.
    for (auto it = occupied.upper_bound(offset - bytes);
         it != occupied.end() && it->first < offset + bytes; ++it)
      if (it->second >= life.begin)
        return op->emitError("overlapping live buffers");
    occupied[offset] = life.end;
  }
  int64_t used = vmem.empty() ? 0 : vmem.rbegin()->first + bytes;
  int64_t spilled = scratch.empty() ? 0 : scratch.rbegin()->first + bytes;
  if (used != number(module, "npu.bytes", -1) || spilled != number(module, "npu.spill_bytes", -1) ||
      peak * bytes != number(module, "npu.peak_live_bytes", -1) ||
      used - int64_t(vmem.size()) * bytes != number(module, "npu.padding_bytes", -1))
    return emitOpError("inconsistent vector allocation statistics");
  return success();
}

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
LogicalResult MinOp::verify() { return verifyVPU(*this); }
LogicalResult PowOp::verify() { return verifyVPU(*this); }
LogicalResult CmpLtOp::verify() { return verifyVPU(*this); }
LogicalResult CmpLeOp::verify() { return verifyVPU(*this); }
LogicalResult CmpGtOp::verify() { return verifyVPU(*this); }
LogicalResult CmpGeOp::verify() { return verifyVPU(*this); }
LogicalResult CmpEqOp::verify() { return verifyVPU(*this); }
LogicalResult CmpNeOp::verify() { return verifyVPU(*this); }
LogicalResult NegOp::verify() { return verifyVPU(*this); }
LogicalResult AbsOp::verify() { return verifyVPU(*this); }
LogicalResult ExpOp::verify() { return verifyVPU(*this); }
LogicalResult LogOp::verify() { return verifyVPU(*this); }
LogicalResult SqrtOp::verify() { return verifyVPU(*this); }
LogicalResult RsqrtOp::verify() { return verifyVPU(*this); }
LogicalResult TanhOp::verify() { return verifyVPU(*this); }
LogicalResult SigmoidOp::verify() { return verifyVPU(*this); }
LogicalResult SinOp::verify() { return verifyVPU(*this); }
LogicalResult CosOp::verify() { return verifyVPU(*this); }
LogicalResult TanOp::verify() { return verifyVPU(*this); }
LogicalResult AsinOp::verify() { return verifyVPU(*this); }
LogicalResult AcosOp::verify() { return verifyVPU(*this); }
LogicalResult AtanOp::verify() { return verifyVPU(*this); }
LogicalResult SinhOp::verify() { return verifyVPU(*this); }
LogicalResult CoshOp::verify() { return verifyVPU(*this); }
LogicalResult ErfOp::verify() { return verifyVPU(*this); }
LogicalResult ErfcOp::verify() { return verifyVPU(*this); }
LogicalResult Exp2Op::verify() { return verifyVPU(*this); }
LogicalResult Log2Op::verify() { return verifyVPU(*this); }
LogicalResult Expm1Op::verify() { return verifyVPU(*this); }
LogicalResult Log1pOp::verify() { return verifyVPU(*this); }
LogicalResult ReciprocalOp::verify() { return verifyVPU(*this); }
LogicalResult FloorOp::verify() { return verifyVPU(*this); }
LogicalResult CeilOp::verify() { return verifyVPU(*this); }
LogicalResult RoundOp::verify() { return verifyVPU(*this); }
LogicalResult TruncOp::verify() { return verifyVPU(*this); }
LogicalResult SignOp::verify() { return verifyVPU(*this); }
LogicalResult IsinfOp::verify() { return verifyVPU(*this); }
LogicalResult IsnanOp::verify() { return verifyVPU(*this); }
LogicalResult Atan2Op::verify() { return verifyVPU(*this); }
LogicalResult FmodOp::verify() { return verifyVPU(*this); }
LogicalResult ReduceSumOp::verify() { return verifyVPU(*this); }
LogicalResult ReduceMaxOp::verify() { return verifyVPU(*this); }
LogicalResult ReduceMinOp::verify() { return verifyVPU(*this); }
LogicalResult ReduceMeanOp::verify() { return verifyVPU(*this); }
LogicalResult FmaOp::verify() { return verifyVPU(*this); }
LogicalResult SelectOp::verify() { return verifyVPU(*this); }

} // namespace npu
