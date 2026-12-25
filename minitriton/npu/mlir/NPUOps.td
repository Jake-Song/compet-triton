// MiniTriton NPU dialect. One function describes a single grid program.
// The runtime supplies its output tile coordinates and masks boundary accesses.
include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/CommonTypeConstraints.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def NPU_Dialect : Dialect {
  let name = "npu";
  let cppNamespace = "::npu";
  let useDefaultTypePrinterParser = 1;
}

def DMAToken : TypeDef<NPU_Dialect, "Token"> {
  let mnemonic = "token";
  let summary = "Completion of an asynchronous pair of input transfers";
}

class NPU_Op<string mnemonic, list<Trait> traits = []> : Op<NPU_Dialect, mnemonic, traits>;
def Matrix : 2DTensorOf<[F32]>;
def Tile : 1DTensorOf<[F32]>;
def LaneInput : AnyTypeOf<[Tile, F32]>;
def Positive : ConfinedAttr<I64Attr, [IntPositive]>;
def Offset : ConfinedAttr<I64Attr, [IntNonNegative]>;

// A whole-function GEMM. Bias and activation apply after the last reduction.
def MatmulOp : NPU_Op<"matmul"> {
  let arguments = (ins Matrix:$a, Matrix:$b, Optional<AnyTensor>:$bias,
                       StrAttr:$activation, OptionalAttr<DenseI64ArrayAttr>:$tile,
                       OptionalAttr<Positive>:$stages);
  let results = (outs Matrix:$result);
  let hasVerifier = 1;
}

// Whole tensors with trailing matrix dimensions and broadcast batch axes.
def BatchMatmulOp : NPU_Op<"batch_matmul"> {
  let arguments = (ins AnyRankedTensor:$a, AnyRankedTensor:$b);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

// Attention normalizes a row of logits with optional masking. A fully
// masked row contributes zero to the following value product.
def AttentionSoftmaxOp : NPU_Op<"attention_softmax"> {
  let arguments = (ins AnyRankedTensor:$scores, Optional<AnyRankedTensor>:$mask,
                       BoolAttr:$causal);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

def EmbeddingOp : NPU_Op<"embedding"> {
  let arguments = (ins AnyRankedTensor:$table, AnyRankedTensor:$ids);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

// A program reads one reduction domain, in the original row-major order.
// Dropped axes and keepdim are distinguished by the result tensor type.
def TensorReduceOp : NPU_Op<"tensor_reduce"> {
  let arguments = (ins AnyRankedTensor:$input, StrAttr:$kind,
                       DenseI64ArrayAttr:$axes, Offset:$correction);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

// Values and indices share the same stable ordering. Each live result
// has its own typed entry, so an unused return value costs no HBM traffic.
def OrderOp : NPU_Op<"order"> {
  let arguments = (ins AnyRankedTensor:$input, Offset:$axis, BoolAttr:$topk,
                       BoolAttr:$descending, BoolAttr:$sorted, BoolAttr:$indices);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

def PrefixScanOp : NPU_Op<"prefix_scan", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input, StrAttr:$kind, Offset:$axis,
                       BoolAttr:$indices, BoolAttr:$reverse, BoolAttr:$exclusive);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

def ConcatOp : NPU_Op<"concat", [Pure]> {
  let arguments = (ins Variadic<AnyRankedTensor>:$inputs, Offset:$axis, BoolAttr:$stack);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

// Per-input-axis affine coordinates. A zero step selects one element
// and drops that axis, while -1 reverses a retained dimension.
def TensorSliceOp : NPU_Op<"tensor_slice", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input, DenseI64ArrayAttr:$starts,
                       DenseI64ArrayAttr:$steps);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

// Scalar VPU intrinsics without a matching upstream MLIR math operation.
// They stay inside linalg.generic so neighboring pointwise regions can fuse.
def ScalarMathOp : NPU_Op<"scalar_math", [Pure]> {
  let arguments = (ins F32:$input, StrAttr:$kind);
  let results = (outs AnyTypeOf<[F32, I1]>:$result);
  let hasVerifier = 1;
}

// Functional updates return a new buffer. A scalar fill and tensor
// updates are mutually exclusive.
def IndexedOp : NPU_Op<"indexed"> {
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$ids,
                       Optional<AnyRankedTensor>:$updates, StrAttr:$kind,
                       Offset:$axis, OptionalAttr<AnyAttr>:$fill);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

// Physical 3D allocation [slots, rows, columns]. C slots retire at store completion.
def AllocOp : NPU_Op<"vmem_alloc"> {
  let arguments = (ins Offset:$offset, Positive:$phase);
  let results = (outs MemRefOf<[F32]>:$buffer);
  let hasVerifier = 1;
}
def ZeroOp : NPU_Op<"zero"> {
  let arguments = (ins MemRefOf<[F32]>:$dest);
  let results = (outs Matrix:$result);
  let hasVerifier = 1;
}
def Load2DOp : NPU_Op<"dma_load_2d"> {
  let arguments = (ins Matrix:$a, Matrix:$b, MemRefOf<[F32]>:$aRing,
                       MemRefOf<[F32]>:$bRing, Offset:$kTile, Offset:$slot);
  let results = (outs DMAToken:$ticket);
  let hasVerifier = 1;
}
def WaitOp : NPU_Op<"wait"> {
  let arguments = (ins DMAToken:$ticket);
  let results = (outs Matrix:$lhs, Matrix:$rhs);
  let hasVerifier = 1;
}
def MXUOp : NPU_Op<"mxu_matmul"> {
  let arguments = (ins Matrix:$lhs, Matrix:$rhs, Matrix:$acc);
  let results = (outs Matrix:$result);
  let hasVerifier = 1;
}
// Each input ends a contiguous K slice on a distinct logical core.
// Gather in slice order onto core zero of this output tile's assigned set.
def ReduceOp : NPU_Op<"reduce"> {
  let arguments = (ins Variadic<Matrix>:$partials);
  let results = (outs Matrix:$result);
  let hasVerifier = 1;
}
def BiasOp : NPU_Op<"vpu_bias"> {
  let arguments = (ins Matrix:$acc, AnyTensor:$bias);
  let results = (outs Matrix:$result);
  let hasVerifier = 1;
}
def ReluOp : NPU_Op<"vpu_relu"> {
  let arguments = (ins Matrix:$input, StrAttr:$mode);
  let results = (outs Matrix:$result);
  let hasVerifier = 1;
}
def Store2DOp : NPU_Op<"dma_store_2d"> {
  let arguments = (ins Matrix:$input);
  let results = (outs Matrix:$result);
  let hasVerifier = 1;
}

// Vector SSA operations. Tiling changes their result types. VMEM placement
// annotates definitions, so all uses share one physical location.
def LoadOp : NPU_Op<"dma_load"> {
  let hasVerifier = 1;
  let arguments = (ins StrAttr:$hbm);
  let results = (outs Tile:$result);
}
// A spill creates a private HBM allocation; reloads consume that exact SSA
// handle. Neither operation changes the external kernel parameter list.
def SpillOp : NPU_Op<"spill"> {
  let arguments = (ins Tile:$input);
  let results = (outs MemRefOf<[F32]>:$storage);
  let hasVerifier = 1;
}
def ReloadOp : NPU_Op<"reload"> {
  let arguments = (ins MemRefOf<[F32]>:$storage);
  let results = (outs Tile:$result);
  let hasVerifier = 1;
}
class BinaryOp<string mnemonic> : NPU_Op<mnemonic> {
  let arguments = (ins LaneInput:$lhs, LaneInput:$rhs);
  let results = (outs Tile:$result);
  let hasVerifier = 1;
}
def AddOp : BinaryOp<"vpu_add">;
def SubOp : BinaryOp<"vpu_sub">;
def MulOp : BinaryOp<"vpu_mul">;
def DivOp : BinaryOp<"vpu_div">;
def MaxOp : BinaryOp<"vpu_max">;
class UnaryOp<string mnemonic> : NPU_Op<mnemonic> {
  let arguments = (ins Tile:$input);
  let results = (outs Tile:$result);
  let hasVerifier = 1;
}
def MinOp : BinaryOp<"vpu_min">;
def PowOp : BinaryOp<"vpu_pow">;
def CmpLtOp : BinaryOp<"vpu_cmplt">;
def CmpLeOp : BinaryOp<"vpu_cmple">;
def CmpGtOp : BinaryOp<"vpu_cmpgt">;
def CmpGeOp : BinaryOp<"vpu_cmpge">;
def CmpEqOp : BinaryOp<"vpu_cmpeq">;
def CmpNeOp : BinaryOp<"vpu_cmpne">;
def NegOp : UnaryOp<"vpu_neg">;
def AbsOp : UnaryOp<"vpu_abs">;
def ExpOp : UnaryOp<"vpu_exp">;
def LogOp : UnaryOp<"vpu_log">;
def SqrtOp : UnaryOp<"vpu_sqrt">;
def RsqrtOp : UnaryOp<"vpu_rsqrt">;
def TanhOp : UnaryOp<"vpu_tanh">;
def SigmoidOp : UnaryOp<"vpu_sigmoid">;
def SinOp : UnaryOp<"vpu_sin">;
def CosOp : UnaryOp<"vpu_cos">;
def TanOp : UnaryOp<"vpu_tan">;
def AsinOp : UnaryOp<"vpu_asin">;
def AcosOp : UnaryOp<"vpu_acos">;
def AtanOp : UnaryOp<"vpu_atan">;
def SinhOp : UnaryOp<"vpu_sinh">;
def CoshOp : UnaryOp<"vpu_cosh">;
def ErfOp : UnaryOp<"vpu_erf">;
def ErfcOp : UnaryOp<"vpu_erfc">;
def Exp2Op : UnaryOp<"vpu_exp2">;
def Log2Op : UnaryOp<"vpu_log2">;
def Expm1Op : UnaryOp<"vpu_expm1">;
def Log1pOp : UnaryOp<"vpu_log1p">;
def ReciprocalOp : UnaryOp<"vpu_reciprocal">;
def FloorOp : UnaryOp<"vpu_floor">;
def CeilOp : UnaryOp<"vpu_ceil">;
def RoundOp : UnaryOp<"vpu_round">;
def TruncOp : UnaryOp<"vpu_trunc">;
def SignOp : UnaryOp<"vpu_sign">;
def IsinfOp : UnaryOp<"vpu_isinf">;
def IsnanOp : UnaryOp<"vpu_isnan">;
def Atan2Op : BinaryOp<"vpu_atan2">;
def FmodOp : BinaryOp<"vpu_fmod">;
// Each block reduction broadcasts its result to all lanes. Keep the row intact.
def ReduceSumOp : UnaryOp<"vpu_reduce_sum">;
def ReduceMaxOp : UnaryOp<"vpu_reduce_max">;
def ReduceMinOp : UnaryOp<"vpu_reduce_min">;
def ReduceMeanOp : UnaryOp<"vpu_reduce_mean">;
def FmaOp : NPU_Op<"vpu_fma"> {
  let arguments = (ins LaneInput:$a, LaneInput:$b, LaneInput:$c);
  let results = (outs Tile:$result);
  let hasVerifier = 1;
}
def SelectOp : NPU_Op<"vpu_select"> {
  let arguments = (ins LaneInput:$cond, LaneInput:$lhs, LaneInput:$rhs);
  let results = (outs Tile:$result);
  let hasVerifier = 1;
}
def StoreOp : NPU_Op<"dma_store"> {
  let hasVerifier = 1;
  let arguments = (ins Tile:$input, StrAttr:$hbm);
}

// Explicit multidimensional tile SSA. These operations participate in scf
// regions before physical VMEM allocation and instruction selection.
class TileCompute<string name> : NPU_Op<name> {
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$kind);
  let results = (outs AnyType:$result);
}
def TileComputeOp : TileCompute<"tile_compute">;
def TileLoadOp : TileCompute<"dma_load_tile">;
def TileTransposeOp : TileCompute<"tile_transpose">;
def TileProductOp : NPU_Op<"mxu_tile_matmul"> {
  let arguments = (ins Matrix:$lhs, Matrix:$rhs, StrAttr:$kind);
  let results = (outs Matrix:$result);
}
def TileStoreOp : NPU_Op<"dma_store_tile"> {
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$kind);
}
// Indexed accesses carry an HBM binding and SSA operands for the offset,
// predicate and value. Atomic instructions also return the previous value.
def GatherOp : TileCompute<"dma_gather">;
def ScatterOp : NPU_Op<"dma_scatter"> {
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$kind);
}
def AtomicOp : TileCompute<"atomic">;
def BatchProductOp : TileCompute<"mxu_batch_matmul">;
