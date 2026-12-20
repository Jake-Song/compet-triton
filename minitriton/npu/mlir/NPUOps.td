// MiniTriton NPU dialect. One function describes a single grid program.
// The runtime supplies its output tile coordinates and masks boundary accesses.
include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/CommonTypeConstraints.td"

def NPU_Dialect : Dialect {
  let name = "npu";
  let cppNamespace = "::npu";
  let useDefaultTypePrinterParser = 1;
}

def DMAToken : TypeDef<NPU_Dialect, "Token"> {
  let mnemonic = "token";
  let summary = "Completion of an asynchronous pair of input transfers";
}

class NPU_Op<string mnemonic> : Op<NPU_Dialect, mnemonic>;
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
def FmaOp : NPU_Op<"vpu_fma"> {
  let arguments = (ins LaneInput:$a, LaneInput:$b, LaneInput:$c);
  let results = (outs Tile:$result);
  let hasVerifier = 1;
}
def StoreOp : NPU_Op<"dma_store"> {
  let hasVerifier = 1;
  let arguments = (ins Tile:$input, StrAttr:$hbm);
}
