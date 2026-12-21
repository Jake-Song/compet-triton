"""Verify an explicit tiled contraction before sharing the whole-matrix NPU passes."""

from __future__ import annotations

from dataclasses import dataclass

from minitriton.ir.elementwise import VPU_OPS
from minitriton.ir.ops import Function, Module, Value
from minitriton.ir.types import F32, TensorType, dot_type


@dataclass(frozen=True)
class TileLaunch:
    tile: tuple[int, int, int]
    grid: tuple[int, int]
    scalars: tuple[tuple[int, int], ...]

    def validate(self, grid, args):
        if grid not in (self.grid, (*self.grid, 1)):
            raise ValueError(f"Expected output tile grid {self.grid}")
        if any(args[i] != value for i, value in self.scalars):
            raise ValueError("Static tile loop arguments changed. Recompile for the new dimensions.")


def _is_origin(v: Value, axis: str, size: int) -> bool:
    op = v.defining_op
    if not op:
        return False
    if op.opcode in ("arith.muli", "arith.shli"):
        pid, factor = op.operands
        if op.opcode == "arith.muli" and pid.defining_op and pid.defining_op.opcode == "arith.constant":
            pid, factor = factor, pid
        constant = factor.defining_op
        if not constant or constant.opcode != "arith.constant":
            return False
        stride = constant.attrs["value"]
        if op.opcode == "arith.shli":
            stride = 1 << stride
        if stride != size:
            return False
        op = pid.defining_op
    elif size != 1:
        return False
    return op is not None and op.opcode == "tt.get_program_id" and op.attrs["axis"] == axis


def is_canonical_gemm_tile(module: Module) -> bool:
    """Return True when a tiled module looks like a single-GEMM K-loop candidate.

    Complex explicit tile kernels (e.g. FlashAttention, fused tiled MLPs, tiled 2D
    softmax/layernorm, multi-output or transposed tile kernels) return False and
    lower directly through `tile_program.lower_tile_program`.
    """
    ops = module.function.body.ops
    stores = [op for op in ops if op.opcode in ("tt.store", "tt.store_tile")]
    if len(stores) != 1 or stores[0].opcode != "tt.store_tile" or len(stores[0].operands) != 4:
        return False
    dots = [op for op in ops if op.opcode == "tt.dot"]
    if not dots:
        return False
    if any(op.opcode in ("tt.for", "tt.if", "tt.trans", "tt.full", "arith.select", "arith.cmpi") or op.opcode.startswith("tt.reduce_")
           for op in ops):
        return False
    zeros = [op for op in ops if op.opcode == "tt.zeros"]
    if len(zeros) != 1:
        return False
    # Every dot must directly consume two 2D load_tiles from the same (A, B) buffers.
    pair = None
    for dot in dots:
        lhs, rhs = dot.operands
        if (not lhs.defining_op or lhs.defining_op.opcode != "tt.load_tile" or len(lhs.defining_op.operands) != 3 or
                not rhs.defining_op or rhs.defining_op.opcode != "tt.load_tile" or len(rhs.defining_op.operands) != 3):
            return False
        cur = (lhs.defining_op.operands[0], rhs.defining_op.operands[0])
        if pair is None:
            pair = cur
        elif cur != pair:
            return False
    return True


def lift_tiles(module: Module) -> tuple[Module, TileLaunch]:
    """Prove that each program writes one C tile with a complete ordered K reduction.

    The static loop has been unrolled into SSA. Match its data dependencies, not
    variable names. Padding of partial A/B tiles and cropped stores belong to the
    native matrix schedule. Never silently drop offsets or partial K iterations.
    """
    fn = module.function
    stores = [op for op in fn.body.ops if op.opcode in ("tt.store", "tt.store_tile")]
    if len(stores) != 1 or stores[0].opcode != "tt.store_tile" or len(stores[0].operands) != 4:
        raise ValueError("Expected a single 2D store_tile")
    out, row, col, root = stores[0].operands
    if not isinstance(root.ty, TensorType) or len(root.ty.shape) != 2 or out.defining_op:
        raise ValueError("Expected a rank-2 output tile and a direct output buffer")
    bm, bn = root.ty.shape
    if not _is_origin(row, "x", bm) or not _is_origin(col, "y", bn):
        raise ValueError("Output tile offsets must be program_id(0)*BM and program_id(1)*BN")

    dots = [op for op in fn.body.ops if op.opcode == "tt.dot"]
    if not dots:
        raise ValueError("Expected a tiled dot loop")
    bk = dots[0].operands[0].ty.shape[1]
    inputs = []
    for i, dot in enumerate(dots):
        if dot.result.ty != root.ty:
            raise ValueError("Inconsistent output tile shape")
        for side, operand in enumerate(dot.operands):
            load = operand.defining_op
            if not load or load.opcode != "tt.load_tile" or len(load.operands) != 3:
                raise ValueError("Expected two load_tile operands per dot")
            ptr, x, y = load.operands
            expected = (bk, bn) if side else (bm, bk)
            origin, offset = (y, x) if side else (x, y)
            if (ptr.defining_op or operand.ty.shape != expected or
                    not _is_origin(origin, "y" if side else "x", expected[side])):
                raise ValueError("Input tile offsets or shapes do not match the output tile")
            k = offset.defining_op
            if not k or k.opcode != "arith.constant" or k.attrs["value"] != i * bk:
                raise ValueError("K tile offsets must cover K in order with step BK")
            if i == 0:
                inputs.append(ptr)
            elif ptr is not inputs[side]:
                raise ValueError("K iterations must read the same matrix buffers")
    a, b = inputs
    m, k = a.ty.shape
    if b.ty.shape[0] != k or out.ty.shape != (m, b.ty.shape[1]):
        raise ValueError("Incompatible tiled matrix shapes")
    n = b.ty.shape[1]
    if len(dots) != (k + bk - 1) // bk:
        raise ValueError("Tile loop must cover the full K dimension")

    # Follow the accumulator SSA chain through all unrolled iterations.
    zeros = [op.result for op in fn.body.ops if op.opcode == "tt.zeros"]
    if len(zeros) != 1 or zeros[0].ty != root.ty:
        raise ValueError("Expected one zero accumulator of shape (BM, BN)")
    acc = zeros[0]
    for dot in dots:
        uses = [op for op in fn.body.ops if op.opcode == "arith.addf" and
                ((op.operands[0] is acc and op.operands[1] is dot.result) or
                 (op.operands[1] is acc and op.operands[0] is dot.result))]
        if len(uses) != 1:
            raise ValueError("Expected one accumulator update per K tile")
        acc = uses[0].result

    body = Function(fn.name, params=fn.params)
    def load(ptr):
        return body.add_op("tt.load", [ptr], TensorType(ptr.ty.shape, F32)).result

    lhs, rhs = load(a), load(b)
    result_ty = dot_type(lhs.ty, rhs.ty)
    full = body.add_op("tt.dot", [lhs, rhs], result_ty).result
    mapped = {id(acc): full}

    def lift(v):
        if id(v) in mapped:
            return mapped[id(v)]
        op = v.defining_op
        if not op:
            raise ValueError("Unexpected tile epilogue parameter")
        if op.opcode == "tt.load_tile":
            ptr, *idx = op.operands
            column = len(idx) == 1
            if (ptr.defining_op or ptr.ty.shape != ((n,) if column else (m, n)) or
                    v.ty.shape != ((bn,) if column else (bm, bn)) or
                    not _is_origin(idx[-1], "y", bn) or (not column and not _is_origin(idx[0], "x", bm))):
                raise ValueError("Invalid tile epilogue load")
            lifted = load(ptr)
        elif op.opcode == "arith.constant":
            lifted = body.add_op(op.opcode, [], result_ty, dict(op.attrs)).result
        elif op.opcode == "tt.broadcast" or (op.opcode in VPU_OPS and not op.opcode.startswith("tt.reduce_")):
            lifted = body.add_op(op.opcode, [lift(x) for x in op.operands], result_ty).result
        else:
            raise ValueError(f"Unsupported tile epilogue {op.opcode}")
        mapped[id(v)] = lifted
        return lifted

    value = lift(root)
    if not any(any(v is full for v in op.operands) for op in body.body.ops) and value is not full:
        raise ValueError("Output must consume the complete K accumulator")
    body.add_op("tt.store", [out, value])
    body.add_op("tt.return")
    scalars = tuple((i, p.attrs["tt.specialized"]) for i, p in enumerate(fn.params) if "tt.specialized" in p.attrs)
    return Module(body), TileLaunch((bm, bn, bk), ((m + bm - 1) // bm, (n + bn - 1) // bn), scalars)
