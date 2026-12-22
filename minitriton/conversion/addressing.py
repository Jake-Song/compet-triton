"""Prove the addressing convention of the contiguous vector DMA engine."""

from __future__ import annotations

from minitriton.ir.ops import Module, Value
from minitriton.ir.types import I32, PointerType, TensorType


class IndexedAccess(ValueError):
    """An access needs explicit per-lane addressing instead of implicit DMA."""


def _unsplat(v: Value) -> Value:
    while v.defining_op and v.defining_op.opcode == "tt.splat":
        v = v.defining_op.operands[0]
    return v


def pointer_parts(ptr: Value) -> tuple[Value, list[Value]]:
    """Decompose both hoisted and flat TTIR pointers, retaining every offset."""
    offsets = []
    ptr = _unsplat(ptr)
    while ptr.defining_op:
        if ptr.defining_op.opcode != "tt.addptr":
            raise ValueError(f"Unsupported address producer {ptr.defining_op.opcode}")
        base, offset = ptr.defining_op.operands
        offsets.append(offset)
        ptr = _unsplat(base)
    ty = ptr.ty.elem_type if isinstance(ptr.ty, TensorType) else ptr.ty
    if not isinstance(ty, PointerType):
        raise TypeError("Memory operations require a pointer")
    return ptr, offsets[::-1]


def _affine(v: Value) -> tuple[int, int, int]:
    """Return coefficients of (program_id(0), lane, 1), or decline the fast path."""
    op = _unsplat(v).defining_op
    if op:
        if op.opcode == "tt.get_program_id" and op.attrs["axis"] == "x":
            return 1, 0, 0
        if op.opcode == "tt.make_range":
            return 0, 1, op.attrs["start"]
        if op.opcode == "arith.constant" and type(op.attrs["value"]) is int:
            return 0, 0, op.attrs["value"]
        if op.opcode in ("arith.addi", "arith.subi", "arith.muli", "arith.shli"):
            a, b = map(_affine, op.operands)
            if op.opcode in ("arith.addi", "arith.subi"):
                sign = 1 if op.opcode == "arith.addi" else -1
                return tuple(x + sign * y for x, y in zip(a, b))
            if op.opcode == "arith.muli" and a[:2] == (0, 0):
                a, b = b, a
            if b[:2] == (0, 0):
                scale = b[2]
                if op.opcode == "arith.shli":
                    if not 0 <= scale < 32:
                        raise IndexedAccess("Invalid index shift")
                    scale = 1 << scale
                return tuple(x * scale for x in a)
    raise IndexedAccess("Nonlinear or indirect vector address")


def linear_length(module: Module) -> str | None:
    """The VLIW backend implements exactly one contiguous interval per block.

    A scalar block reduction is the one exception to the addressing rule.
    For all lane accesses both the mask and address must be proven equivalent.
    """
    bounds = set()
    for op in module.function.body.ops:
        if op.opcode not in ("tt.load", "tt.store"):
            continue
        ptr = op.operands[0]
        _, offsets = pointer_parts(ptr)
        coeffs = [0, 0, 0]
        for offset in offsets:
            coeffs = [a + b for a, b in zip(coeffs, _affine(offset))]
        if isinstance(ptr.ty, PointerType):
            if op.opcode == "tt.store" and len(op.operands) == 2 and coeffs == [1, 0, 0]:
                continue
            raise IndexedAccess("Scalar access requires an explicit offset")
        if len(ptr.ty.shape) != 1 or coeffs != [ptr.ty.numel, 1, 0]:
            raise IndexedAccess("Noncontiguous vector address")
        mask_pos = 1 if op.opcode == "tt.load" else 2
        if len(op.operands) <= mask_pos:
            bounds.add(None)
            continue
        cmp = op.operands[mask_pos].defining_op
        if not cmp or cmp.opcode != "arith.cmpi" or cmp.attrs["predicate"] != "slt":
            raise IndexedAccess("Noncanonical vector predicate")
        lhs, rhs = cmp.operands
        rhs = _unsplat(rhs)
        if list(_affine(lhs)) != coeffs or rhs.defining_op or rhs.ty != I32:
            raise IndexedAccess("Mask is not the common prefix of this block")
        bounds.add(rhs.name[1:])
        if len(op.operands) == 3 and op.opcode == "tt.load":
            other = _unsplat(op.operands[2]).defining_op
            if not other or other.opcode != "arith.constant":
                raise IndexedAccess("A dynamic fill needs per-lane selection")
    if len(bounds) > 1:
        raise IndexedAccess("Inconsistent load and store masks")
    return next(iter(bounds), None)
