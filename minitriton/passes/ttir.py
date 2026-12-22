"""Layer 2: Core hardware-agnostic MLIR/TTIR optimization passes.

Implements standard MLIR middle-end passes:
- `CanonicalizePass` (Constant Folding, Algebraic Simplification, Strength Reduction)
- `HoistScalarAddPtrPass` (LICM-style hoisting of scalar pointer base out of tensor addptr)
- `FMAFusionPass` (Pattern rewrite: `arith.mulf` + `arith.addf` -> `arith.fma`)
- `CSEPass` (Commutative-aware Common Subexpression Elimination)
- `DCEPass` (Dead Code Elimination)
"""

from __future__ import annotations

import copy
from typing import Any

from minitriton.ir.elementwise import VPU_OPS
from minitriton.ir.ops import Module, Op, Value
from minitriton.ir.types import I32, PointerType, ScalarType, TensorType
from minitriton.passes.pass_manager import Pass, PassManager

_SIDE_EFFECT_OPS = frozenset({"tt.store", "tt.store_tile", "tt.index_store", "tt.block_store", "tt.atomic", "tt.return"})

_COMMUTATIVE_OPS = frozenset(
    {
        "arith.addi",
        "arith.muli",
        "arith.addf",
        "arith.mulf",
        "arith.maximumf",
        "arith.minimumf",
        "arith.cmpf_eq",
        "arith.cmpf_ne",
    }
)

_PURE_CSE_OPS = frozenset(
    {
        "arith.constant",
        "arith.addi",
        "arith.subi",
        "arith.muli",
        "arith.shli",
        "arith.addf",
        "arith.subf",
        "arith.mulf",
        "arith.divf",
        "arith.maximumf",
        "arith.fma",
        "arith.cmpi",
        *VPU_OPS,
        "tt.get_program_id",
        "tt.make_range",
        "tt.splat",
        "tt.broadcast",
        "tt.trans",
        "tt.addptr",
    }
)


def _replace_all_uses(ops: list[Op], old: Value, new: Value) -> None:
    for op in ops:
        op.operands = [new if v is old else v for v in op.operands]


def _const_value(v: Value) -> int | float | None:
    """Return constant value for both scalar and dense tensor `arith.constant`."""
    if v.defining_op is not None and v.defining_op.opcode == "arith.constant":
        return v.defining_op.attrs["value"]
    return None


def _is_power_of_two_int(val: int | float | None) -> int | None:
    if isinstance(val, int) and val >= 2 and (val & (val - 1)) == 0:
        return val.bit_length() - 1
    return None


def _use_count(ops: list[Op], val: Value) -> int:
    return sum(1 for op in ops for operand in op.operands if operand is val)


class CanonicalizePass(Pass):
    """Constant folding, algebraic simplification, strength reduction, and splat folding."""

    name = "ttir.canonicalize"

    def run(self, module: Module) -> Module:
        fn = module.function
        ops = fn.body.ops
        new_ops: list[Op] = []

        for idx, op in enumerate(ops):
            rest = ops[idx + 1 :]

            # 1. Fold `tt.splat(arith.constant c)` -> `arith.constant dense<c>`
            if op.opcode == "tt.splat" and op.result is not None:
                c = _const_value(op.operands[0])
                if c is not None and isinstance(op.result.ty, TensorType):
                    op.opcode = "arith.constant"
                    op.operands = []
                    op.attrs = {"value": c}
                    new_ops.append(op)
                    continue

            # 1b. Algebraic involution cancellations: neg(neg(x)) -> x, trans(trans(x)) -> x
            if op.opcode in ("arith.negf", "tt.trans") and op.result is not None:
                src = op.operands[0]
                if src.defining_op is not None and src.defining_op.opcode == op.opcode:
                    _replace_all_uses(rest, op.result, src.defining_op.operands[0])
                    continue
                if op.opcode == "arith.negf":
                    c = _const_value(src)
                    if c is not None:
                        op.opcode = "arith.constant"
                        op.operands = []
                        op.attrs = {"value": -float(c)}
                        new_ops.append(op)
                        continue

            # 2. Pure constant folding on binary arithmetic ops
            if (
                op.opcode
                in (
                    "arith.addi",
                    "arith.subi",
                    "arith.muli",
                    "arith.shli",
                    "arith.addf",
                    "arith.subf",
                    "arith.mulf",
                    "arith.divf",
                    "arith.maximumf",
                    "arith.minimumf",
                    "math.powf",
                )
                and op.result is not None
            ):
                lhs, rhs = op.operands
                lc, rc = _const_value(lhs), _const_value(rhs)
                if lc is not None and rc is not None:
                    folded = _eval_binary_const(op.opcode, lc, rc)
                    if folded is not None:
                        op.opcode = "arith.constant"
                        op.operands = []
                        op.attrs = {"value": folded}
                        new_ops.append(op)
                        continue

                # 3. Algebraic identities & absorbing elements
                if op.opcode in ("arith.addi", "arith.addf"):
                    if rc == 0:
                        _replace_all_uses(rest, op.result, lhs)
                        continue
                    if lc == 0:
                        _replace_all_uses(rest, op.result, rhs)
                        continue

                elif op.opcode in ("arith.subi", "arith.subf"):
                    if rc == 0:
                        _replace_all_uses(rest, op.result, lhs)
                        continue
                    if lhs is rhs:
                        op.opcode = "arith.constant"
                        op.operands = []
                        op.attrs = {"value": 0.0 if op.opcode == "arith.subf" else 0}
                        new_ops.append(op)
                        continue

                elif op.opcode in ("arith.muli", "arith.mulf"):
                    if rc == 1:
                        _replace_all_uses(rest, op.result, lhs)
                        continue
                    if lc == 1:
                        _replace_all_uses(rest, op.result, rhs)
                        continue
                    if rc == 0 or lc == 0:
                        op.opcode = "arith.constant"
                        op.operands = []
                        op.attrs = {"value": 0.0 if op.opcode == "arith.mulf" else 0}
                        new_ops.append(op)
                        continue
                    # Strength reduction: float x * 2.0 -> x + x
                    if op.opcode == "arith.mulf":
                        if rc == 2.0:
                            op.opcode = "arith.addf"
                            op.operands = [lhs, lhs]
                        elif lc == 2.0:
                            op.opcode = "arith.addf"
                            op.operands = [rhs, rhs]
                    # Strength reduction: int x * 2^k -> x << k (when scalar i32)
                    elif op.opcode == "arith.muli" and op.result.ty == I32:
                        shift = _is_power_of_two_int(rc)
                        target_operand = lhs
                        if shift is None:
                            shift = _is_power_of_two_int(lc)
                            target_operand = rhs
                        if shift is not None:
                            sh_val = Value(fn.next_ssa_name("sh"), I32)
                            sh_op = Op("arith.constant", [], sh_val, {"value": shift})
                            sh_val.defining_op = sh_op
                            new_ops.append(sh_op)
                            op.opcode = "arith.shli"
                            op.operands = [target_operand, sh_val]

                elif op.opcode == "arith.divf":
                    if rc == 1.0:
                        _replace_all_uses(rest, op.result, lhs)
                        continue

                elif op.opcode in ("arith.maximumf", "arith.minimumf"):
                    if lhs is rhs:
                        _replace_all_uses(rest, op.result, lhs)
                        continue

                elif op.opcode == "math.powf":
                    if rc == 1.0:
                        _replace_all_uses(rest, op.result, lhs)
                        continue
                    if rc == 0.0:
                        op.opcode = "arith.constant"
                        op.operands = []
                        op.attrs = {"value": 1.0}
                        new_ops.append(op)
                        continue

            new_ops.append(op)

        fn.body.ops = new_ops
        return module


def _eval_binary_const(opcode: str, lc: int | float, rc: int | float) -> int | float | None:
    if opcode == "arith.addi":
        return int(lc) + int(rc)
    if opcode == "arith.subi":
        return int(lc) - int(rc)
    if opcode == "arith.muli":
        return int(lc) * int(rc)
    if opcode == "arith.shli":
        return int(lc) << int(rc)
    if opcode == "arith.addf":
        return float(lc) + float(rc)
    if opcode == "arith.subf":
        return float(lc) - float(rc)
    if opcode == "arith.mulf":
        return float(lc) * float(rc)
    if opcode == "arith.divf":
        return None if float(rc) == 0.0 else float(lc) / float(rc)
    if opcode == "arith.maximumf":
        return max(float(lc), float(rc))
    if opcode == "arith.minimumf":
        return min(float(lc), float(rc))
    if opcode == "math.powf":
        try:
            return float(lc) ** float(rc)
        except (OverflowError, ValueError, ZeroDivisionError):
            return None
    return None


class HoistScalarAddPtrPass(Pass):
    """LICM-style pointer hoisting: pull scalar block_start out of tensor `tt.addptr`.

    Transforms:
      %offs = arith.addi (tt.splat %base), %range
      %ptr  = tt.addptr (tt.splat %p), %offs
    Into:
      %p_base = tt.addptr %p, %base               (scalar — 1 op instead of per-tile!)
      %p_splat = tt.splat %p_base
      %ptr = tt.addptr %p_splat, %range
    """

    name = "ttir.hoist_scalar_addptr"

    def run(self, module: Module) -> Module:
        fn = module.function
        new_ops: list[Op] = []

        for op in fn.body.ops:
            if (
                op.opcode == "tt.addptr"
                and op.result is not None
                and isinstance(op.result.ty, TensorType)
                and isinstance(op.result.ty.elem_type, PointerType)
            ):
                ptr_tensor, off_tensor = op.operands
                ptr_def = ptr_tensor.defining_op
                off_def = off_tensor.defining_op

                if (
                    ptr_def is not None
                    and ptr_def.opcode == "tt.splat"
                    and isinstance(ptr_def.operands[0].ty, PointerType)
                    and off_def is not None
                    and off_def.opcode == "arith.addi"
                ):
                    o0, o1 = off_def.operands
                    scalar_base: Value | None = None
                    vec_off: Value | None = None
                    if o0.defining_op is not None and o0.defining_op.opcode == "tt.splat":
                        scalar_base, vec_off = o0.defining_op.operands[0], o1
                    elif o1.defining_op is not None and o1.defining_op.opcode == "tt.splat":
                        scalar_base, vec_off = o1.defining_op.operands[0], o0

                    if scalar_base is not None and vec_off is not None and scalar_base.ty == I32:
                        root_ptr = ptr_def.operands[0]
                        # Emit scalar `tt.addptr %root_ptr, %scalar_base`
                        p_base_val = Value(fn.next_ssa_name("pbase"), root_ptr.ty)
                        p_base_op = Op("tt.addptr", [root_ptr, scalar_base], p_base_val)
                        p_base_val.defining_op = p_base_op
                        new_ops.append(p_base_op)

                        # Emit `tt.splat %p_base_val`
                        splat_val = Value(fn.next_ssa_name("psplat"), op.result.ty)
                        splat_op = Op("tt.splat", [p_base_val], splat_val)
                        splat_val.defining_op = splat_op
                        new_ops.append(splat_op)

                        # Rewrite tensor addptr to use `%splat_val, %vec_off`
                        op.operands = [splat_val, vec_off]

            new_ops.append(op)

        fn.body.ops = new_ops
        return module


class FMAFusionPass(Pass):
    """MLIR Pattern Rewrite: fuse single-use `arith.mulf` + `arith.addf` into `arith.fma`."""

    name = "ttir.fma_fusion"

    def run(self, module: Module) -> Module:
        ops = module.function.body.ops

        for op in ops:
            if op.opcode != "arith.addf" or op.result is None:
                continue
            lhs, rhs = op.operands

            # Match `addf(mulf(a, b), c)` when mulf has a single use
            if lhs.defining_op is not None and lhs.defining_op.opcode == "arith.mulf" and _use_count(ops, lhs) == 1:
                a, b = lhs.defining_op.operands
                op.opcode = "arith.fma"
                op.operands = [a, b, rhs]
            elif rhs.defining_op is not None and rhs.defining_op.opcode == "arith.mulf" and _use_count(ops, rhs) == 1:
                a, b = rhs.defining_op.operands
                op.opcode = "arith.fma"
                op.operands = [a, b, lhs]

        return module


class CSEPass(Pass):
    """Commutative-aware Common Subexpression Elimination."""

    name = "common.cse"

    def run(self, module: Module) -> Module:
        ops = module.function.body.ops
        seen: dict[tuple[Any, ...], Value] = {}
        new_ops: list[Op] = []

        for idx, op in enumerate(ops):
            if op.opcode in _PURE_CSE_OPS and op.result is not None:
                op_ids = tuple(id(v) for v in op.operands)
                if op.opcode in _COMMUTATIVE_OPS:
                    op_ids = tuple(sorted(op_ids))
                elif op.opcode == "arith.fma":
                    # a * b + c is commutative in (a, b)
                    op_ids = (*sorted(op_ids[:2]), op_ids[2])

                key = (
                    op.opcode,
                    op_ids,
                    tuple(sorted(op.attrs.items())),
                    op.result.ty,
                )
                if key in seen:
                    _replace_all_uses(ops[idx + 1 :], op.result, seen[key])
                    continue
                seen[key] = op.result
            new_ops.append(op)

        module.function.body.ops = new_ops
        return module


class DCEPass(Pass):
    """Dead Code Elimination for unused pure ops."""

    name = "common.dce"

    def run(self, module: Module) -> Module:
        ops = module.function.body.ops
        changed = True
        while changed:
            changed = False
            used: set[int] = set()
            for op in ops:
                for v in op.operands:
                    used.add(id(v))
            kept: list[Op] = []
            for op in ops:
                if op.opcode in _SIDE_EFFECT_OPS or op.opcode == "tt.load":
                    kept.append(op)
                elif op.result is not None and id(op.result) in used:
                    kept.append(op)
                else:
                    changed = True
            ops = kept
        module.function.body.ops = ops
        return module


def run_ttir_pipeline(
    raw_ttir: Module,
    *,
    enable_fma_fusion: bool = True,
    enable_ptr_hoisting: bool = True,
) -> tuple[Module, PassManager]:
    """Run Layer 2 MLIR/TTIR optimization passes on a deep copy of raw TTIR."""
    mod = copy.deepcopy(raw_ttir)
    passes: list[Pass] = [CanonicalizePass()]
    if enable_ptr_hoisting:
        passes.append(HoistScalarAddPtrPass())
    if enable_fma_fusion:
        passes.append(FMAFusionPass())
    passes.extend([CSEPass(), DCEPass()])
    pm = PassManager(passes)
    pm.run(mod)
    return mod, pm
