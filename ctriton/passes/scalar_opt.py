"""Scalar & Tile-level algebraic optimizations: Constant folding, CSE, DCE, FMA contraction, scalar-div hoisting."""

from __future__ import annotations

import math
from typing import Any

from ctriton.ir.ops import Block, Function, Op, Value
from ctriton.ir.types import F32, F64, F16, ScalarType, TensorType
from ctriton.passes.pipeline import Pass
from ctriton.target.sm75 import SM75Target

_SIDE_EFFECT_OPS = frozenset({
    "tt.store",
    "tt.atomic_rmw",
    "tt.return",
    "tt.reduce.return",
    "scf.yield",
    "scf.for",
    "scf.if",
    "tt.call",
})


def _const_val(v: Value) -> Any | None:
    if v.defining_op is not None and v.defining_op.opcode == "arith.constant":
        return v.defining_op.attrs.get("value")
    return None


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


class ScalarOptPass(Pass):
    """Runs constant folding, algebraic simplification, FMA fusion, CSE, and DCE to fixpoint."""

    name = "scalar_opt"

    def run(self, fn: Function, target: SM75Target) -> bool:
        any_changed = False
        for _ in range(6):
            changed = False
            changed |= self._fold_and_simplify_block(fn.body, fn)
            changed |= self._cse_block(fn.body)
            changed |= self._fuse_fma_block(fn.body, fn)
            changed |= self._dce_block(fn.body)
            any_changed |= changed
            if not changed:
                break
        return any_changed

    def _fold_and_simplify_block(self, block: Block, fn: Function) -> bool:
        changed = False
        i = 0
        while i < len(block.ops):
            op = block.ops[i]
            for reg in op.regions:
                for sb in reg.blocks:
                    changed |= self._fold_and_simplify_block(sb, fn)

            # 0. Same-type arith.bitcast(x) -> x
            if op.opcode == "arith.bitcast" and op.operands[0].type == op.result.type:
                op.result.replace_all_uses_with(op.operands[0])
                op.erase()
                changed = True
                continue

            # 1. tt.splat(arith.constant) -> arith.constant dense<val>
            if op.opcode == "tt.splat":
                c = _const_val(op.operands[0])
                if c is not None:
                    new_op = Op(
                        "arith.constant",
                        result_types=[op.result.type],
                        result_names=[fn.fresh_name("%cst")],
                        attrs={"value": c},
                    )
                    block.insert_before(op, new_op)
                    op.result.replace_all_uses_with(new_op.result)
                    op.erase()
                    changed = True
                    continue

            # 2. Constant folding on binary integer/float ops
            if len(op.operands) == 2 and len(op.results) == 1:
                c0 = _const_val(op.operands[0])
                c1 = _const_val(op.operands[1])
                if c0 is not None and c1 is not None:
                    folded = self._try_fold_binary(op.opcode, c0, c1)
                    if folded is not None:
                        new_op = Op(
                            "arith.constant",
                            result_types=[op.result.type],
                            result_names=[fn.fresh_name("%cfold")],
                            attrs={"value": folded},
                        )
                        block.insert_before(op, new_op)
                        op.result.replace_all_uses_with(new_op.result)
                        op.erase()
                        changed = True
                        continue

                # Algebraic identities
                if op.opcode in ("arith.addi", "arith.addf"):
                    if c1 == 0 or c1 == 0.0:
                        op.result.replace_all_uses_with(op.operands[0])
                        op.erase()
                        changed = True
                        continue
                    if c0 == 0 or c0 == 0.0:
                        op.result.replace_all_uses_with(op.operands[1])
                        op.erase()
                        changed = True
                        continue
                if op.opcode in ("arith.subi", "arith.subf"):
                    if c1 == 0 or c1 == 0.0:
                        op.result.replace_all_uses_with(op.operands[0])
                        op.erase()
                        changed = True
                        continue
                if op.opcode in ("arith.muli", "arith.mulf"):
                    if c1 == 1 or c1 == 1.0:
                        op.result.replace_all_uses_with(op.operands[0])
                        op.erase()
                        changed = True
                        continue
                    if c0 == 1 or c0 == 1.0:
                        op.result.replace_all_uses_with(op.operands[1])
                        op.erase()
                        changed = True
                        continue
                    # Integer multiply by power of 2 -> shli
                    if op.opcode == "arith.muli" and isinstance(c1, int) and _is_power_of_two(c1) and c1 > 1:
                        shift = c1.bit_length() - 1
                        shift_op = Op(
                            "arith.constant",
                            result_types=[op.result.type],
                            result_names=[fn.fresh_name("%sh")],
                            attrs={"value": shift},
                        )
                        shl_op = Op(
                            "arith.shli",
                            operands=[op.operands[0], shift_op.result],
                            result_types=[op.result.type],
                            result_names=[fn.fresh_name("%shl")],
                        )
                        block.insert_before(op, shift_op)
                        block.insert_before(op, shl_op)
                        op.result.replace_all_uses_with(shl_op.result)
                        op.erase()
                        changed = True
                        continue

                # Division by constant float -> multiply by reciprocal
                if op.opcode == "arith.divf" and isinstance(c1, float) and c1 != 0.0 and math.isfinite(c1):
                    inv_op = Op(
                        "arith.constant",
                        result_types=[op.result.type],
                        result_names=[fn.fresh_name("%inv")],
                        attrs={"value": 1.0 / c1},
                    )
                    mul_op = Op(
                        "arith.mulf",
                        operands=[op.operands[0], inv_op.result],
                        result_types=[op.result.type],
                        result_names=[fn.fresh_name("%dmul")],
                    )
                    block.insert_before(op, inv_op)
                    block.insert_before(op, mul_op)
                    op.result.replace_all_uses_with(mul_op.result)
                    op.erase()
                    changed = True
                    continue

            i += 1
        return changed

    def _try_fold_binary(self, opcode: str, a: Any, b: Any) -> Any | None:
        try:
            if opcode == "arith.addi":
                return int(a) + int(b)
            if opcode == "arith.subi":
                return int(a) - int(b)
            if opcode == "arith.muli":
                return int(a) * int(b)
            if opcode == "arith.addf":
                return float(a) + float(b)
            if opcode == "arith.subf":
                return float(a) - float(b)
            if opcode == "arith.mulf":
                return float(a) * float(b)
            if opcode == "arith.divf" and float(b) != 0.0:
                return float(a) / float(b)
        except Exception:
            return None
        return None

    def _cse_block(self, block: Block) -> bool:
        changed = False
        seen: dict[tuple[Any, ...], Value] = {}
        i = 0
        while i < len(block.ops):
            op = block.ops[i]
            for reg in op.regions:
                for sb in reg.blocks:
                    changed |= self._cse_block(sb)

            if op.opcode in _SIDE_EFFECT_OPS or op.opcode in ("tt.load", "tt.reduce", "tt.dot") or op.regions:
                i += 1
                continue
            if len(op.results) != 1:
                i += 1
                continue

            # Canonicalize commutative ops
            opnds = tuple(id(o) for o in op.operands)
            if op.opcode in ("arith.addi", "arith.muli", "arith.addf", "arith.mulf", "arith.andi", "arith.ori"):
                opnds = tuple(sorted(opnds))
            attrs_key = tuple(sorted((k, repr(v)) for k, v in op.attrs.items()))
            key = (op.opcode, opnds, attrs_key, str(op.result.type))
            if key in seen:
                op.result.replace_all_uses_with(seen[key])
                op.erase()
                changed = True
                continue
            seen[key] = op.result
            i += 1
        return changed

    def _fuse_fma_block(self, block: Block, fn: Function) -> bool:
        """Fuse addf(mulf(a, b), c) -> math.fma(a, b, c) when mulf has single use."""
        changed = False
        i = 0
        while i < len(block.ops):
            op = block.ops[i]
            for reg in op.regions:
                for sb in reg.blocks:
                    changed |= self._fuse_fma_block(sb, fn)
            if op.opcode == "arith.addf" and len(op.operands) == 2:
                lhs, rhs = op.operands
                target_mul = None
                addend = None
                if lhs.defining_op and lhs.defining_op.opcode == "arith.mulf" and len(lhs.uses) == 1:
                    target_mul, addend = lhs.defining_op, rhs
                elif rhs.defining_op and rhs.defining_op.opcode == "arith.mulf" and len(rhs.uses) == 1:
                    target_mul, addend = rhs.defining_op, lhs
                if target_mul is not None and addend is not None and target_mul.parent_block is block:
                    fma_op = Op(
                        "math.fma",
                        operands=[target_mul.operands[0], target_mul.operands[1], addend],
                        result_types=[op.result.type],
                        result_names=[fn.fresh_name("%fma")],
                    )
                    block.insert_before(op, fma_op)
                    op.result.replace_all_uses_with(fma_op.result)
                    op.erase()
                    target_mul.erase()
                    changed = True
                    continue
            i += 1
        return changed

    def _dce_block(self, block: Block) -> bool:
        changed = False
        for op in list(block.ops):
            for reg in op.regions:
                for sb in reg.blocks:
                    changed |= self._dce_block(sb)
        i = len(block.ops) - 1
        while i >= 0:
            op = block.ops[i]
            if op.opcode not in _SIDE_EFFECT_OPS and not op.regions:
                if op.results and all(len(r.uses) == 0 for r in op.results):
                    op.erase()
                    changed = True
            i -= 1
        return changed
