"""Layer 2: TTIR optimization passes (analogous to `CUDABackend.make_ttir`).

Operates on hardware-agnostic TTIR (`tt.*`, `arith.*`):
- CanonicalizePass: algebraic simplifications & `splat(const)` -> `dense<const>`
- CSEPass: Common Subexpression Elimination for pure ops
- DCEPass: Dead Code Elimination for unused pure ops
"""

from __future__ import annotations

import copy
from typing import Any

from minitriton.ir.ops import Module, Op, Value
from minitriton.ir.types import TensorType
from minitriton.passes.pass_manager import Pass, PassManager

_SIDE_EFFECT_OPS = frozenset({"tt.store", "tt.return"})
_PURE_CSE_OPS = frozenset(
    {
        "arith.constant",
        "arith.addi",
        "arith.subi",
        "arith.muli",
        "arith.addf",
        "arith.subf",
        "arith.mulf",
        "arith.divf",
        "arith.cmpi",
        "tt.get_program_id",
        "tt.make_range",
        "tt.splat",
        "tt.addptr",
    }
)


def _replace_all_uses(ops: list[Op], old: Value, new: Value) -> None:
    for op in ops:
        op.operands = [new if v is old else v for v in op.operands]


def _const_value(v: Value) -> int | float | None:
    if v.defining_op is not None and v.defining_op.opcode == "arith.constant":
        if not isinstance(v.ty, TensorType):
            return v.defining_op.attrs["value"]
    return None


class CanonicalizePass(Pass):
    name = "ttir.canonicalize"

    def run(self, module: Module) -> Module:
        ops = module.function.body.ops
        for idx, op in enumerate(list(ops)):
            # Fold `tt.splat(arith.constant c)` -> `arith.constant dense<c>`
            if op.opcode == "tt.splat" and op.result is not None:
                c = _const_value(op.operands[0])
                if c is not None and isinstance(op.result.ty, TensorType):
                    op.opcode = "arith.constant"
                    op.operands = []
                    op.attrs = {"value": c}
                    continue

            # Algebraic identities: x + 0 -> x, 0 + x -> x
            if op.opcode in ("arith.addi", "arith.addf") and op.result is not None:
                lhs, rhs = op.operands
                if _const_value(rhs) == 0:
                    _replace_all_uses(ops[idx + 1 :], op.result, lhs)
                elif _const_value(lhs) == 0:
                    _replace_all_uses(ops[idx + 1 :], op.result, rhs)

            # Algebraic identities: x * 1 -> x, 1 * x -> x
            if op.opcode in ("arith.muli", "arith.mulf") and op.result is not None:
                lhs, rhs = op.operands
                if _const_value(rhs) == 1:
                    _replace_all_uses(ops[idx + 1 :], op.result, lhs)
                elif _const_value(lhs) == 1:
                    _replace_all_uses(ops[idx + 1 :], op.result, rhs)
        return module


class CSEPass(Pass):
    name = "common.cse"

    def run(self, module: Module) -> Module:
        ops = module.function.body.ops
        seen: dict[tuple[Any, ...], Value] = {}
        new_ops: list[Op] = []

        for idx, op in enumerate(ops):
            if op.opcode in _PURE_CSE_OPS and op.result is not None:
                key = (
                    op.opcode,
                    tuple(id(v) for v in op.operands),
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


def run_ttir_pipeline(raw_ttir: Module) -> tuple[Module, PassManager]:
    """Run Layer 2 TTIR passes on a deep copy of raw TTIR."""
    mod = copy.deepcopy(raw_ttir)
    pm = PassManager([CanonicalizePass(), CSEPass(), DCEPass()])
    pm.run(mod)
    return mod, pm
