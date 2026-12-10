"""IR integrity verifier for CompetIR."""

from __future__ import annotations

from ctriton.ir.ops import Block, Function, Module, Value


class IRVerificationError(RuntimeError):
    pass


def verify_block(block: Block, defined: set[Value]) -> None:
    local_defined = set(defined)
    for arg in block.args:
        local_defined.add(arg)

    for op in block.ops:
        for opnd in op.operands:
            if opnd not in local_defined:
                raise IRVerificationError(
                    f"Use of undefined SSA value {opnd.name} in op {op.opcode}"
                )
        for reg in op.regions:
            for sub_block in reg.blocks:
                verify_block(sub_block, local_defined)
        for res in op.results:
            if res in local_defined:
                raise IRVerificationError(f"Duplicate SSA definition {res.name}")
            local_defined.add(res)


def verify_function(fn: Function) -> None:
    defined: set[Value] = set(fn.params)
    verify_block(fn.body, defined)


def verify_module(mod: Module) -> None:
    for fn in mod.functions:
        verify_function(fn)
