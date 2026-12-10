"""Fast-math & sm_75 SFU strength reduction pass.

Key sm_75 wins:
1. exp(x - splat(m)) -> ex2.approx.ftz.f32(fma(x, LOG2E, -(m * LOG2E)))
   Saves 1 FP32 instruction per element in Softmax and FlashAttention!
2. exp(x) -> ex2.approx.ftz.f32(x * LOG2E)
3. divf(tensor_x, splat(scalar_d)) -> mulf(tensor_x, splat(ctriton.rcp_f32(scalar_d)))
   Replaces N slow vector divisions with 1 scalar rcp + N single-cycle multiplies!
4. divf(1.0, math.sqrt(x)) -> math.rsqrt(x) (uses single SFU rsqrt.approx.ftz.f32!)
"""

from __future__ import annotations

import math

from ctriton.ir.ops import Block, Function, Op, Value
from ctriton.ir.types import F32, TensorType
from ctriton.passes.pipeline import Pass
from ctriton.target.sm75 import SM75Target

LOG2E = 1.4426950408889634


def _is_f32_val(v: Value) -> bool:
    if v.type == F32:
        return True
    if isinstance(v.type, TensorType) and v.type.elem_type == F32:
        return True
    return False


class FastMathPass(Pass):
    name = "fast_math"

    def __init__(self, enable_fast_exp: bool = True, enable_hoist_rcp: bool = True) -> None:
        self.enable_fast_exp = enable_fast_exp
        self.enable_hoist_rcp = enable_hoist_rcp

    def run(self, fn: Function, target: SM75Target) -> bool:
        return self._run_block(fn.body, fn)

    def _run_block(self, block: Block, fn: Function) -> bool:
        changed = False
        i = 0
        while i < len(block.ops):
            op = block.ops[i]
            for reg in op.regions:
                for sb in reg.blocks:
                    changed |= self._run_block(sb, fn)

            # 1. exp(x - splat(m)) -> exp2(fma(x, LOG2E, -(m * LOG2E)))
            #    exp(x)           -> exp2(x * LOG2E)
            if self.enable_fast_exp and op.opcode == "math.exp" and _is_f32_val(op.result):
                x = op.operands[0]
                if (
                    x.defining_op is not None
                    and x.defining_op.opcode == "arith.subf"
                    and len(x.uses) == 1
                    and x.defining_op.parent_block is block
                    and x.defining_op.operands[1].defining_op is not None
                    and x.defining_op.operands[1].defining_op.opcode == "tt.splat"
                ):
                    sub_op = x.defining_op
                    orig_x = sub_op.operands[0]
                    splat_m = sub_op.operands[1].defining_op
                    scalar_m = splat_m.operands[0]

                    c_neg_log2e = Op(
                        "arith.constant",
                        result_types=[F32],
                        result_names=[fn.fresh_name("%nlog2e")],
                        attrs={"value": -LOG2E},
                    )
                    m_scaled = Op(
                        "arith.mulf",
                        operands=[scalar_m, c_neg_log2e.result],
                        result_types=[F32],
                        result_names=[fn.fresh_name("%m_nlog2e")],
                    )
                    m_splat = Op(
                        "tt.splat",
                        operands=[m_scaled.result],
                        result_types=[op.result.type],
                        result_names=[fn.fresh_name("%msplat")],
                    )
                    c_log2e_t = Op(
                        "arith.constant",
                        result_types=[op.result.type],
                        result_names=[fn.fresh_name("%log2e")],
                        attrs={"value": LOG2E},
                    )
                    fma_op = Op(
                        "math.fma",
                        operands=[orig_x, c_log2e_t.result, m_splat.result],
                        result_types=[op.result.type],
                        result_names=[fn.fresh_name("%exp_arg")],
                    )
                    exp2_op = Op(
                        "math.exp2",
                        operands=[fma_op.result],
                        result_types=[op.result.type],
                        result_names=[fn.fresh_name("%exp2")],
                        attrs={"fast": True},
                    )
                    for nop in (c_neg_log2e, m_scaled, m_splat, c_log2e_t, fma_op, exp2_op):
                        block.insert_before(op, nop)
                    op.result.replace_all_uses_with(exp2_op.result)
                    op.erase()
                    sub_op.erase()
                    changed = True
                    continue

                # General exp(x) -> exp2(x * LOG2E)
                c_log2e = Op(
                    "arith.constant",
                    result_types=[op.result.type],
                    result_names=[fn.fresh_name("%log2e")],
                    attrs={"value": LOG2E},
                )
                mul_op = Op(
                    "arith.mulf",
                    operands=[x, c_log2e.result],
                    result_types=[op.result.type],
                    result_names=[fn.fresh_name("%scaled")],
                )
                exp2_op = Op(
                    "math.exp2",
                    operands=[mul_op.result],
                    result_types=[op.result.type],
                    result_names=[fn.fresh_name("%exp2")],
                    attrs={"fast": True},
                )
                block.insert_before(op, c_log2e)
                block.insert_before(op, mul_op)
                block.insert_before(op, exp2_op)
                op.result.replace_all_uses_with(exp2_op.result)
                op.erase()
                changed = True
                continue

            # 2. divf(1.0, math.sqrt(x)) -> math.rsqrt(x)
            if op.opcode == "arith.divf" and _is_f32_val(op.result):
                num, den = op.operands
                if (
                    num.defining_op is not None
                    and num.defining_op.opcode == "arith.constant"
                    and num.defining_op.attrs.get("value") == 1.0
                    and den.defining_op is not None
                    and den.defining_op.opcode == "math.sqrt"
                ):
                    rsqrt_op = Op(
                        "math.rsqrt",
                        operands=[den.defining_op.operands[0]],
                        result_types=[op.result.type],
                        result_names=[fn.fresh_name("%rsqrt")],
                        attrs={"fast": True},
                    )
                    block.insert_before(op, rsqrt_op)
                    op.result.replace_all_uses_with(rsqrt_op.result)
                    op.erase()
                    changed = True
                    continue

                # 3. divf(tensor_x, splat(scalar_d)) -> mulf(tensor_x, splat(rcp(scalar_d)))
                if (
                    self.enable_hoist_rcp
                    and isinstance(op.result.type, TensorType)
                    and den.defining_op is not None
                    and den.defining_op.opcode == "tt.splat"
                ):
                    scalar_d = den.defining_op.operands[0]
                    if scalar_d.type == F32:
                        rcp_op = Op(
                            "ctriton.rcp",
                            operands=[scalar_d],
                            result_types=[F32],
                            result_names=[fn.fresh_name("%rcp")],
                        )
                        splat_rcp = Op(
                            "tt.splat",
                            operands=[rcp_op.result],
                            result_types=[op.result.type],
                            result_names=[fn.fresh_name("%rcp_splat")],
                        )
                        mul_op = Op(
                            "arith.mulf",
                            operands=[num, splat_rcp.result],
                            result_types=[op.result.type],
                            result_names=[fn.fresh_name("%div_mul")],
                        )
                        block.insert_before(op, rcp_op)
                        block.insert_before(op, splat_rcp)
                        block.insert_before(op, mul_op)
                        op.result.replace_all_uses_with(mul_op.result)
                        op.erase()
                        changed = True
                        continue

            i += 1
        return changed
