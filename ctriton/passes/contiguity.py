"""Static contiguity, divisibility, and constancy dataflow analysis for 128-bit vectorization."""

from __future__ import annotations

from dataclasses import dataclass

from ctriton.ir.ops import Block, Function, Op, Value
from ctriton.ir.types import PointerType, ScalarType, TensorType
from ctriton.passes.pipeline import Pass
from ctriton.target.sm75 import SM75Target


@dataclass(frozen=True)
class AxisInfo:
    """Dataflow facts along the innermost dimension of a Value."""

    contiguity: int = 1    # number of consecutive stride-1 elements
    divisibility: int = 1  # largest known power-of-2 divisor of base value/address (in elements)
    constancy: int = 1     # number of consecutive identical elements


def _pow2_divisor(val: int) -> int:
    if val == 0:
        return 1 << 20
    a = abs(val)
    return a & -a


def _min_pow2(a: int, b: int) -> int:
    return min(a, b)


class ContiguityAnalysisPass(Pass):
    """Computes AxisInfo for every SSA Value and annotates tt.load/tt.store with vectorization info."""

    name = "contiguity_analysis"

    def run(self, fn: Function, target: SM75Target) -> bool:
        info: dict[Value, AxisInfo] = {}
        for p in fn.params:
            div = int(p.meta.get("divisibility", 1))
            info[p] = AxisInfo(contiguity=1, divisibility=div, constancy=1)
            p.meta["axis_info"] = info[p]

        self._analyze_block(fn.body, info)
        return False

    def _analyze_block(self, block: Block, info: dict[Value, AxisInfo]) -> None:
        for arg in block.args:
            if arg not in info:
                info[arg] = AxisInfo()
                arg.meta["axis_info"] = info[arg]

        for op in block.ops:
            ai = self._transfer(op, info)
            for res in op.results:
                info[res] = ai
                res.meta["axis_info"] = ai

            # Annotate tt.load / tt.store vectorization eligibility
            if op.opcode in ("tt.load", "tt.store"):
                self._annotate_mem_op(op, info)

            # Recurse into regions (e.g., scf.for)
            if op.opcode == "scf.for" and op.regions:
                body = op.regions[0].entry
                # IV inherits min divisibility of lb and step
                lb_ai = info.get(op.operands[0], AxisInfo())
                step_ai = info.get(op.operands[2], AxisInfo())
                if body.args:
                    iv_div = _min_pow2(lb_ai.divisibility, step_ai.divisibility)
                    info[body.args[0]] = AxisInfo(contiguity=1, divisibility=iv_div, constancy=1)
                    body.args[0].meta["axis_info"] = info[body.args[0]]
                    for arg_idx, init_val in enumerate(op.operands[3:], start=1):
                        if arg_idx < len(body.args):
                            init_ai = info.get(init_val, AxisInfo())
                            info[body.args[arg_idx]] = init_ai
                            body.args[arg_idx].meta["axis_info"] = init_ai
                self._analyze_block(body, info)
            else:
                for reg in op.regions:
                    for sb in reg.blocks:
                        self._analyze_block(sb, info)

    def _transfer(self, op: Op, info: dict[Value, AxisInfo]) -> AxisInfo:
        if op.opcode == "arith.constant":
            v = op.attrs.get("value")
            div = _pow2_divisor(int(v)) if isinstance(v, int) and not isinstance(v, bool) else 1
            ty = op.result.type
            const_len = ty.shape[-1] if isinstance(ty, TensorType) else 1
            return AxisInfo(contiguity=1, divisibility=div, constancy=const_len)

        if op.opcode == "tt.make_range":
            start = int(op.attrs.get("start", 0))
            end = int(op.attrs.get("end", 1))
            length = end - start
            return AxisInfo(contiguity=length, divisibility=_pow2_divisor(start) if start else length, constancy=1)

        if op.opcode == "tt.splat":
            src = info.get(op.operands[0], AxisInfo())
            ty = op.result.type
            const_len = ty.shape[-1] if isinstance(ty, TensorType) else 1
            return AxisInfo(contiguity=1, divisibility=src.divisibility, constancy=const_len)

        if op.opcode == "tt.broadcast":
            src = info.get(op.operands[0], AxisInfo())
            in_ty = op.operands[0].type
            out_ty = op.result.type
            if isinstance(in_ty, TensorType) and isinstance(out_ty, TensorType):
                if in_ty.shape[-1] == 1 and out_ty.shape[-1] > 1:
                    return AxisInfo(contiguity=1, divisibility=src.divisibility, constancy=out_ty.shape[-1])
            return src

        if op.opcode == "tt.expand_dims":
            src = info.get(op.operands[0], AxisInfo())
            axis = int(op.attrs.get("axis", 0))
            out_ty = op.result.type
            if isinstance(out_ty, TensorType) and axis == out_ty.rank - 1:
                return AxisInfo(contiguity=1, divisibility=src.divisibility, constancy=1)
            return src

        if op.opcode in ("arith.addi", "tt.addptr"):
            a = info.get(op.operands[0], AxisInfo())
            b = info.get(op.operands[1], AxisInfo())
            # constant/splat + contiguous -> contiguous
            if a.constancy > 1 and b.contiguity > 1:
                contig = min(a.constancy, b.contiguity)
                div = _min_pow2(a.divisibility, b.divisibility)
                return AxisInfo(contiguity=contig, divisibility=div, constancy=1)
            if b.constancy > 1 and a.contiguity > 1:
                contig = min(b.constancy, a.contiguity)
                div = _min_pow2(a.divisibility, b.divisibility)
                return AxisInfo(contiguity=contig, divisibility=div, constancy=1)
            return AxisInfo(
                contiguity=1,
                divisibility=_min_pow2(a.divisibility, b.divisibility),
                constancy=min(a.constancy, b.constancy),
            )

        if op.opcode == "arith.muli":
            a = info.get(op.operands[0], AxisInfo())
            b = info.get(op.operands[1], AxisInfo())
            return AxisInfo(
                contiguity=1,
                divisibility=min(1 << 20, a.divisibility * b.divisibility),
                constancy=min(a.constancy, b.constancy),
            )

        if op.opcode == "arith.shli":
            a = info.get(op.operands[0], AxisInfo())
            b_op = op.operands[1].defining_op
            if b_op and b_op.opcode == "arith.constant":
                sh = int(b_op.attrs.get("value", 0))
                return AxisInfo(contiguity=1, divisibility=min(1 << 20, a.divisibility << sh), constancy=a.constancy)
            return AxisInfo(divisibility=a.divisibility, constancy=a.constancy)

        if op.opcode == "arith.cmpi":
            # Mask `offsets < bound`: constant across groups of min(offsets.div, bound.div, offsets.contig)
            a = info.get(op.operands[0], AxisInfo())
            b = info.get(op.operands[1], AxisInfo())
            if op.attrs.get("pred") in ("slt", "ult") and a.contiguity > 1 and b.constancy >= a.contiguity:
                uniform_span = min(a.contiguity, a.divisibility, b.divisibility)
                return AxisInfo(contiguity=1, divisibility=1, constancy=max(1, uniform_span))
            return AxisInfo(contiguity=1, divisibility=1, constancy=min(a.constancy, b.constancy))

        return AxisInfo()

    def _annotate_mem_op(self, op: Op, info: dict[Value, AxisInfo]) -> None:
        ptr = op.operands[0]
        ptr_ty = ptr.type
        if not isinstance(ptr_ty, TensorType) or not isinstance(ptr_ty.elem_type, PointerType):
            op.attrs["max_vec"] = 1
            op.attrs["mask_uniform_vec"] = 1
            return

        elem_bytes = ptr_ty.elem_type.elem_type.bytewidth
        # Max 128-bit (16-byte) vector transaction on sm_75
        hw_max_vec = max(1, 16 // elem_bytes)
        ptr_ai = info.get(ptr, AxisInfo())
        max_vec = min(hw_max_vec, ptr_ai.contiguity, ptr_ai.divisibility)
        # Round down to power of 2
        if max_vec >= 1:
            max_vec = 1 << (max_vec.bit_length() - 1)
        else:
            max_vec = 1

        mask_idx = 1 if op.opcode == "tt.load" else 2
        if len(op.operands) > mask_idx:
            mask_ai = info.get(op.operands[mask_idx], AxisInfo())
            mask_uniform = min(max_vec, mask_ai.constancy)
            mask_uniform = 1 << (mask_uniform.bit_length() - 1) if mask_uniform >= 1 else 1
        else:
            mask_uniform = max_vec

        op.attrs["max_vec"] = max_vec
        op.attrs["mask_uniform_vec"] = mask_uniform
