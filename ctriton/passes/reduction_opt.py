"""Reduction optimization pass: Warp shuffle + 1-barrier broadcast cross-warp reduction for sm_75."""

from __future__ import annotations

from ctriton.ir.ops import Function
from ctriton.passes.pipeline import Pass
from ctriton.target.sm75 import SM75Target


class ReductionOptPass(Pass):
    """Annotates tt.reduce ops with sm_75 warp-shuffle and 1-barrier broadcast shared memory plan."""

    name = "reduction_opt"

    def run(self, fn: Function, target: SM75Target) -> bool:
        if fn.attrs.get("has_dot"):
            return False

        num_warps = int(fn.attrs.get("num_warps", 4))
        smem_bytes = 0
        changed = False

        for op in fn.walk_ops():
            if op.opcode != "tt.reduce":
                continue
            # Strategy:
            # 1. Thread-local unrolled reduction over elems_per_thread
            # 2. Intra-warp shfl.sync.bfly.b32 (offsets 16, 8, 4, 2, 1) -> zero smem!
            # 3. If num_warps > 1:
            #    Use 1-barrier broadcast reduction:
            #    - Lane 0 of each warp stores warp_val to smem[warp_id] (num_warps * 4 bytes)
            #    - Single bar.sync 0
            #    - Every thread reads all num_warps values from smem (hardware broadcast, 0 bank conflict)
            #      and reduces in registers! Eliminates the 2nd bar.sync completely!
            if num_warps == 1:
                op.attrs["reduce_strategy"] = "warp_only"
            elif num_warps <= 8:
                op.attrs["reduce_strategy"] = "one_barrier_broadcast"
                smem_bytes = max(smem_bytes, num_warps * 4)
            else:
                op.attrs["reduce_strategy"] = "two_barrier_warp0"
                smem_bytes = max(smem_bytes, num_warps * 4)
            changed = True

        if smem_bytes > 0:
            # Align to 16 bytes
            smem_bytes = ((smem_bytes + 15) // 16) * 16
            fn.attrs["static_smem_bytes"] = max(int(fn.attrs.get("static_smem_bytes", 0)), smem_bytes)
        return changed
