"""Layout assignment pass targeting sm_75 coalescing, 128-bit vectorization, and occupancy."""

from __future__ import annotations

from ctriton.ir.layouts import BlockedLayout
from ctriton.ir.ops import Function
from ctriton.ir.types import TensorType
from ctriton.passes.pipeline import Pass
from ctriton.target.sm75 import SM75Target


class LayoutAssignPass(Pass):
    """Selects optimal num_warps and BlockedLayout for 1D/elementwise/reduction kernels on sm_75."""

    name = "layout_assign"

    def __init__(self, num_warps: int | None = None, forced_vec_width: int | None = None) -> None:
        self.num_warps = num_warps
        self.forced_vec_width = forced_vec_width

    def run(self, fn: Function, target: SM75Target) -> bool:
        # Find dominant 1D tensor size and max safe vector width across memory ops
        max_block_size = 1
        min_mem_vec = 16
        has_mem = False
        has_reduce = False
        has_dot = False

        for op in fn.walk_ops():
            if op.opcode == "tt.dot":
                has_dot = True
            if op.opcode == "tt.reduce":
                has_reduce = True
            if op.opcode in ("tt.load", "tt.store"):
                has_mem = True
                v = int(op.attrs.get("max_vec", 1))
                min_mem_vec = min(min_mem_vec, v)
            for res in op.results:
                if isinstance(res.type, TensorType) and res.type.rank == 1:
                    max_block_size = max(max_block_size, res.type.shape[0])

        if has_dot:
            # Stage 2/3 GEMM/Attention passes handle 2D MMA layouts
            fn.attrs["has_dot"] = True
            return False

        # Choose num_warps tuned for Turing sm_75 (1024 max threads/SM, 4 sub-partitions)
        if self.num_warps is not None:
            num_warps = self.num_warps
        else:
            if max_block_size <= 128:
                num_warps = 2 if max_block_size >= 64 else 1
            elif max_block_size <= 512:
                num_warps = 4
            elif max_block_size <= 2048:
                num_warps = 4 if not has_reduce else 4
            elif max_block_size <= 4096:
                num_warps = 8
            else:
                num_warps = 8

        num_threads = num_warps * target.warp_size
        elems_per_thread = max(1, max_block_size // num_threads) if max_block_size >= num_threads else 1

        if self.forced_vec_width is not None:
            vec_width = min(self.forced_vec_width, elems_per_thread)
        elif has_mem:
            vec_width = min(min_mem_vec, elems_per_thread)
        else:
            vec_width = 1
        vec_width = 1 << (vec_width.bit_length() - 1) if vec_width >= 1 else 1

        # Store chosen CTA config on function
        fn.attrs["num_warps"] = num_warps
        fn.attrs["num_threads"] = num_threads
        fn.attrs["block_size"] = max_block_size
        fn.attrs["vec_width"] = vec_width

        # Annotate 1D tensor types with BlockedLayout
        for op in fn.walk_ops():
            for res in op.results:
                if isinstance(res.type, TensorType) and res.type.rank == 1:
                    n = res.type.shape[0]
                    ept = max(1, n // num_threads) if n >= num_threads else 1
                    vw = min(vec_width, ept)
                    vw = 1 << (vw.bit_length() - 1) if vw >= 1 else 1
                    layout = BlockedLayout(
                        size_per_thread=(vw,),
                        threads_per_warp=(target.warp_size,),
                        warps_per_cta=(num_warps,),
                        order=(0,),
                    )
                    res.type = res.type.with_layout(layout)
        return True
