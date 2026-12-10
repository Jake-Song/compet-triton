"""Register pressure & Turing sm_75 occupancy budget estimator."""

from __future__ import annotations

from ctriton.ir.ops import Function
from ctriton.passes.pipeline import Pass
from ctriton.target.sm75 import SM75Target


class RegBudgetPass(Pass):
    """Estimates per-thread register pressure and attaches optional .maxnreg hints for sm_75."""

    name = "reg_budget"

    def __init__(self, maxnreg: int | None = None) -> None:
        self.maxnreg = maxnreg

    def run(self, fn: Function, target: SM75Target) -> bool:
        if self.maxnreg is not None:
            fn.attrs["maxnreg"] = self.maxnreg
            return True

        if fn.attrs.get("has_dot"):
            return False

        num_threads = int(fn.attrs.get("num_threads", 128))
        block_size = int(fn.attrs.get("block_size", 1024))
        ept = max(1, block_size // num_threads)
        # Heuristic: avoid spilling by only capping registers when live tensor regs are comfortably small
        if ept <= 8 and num_threads <= 256:
            # 64 regs/thread gives 100% occupancy (32 warps/SM) on sm_75
            fn.attrs["suggested_maxrregcount"] = target.optimal_maxrregcount(num_threads, target_blocks_per_sm=max(1, target.max_threads_per_sm // num_threads))
        return False
