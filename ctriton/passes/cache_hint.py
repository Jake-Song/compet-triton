"""L2 cache policy selection pass tailored for Turing's 4 MiB L2 cache."""

from __future__ import annotations

from ctriton.ir.ops import Function
from ctriton.passes.pipeline import Pass
from ctriton.target.sm75 import SM75Target


class CacheHintPass(Pass):
    """Assigns PTX cache modifiers (.ca / .cg / .cs) to global loads and stores.

    On Turing sm_75 (4 MiB L2):
    - Streaming write-only stores (`tt.store`) get `.cs` (evict-first) so output buffers
      don't thrash input tensors or weights cached in L2.
    - Single-pass streaming loads in pure elementwise/reduction kernels keep default or `.cs`
      when explicitly requested; reused operands keep `.ca`.
    """

    name = "cache_hint"

    def __init__(self, streaming_stores: bool = True, streaming_loads: bool = False) -> None:
        self.streaming_stores = streaming_stores
        self.streaming_loads = streaming_loads

    def run(self, fn: Function, target: SM75Target) -> bool:
        if fn.attrs.get("has_dot"):
            return False
        changed = False
        for op in fn.walk_ops():
            if op.opcode == "tt.store" and "cache" not in op.attrs:
                if self.streaming_stores:
                    op.attrs["cache"] = "cs"
                    changed = True
            elif op.opcode == "tt.load" and "cache" not in op.attrs:
                if self.streaming_loads:
                    op.attrs["cache"] = "cs"
                    changed = True
        return changed
