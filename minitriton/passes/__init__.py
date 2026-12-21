"""MiniTriton TTIR optimization and kernel fusion passes."""


from minitriton.passes.fusion import fuse_ttir_kernels
from minitriton.passes.pass_manager import Pass, PassManager, PassSnapshot
from minitriton.passes.ttir import (
    CanonicalizePass,
    CSEPass,
    DCEPass,
    FMAFusionPass,
    HoistScalarAddPtrPass,
    run_ttir_pipeline,
)

__all__ = [
    "CanonicalizePass",
    "CSEPass",
    "DCEPass",
    "FMAFusionPass",
    "HoistScalarAddPtrPass",
    "Pass",
    "PassManager",
    "PassSnapshot",
    "fuse_ttir_kernels",
    "run_ttir_pipeline",
]
