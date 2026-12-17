"""Compiler passes (Layer 2: TTIR, Layer 3: TTGIR, Layer 4: TTGIR -> LLIR, Kernel Fusion)."""

from minitriton.passes.fusion import fuse_ttir_kernels
from minitriton.passes.pass_manager import Pass, PassManager, PassSnapshot
from minitriton.passes.ttgir import (
    CoalescePass,
    ConvertToTTGIRPass,
    RemoveLayoutConversionsPass,
    run_ttgir_pipeline,
)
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
    "CoalescePass",
    "ConvertToTTGIRPass",
    "CSEPass",
    "DCEPass",
    "FMAFusionPass",
    "HoistScalarAddPtrPass",
    "Pass",
    "PassManager",
    "PassSnapshot",
    "RemoveLayoutConversionsPass",
    "fuse_ttir_kernels",
    "run_ttgir_pipeline",
    "run_ttir_pipeline",
]
