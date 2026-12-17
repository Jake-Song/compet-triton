"""Compiler passes (Layer 2: TTIR, Layer 3: TTGIR, Layer 4: TTGIR -> LLIR)."""

from minitriton.passes.pass_manager import Pass, PassManager, PassSnapshot
from minitriton.passes.ttgir import (
    CoalescePass,
    ConvertToTTGIRPass,
    RemoveLayoutConversionsPass,
    run_ttgir_pipeline,
)
from minitriton.passes.ttir import CanonicalizePass, CSEPass, DCEPass, run_ttir_pipeline

__all__ = [
    "CanonicalizePass",
    "CoalescePass",
    "ConvertToTTGIRPass",
    "CSEPass",
    "DCEPass",
    "Pass",
    "PassManager",
    "PassSnapshot",
    "RemoveLayoutConversionsPass",
    "run_ttgir_pipeline",
    "run_ttir_pipeline",
]
