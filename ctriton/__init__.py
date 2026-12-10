"""Compet-Triton (ctriton): sm_75-specialized optimizing GPU compiler."""

import os

os.environ.setdefault("TRITON_CACHE_DIR", os.path.abspath(".ctriton_cache/triton"))

from ctriton.compiler import CompileArtifacts, CompileOptions, compile_triton_kernel
from ctriton.target.sm75 import SM75, SM75Target

__all__ = [
    "SM75Target",
    "SM75",
    "CompileOptions",
    "CompileArtifacts",
    "compile_triton_kernel",
]
