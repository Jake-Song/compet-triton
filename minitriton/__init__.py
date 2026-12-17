"""MiniTriton: Educational from-scratch Triton-style GPU compiler (AST -> SASS)."""

from minitriton import language
from minitriton.compiler import CompiledKernel, JITFunction, compile_kernel, compile_ttir_module_to_gpu, jit
from minitriton.language import arange, constexpr, load, maximum, program_id, store
from minitriton.npu import CompiledNPUKernel, NPUSimStats, NPUTargetConfig, compile_npu_kernel, compile_npu_ttir_module
from minitriton.passes import fuse_ttir_kernels

__all__ = [
    "CompiledKernel",
    "CompiledNPUKernel",
    "JITFunction",
    "NPUSimStats",
    "NPUTargetConfig",
    "arange",
    "compile_kernel",
    "compile_npu_kernel",
    "compile_npu_ttir_module",
    "compile_ttir_module_to_gpu",
    "constexpr",
    "fuse_ttir_kernels",
    "jit",
    "language",
    "load",
    "maximum",
    "program_id",
    "store",
]
