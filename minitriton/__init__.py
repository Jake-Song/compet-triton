"""MiniTriton: Educational from-scratch Triton-style GPU compiler (AST -> SASS)."""

from minitriton import language
from minitriton.backend.matmul_ptx import CompiledGPUMatMul, compile_gpu_matmul
from minitriton.compiler import CompiledKernel, JITFunction, compile_kernel, compile_ttir_module_to_gpu, jit
from minitriton.ir.matmul_ir import MatMulIR, SwizzleEncoding, analyze_sram_bank_conflicts
from minitriton.language import arange, constexpr, load, maximum, program_id, store
from minitriton.npu import (
    BufferLifetime, CompiledNPUKernel, NPUEvent, NPUFabricConfig, NPUProfile,
    NPUResourceStats, NPUSRAMConfig, NPUSimStats, NPUTargetConfig,
    VectorMemoryPlan, compile_npu_kernel, compile_npu_ttir_module, profile_npu, write_npu_timeline,
)
from minitriton.npu.frontends import NPUProgram, compile_torch, compile_triton, npu_backend
from minitriton.npu.matmul_npu import (
    CompiledNPUMatMul, MatMulCost, MatMulEpilogue, MatMulTrial, MatMulTuningSummary,
    NPUMatMulHWConfig, NPUMatMulStats, compile_npu_matmul,
)
from minitriton.passes import fuse_ttir_kernels
from minitriton.passes.matmul_opt import run_matmul_mlir_pipeline

__all__ = [
    "BufferLifetime",
    "CompiledGPUMatMul",
    "CompiledKernel",
    "CompiledNPUKernel",
    "CompiledNPUMatMul",
    "JITFunction",
    "MatMulCost",
    "MatMulEpilogue",
    "MatMulIR",
    "MatMulTrial",
    "MatMulTuningSummary",
    "NPUEvent",
    "NPUFabricConfig",
    "NPUMatMulHWConfig",
    "NPUMatMulStats",
    "NPUProgram",
    "NPUProfile",
    "NPUResourceStats",
    "NPUSRAMConfig",
    "NPUSimStats",
    "NPUTargetConfig",
    "SwizzleEncoding",
    "VectorMemoryPlan",
    "analyze_sram_bank_conflicts",
    "arange",
    "compile_gpu_matmul",
    "compile_kernel",
    "compile_npu_kernel",
    "compile_npu_matmul",
    "compile_npu_ttir_module",
    "compile_torch",
    "compile_triton",
    "compile_ttir_module_to_gpu",
    "constexpr",
    "fuse_ttir_kernels",
    "jit",
    "language",
    "load",
    "maximum",
    "npu_backend",
    "program_id",
    "profile_npu",
    "run_matmul_mlir_pipeline",
    "store",
    "write_npu_timeline",
]
