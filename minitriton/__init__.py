"""MiniTriton: Educational NPU compiler and CPU simulator."""

from minitriton import language
from minitriton.compiler import JITFunction, jit
from minitriton.ir.matmul_ir import MatMulIR, SwizzleEncoding, analyze_sram_bank_conflicts
from minitriton.language import arange, constexpr, dot, load, maximum, program_id, store
from minitriton.npu import (
    BufferLifetime, CompiledNPUKernel, NPUEvent, NPUFabricConfig, NPUProfile,
    NPUResourceStats, NPUSRAMConfig, NPUSimStats, NPUTargetConfig,
    VectorMemoryPlan, compile_npu_kernel, compile_npu_ttir_module, profile_npu, write_npu_timeline,
)
from minitriton.npu.frontends import NPUProgram, compile_torch, npu_backend
from minitriton.npu.matmul_npu import (
    CompiledNPUMatMul, MatMulCost, MatMulEpilogue, MatMulTrial, MatMulTuningSummary,
    NPUMatMulHWConfig, NPUMatMulStats, compile_npu_matmul,
)
from minitriton.passes import fuse_ttir_kernels

__all__ = [
    "BufferLifetime",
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
    "compile_npu_kernel",
    "compile_npu_matmul",
    "compile_npu_ttir_module",
    "compile_torch",
    "constexpr",
    "dot",
    "fuse_ttir_kernels",
    "jit",
    "language",
    "load",
    "maximum",
    "npu_backend",
    "program_id",
    "profile_npu",
    "store",
    "write_npu_timeline",
]
