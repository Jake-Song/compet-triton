"""MiniTriton: Educational NPU compiler and CPU simulator."""

from mininpu import NPUSimulator, PEUpdate, assemble, disassemble
from minitriton import language
from minitriton.compiler import JITFunction, jit
from minitriton.ir.matmul_ir import MatMulIR, SwizzleEncoding, analyze_sram_bank_conflicts
from minitriton.language import (
    abs, arange, clamp, constexpr, dot, exp, fma, full, gelu, layernorm, load, load_tile, log, max,
    maximum, mean, min, minimum, neg, pow, program_id, relu, rmsnorm, rsqrt, sigmoid, silu, softmax,
    sqrt, store, store_tile, sum, tanh, trans, transpose, where, zeros,
)
from minitriton.npu import (
    BufferLifetime, CompiledNPUKernel, NPUEvent, NPUFabricConfig, NPUProfile,
    NPUResourceStats, NPUSRAMConfig, NPUSimStats, NPUTargetConfig,
    VectorMemoryPlan, compile_npu_kernel, compile_npu_ttir_module, profile_npu, write_npu_timeline,
)
from minitriton.npu.frontends import NPUProgram, compile_torch, npu_backend
from minitriton.npu.matmul_npu import (
    CompiledNPUMatMul, DMADescriptor, MatMulCost, MatMulEpilogue, MatMulHints, MatMulPolicy, MatMulTrial,
    MatMulTuningSummary, NPUMatMulHWConfig, NPUMatMulStats, compile_npu_matmul,
)
from minitriton.passes import fuse_ttir_kernels

__all__ = [
    "NPUSimulator",
    "PEUpdate",
    "assemble",
    "disassemble",
    "BufferLifetime",
    "CompiledNPUKernel",
    "CompiledNPUMatMul",
    "DMADescriptor",
    "JITFunction",
    "MatMulCost",
    "MatMulEpilogue",
    "MatMulHints",
    "MatMulPolicy",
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
    "abs", "clamp", "exp", "fma", "full", "gelu", "layernorm", "load_tile", "log", "max", "mean", "min",
    "minimum", "neg", "pow", "relu", "rmsnorm", "rsqrt", "sigmoid", "silu", "softmax", "sqrt", "store_tile",
    "sum", "tanh", "trans", "transpose", "where", "zeros",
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
