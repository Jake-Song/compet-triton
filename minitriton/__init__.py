"""MiniTriton: Educational NPU compiler and CPU simulator."""

from mininpu import NPUSimulationOptions, NPUSimulator, PEUpdate, assemble, disassemble
from mininpu.hardware import (
    ControlUnitConfig, DMAConfig, ExecutionUnitConfig, InterconnectConfig, MXUConfig, NPUCoreConfig,
    NPUHardwareSpec, RegisterFileConfig, ScalarUnitConfig, SharedSRAMConfig, VMEMConfig, VPUConfig,
)
from minitriton import language
from minitriton.compiler import JITFunction, jit
from minitriton.ir.matmul_ir import MatMulIR, SwizzleEncoding, analyze_sram_bank_conflicts
from minitriton.language import (
    abs, acos, advance, all, any, arange, argmax, argmin, argsort, asin, associative_scan, atan, atan2,
    atomic_add, atomic_and, atomic_cas, atomic_max, atomic_min, atomic_or, atomic_xchg, atomic_xor,
    bfloat16, bitcast, bmm, bool_, broadcast, broadcast_to, cast, cat, ceil, clamp, constexpr, cos, cosh,
    cummax, cummin, cumprod, cumsum, dot, embedding, erf, erfc, exp, exp2, expand_dims, expm1, flatten,
    flip, float16, float32, floor, fma, fmod, full, gather, gelu, index_select, int32, int64, interleave,
    isinf, isnan, join, layernorm, load, load_tile, log, log1p, log2, log_softmax, logsumexp,
    make_block_ptr, matmul, max, maximum, mean, min, minimum, neg, num_programs, permute, pow, prod,
    program_id, reciprocal, reduce, relu, repeat, reshape, rmsnorm, round, rsqrt, scan, scatter, sigmoid,
    sign, silu, sin, sinh, slice, softmax, softplus, sort, split, sqrt, squeeze, stack, std, store, store_tile, sum,
    tan, tanh, to, topk, trans, transpose, trunc, unsqueeze, var, view, where, zeros,
)
from minitriton.npu import (
    BufferLifetime, CompiledNPUKernel, HBMConfig, NoCConfig, NPUEvent, NPUFabricConfig, NPUProfile,
    NPUResourceStats, NPUSRAMConfig, NPUSimStats, NPUTargetConfig,
    VectorMemoryPlan, compile_npu_kernel, compile_npu_ttir_module, profile_npu, write_npu_timeline,
)
from minitriton.npu.frontends import DSLBackend, NPUProgram, compile_torch, npu_backend
from minitriton.npu.matmul_npu import (
    CompiledNPUMatMul, DMADescriptor, MatMulCost, MatMulEpilogue, MatMulHints, MatMulPolicy, MatMulTrial,
    MatMulTuningSummary, NPUMatMulHWConfig, NPUMatMulStats, compile_npu_matmul,
)
from minitriton.npu.target import NPUCompilerPolicy
from minitriton.passes import fuse_ttir_kernels

__all__ = [
    "DMAConfig", "HBMConfig", "NoCConfig", "InterconnectConfig", "MXUConfig", "NPUCoreConfig", "NPUHardwareSpec",
    "ControlUnitConfig", "ExecutionUnitConfig", "RegisterFileConfig", "ScalarUnitConfig",
    "SharedSRAMConfig", "VMEMConfig", "VPUConfig",
    *language.__all__,
    "NPUSimulationOptions",
    "NPUSimulator",
    "PEUpdate",
    "assemble",
    "disassemble",
    "BufferLifetime",
    "CompiledNPUKernel",
    "CompiledNPUMatMul",
    "DMADescriptor",
    "DSLBackend",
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
    "NPUCompilerPolicy",
    "NPUTargetConfig",
    "SwizzleEncoding",
    "VectorMemoryPlan",
    "analyze_sram_bank_conflicts",
    "compile_npu_kernel",
    "compile_npu_matmul",
    "compile_npu_ttir_module",
    "compile_torch",
    "fuse_ttir_kernels",
    "jit",
    "language",
    "npu_backend",
    "profile_npu",
    "write_npu_timeline",
]
