"""MiniTriton NPU Backend (TPU/NPU-style SRAM + DMA + VPU + VLIW target)."""

from mininpu import NPUSimulator, assemble, disassemble
from minitriton.npu.codegen import emit_npu_assembly
from minitriton.npu.compiler import CompiledNPUKernel, compile_npu_kernel, compile_npu_ttir_module
from minitriton.npu.events import NPUEvent, NPUResourceStats, PEUpdate
from minitriton.npu.fabric import NPUFabricConfig
from minitriton.npu.ir import BufferLifetime, NPUModule, NPUOp, NPUTargetConfig, VectorMemoryPlan, VLIWBundle, VMEMSlot
from minitriton.npu.passes import run_npu_pipeline, verify_vliw_hazards
from minitriton.npu.profile import NPUProfile, profile_npu, write_npu_timeline
from minitriton.npu.simulator import NPURuntime, NPUSimStats
from minitriton.npu.sram import NPUSRAMConfig

__all__ = [
    "NPUSimulator",
    "assemble",
    "disassemble",
    "BufferLifetime",
    "CompiledNPUKernel",
    "NPUEvent",
    "PEUpdate",
    "NPUFabricConfig",
    "NPUModule",
    "NPUOp",
    "NPUProfile",
    "NPUResourceStats",
    "NPURuntime",
    "NPUSRAMConfig",
    "NPUSimStats",
    "NPUTargetConfig",
    "VectorMemoryPlan",
    "VLIWBundle",
    "VMEMSlot",
    "compile_npu_kernel",
    "compile_npu_ttir_module",
    "emit_npu_assembly",
    "profile_npu",
    "run_npu_pipeline",
    "verify_vliw_hazards",
    "write_npu_timeline",
]
