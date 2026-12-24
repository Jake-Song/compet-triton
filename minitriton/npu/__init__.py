"""MiniTriton NPU Backend (TPU/NPU-style SRAM + DMA + VPU + VLIW target)."""

from mininpu import NPUSimulationOptions, NPUSimulator, PEUpdate, assemble, disassemble
from mininpu.events import NPUEvent, NPUResourceStats
from mininpu.fabric import HBMConfig, NoCConfig, NPUFabricConfig
from mininpu.hardware import (
    ControlUnitConfig, DMAConfig, ExecutionUnitConfig, InterconnectConfig, MXUConfig, NPUCoreConfig,
    NPUHardwareSpec, RegisterFileConfig, ScalarUnitConfig, SharedSRAMConfig, VMEMConfig, VPUConfig,
)
from mininpu.sram import NPUSRAMConfig
from minitriton.npu.codegen import emit_npu_assembly
from minitriton.npu.compiler import CompiledNPUKernel, compile_npu_kernel, compile_npu_ttir_module
from minitriton.npu.ir import BufferLifetime, NPUModule, NPUOp, NPUTargetConfig, VectorMemoryPlan, VLIWBundle, VMEMSlot
from minitriton.npu.passes import run_npu_pipeline, verify_vliw_hazards
from minitriton.npu.profile import NPUProfile, profile_npu, write_npu_timeline
from minitriton.npu.target import NPUCompilerPolicy
from minitriton.npu.simulator import NPURuntime, NPUSimStats

__all__ = [
    "DMAConfig", "HBMConfig", "NoCConfig", "InterconnectConfig", "MXUConfig", "NPUCoreConfig", "NPUHardwareSpec",
    "ControlUnitConfig", "ExecutionUnitConfig", "RegisterFileConfig", "ScalarUnitConfig",
    "SharedSRAMConfig", "VMEMConfig", "VPUConfig",
    "NPUSimulationOptions",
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
    "NPUCompilerPolicy",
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
