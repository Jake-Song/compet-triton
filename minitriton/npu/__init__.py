"""MiniTriton NPU Backend (TPU/NPU-style SRAM + DMA + VPU + VLIW target)."""

from minitriton.npu.codegen import NPUProgramArtifact, emit_npu_assembly_and_binary
from minitriton.npu.compiler import CompiledNPUKernel, compile_npu_kernel, compile_npu_ttir_module
from minitriton.npu.ir import NPUModule, NPUOp, NPUTargetConfig, VLIWBundle, VMEMSlot
from minitriton.npu.passes import run_npu_pipeline, verify_vliw_hazards
from minitriton.npu.simulator import NPURuntime, NPUSimStats

__all__ = [
    "CompiledNPUKernel",
    "NPUModule",
    "NPUOp",
    "NPUProgramArtifact",
    "NPURuntime",
    "NPUSimStats",
    "NPUTargetConfig",
    "VLIWBundle",
    "VMEMSlot",
    "compile_npu_kernel",
    "compile_npu_ttir_module",
    "emit_npu_assembly_and_binary",
    "run_npu_pipeline",
    "verify_vliw_hazards",
]
