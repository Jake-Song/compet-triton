"""Standalone MiniNPU assembler and instruction runtime."""

from . import reference
from .events import PEUpdate
from .fabric import HBMConfig, NPUFabricConfig, NoCConfig
from .sram import NPUSRAMConfig
from .hardware import (
    ControlUnitConfig, DMAConfig, ExecutionUnitConfig, InterconnectConfig, MXUConfig, NPUCoreConfig,
    NPUHardwareSpec, RegisterFileConfig, ScalarUnitConfig, SharedSRAMConfig, VMEMConfig, VPUConfig,
)
from .isa import Binary, Instruction, Program, assemble, disassemble
from .machine import HazardError, NPUSimulator
from .options import NPUSimulationOptions
from .reference import BitMismatch, assert_bit_exact

__all__ = [
    "DMAConfig", "HBMConfig", "NoCConfig", "InterconnectConfig", "MXUConfig", "NPUCoreConfig", "NPUHardwareSpec",
    "ControlUnitConfig", "ExecutionUnitConfig", "RegisterFileConfig", "ScalarUnitConfig",
    "SharedSRAMConfig", "VMEMConfig", "VPUConfig",
    "NPUFabricConfig", "NPUSRAMConfig",
    "Binary", "Instruction", "Program", "assemble", "disassemble", "NPUSimulator", "NPUSimulationOptions", "HazardError",
    "PEUpdate", "reference", "BitMismatch", "assert_bit_exact",
]
