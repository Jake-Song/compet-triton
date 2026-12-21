"""Standalone MiniNPU assembler and instruction runtime."""

from .isa import Binary, Instruction, Program, assemble, disassemble
from .machine import HazardError, NPUSimulator

__all__ = ["Binary", "Instruction", "Program", "assemble", "disassemble", "NPUSimulator", "HazardError"]
