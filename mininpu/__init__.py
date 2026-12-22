"""Standalone MiniNPU assembler and instruction runtime."""

from . import reference
from .events import PEUpdate
from .isa import Binary, Instruction, Program, assemble, disassemble
from .machine import HazardError, NPUSimulator
from .reference import BitMismatch, assert_bit_exact

__all__ = [
    "Binary", "Instruction", "Program", "assemble", "disassemble", "NPUSimulator", "HazardError",
    "PEUpdate", "reference", "BitMismatch", "assert_bit_exact",
]
