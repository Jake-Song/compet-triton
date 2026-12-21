"""Matrix tile metadata and VMEM addressing for the NPU simulator."""

from __future__ import annotations

from dataclasses import dataclass

from mininpu.layout import SwizzleEncoding, analyze_sram_bank_conflicts

__all__ = ["MatMulIR", "SwizzleEncoding", "analyze_sram_bank_conflicts"]


@dataclass
class MatMulIR:
    """Matrix schedule parameters and final IR from the native NPU compiler."""

    name: str
    m: int
    n: int
    k: int
    block_m: int = 0
    block_n: int = 0
    block_k: int = 0
    tiled: bool = False
    swizzle_a: SwizzleEncoding | None = None
    swizzle_b: SwizzleEncoding | None = None
    bank_conflicts_a_before: int = 1
    bank_conflicts_b_before: int = 1
    bank_conflicts_a_after: int = 1
    bank_conflicts_b_after: int = 1
    num_stages: int = 1
    smem_a_bytes: int = 0
    smem_b_bytes: int = 0
    total_sram_bytes: int = 0
    pipelined: bool = False

    mlir_text: str | None = None

    @property
    def num_k_tiles(self) -> int:
        if not self.tiled or self.block_k <= 0:
            return 1
        return (self.k + self.block_k - 1) // self.block_k

    def dump(self) -> str:
        if self.mlir_text is None:
            raise ValueError("No native NPU IR attached to this matrix")
        return self.mlir_text

    def __str__(self) -> str:
        return self.dump()
