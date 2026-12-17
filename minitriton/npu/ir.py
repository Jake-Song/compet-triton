"""NPU-specific IR (replacing TTGIR/LLIR for a TPU/NPU-style target).

Models a clean TPU/NPU-style accelerator with:
- Off-chip HBM (global tensors)
- On-chip VMEM (explicit software-managed SRAM scratchpad with static byte offsets)
- Async DMA engines (`npu.dma_load`, `npu.dma_store`)
- Wide SIMD Vector Processing Unit (`npu.vpu_add`, `npu.vpu_sub`, `npu.vpu_mul`, `npu.vpu_div`)
- Static VLIW bundles issuing `[DMA_LD | VPU | DMA_ST]` concurrently in the same stage
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class NPUTargetConfig:
    """Hardware parameters for the virtual TPU/NPU core."""

    name: str = "minitpu-v1"
    vmem_size_bytes: int = 32 * 1024  # 32 KB on-chip SRAM scratchpad per core
    vpu_width: int = 128              # SIMD lanes per cycle (e.g., 128 f32 elements/cycle)
    tile_elems: int = 256             # Sub-tile size processed per VMEM buffer slot
    dma_bytes_per_cycle: int = 64     # HBM <-> VMEM DMA bandwidth (bytes/cycle)
    dma_startup_cycles: int = 20      # Fixed HBM DMA startup latency
    vpu_op_latency: int = 4           # VPU pipeline latency per op


@dataclass
class VMEMSlot:
    """A statically allocated region inside the on-chip VMEM scratchpad."""

    name: str
    num_elems: int
    elem_bytes: int = 4
    offset_bytes: int = -1  # Assigned by StaticSRAMAllocPass

    @property
    def size_bytes(self) -> int:
        return self.num_elems * self.elem_bytes

    def format_mlir(self) -> str:
        addr = f"0x{self.offset_bytes:04x}" if self.offset_bytes >= 0 else "unallocated"
        return f"%{self.name} = npu.vmem_alloc {self.num_elems}xf32 {{offset = {addr}, bytes = {self.size_bytes}}}"


@dataclass
class NPUOp:
    """An operation in NPU-IR (explicit DMA + VPU + tile coordinates)."""

    opcode: str  # "npu.dma_load", "npu.dma_store", "npu.vpu_add", ...
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def unit(self) -> str:
        if self.opcode == "npu.dma_load":
            return "DMA_LD"
        if self.opcode == "npu.dma_store":
            return "DMA_ST"
        if self.opcode.startswith("npu.vpu_"):
            return "VPU"
        return "CTRL"

    def format_mlir(self) -> str:
        if self.opcode == "npu.dma_load":
            return (
                f"npu.dma_load hbm={self.attrs['hbm_param']}"
                f"[tile={self.attrs['tile_idx']}, off={self.attrs['tile_offset']}, len={self.attrs['tile_elems']}]"
                f" -> %{self.attrs['vmem_dst']} (pingpong={self.attrs.get('slot_idx', 0)})"
            )
        if self.opcode == "npu.dma_store":
            return (
                f"npu.dma_store %{self.attrs['vmem_src']} (pingpong={self.attrs.get('slot_idx', 0)})"
                f" -> hbm={self.attrs['hbm_param']}"
                f"[tile={self.attrs['tile_idx']}, off={self.attrs['tile_offset']}, len={self.attrs['tile_elems']}]"
            )
        if self.opcode == "npu.vpu_fma":
            return (
                f"npu.vpu_fma %{self.attrs['vmem_dst']} = "
                f"{_fmt_vpu_operand(self.attrs, 'a')}, "
                f"{_fmt_vpu_operand(self.attrs, 'b')}, "
                f"{_fmt_vpu_operand(self.attrs, 'c')} "
                f"(tile={self.attrs['tile_idx']}, len={self.attrs['tile_elems']})"
            )
        if self.opcode.startswith("npu.vpu_"):
            return (
                f"{self.opcode} %{self.attrs['vmem_dst']} = "
                f"{_fmt_vpu_operand(self.attrs, 'lhs')}, "
                f"{_fmt_vpu_operand(self.attrs, 'rhs')} "
                f"(tile={self.attrs['tile_idx']}, len={self.attrs['tile_elems']})"
            )
        return f"{self.opcode} {self.attrs}"


def _fmt_vpu_operand(attrs: dict[str, Any], key: str) -> str:
    if f"imm_{key}" in attrs:
        return f"#{attrs[f'imm_{key}']}"
    return f"%{attrs[f'vmem_{key}']}"


@dataclass
class VLIWBundle:
    """A single static VLIW schedule step executing independent NPU units concurrently."""

    step_idx: int
    phase: str  # "prologue", "steady", "epilogue"
    dma_loads: list[NPUOp] = field(default_factory=list)
    vpu_ops: list[NPUOp] = field(default_factory=list)
    dma_stores: list[NPUOp] = field(default_factory=list)

    def all_ops(self) -> list[NPUOp]:
        return [*self.dma_loads, *self.vpu_ops, *self.dma_stores]

    def format_vliw(self) -> str:
        lines = [f"  // Bundle #{self.step_idx} [{self.phase}]"]
        lines.append("  {")
        for op in self.dma_loads:
            lines.append(f"    [DMA_LD] {op.format_mlir()}")
        for op in self.vpu_ops:
            lines.append(f"    [VPU   ] {op.format_mlir()}")
        for op in self.dma_stores:
            lines.append(f"    [DMA_ST] {op.format_mlir()}")
        lines.append("  } ; sync_barrier")
        return "\n".join(lines)


@dataclass
class NPUModule:
    """Top-level NPU-IR module holding SRAM allocations, tile ops, and VLIW schedule."""

    kernel_name: str
    target: NPUTargetConfig
    block_size: int
    hbm_params: list[str]
    length_param: str | None
    vmem_slots: list[VMEMSlot] = field(default_factory=list)
    ops: list[NPUOp] = field(default_factory=list)
    vliw_bundles: list[VLIWBundle] = field(default_factory=list)
    total_vmem_bytes: int = 0
    num_subtiles: int = 1
    double_buffered: bool = False

    def slot_map(self) -> dict[str, VMEMSlot]:
        return {s.name: s for s in self.vmem_slots}

    def dump(self) -> str:
        lines = [
            f'npu.module @{self.kernel_name} attributes {{'
            f'target = "{self.target.name}", '
            f'block_size = {self.block_size}, '
            f'subtiles = {self.num_subtiles}, '
            f'double_buffered = {str(self.double_buffered).lower()}, '
            f'vmem_used = {self.total_vmem_bytes}/{self.target.vmem_size_bytes}B'
            f'}} {{'
        ]
        if self.vmem_slots:
            lines.append("  // --- Static On-Chip VMEM (SRAM Scratchpad) Allocations ---")
            for slot in self.vmem_slots:
                lines.append(f"  {slot.format_mlir()}")

        if self.vliw_bundles:
            lines.append("  // --- Static VLIW Software-Pipelined Schedule ---")
            for b in self.vliw_bundles:
                lines.append(b.format_vliw())
        else:
            lines.append("  // --- Sequential Tile Operations ---")
            for op in self.ops:
                lines.append(f"  {op.format_mlir()}")

        lines.append("}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.dump()
