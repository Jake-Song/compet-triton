"""Target configuration and the VLIW emitter's decoded MLIR operands.

The native dialect owns all SSA transformations and physical placement.
The ISA encoder consumes these schedules before binary serialization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from minitriton.npu.sram import NPUSRAMConfig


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
    allow_spill: bool = False         # Permit serial fallback and private HBM temporaries
    sram: NPUSRAMConfig | None = None
    bank_conflict_penalty: int = 1
    bank_aware: bool = True
    dma_channels: int = 1
    dma_queue_depth: int = 0
    reorder_vpu: bool = False


@dataclass(frozen=True)
class BufferLifetime:
    """Inclusive issue/read/write ticks of one SSA definition."""

    opcode: str
    tile: int
    space: str
    offset_bytes: int
    size_bytes: int
    begin: int
    end: int


@dataclass(frozen=True)
class VectorMemoryPlan:
    buffers: tuple[BufferLifetime, ...]
    peak_live_bytes: int
    padding_bytes: int
    spill_bytes: int
    serial: bool
    compact_inputs: bool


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


@dataclass
class NPUOp:
    """An operation in NPU-IR (explicit DMA + VPU + tile coordinates)."""

    opcode: str  # "npu.dma_load", "npu.dma_store", "npu.vpu_add", ...
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def unit(self) -> str:
        if self.opcode in ("npu.dma_load", "npu.reload"):
            return "DMA_LD"
        if self.opcode in ("npu.dma_store", "npu.spill"):
            return "DMA_ST"
        if self.opcode.startswith("npu.vpu_"):
            return "VPU"
        return "CTRL"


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
    mlir_text: str = ""
    memory_plan: VectorMemoryPlan | None = None

    def slot_map(self) -> dict[str, VMEMSlot]:
        return {s.name: s for s in self.vmem_slots}

    def dump(self) -> str:
        return self.mlir_text

    def __str__(self) -> str:
        return self.dump()
