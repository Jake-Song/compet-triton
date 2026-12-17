"""NPU Backend & Cycle-Model Simulator for 2D MatMul (Tiling + Swizzling + Multi-Buffering + DMA Pipelining).

Models a TPU/NPU core with:
  - 2D Systolic Array MXU (`mxu_dim x mxu_dim`, e.g., 16x16 MACs/cycle)
  - 32-bank on-chip VMEM scratchpad (`bytearray`) with real XOR-swizzled 2D storage
  - Asynchronous 2D HBM <-> VMEM DMA engine with finite startup latency + burst bandwidth
  - N-stage ring-buffer software pipelining (`num_stages = 1, 2, 3, ...`) + static VLIW hazard verifier
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from minitriton.ir.matmul_ir import MatMulIR, SwizzleEncoding
from minitriton.npu.mlir.matrix import MatMulCost, MatrixStep, lower_matrix
from minitriton.passes.pass_manager import PassSnapshot


@dataclass(frozen=True)
class NPUMatMulHWConfig:
    """Hardware parameters for the 2D MatMul NPU core simulator."""

    name: str = "minitpu-mxu-v1"
    vmem_size_bytes: int = 64 * 1024
    mxu_dim: int = 16              # 16x16 = 256 MACs/cycle systolic array
    dma_startup_cycles: int = 100  # High HBM round-trip latency (hidden by multi-buffering!)
    dma_bytes_per_cycle: int = 64  # HBM burst transfer bandwidth
    bank_conflict_penalty: int = 4 # Extra stall cycles per bank conflict way per K-step
    vpu_width: int = 128


@dataclass(frozen=True)
class MatMulEpilogue:
    """Operations on the completed FP32 accumulator before its only HBM store."""

    bias: Literal["none", "column", "matrix"] = "none"
    activation: Literal["none", "relu", "maxnum"] = "none"


@dataclass(frozen=True)
class NPUMatMulStats:
    total_cycles: int
    mxu_compute_cycles: int
    bank_conflict_stall_cycles: int
    dma_wait_stall_cycles: int
    bank_conflicts_a: int
    bank_conflicts_b: int
    vmem_used_bytes: int
    vmem_capacity_bytes: int
    num_stages: int
    swizzled: bool
    epilogue_cycles: int = 0

    @property
    def mxu_utilization(self) -> float:
        return self.mxu_compute_cycles / max(1, self.total_cycles)


@dataclass
class CompiledNPUMatMul:
    ir: MatMulIR
    hw: NPUMatMulHWConfig
    pass_trace: list[PassSnapshot]
    npuasm: str
    schedule: tuple[MatrixStep, ...]
    a_slot_offsets: list[int]
    b_slot_offsets: list[int]
    c_acc_offset: int
    total_vmem_bytes: int
    epilogue: MatMulEpilogue = MatMulEpilogue()
    last_stats: NPUMatMulStats | None = None
    cost_candidates: tuple[MatMulCost, ...] = ()

    @property
    def estimated_cost(self) -> MatMulCost | None:
        return self.cost_candidates[0] if self.cost_candidates else None

    @property
    def npuir(self) -> str:
        return self.pass_trace[-1].ir_text

    def run(self, a: Any, b: Any, c: Any, *, bias: Any = None) -> NPUMatMulStats:
        stats = simulate_npu_matmul(self, a, b, c, bias=bias)
        self.last_stats = stats
        return stats


def _verify_matmul_vliw_hazards(
    num_stages: int,
    a_offsets: list[int],
    b_offsets: list[int],
    c_offset: int,
    a_bytes: int,
    b_bytes: int,
    c_bytes: int,
) -> None:
    """Static VLIW verifier: verify all ring buffer slots & C accumulator are disjoint, and S>=2 avoids RAW/WAR."""
    regions = [
        *[(f"a_s{i}", off, off + a_bytes) for i, off in enumerate(a_offsets)],
        *[(f"b_s{i}", off, off + b_bytes) for i, off in enumerate(b_offsets)],
        ("c_acc", c_offset, c_offset + c_bytes),
    ]
    for i in range(len(regions)):
        n1, l1, r1 = regions[i]
        for j in range(i + 1, len(regions)):
            n2, l2, r2 = regions[j]
            if l1 < r2 and l2 < r1:
                raise RuntimeError(f"VMEM static allocation overlap: {n1}[{l1},{r1}) vs {n2}[{l2},{r2})")

    if num_stages >= 2:
        prefetch = num_stages - 1
        for t in range(num_stages * 2):
            cur_slot = t % num_stages
            next_slot = (t + prefetch) % num_stages
            if cur_slot == next_slot:
                raise RuntimeError(f"VLIW multi-buffer hazard at step {t}: cur_slot == next_slot == {cur_slot}")


def compile_npu_matmul(
    m: int,
    n: int,
    k: int,
    *,
    name: str = "matmul_kernel",
    block_m: int | None = None,
    block_n: int | None = None,
    block_k: int | None = None,
    swizzle: bool | None = None,
    num_stages: int | None = None,
    cost_model: bool = False,
    hw: NPUMatMulHWConfig | None = None,
    epilogue: MatMulEpilogue = MatMulEpilogue(),
) -> CompiledNPUMatMul:
    """With cost_model=True, rank legal settings for every omitted parameter.

    The default fixed configuration is (32, 32, 16), two slots and XOR layout.
    """
    tile = (block_m, block_n, block_k)
    if not cost_model:
        tile = tuple(default if d is None else d for d, default in zip(tile, (32, 32, 16)))
        num_stages = 2 if num_stages is None else num_stages
    return _compile_matmul(name, m, n, k, tile, num_stages, swizzle,
                           hw or NPUMatMulHWConfig(), epilogue or MatMulEpilogue(), cost_model=cost_model)


def _compile_matmul(name, m, n, k, tile, num_stages, swizzle, cfg, epilogue, module=None, *, cost_model=False):
    dims = (m, n, k, *(d for d in tile or () if d is not None),
            cfg.mxu_dim, cfg.vpu_width, cfg.vmem_size_bytes, cfg.dma_bytes_per_cycle)
    if type(cost_model) is not bool or (swizzle is not None and type(swizzle) is not bool):
        raise ValueError("cost_model and swizzle must be boolean")
    if any(type(d) is not int or d < 0 for d in (cfg.dma_startup_cycles, cfg.bank_conflict_penalty)):
        raise ValueError("DMA startup and bank conflict penalty must be nonnegative integers")
    if any(type(d) is not int or d <= 0 for d in dims):
        raise ValueError("Matrix dimensions, tile sizes and hardware dimensions must be positive integers")
    if num_stages is not None and (type(num_stages) is not int or num_stages < 1):
        raise ValueError("num_stages must be a positive integer")
    if epilogue.bias not in ("none", "column", "matrix") or epilogue.activation not in ("none", "relu", "maxnum"):
        raise ValueError("Unsupported matmul epilogue")
    (ir, trace, schedule, a_offsets, b_offsets, c_offset, cursor, epilogue, costs) = lower_matrix(
        name, m, n, k, tile, num_stages, swizzle, cfg, epilogue, module, cost_model
    )
    block_m, block_n, block_k = ir.block_m, ir.block_n, ir.block_k
    num_stages = ir.num_stages
    a_bytes, b_bytes, c_bytes = block_m * block_k * 4, block_k * block_n * 4, block_m * block_n * 4
    bias_bytes = {"none": 0, "column": block_n * 4, "matrix": c_bytes}[epilogue.bias]
    _verify_matmul_vliw_hazards(num_stages, a_offsets, b_offsets, c_offset, a_bytes, b_bytes, c_bytes)

    # Emit readable `.npuasm` VLIW assembly
    swz_tag = "XOR_SWIZZLED" if ir.swizzle_a is not None else "LINEAR"
    lines = [
        f"; Generated by MiniTriton NPU 2D MatMul Backend (target={cfg.name})",
        f"; Tiling=({block_m}x{block_n}x{block_k}), Stages={num_stages}, SRAM_Layout={swz_tag}",
        f"; Bank Conflicts: A {ir.bank_conflicts_a_before}->{ir.bank_conflicts_a_after}, B {ir.bank_conflicts_b_before}->{ir.bank_conflicts_b_after}",
        f".kernel @{name}",
        f".vmem_bytes {cursor}",
        "",
        "; --- Static VMEM Ring-Buffer Allocation ---",
    ]
    for i, off in enumerate(a_offsets):
        lines.append(f".vmem %a_s{i:<2} = 0x{off:04x}  ; {block_m}x{block_k}xf32 ({a_bytes}B, {swz_tag})")
    for i, off in enumerate(b_offsets):
        lines.append(f".vmem %b_s{i:<2} = 0x{off:04x}  ; {block_k}x{block_n}xf32 ({b_bytes}B, {swz_tag})")
    lines.append(f".vmem %c_acc = 0x{c_offset:04x}  ; {block_m}x{block_n}xf32 ({c_bytes}B, FP32 Accumulator)")
    lines.append("")

    num_k_tiles = ir.num_k_tiles
    lines.append(f"; --- K-Loop Schedule (num_k_tiles={num_k_tiles}, num_stages={num_stages}) ---")
    lines.append(f"  MXU.ZERO  vmem[0x{c_offset:04x}], shape=({block_m},{block_n})")

    # Render the same instruction stream consumed by the simulator.
    for step in schedule:
        slot, t = step.slot, step.tile
        if step.opcode == "npu.dma_load_2d":
            load = "DMA.LD.2D.ASYNC" if num_stages > 1 else "DMA.LD.2D"
            lines.append(f"  {load} %a_s{slot}, hbm[A, pid_m, {t * block_k}], {swz_tag}")
            lines.append(f"  {load} %b_s{slot}, hbm[B, {t * block_k}, pid_n], {swz_tag}")
        elif step.opcode == "npu.wait":
            lines.append(f"  WAIT_DMA({t})")
        elif step.opcode == "npu.mxu_matmul":
            lines.append(f"  MXU.MATMUL %c_acc += %a_s{slot} @ %b_s{slot}")

    if bias_bytes:
        indices = "pid_n" if epilogue.bias == "column" else "pid_m, pid_n"
        lines.append(f"  DMA.LD  vmem[0x0000], hbm[bias, {indices}] ; {bias_bytes}B after K loop")
        lines.append(f"  VPU.VADD.F32 %c_acc, %c_acc, vmem[0x0000] ; {epilogue.bias}")
    if epilogue.activation != "none":
        op = "VMAXNUM" if epilogue.activation == "maxnum" else "VMAX"
        lines.append(f"  VPU.{op}.F32 %c_acc, %c_acc, #0.0")
    lines.append(f"  DMA.ST.2D  hbm[C, pid_m, pid_n], vmem[0x{c_offset:04x}]")
    lines.append("  HALT")

    return CompiledNPUMatMul(
        ir=ir,
        hw=cfg,
        pass_trace=trace,
        npuasm="\n".join(lines) + "\n",
        schedule=schedule,
        a_slot_offsets=a_offsets,
        b_slot_offsets=b_offsets,
        c_acc_offset=c_offset,
        total_vmem_bytes=cursor,
        epilogue=epilogue,
        cost_candidates=costs,
    )


def _write_2d_to_vmem(
    vmem: bytearray,
    offset: int,
    tile: np.ndarray,
    swizzle: SwizzleEncoding | None,
) -> None:
    rows, cols = tile.shape
    buf = np.frombuffer(vmem, dtype=np.float32, count=rows * cols, offset=offset).reshape(rows, cols)
    if swizzle is None:
        buf[:, :] = tile
    else:
        for r in range(rows):
            for c in range(cols):
                buf[r, swizzle.swizzle_col(r, c)] = tile[r, c]


def _read_2d_from_vmem(
    vmem: bytearray,
    offset: int,
    rows: int,
    cols: int,
    swizzle: SwizzleEncoding | None,
) -> np.ndarray:
    buf = np.frombuffer(vmem, dtype=np.float32, count=rows * cols, offset=offset).reshape(rows, cols)
    if swizzle is None:
        return buf.copy()
    out = np.empty((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            out[r, c] = buf[r, swizzle.swizzle_col(r, c)]
    return out


def simulate_npu_matmul(compiled: CompiledNPUMatMul, a_in: Any, b_in: Any, c_out: Any, *, bias: Any = None) -> NPUMatMulStats:
    """Execute 2D MatMul through the actual XOR-swizzled VMEM `bytearray` and cycle model."""
    ir = compiled.ir
    hw = compiled.hw
    bm, bn, bk = ir.block_m, ir.block_n, ir.block_k
    s = ir.num_stages

    def to_np(x: Any) -> tuple[np.ndarray, Any | None]:
        if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
            return x.detach().cpu().numpy().astype(np.float32, copy=True), x
        return np.asarray(x, dtype=np.float32), None

    a_arr, _ = to_np(a_in)
    b_arr, _ = to_np(b_in)
    c_arr, c_torch = to_np(c_out)
    m, k = a_arr.shape
    _, n = b_arr.shape
    ep = compiled.epilogue
    bias_arr = None if bias is None else to_np(bias)[0]
    expected = {"none": None, "column": (n,), "matrix": (m, n)}[ep.bias]
    if (None if bias_arr is None else bias_arr.shape) != expected:
        raise ValueError(f"Expected bias shape {expected}")
    vpu_cycles = math.ceil(bm * bn / hw.vpu_width)
    epilogue_cycles = 0

    vmem = bytearray(hw.vmem_size_bytes)
    grid_m = (m + bm - 1) // bm
    grid_n = (n + bn - 1) // bn

    # Cycle cost per K-tile
    mxu_macs_per_cycle = hw.mxu_dim * hw.mxu_dim
    mxu_tile_cycles = math.ceil((bm * bn * bk) / mxu_macs_per_cycle)
    tile_dma_bytes = (bm * bk + bk * bn) * 4
    dma_transfer_cycles = math.ceil(tile_dma_bytes / hw.dma_bytes_per_cycle)
    # Bank conflict penalty scales with excess conflict ways on A and B reads across BK steps
    conflict_ways = (ir.bank_conflicts_a_after - 1) + (ir.bank_conflicts_b_after - 1)
    bank_stall_per_tile = conflict_ways * hw.bank_conflict_penalty

    total_cycles = 0
    total_mxu_cycles = 0
    total_bank_stalls = 0
    total_dma_waits = 0

    for pm in range(grid_m):
        r0 = pm * bm
        r1 = min(m, r0 + bm)
        for pn in range(grid_n):
            c0 = pn * bn
            c1 = min(n, c0 + bn)

            # Zero FP32 C accumulator in VMEM
            c_view = np.frombuffer(vmem, dtype=np.float32, count=bm * bn, offset=compiled.c_acc_offset).reshape(bm, bn)
            c_view.fill(0.0)

            # Cycle-level multi-stage async DMA queue simulation for this output tile
            core_clock = 0
            dma_bus_free = 0
            dma_ready: dict[int, int] = {}

            def issue_dma(t_idx: int, slot: int) -> None:
                nonlocal dma_bus_free
                k0 = t_idx * bk
                k1 = min(k, k0 + bk)
                a_tile = np.zeros((bm, bk), dtype=np.float32)
                b_tile = np.zeros((bk, bn), dtype=np.float32)
                a_tile[: r1 - r0, : k1 - k0] = a_arr[r0:r1, k0:k1]
                b_tile[: k1 - k0, : c1 - c0] = b_arr[k0:k1, c0:c1]

                _write_2d_to_vmem(vmem, compiled.a_slot_offsets[slot], a_tile, ir.swizzle_a)
                _write_2d_to_vmem(vmem, compiled.b_slot_offsets[slot], b_tile, ir.swizzle_b)

                # Async DMA model: transfer occupies DMA bus sequentially, while HBM startup
                # latency overlaps across multiple in-flight requests!
                bus_start = max(core_clock, dma_bus_free)
                dma_bus_free = bus_start + dma_transfer_cycles
                dma_ready[t_idx] = max(core_clock + hw.dma_startup_cycles, dma_bus_free)

            # Execute the verified MLIR order, including the DMA prologue and drain.
            for step in compiled.schedule:
                t, slot = step.tile, step.slot
                if step.opcode == "npu.dma_load_2d":
                    issue_dma(t, slot)
                    continue
                if step.opcode == "npu.wait":
                    ready_at = dma_ready.pop(t)
                    total_dma_waits += max(0, ready_at - core_clock)
                    core_clock = max(core_clock, ready_at)
                    continue
                if step.opcode != "npu.mxu_matmul":
                    raise ValueError(f"Unknown matrix instruction {step.opcode}")
                a_sub = _read_2d_from_vmem(vmem, compiled.a_slot_offsets[slot], bm, bk, ir.swizzle_a)
                b_sub = _read_2d_from_vmem(vmem, compiled.b_slot_offsets[slot], bk, bn, ir.swizzle_b)
                c_view += a_sub @ b_sub

                core_clock += mxu_tile_cycles + bank_stall_per_tile
                total_mxu_cycles += mxu_tile_cycles
                total_bank_stalls += bank_stall_per_tile

            # The VPU operates directly on the MXU accumulator, once per output tile.
            extra = 0
            if bias_arr is not None:
                shape = (bn,) if ep.bias == "column" else (bm, bn)
                buf = np.frombuffer(vmem, dtype=np.float32, count=math.prod(shape)).reshape(shape)
                buf.fill(0)
                if ep.bias == "column":
                    buf[: c1 - c0] = bias_arr[c0:c1]
                else:
                    buf[: r1 - r0, : c1 - c0] = bias_arr[r0:r1, c0:c1]
                c_view += buf
                extra += hw.dma_startup_cycles + math.ceil(buf.nbytes / hw.dma_bytes_per_cycle) + vpu_cycles
            if ep.activation != "none":
                maximum = np.fmax if ep.activation == "maxnum" else np.maximum
                maximum(c_view, 0, out=c_view)
                extra += vpu_cycles
            core_clock += extra
            epilogue_cycles += extra

            # Epilogue DMA store of C tile
            c_arr[r0:r1, c0:c1] = c_view[: r1 - r0, : c1 - c0]
            c_store_cycles = hw.dma_startup_cycles + math.ceil((bm * bn * 4) / hw.dma_bytes_per_cycle)
            core_clock += c_store_cycles
            total_cycles += core_clock

    if c_torch is not None:
        import torch

        c_torch.copy_(torch.from_numpy(c_arr).to(device=c_torch.device, dtype=c_torch.dtype))
    elif isinstance(c_out, np.ndarray) and c_out is not c_arr:
        c_out[...] = c_arr

    return NPUMatMulStats(
        total_cycles=total_cycles,
        mxu_compute_cycles=total_mxu_cycles,
        bank_conflict_stall_cycles=total_bank_stalls,
        dma_wait_stall_cycles=total_dma_waits,
        bank_conflicts_a=ir.bank_conflicts_a_after,
        bank_conflicts_b=ir.bank_conflicts_b_after,
        vmem_used_bytes=compiled.total_vmem_bytes,
        vmem_capacity_bytes=hw.vmem_size_bytes,
        num_stages=s,
        swizzled=ir.swizzle_a is not None,
        epilogue_cycles=epilogue_cycles,
    )
