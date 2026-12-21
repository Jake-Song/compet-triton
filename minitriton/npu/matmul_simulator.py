"""Execute the verified output grid on the NPU event engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from minitriton.ir.matmul_ir import analyze_sram_bank_conflicts
from minitriton.npu.events import EventEngine, NPUEvent, NPUResourceStats
from minitriton.npu.fabric import FabricEngine

if TYPE_CHECKING:
    from minitriton.npu.matmul_npu import CompiledNPUMatMul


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
    store_cycles: int = 0
    core_cycles: tuple[int, ...] = ()
    core_tile_counts: tuple[int, ...] = ()
    split_k: int = 1
    reduction_cycles: int = 0
    reduction_bytes: int = 0
    shared_sram_used_bytes: int = 0
    shared_load_cycles: int = 0
    shared_bytes_read: int = 0
    memory_policy: str = "direct"
    hbm_bytes_read: int = 0
    hbm_bytes_written: int = 0
    useful_macs: int = 0
    executed_macs: int = 0
    mxu_tiles: int = 0
    bank_padding_bytes: int = 0
    bank_write_stall_cycles: int = 0
    input_reuse: str = "none"
    vmem_reused_bytes: int = 0
    dma_queue_stall_cycles: int = 0
    a_loads: int = 0
    b_loads: int = 0
    output_stages: int = 1
    output_wait_cycles: int = 0
    core_mapping: str = "linear"
    hbm_wait_cycles: int = 0
    link_wait_cycles: int = 0
    noc_bytes: int = 0
    noc_routing: str = "xy"
    weight_packing: bool = False
    multicast: bool = False
    multicast_saved_bytes: int = 0
    prefetch_distance: int = 0
    resource_stats: tuple[NPUResourceStats, ...] = ()
    timeline: tuple[NPUEvent, ...] = field(default=(), repr=False, compare=False)

    @property
    def useful_mac_ratio(self) -> float:
        return self.useful_macs / max(1, self.executed_macs)

    @property
    def load_imbalance_cycles(self) -> int:
        return self.total_cycles - min(self.core_cycles, default=self.total_cycles)

    @property
    def mxu_utilization(self) -> float:
        cores = len(self.core_cycles) or 1
        return self.mxu_compute_cycles / max(1, self.total_cycles * cores)


def _ceil(n, d):
    return (n + d - 1) // d


@lru_cache(maxsize=64)
def _indices(rows, cols, swizzle):
    if swizzle is None:
        return slice(0, rows), slice(0, cols)
    r = np.arange(rows)[:, None]
    phase = (r // swizzle.per_phase) % swizzle.max_phase
    return r, np.arange(cols)[None, :] ^ (phase * swizzle.vec)


def _view(vmem, offset, rows, cols):
    return np.frombuffer(vmem, dtype=np.float32, count=rows * cols, offset=offset).reshape(rows, cols)


def _load(buf, indices, src, shape):
    if src.shape != shape:
        padded = np.zeros(shape, dtype=np.float32)
        padded[:src.shape[0], :src.shape[1]] = src
        src = padded
    buf[indices] = src


class _Simulator:
    def __init__(self, kernel, *, trace):
        self.kernel = kernel
        self.ir, self.hw = kernel.ir, kernel.hw
        if self.hw.fabric:
            self.engine = FabricEngine(self.hw, trace=trace, routing=kernel.grid.noc_routing)
        else:
            self.engine = EventEngine(self.hw.num_cores, trace=trace, dma_channels=self.hw.dma_channels,
                                      dma_queue_depth=self.hw.dma_queue_depth)
        self.resident = [{} for _ in range(self.hw.num_cores)]
        self.reused = self.a_loads = self.b_loads = self.multicast_saved = 0
        self.packed_b: dict[tuple[int, int], np.ndarray] | None = None
        self.counts = [0] * self.hw.num_cores
        self.releases = [[0] * kernel.grid.output_stages for _ in self.counts]
        self.output_wait = 0
        self.vmem = [bytearray(kernel.total_vmem_bytes) for _ in range(self.hw.num_cores)]
        self.shared = None
        self.shared_read = 0
        self.bank_write = 0
        self.compute = self.wait = self.bank = self.epilogue = self.store = 0
        self.reduce = self.reduce_bytes = self.stage = self.peak_shared = 0
        self.read = self.written = self.macs = self.microtiles = 0

    def stage_panels(self, a, b, tile):
        # A barrier protects the single shared allocation between groups.
        grid = self.kernel.grid
        a_bytes = a.nbytes if grid.promote_a else 0
        size = a_bytes + (b.nbytes if grid.promote_b else 0)
        if size > self.hw.shared_sram_bytes:
            raise RuntimeError("Panel group exceeds shared SRAM")
        self.peak_shared = max(self.peak_shared, size)
        self.read += size
        cycles = self.hw.dma_startup_cycles + _ceil(size, self.hw.dma_bytes_per_cycle)
        self.stage += cycles
        self.engine.issue(None, "SHARED_DMA", "npu.stage", cycles, tile=tile, nbytes=size)
        # The first group is the largest. Reuse its storage for every edge group.
        if self.shared is None:
            self.shared = bytearray(size)
        if grid.promote_a:
            lhs = _view(self.shared, 0, *a.shape)
            lhs[:] = a
            a = lhs
        if grid.promote_b:
            rhs = _view(self.shared, a_bytes, *b.shape)
            rhs[:] = b
            b = rhs
        return a, b

    def partition(self, core, schedule, a, b, rows, cols, tile, mcast_mask=0):
        hw, ir, kernel = self.hw, self.ir, self.kernel
        bm, bn, bk = ir.block_m, ir.block_n, ir.block_k
        vmem = self.vmem[core]
        output_slot = self.counts[core] % kernel.grid.output_stages
        self.output_wait += self.engine.begin_output(core, tile, output_slot, self.releases[core][output_slot])
        acc = _view(vmem, kernel.c_acc_offset + output_slot * 4 * bm * bn, bm, bn)[:rows, :cols]
        acc.fill(0)
        ready = {}
        read_stalls = {}
        self.counts[core] += 1
        for step in schedule:
            t, slot = step.tile, step.slot
            if step.opcode == "npu.wait":
                self.wait += self.engine.wait(core, ready.pop(t), tile=tile, k_tile=t, slot=slot)
                continue
            start = t * bk
            width = min(bk, ir.k - start) if kernel.grid.shrink else bk
            # The active rectangle can shrink in all three axes. The physical
            # strides and XOR phases are still those of the allocated rings.
            a_offset = kernel.a_slot_offsets[t % len(kernel.a_slot_offsets)]
            b_offset = kernel.b_slot_offsets[t % len(kernel.b_slot_offsets)]
            lhs = _view(vmem, a_offset, bm, bk)
            rhs = _view(vmem, b_offset, bk, bn)
            ai = _indices(rows, width, ir.swizzle_a)
            bi = _indices(width, cols, ir.swizzle_b)
            if step.opcode == "npu.dma_load_2d":
                # Each retained K tile has its own physical slot and global panel tag.
                # A different Split-K partition may have executed here last.
                keep = kernel.grid.input_reuse
                hit = "none"
                if keep != "none":
                    panel = tile[0 if keep == "a" else 1]
                    if self.resident[core].get(t) == panel:
                        hit = keep
                    self.resident[core][t] = panel
                a_bytes = b_bytes = 0
                if hit != "a":
                    _load(lhs, ai, a[:, start:start + width], (rows, width))
                    a_bytes = 4 * width * rows
                    self.a_loads += 1
                if hit != "b":
                    src_b = self.packed_b[t, tile[1]][:width, :cols] if self.packed_b is not None else b[start:start + width, :]
                    _load(rhs, bi, src_b, (width, cols))
                    b_bytes = 4 * width * cols
                    self.b_loads += 1
                reused = 4 * (rows + cols) * width - a_bytes - b_bytes
                self.reused += reused
                shared = (a_bytes if kernel.grid.promote_a else 0) + (b_bytes if kernel.grid.promote_b else 0)
                mcast = ((a_bytes if (mcast_mask & 1) and not kernel.grid.promote_a else 0) +
                         (b_bytes if (mcast_mask & 2) and not kernel.grid.promote_b else 0))
                self.multicast_saved += mcast
                direct = a_bytes + b_bytes - shared - mcast
                self.read += direct
                self.shared_read += shared
                startup = hw.dma_startup_cycles if direct else 0
                transfer = (_ceil(direct, hw.dma_bytes_per_cycle) +
                            _ceil(shared, hw.shared_bytes_per_cycle) +
                            _ceil(mcast, hw.interconnect_bytes_per_cycle))
                write = 0
                if hw.sram:
                    reads, writes = hw.sram.matrix(
                        a_offset, b_offset, rows, cols, width, bk, bn, ir.swizzle_a, ir.swizzle_b, hit,
                        pack_b=kernel.grid.weight_packing,
                    )
                    read_stalls[t] = reads
                    write = writes * hw.bank_conflict_penalty
                    self.bank_write += write
                ready[t] = self.engine.load(
                    core, step.opcode, transfer + write, min_latency=startup, reused_bytes=reused,
                    tile=tile, k_tile=t, slot=slot, nbytes=direct + shared + mcast, shared_bytes=shared + mcast,
                    bank_stall_cycles=write,
                )
                continue
            if step.opcode != "npu.mxu_matmul":
                raise ValueError(f"Unknown matrix instruction {step.opcode}")
            x, y = lhs[ai], rhs[bi]
            d = hw.mxu_dim
            for i in range(0, rows, d):
                for j in range(0, cols, d):
                    acc[i:i+d, j:j+d] += x[i:i+d, :] @ y[:, j:j+d]
                    self.microtiles += 1
            macs = rows * cols * width
            compute = _ceil(macs, d * d)
            if hw.sram:
                penalty = read_stalls.pop(t) * hw.bank_conflict_penalty
            else:
                ways_a = analyze_sram_bank_conflicts(rows, bk, swizzle=ir.swizzle_a)
                ways_b = 1 if kernel.grid.weight_packing else analyze_sram_bank_conflicts(width, bn, swizzle=ir.swizzle_b)
                penalty = (ways_a + ways_b - 2) * hw.bank_conflict_penalty
            self.macs += macs
            self.compute += compute
            self.bank += penalty
            self.engine.issue(core, "MXU", step.opcode, compute + penalty, tile=tile, k_tile=t, slot=slot,
                              bank_stall_cycles=penalty)
        return acc

    def finish(self, ids, partials, bias, out, tile):
        hw, ep = self.hw, self.kernel.epilogue
        acc = partials[0]
        owner = ids[0]
        grid = self.kernel.grid
        slot = (self.counts[owner] - 1) % grid.output_stages
        overlap = grid.output_stages > 1
        ready = 0
        vpu = _ceil(acc.size, hw.vpu_width)
        if len(ids) > 1:
            self.engine.barrier(ids, drain=False)
            size = acc.nbytes
            transfer = hw.interconnect_startup_cycles + _ceil(size, hw.interconnect_bytes_per_cycle)
            for peer, partial in zip(ids[1:], partials[1:], strict=True):
                acc += partial
                self.engine.issue(owner, "INTERCONNECT", "npu.reduce", transfer, tile=tile, nbytes=size, peer=peer)
                self.engine.issue(owner, "VPU", "npu.reduce", vpu, tile=tile)
                self.reduce += transfer + vpu
                self.reduce_bytes += size
            self.engine.barrier(ids, drain=False)

        if bias is not None:
            # Retained input slots must survive the epilogue.
            rows, cols = acc.shape
            stride = 4 * self.ir.block_n * (1 if ep.bias == "column" else self.ir.block_m)
            buf = _view(self.vmem[owner], grid.bias_offset + slot * stride, 1 if ep.bias == "column" else rows, cols)
            buf.fill(0)
            buf[:out.shape[0], :out.shape[1]] = bias
            acc += buf
            self.read += buf.nbytes
            load = hw.dma_startup_cycles + _ceil(buf.nbytes, hw.dma_bytes_per_cycle)
            self.engine.issue(owner, "DMA_LD", "npu.dma_load_bias", load, tile=tile, nbytes=buf.nbytes)
            ready = self.engine.issue(owner, "VPU", "npu.vpu_bias", vpu, tile=tile, asynchronous=overlap)
            self.epilogue += load + vpu
        if ep.activation != "none":
            maximum = np.fmax if ep.activation == "maxnum" else np.maximum
            maximum(acc, 0, out=acc)
            ready = self.engine.issue(owner, "VPU", "npu.vpu_relu", vpu, tile=tile,
                                      asynchronous=overlap, after=ready)
            self.epilogue += vpu
        out[:] = acc[:out.shape[0], :out.shape[1]]
        store = hw.dma_startup_cycles + _ceil(acc.nbytes, hw.dma_bytes_per_cycle)
        self.written += acc.nbytes
        self.store += store
        self.releases[owner][slot] = self.engine.issue(
            owner, "DMA_ST", "npu.dma_store_2d", store, tile=tile, nbytes=acc.nbytes,
            asynchronous=overlap, after=ready,
        )

    def run(self, a, b, out, bias):
        hw, ir, grid = self.hw, self.ir, self.kernel.grid
        bm, bn, bk = ir.block_m, ir.block_n, ir.block_k
        gm, gn = grid.group
        if grid.weight_packing:
            self.packed_b = {}
            for kt in range(_ceil(ir.k, bk)):
                for pn in range(_ceil(ir.n, bn)):
                    raw = b[kt * bk:(kt + 1) * bk, pn * bn:(pn + 1) * bn]
                    block = np.zeros((bk, bn), dtype=np.float32)
                    block[:raw.shape[0], :raw.shape[1]] = raw
                    self.packed_b[kt, pn] = block
        panel = None
        lhs, rhs, base_m, base_n = a, b, 0, 0
        wave_count = 0
        wave_rows: list[int] = []
        wave_cols: list[int] = []
        for pm, pn, *ids in grid.jobs(ir):
            tile = (pm, pn)
            if (grid.promote_a or grid.promote_b) and panel != (pm // gm, pn // gn):
                panel = pm // gm, pn // gn
                base_m, base_n = panel[0] * gm * bm, panel[1] * gn * bn
                lhs, rhs = self.stage_panels(a[base_m:base_m + gm * bm], b[:, base_n:base_n + gn * bn], tile)
            mcast_mask = 0
            if grid.multicast and hw.num_cores > 1 and self.kernel.split_k == 1:
                if wave_count % hw.num_cores == 0:
                    wave_rows.clear()
                    wave_cols.clear()
                if pm in wave_rows:
                    mcast_mask |= 1
                else:
                    wave_rows.append(pm)
                if pn in wave_cols:
                    mcast_mask |= 2
                else:
                    wave_cols.append(pn)
                wave_count += 1
            r, c = pm * bm, pn * bn
            x = lhs[r - base_m:r - base_m + bm]
            y = rhs[:, c - base_n:c - base_n + bn]
            dst = out[r:r+bm, c:c+bn]
            rows, cols = dst.shape if grid.shrink else (bm, bn)
            partials = [self.partition(core, steps, x, y, rows, cols, tile, mcast_mask=mcast_mask)
                        for core, steps in zip(ids, grid.partitions, strict=True)]
            tile_bias = None
            if bias is not None:
                tile_bias = bias[c:c+bn] if bias.ndim == 1 else bias[r:r+bm, c:c+bn]
            self.finish(ids, partials, tile_bias, dst, tile)
        fabric = self.engine if isinstance(self.engine, FabricEngine) else None
        if fabric:
            fabric.finish()
            self.wait, self.output_wait = fabric.input_wait, fabric.output_wait
        clocks = self.engine.core_cycles
        return NPUMatMulStats(
            total_cycles=max(clocks), core_cycles=clocks, core_tile_counts=tuple(self.counts),
            mxu_compute_cycles=self.compute, bank_conflict_stall_cycles=self.bank, dma_wait_stall_cycles=self.wait,
            bank_conflicts_a=ir.bank_conflicts_a_after, bank_conflicts_b=ir.bank_conflicts_b_after,
            vmem_used_bytes=self.kernel.total_vmem_bytes, vmem_capacity_bytes=hw.vmem_size_bytes,
            num_stages=ir.num_stages, swizzled=ir.swizzle_a is not None, epilogue_cycles=self.epilogue,
            store_cycles=self.store, split_k=self.kernel.split_k, reduction_cycles=self.reduce,
            reduction_bytes=self.reduce_bytes, shared_sram_used_bytes=self.peak_shared, shared_load_cycles=self.stage,
            shared_bytes_read=self.shared_read, memory_policy=grid.memory_policy,
            hbm_bytes_read=self.read, hbm_bytes_written=self.written, useful_macs=ir.m * ir.n * ir.k,
            executed_macs=self.macs, mxu_tiles=self.microtiles,
            bank_padding_bytes=self.kernel.b_slot_offsets[0] - ir.smem_a_bytes,
            bank_write_stall_cycles=self.bank_write,
            input_reuse=grid.input_reuse, vmem_reused_bytes=self.reused,
            dma_queue_stall_cycles=self.engine.queue_stalls, a_loads=self.a_loads, b_loads=self.b_loads,
            output_stages=grid.output_stages, output_wait_cycles=self.output_wait,
            core_mapping=grid.core_mapping, hbm_wait_cycles=fabric.hbm_wait if fabric else 0,
            link_wait_cycles=fabric.link_wait if fabric else 0, noc_bytes=fabric.link_bytes if fabric else 0,
            noc_routing=grid.noc_routing, weight_packing=grid.weight_packing, multicast=grid.multicast,
            multicast_saved_bytes=self.multicast_saved, prefetch_distance=grid.prefetch_distance,
            resource_stats=self.engine.resource_stats, timeline=self.engine.timeline,
        )


def simulate_npu_matmul(compiled: CompiledNPUMatMul, a_in: Any, b_in: Any, c_out: Any,
                        *, bias: Any = None, trace: bool = False) -> NPUMatMulStats:
    def to_np(x):
        if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
            return x.detach().cpu().numpy().astype(np.float32, copy=True)
        return np.asarray(x, dtype=np.float32)

    ir = compiled.ir
    a, b, out = map(to_np, (a_in, b_in, c_out))
    expected = ((ir.m, ir.k), (ir.k, ir.n), (ir.m, ir.n))
    if (a.shape, b.shape, out.shape) != expected:
        raise ValueError(f"Program was compiled for static shapes {expected}")
    bias_arr = None if bias is None else to_np(bias)
    expected_bias = {"none": None, "column": (ir.n,), "matrix": (ir.m, ir.n)}[compiled.epilogue.bias]
    if (None if bias_arr is None else bias_arr.shape) != expected_bias:
        raise ValueError(f"Expected bias shape {expected_bias}")
    # A tile store must not overwrite inputs still needed by later tiles.
    if any(np.may_share_memory(out, src) for src in (a, b, bias_arr) if src is not None):
        out = np.empty_like(out)
    stats = _Simulator(compiled, trace=trace).run(a, b, out, bias_arr)
    if hasattr(c_out, "detach"):
        import torch

        c_out.copy_(torch.from_numpy(out).to(device=c_out.device, dtype=c_out.dtype))
    elif isinstance(c_out, np.ndarray) and c_out is not out:
        c_out[...] = out
    return stats
