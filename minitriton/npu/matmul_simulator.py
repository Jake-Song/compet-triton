"""Execute the verified output grid with independent logical NPU core clocks."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from minitriton.ir.matmul_ir import analyze_sram_bank_conflicts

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
    def __init__(self, kernel):
        self.kernel = kernel
        self.ir, self.hw = kernel.ir, kernel.hw
        self.clocks = [0] * self.hw.num_cores
        self.counts = [0] * self.hw.num_cores
        self.vmem = [bytearray(kernel.total_vmem_bytes) for _ in self.clocks]
        self.shared = None
        self.shared_read = 0
        self.compute = self.wait = self.bank = self.epilogue = self.store = 0
        self.reduce = self.reduce_bytes = self.stage = self.peak_shared = 0
        self.read = self.written = self.macs = self.microtiles = 0

    def stage_panels(self, a, b):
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
        self.clocks = [max(self.clocks) + cycles] * self.hw.num_cores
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

    def partition(self, core, schedule, a, b, rows, cols):
        hw, ir, kernel = self.hw, self.ir, self.kernel
        bm, bn, bk = ir.block_m, ir.block_n, ir.block_k
        vmem = self.vmem[core]
        acc = _view(vmem, kernel.c_acc_offset, bm, bn)[:rows, :cols]
        acc.fill(0)
        clock = bus = self.clocks[core]
        ready = {}
        self.counts[core] += 1
        for step in schedule:
            t, slot = step.tile, step.slot
            if step.opcode == "npu.wait":
                stall = max(0, ready.pop(t) - clock)
                self.wait += stall
                clock += stall
                continue
            start = t * bk
            width = min(bk, ir.k - start) if kernel.grid.shrink else bk
            # The active rectangle can shrink in all three axes. The physical
            # strides and XOR phases are still those of the allocated rings.
            lhs = _view(vmem, kernel.a_slot_offsets[slot], bm, bk)
            rhs = _view(vmem, kernel.b_slot_offsets[slot], bk, bn)
            ai = _indices(rows, width, ir.swizzle_a)
            bi = _indices(width, cols, ir.swizzle_b)
            if step.opcode == "npu.dma_load_2d":
                _load(lhs, ai, a[:, start:start + width], (rows, width))
                _load(rhs, bi, b[start:start + width, :], (width, cols))
                shared = 4 * width * ((rows if kernel.grid.promote_a else 0) +
                                      (cols if kernel.grid.promote_b else 0))
                direct = 4 * (rows + cols) * width - shared
                self.read += direct
                self.shared_read += shared
                startup = hw.dma_startup_cycles if direct else 0
                bus = (max(bus, clock) + _ceil(direct, hw.dma_bytes_per_cycle)
                       + _ceil(shared, hw.shared_bytes_per_cycle))
                ready[t] = max(clock + startup, bus)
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
            ways_a = analyze_sram_bank_conflicts(rows, bk, swizzle=ir.swizzle_a)
            ways_b = analyze_sram_bank_conflicts(width, bn, swizzle=ir.swizzle_b)
            penalty = (ways_a + ways_b - 2) * hw.bank_conflict_penalty
            self.macs += macs
            self.compute += compute
            self.bank += penalty
            clock += compute + penalty
        self.clocks[core] = clock
        return acc

    def finish(self, ids, partials, bias, out):
        hw, ep = self.hw, self.kernel.epilogue
        acc = partials[0]
        vpu = _ceil(acc.size, hw.vpu_width)
        if len(ids) > 1:
            for partial in partials[1:]:
                acc += partial
            size = acc.nbytes
            cycles = (len(ids) - 1) * (hw.interconnect_startup_cycles +
                                       _ceil(size, hw.interconnect_bytes_per_cycle) + vpu)
            self.reduce += cycles
            self.reduce_bytes += (len(ids) - 1) * size
            barrier = max(self.clocks[i] for i in ids) + cycles
            for core in ids:
                self.clocks[core] = barrier

        owner = ids[0]
        extra = 0
        if bias is not None:
            # The owner's now-dead input ring holds the bias.
            rows, cols = acc.shape
            buf = _view(self.vmem[owner], 0, 1 if ep.bias == "column" else rows, cols)
            buf.fill(0)
            buf[:out.shape[0], :out.shape[1]] = bias
            acc += buf
            self.read += buf.nbytes
            extra += hw.dma_startup_cycles + _ceil(buf.nbytes, hw.dma_bytes_per_cycle) + vpu
        if ep.activation != "none":
            maximum = np.fmax if ep.activation == "maxnum" else np.maximum
            maximum(acc, 0, out=acc)
            extra += vpu
        out[:] = acc[:out.shape[0], :out.shape[1]]
        store = hw.dma_startup_cycles + _ceil(acc.nbytes, hw.dma_bytes_per_cycle)
        self.written += acc.nbytes
        self.store += store
        self.epilogue += extra
        self.clocks[owner] += extra + store

    def run(self, a, b, out, bias):
        hw, ir, grid = self.hw, self.ir, self.kernel.grid
        bm, bn = ir.block_m, ir.block_n
        gm, gn = grid.group
        panel = None
        lhs, rhs, base_m, base_n = a, b, 0, 0
        for pm, pn, *ids in grid.jobs(ir):
            if (grid.promote_a or grid.promote_b) and panel != (pm // gm, pn // gn):
                panel = pm // gm, pn // gn
                base_m, base_n = panel[0] * gm * bm, panel[1] * gn * bn
                lhs, rhs = self.stage_panels(a[base_m:base_m + gm * bm], b[:, base_n:base_n + gn * bn])
            r, c = pm * bm, pn * bn
            x = lhs[r - base_m:r - base_m + bm]
            y = rhs[:, c - base_n:c - base_n + bn]
            dst = out[r:r+bm, c:c+bn]
            rows, cols = dst.shape if grid.shrink else (bm, bn)
            partials = [self.partition(core, steps, x, y, rows, cols)
                        for core, steps in zip(ids, grid.partitions, strict=True)]
            tile_bias = None
            if bias is not None:
                tile_bias = bias[c:c+bn] if bias.ndim == 1 else bias[r:r+bm, c:c+bn]
            self.finish(ids, partials, tile_bias, dst)
        return NPUMatMulStats(
            total_cycles=max(self.clocks), core_cycles=tuple(self.clocks), core_tile_counts=tuple(self.counts),
            mxu_compute_cycles=self.compute, bank_conflict_stall_cycles=self.bank, dma_wait_stall_cycles=self.wait,
            bank_conflicts_a=ir.bank_conflicts_a_after, bank_conflicts_b=ir.bank_conflicts_b_after,
            vmem_used_bytes=self.kernel.total_vmem_bytes, vmem_capacity_bytes=hw.vmem_size_bytes,
            num_stages=ir.num_stages, swizzled=ir.swizzle_a is not None, epilogue_cycles=self.epilogue,
            store_cycles=self.store, split_k=self.kernel.split_k, reduction_cycles=self.reduce,
            reduction_bytes=self.reduce_bytes, shared_sram_used_bytes=self.peak_shared, shared_load_cycles=self.stage,
            shared_bytes_read=self.shared_read, memory_policy=grid.memory_policy,
            hbm_bytes_read=self.read, hbm_bytes_written=self.written, useful_macs=ir.m * ir.n * ir.k,
            executed_macs=self.macs, mxu_tiles=self.microtiles,
        )


def simulate_npu_matmul(compiled: CompiledNPUMatMul, a_in: Any, b_in: Any, c_out: Any,
                        *, bias: Any = None) -> NPUMatMulStats:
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
    stats = _Simulator(compiled).run(a, b, out, bias_arr)
    if hasattr(c_out, "detach"):
        import torch

        c_out.copy_(torch.from_numpy(out).to(device=c_out.device, dtype=c_out.dtype))
    elif isinstance(c_out, np.ndarray) and c_out is not out:
        c_out[...] = out
    return stats
