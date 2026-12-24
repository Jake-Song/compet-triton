"""Input DMA channels, bounded admission and per-core K-panel residency."""

from dataclasses import replace
import re

import numpy as np
import pytest

import minitriton as mt
from mininpu.events import EventEngine
from minitriton.npu.mlir import verify_npu_ir
from tests.simulation import INTERVAL


def run(kernel):
    ir = kernel.ir
    rng = np.random.default_rng(273)
    a = rng.standard_normal((ir.m, ir.k), dtype=np.float32)
    b = rng.standard_normal((ir.k, ir.n), dtype=np.float32)
    ref = a @ b
    bias = None
    if kernel.epilogue.bias == "matrix":
        bias = rng.standard_normal(ref.shape, dtype=np.float32)
        ref += bias
    out = np.full_like(ref, np.nan)
    if kernel.estimated_cost:
        interval = kernel.run(a, b, out, bias=bias, simulation=INTERVAL)
        for key in ("total_cycles", "vmem_reused_bytes", "dma_queue_stall_cycles", "hbm_bytes_read"):
            assert getattr(interval, key) == getattr(kernel.estimated_cost, key)
        out.fill(np.nan)
    stats = kernel.run(a, b, out, bias=bias, trace=True)
    np.testing.assert_allclose(out, ref, atol=1e-4, rtol=1e-4)
    assert stats.vmem_reused_bytes == sum(e.reused_bytes for e in stats.timeline)
    assert stats.dma_queue_stall_cycles == sum(e.duration for e in stats.timeline if e.opcode == "npu.dma_queue_wait")
    return stats


def test_queue_holds_pending_results_after_the_port_is_free():
    engine = EventEngine(2, trace=True, dma_channels=2, dma_queue_depth=2)
    assert engine.load(0, "a", 5, min_latency=100) == 100
    assert engine.load(0, "b", 10, min_latency=20) == 20
    assert engine.load(0, "c", 5) == 25
    assert engine.load(1, "d", 2) == 2
    assert engine.queue_stalls == 20
    assert [e.start_cycle for e in engine.timeline if e.opcode == "c"] == [20]
    for options in (dict(dma_channels=0), dict(dma_queue_depth=-1)):
        with pytest.raises(ValueError, match="dma_"):
            mt.compile_npu_matmul(32, 32, 64, hw=mt.NPUMatMulHWConfig(**options))


@pytest.mark.parametrize("m,n,keep", [(32, 256, "a"), (256, 32, "b")])
def test_reuse_full_k_and_pressure_tradeoff(m, n, keep):
    hw = mt.NPUMatMulHWConfig(
        dma_bytes_per_cycle=16, sram=mt.NPUSRAMConfig(read_ports=2, write_ports=2),
        fabric=mt.NPUFabricConfig(hbm_bytes_per_cycle=256))
    def compile(hw, mode="auto"):
        return mt.compile_npu_matmul(m, n, 128, input_reuse=mode, hw=hw, num_stages=3)

    direct = run(compile(hw, "none"))
    kernel = compile(hw)
    assert "VMEM.RETAIN" in kernel.npuasm and ".IF_MISS" in kernel.npuasm
    s = run(kernel)
    assert s.input_reuse == keep and s.vmem_used_bytes == 26624
    assert (s.a_loads, s.b_loads) == ((8, 64) if keep == "a" else (64, 8))
    assert direct.hbm_bytes_read - s.hbm_bytes_read == s.vmem_reused_bytes == 114688
    assert s.total_cycles < direct.total_cycles
    dual = replace(hw, dma_channels=2)
    parallel = run(compile(dual))
    assert parallel.total_cycles < s.total_cycles
    shallow = run(compile(replace(dual, dma_queue_depth=1)))
    assert shallow.total_cycles > parallel.total_cycles
    assert shallow.dma_queue_stall_cycles > parallel.dma_queue_stall_cycles
    small = replace(hw, vmem_size_bytes=16384)
    assert run(compile(small)).input_reuse == "none"
    with pytest.raises(MemoryError, match="VMEM"):
        compile(small, keep)


def test_mixed_shared_source_retained_slots_survive_bias_and_split_k():
    hw = mt.NPUMatMulHWConfig(num_cores=3, shared_sram_bytes=4 * 32 * 77, dma_channels=2,
                              dma_queue_depth=2, sram=mt.NPUSRAMConfig())
    mm = mt.compile_npu_matmul(63, 149, 77, hw=hw, split_k=2, input_reuse="a",
                                memory_policy="shared_b", tail_policy="shrink", swizzle=True,
                                num_stages=3, block_m=32, block_n=32, block_k=16,
                                epilogue=mt.MatMulEpilogue("matrix"), cost_model=True)
    stats = run(mm)
    assert stats.vmem_reused_bytes > 0
    assert len(mm.a_slot_offsets) == 5 and len(mm.b_slot_offsets) == 3
    assert mm.grid.bias_offset + 4096 == mm.c_acc_offset
    bad = re.sub("npu.bias_offset = [0-9]+", "npu.bias_offset = 0", mm.npuir)
    with pytest.raises(ValueError, match="bias overlaps"):
        verify_npu_ir(bad)
    with pytest.raises(ValueError, match="slot mismatch"):
        verify_npu_ir(mm.npuir.replace("npu.retain = 1", "npu.retain = 2"))


@mt.jit
def add(x, y, out, n, BLOCK_SIZE: mt.constexpr):
    i = mt.program_id(0) * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    mt.store(out + i, mt.load(x + i, mask=i < n) + mt.load(y + i, mask=i < n), mask=i < n)


def test_vector_two_inputs_use_distinct_channels_when_queue_allows_it():
    x = np.arange(99, dtype=np.float32)
    out = np.empty_like(x)
    results = []
    for depth in [1, 2]:
        hw = mt.NPUTargetConfig(dma_channels=2, dma_queue_depth=depth, dma_startup_cycles=20, vpu_op_latency=4)
        k = add.compile(x, x, out, len(x), BLOCK_SIZE=128, target="npu", npu_config=hw)
        s = k.launch(1, [x, x, out, len(x)], trace=True)
        np.testing.assert_array_equal(out, x + x)
        first, second = (e for e in s.timeline if e.resource.startswith("DMA_LD"))
        assert (second.start_cycle < first.ready_cycle) == (depth == 2)
        if depth == 2:
            assert first.resource != second.resource
        assert s.unpipelined_cycles == sum(e.duration for e in s.timeline if e.resource != "CTRL")
        results.append(s)
    serial, parallel = results
    assert serial.dma_queue_stall_cycles > parallel.dma_queue_stall_cycles == 0
    assert serial.vliw_cycles == serial.unpipelined_cycles
    assert serial.vliw_cycles > parallel.vliw_cycles
