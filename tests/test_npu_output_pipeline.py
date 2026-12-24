"""Cross-tile dependencies for the MXU, epilogue and store pipeline."""

from itertools import groupby

import numpy as np
import pytest

import minitriton as mt
from minitriton.npu.mlir import verify_npu_ir


def check(kernel):
    ir = kernel.ir
    rng = np.random.default_rng(204)
    a = rng.standard_normal((ir.m, ir.k), dtype=np.float32)
    b = rng.standard_normal((ir.k, ir.n), dtype=np.float32)
    expected = a @ b
    bias = None
    if kernel.epilogue.bias == "matrix":
        bias = rng.standard_normal(expected.shape, dtype=np.float32)
        expected += bias
    out = np.full_like(expected, np.nan)
    interval = mt.NPUSimulationOptions(sram_access_model="interval")
    stats = kernel.run(a, b, out, trace=True, simulation=interval, bias=bias)
    np.testing.assert_allclose(out, np.maximum(expected, 0), atol=1e-4, rtol=1e-4)
    assert stats.total_cycles == max(e.ready_cycle for e in stats.timeline)
    assert stats.output_wait_cycles == sum(e.duration for e in stats.timeline if e.opcode == "npu.wait_output")
    if kernel.estimated_cost:
        assert stats.total_cycles == kernel.estimated_cost.total_cycles
        assert stats.output_wait_cycles == kernel.estimated_cost.output_wait_cycles
    # A new occupant must not issue even a prefetch into an unreleased slot.
    for core in range(kernel.hw.num_cores):
        for slot in range(stats.output_stages):
            events = (e for e in stats.timeline if e.core == core and e.output_slot == slot
                      and e.opcode != "npu.wait_output")
            previous = 0
            for _, uses in groupby(events, key=lambda e: e.tile):
                uses = list(uses)
                assert min(e.issue_cycle for e in uses) >= previous
                previous = max(e.end_cycle for e in uses)
    return stats


def test_three_tiles_overlap_and_wait_for_slot_release():
    def compile(stages, cap=65536):
        hw = mt.NPUMatMulHWConfig(vpu_width=4, dma_bytes_per_cycle=128, vmem_size_bytes=cap,
                                  sram=mt.NPUSRAMConfig(read_ports=2, write_ports=2),
                                  fabric=mt.NPUFabricConfig(hbm_bytes_per_cycle=256))
        return mt.compile_npu_matmul(32, 256, 16, hw=hw, num_stages=1, output_stages=stages,
                                     epilogue=mt.MatMulEpilogue(activation="relu"))

    one, two = check(compile(1)), check(compile(2))
    kernel = compile(None)
    three = check(kernel)
    assert (one.total_cycles, two.total_cycles, three.total_cycles) == (4544, 2528, 2360)
    assert (one.output_wait_cycles, two.output_wait_cycles, three.output_wait_cycles) == (0, 812, 420)
    assert three.output_stages == 3
    assert (one.vmem_used_bytes, two.vmem_used_bytes, three.vmem_used_bytes) == (8192, 12288, 16384)
    assert one.hbm_bytes_read == two.hbm_bytes_read == three.hbm_bytes_read
    assert {(e.resource, e.output_slot) for e in three.timeline if e.start_cycle <= 452 < e.end_cycle} == {
        ("DMA_ST", 0), ("VPU", 1), ("MXU", 2)
    }
    assert "DMA.ST.2D.ASYNC" in kernel.npuasm
    assert compile(None, 12288).grid.output_stages == 2
    with pytest.raises(MemoryError, match="VMEM"):
        compile(3, 12288)
    with pytest.raises(ValueError, match="output_stages"):
        compile(0)
    with pytest.raises(ValueError, match="accumulator ring"):
        verify_npu_ir(kernel.npuir.replace("npu.output_stages = 3", "npu.output_stages = 2"))
    with pytest.raises(ValueError, match="release"):
        verify_npu_ir(kernel.npuir.replace("release_slots = 3", "release_slots = 2"))


@pytest.mark.parametrize("split", [1, 2, 3])
def test_pipeline_drains_split_k_bias_and_partial_tiles(split):
    hw = mt.NPUMatMulHWConfig(num_cores=3, dma_channels=2, dma_queue_depth=2, vpu_width=3,
                              shared_sram_bytes=4 * 83 * 64, sram=mt.NPUSRAMConfig())
    kernel = mt.compile_npu_matmul(69, 157, 83, hw=hw, block_m=32, block_n=32, block_k=16,
                                   swizzle=True, num_stages=3, tail_policy="shrink", output_stages=3,
                                   split_k=split, input_reuse="a", memory_policy="shared_a",
                                   epilogue=mt.MatMulEpilogue("matrix", "relu"), cost_model=True)
    stats = check(kernel)
    assert kernel.grid.bias_offset + 3 * 4096 == kernel.c_acc_offset
    assert kernel.c_acc_offset + 3 * 4096 == stats.vmem_used_bytes
    assert stats.hbm_bytes_written == 4 * 69 * 157
    assert sum(e.resource == "DMA_ST" for e in stats.timeline) == 15
