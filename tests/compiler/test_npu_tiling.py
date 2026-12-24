"""L3 logical-core scheduling, boundary tiles and execution-based search."""

from dataclasses import replace
import re

import numpy as np
import pytest

import minitriton as mt
from minitriton.npu.mlir import verify_npu_ir
from tests.simulation import INTERVAL, replay_interval


def execute(kernel):
    ir, ep = kernel.ir, kernel.epilogue
    rng = np.random.default_rng(71)
    a = rng.standard_normal((ir.m, ir.k), dtype=np.float32)
    b = rng.standard_normal((ir.k, ir.n), dtype=np.float32)
    expected = a @ b
    bias = None
    if ep.bias != "none":
        bias = rng.standard_normal(ir.n if ep.bias == "column" else expected.shape, dtype=np.float32)
        expected += bias
    if ep.activation != "none":
        expected = np.maximum(expected, 0)
    out = np.full_like(expected, np.nan)
    if kernel.estimated_cost:
        check_cost(kernel.estimated_cost, kernel.run(a, b, out, bias=bias, simulation=INTERVAL))
        out.fill(np.nan)
    stats = kernel.run(a, b, out, bias=bias)
    np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4)
    assert stats.total_cycles == max(stats.core_cycles)
    assert 0 < stats.mxu_utilization <= 1
    return stats


def check_cost(cost, stats):
    assert cost.vmem_bytes == stats.vmem_used_bytes
    for name in ("total_cycles", "mxu_compute_cycles", "dma_wait_stall_cycles",
                 "bank_conflict_stall_cycles", "epilogue_cycles", "store_cycles",
                 "split_k", "reduction_cycles", "shared_load_cycles"):
        assert getattr(cost, name) == getattr(stats, name), name


@pytest.mark.parametrize("swizzle", [False, True])
def test_shrink_all_axes_and_preserve_physical_ring_layout(swizzle):
    options = dict(num_stages=3, swizzle=swizzle, epilogue=mt.MatMulEpilogue("matrix", "relu"))
    padded = execute(mt.compile_npu_matmul(35, 21, 49, **options))
    shrunk = execute(mt.compile_npu_matmul(35, 21, 49, tail_policy="shrink", **options))
    assert padded.executed_macs == 64 * 32 * 64
    assert shrunk.executed_macs == shrunk.useful_macs == 35 * 21 * 49
    assert shrunk.useful_mac_ratio == 1 > padded.useful_mac_ratio
    assert shrunk.vmem_used_bytes == padded.vmem_used_bytes
    assert shrunk.hbm_bytes_read == 4 * (35 * 49 + 2 * 49 * 21 + 35 * 21)
    assert shrunk.hbm_bytes_written == 4 * 35 * 21
    assert shrunk.mxu_tiles == 3 * 2 * 4
    assert shrunk.total_cycles < padded.total_cycles


def test_core_assignment_limits_makespan_on_uneven_edges():
    options = dict(hw=mt.NPUMatMulHWConfig(num_cores=2), tail_policy="shrink")
    cyclic = execute(mt.compile_npu_matmul(128, 40, 128, load_balance=False, **options))
    kernel = mt.compile_npu_matmul(128, 40, 128, **options)
    balanced = execute(kernel)
    assert kernel.grid.balanced
    assert sorted(job[:2] for job in kernel.grid.assignments) == [(i, j) for i in range(4) for j in range(2)]
    assert balanced.core_tile_counts == cyclic.core_tile_counts == (4, 4)
    assert balanced.load_imbalance_cycles == max(balanced.core_cycles) - min(balanced.core_cycles)
    assert balanced.load_imbalance_cycles < cyclic.load_imbalance_cycles
    assert balanced.total_cycles < cyclic.total_cycles
    assert balanced.mxu_compute_cycles == cyclic.mxu_compute_cycles
    assert balanced.mxu_utilization == balanced.mxu_compute_cycles / (2 * balanced.total_cycles)


def test_shared_sram_stages_each_panel_once_per_group():
    m = n = 128
    k = 64
    capacity = 4 * k * (64 + 64)
    hw = mt.NPUMatMulHWConfig(shared_sram_bytes=capacity, num_cores=4)
    kernel = mt.compile_npu_matmul(m, n, k, hw=hw)
    stats = execute(kernel)
    assert kernel.grid.group == (2, 2)
    assert stats.shared_sram_used_bytes == capacity
    assert stats.hbm_bytes_read == 4 * capacity
    assert stats.shared_load_cycles == 4 * (hw.dma_startup_cycles + capacity // hw.dma_bytes_per_cycle)
    assert stats.mxu_tiles == 16 * 4 * 4
    direct = execute(mt.compile_npu_matmul(m, n, k, hw=replace(hw, shared_sram_bytes=0)))
    assert stats.hbm_bytes_read * 2 == direct.hbm_bytes_read
    assert direct.shared_load_cycles == direct.shared_sram_used_bytes == 0
    with pytest.raises(MemoryError, match="shared SRAM"):
        mt.compile_npu_matmul(m, n, k, hw=replace(hw, shared_sram_bytes=capacity // 2 - 1))
    with pytest.raises(ValueError, match="exceeds shared SRAM"):
        verify_npu_ir(kernel.npuir.replace("npu.group_m = 2", "npu.group_m = 3"))


@pytest.mark.parametrize("bias", ["column", "matrix"])
def test_split_k_reduces_before_single_epilogue_and_store(bias):
    hw = mt.NPUMatMulHWConfig(num_cores=4, shared_sram_bytes=40 * 1024,
                              interconnect_bytes_per_cycle=37, vpu_width=7)
    options = dict(block_m=32, block_n=32, block_k=16, num_stages=2, swizzle=True,
                   hw=hw, tail_policy="shrink", cost_model=True, epilogue=mt.MatMulEpilogue(bias, "maxnum"))
    kernel = mt.compile_npu_matmul(35, 21, 113, split_k=3, **options)
    assert [[step.tile for step in steps if step.opcode == "npu.mxu_matmul"]
            for steps in kernel.grid.partitions] == [[0, 1, 2], [3, 4, 5], [6, 7]]
    assert all(len(set(job[2:])) == 3 for job in kernel.grid.assignments)
    assert kernel.npuir.count('"npu.zero"') == 3
    assert kernel.npuir.count('"npu.reduce"') == 1
    assert kernel.npuasm.index("REDUCE.ADD") < kernel.npuasm.index("VPU.VADD") < kernel.npuasm.index("VPU.VMAX")
    assert kernel.npuir.count('"npu.dma_store_2d"') == 1
    stats = execute(kernel)
    single = execute(mt.compile_npu_matmul(35, 21, 113, split_k=1, **options))
    assert stats.reduction_bytes == 2 * 4 * 35 * 21
    assert stats.reduction_cycles == 2 * sum(
        hw.interconnect_startup_cycles + (4 * size + 36) // 37 + (size + 6) // 7
        for size in (32 * 21, 3 * 21)
    )
    assert stats.epilogue_cycles == single.epilogue_cycles
    assert stats.hbm_bytes_written == single.hbm_bytes_written == 4 * 35 * 21
    assert sum(stats.core_tile_counts) == 2 * 3


def test_cost_model_trades_split_k_for_communication():
    hw = mt.NPUMatMulHWConfig(num_cores=4, fabric=mt.NPUFabricConfig(hbm_bytes_per_cycle=256))
    options = dict(block_m=32, block_n=32, block_k=16, num_stages=2, swizzle=True, cost_model=True)
    fast = mt.compile_npu_matmul(32, 32, 512, hw=hw, **options)
    slow = mt.compile_npu_matmul(32, 32, 512, hw=replace(hw, interconnect_bytes_per_cycle=1), **options)
    assert {c.split_k for c in fast.cost_candidates} == {1, 2, 3, 4}
    assert fast.split_k == 4 and slow.split_k == 1
    assert execute(fast).total_cycles < execute(slow).total_cycles


def test_verify_split_k_coverage_and_order():
    kernel = mt.compile_npu_matmul(32, 32, 53, split_k=2, hw=mt.NPUMatMulHWConfig(num_cores=3))
    for snapshot in kernel.pass_trace:
        assert verify_npu_ir(snapshot.ir_text).strip() == snapshot.ir_text.strip()
    source = kernel.npuir
    bad = re.sub(r'"npu.reduce"\((%\d+), (%\d+)\)', r'"npu.reduce"(\2, \1)', source)
    with pytest.raises(ValueError, match="partials in order"):
        verify_npu_ir(bad)
    with pytest.raises(ValueError, match="Split-K"):
        verify_npu_ir(source.replace("npu.split_k = 2", "npu.split_k = 3"))
    with pytest.raises(ValueError, match="core count"):
        verify_npu_ir(source.replace("npu.num_cores = 3", "npu.num_cores = 1"))


def test_autotune_executes_every_legal_combination_and_reuses_winner():
    options = dict(hw=mt.NPUMatMulHWConfig(num_cores=3, shared_sram_bytes=32000),
                   block_m=32, block_n=16, block_k=16, tail_policy="shrink",
                   epilogue=mt.MatMulEpilogue("column", "relu"))
    kernel = mt.compile_npu_matmul(35, 21, 49, autotune=True, **options)
    trials = kernel.autotune_results
    assert len(trials) == 3 * 3 * 2  # splits, stages, layouts
    assert {t.candidate for t in trials} == set(kernel.cost_candidates)
    for trial in trials:
        check_cost(trial.candidate, replay_interval(kernel, trial.candidate))
    assert [t.rank() for t in trials] == sorted(t.rank() for t in trials)
    assert kernel.last_stats is None and kernel.autotune_seconds > 0
    assert execute(kernel) == trials[0].stats
    assert kernel.autotune_results is trials


def test_autotune_can_overrule_prediction():
    # Two and three stages tie in the static model. On a 64-bank chip the
    # extra slot hides more input latency than the static ranking predicts.
    hw = mt.NPUMatMulHWConfig(sram=mt.NPUSRAMConfig(banks=64))
    kernel = mt.compile_npu_matmul(32, 64, 64, hw=hw, block_m=32, block_n=32, block_k=16,
                                   swizzle=True, autotune=True)
    predicted = kernel.cost_candidates[0]
    winner = kernel.autotune_results[0]
    baseline = next(t for t in kernel.autotune_results if t.candidate == predicted)
    assert predicted.total_cycles == winner.candidate.total_cycles
    assert predicted.vmem_bytes < winner.candidate.vmem_bytes
    assert winner.stats.total_cycles < baseline.stats.total_cycles
    assert kernel.ir.num_stages == winner.candidate.num_stages > predicted.num_stages
    assert kernel.estimated_cost == winner.candidate
    assert winner.stats == execute(kernel)


@pytest.mark.parametrize("options,error", [
    (dict(hw=mt.NPUMatMulHWConfig(num_cores=0)), "positive"),
    (dict(hw=mt.NPUMatMulHWConfig(shared_sram_bytes=-1)), "nonnegative"),
    (dict(split_k=2), "core count"),
    (dict(split_k=3, hw=mt.NPUMatMulHWConfig(num_cores=4)), "K tiles"),
    (dict(split_k=True), "split_k"),
    (dict(tail_policy="invalid"), "tail_policy"),
    (dict(autotune=1), "boolean"),
])
def test_invalid_settings(options, error):
    with pytest.raises(ValueError, match=error):
        mt.compile_npu_matmul(16, 16, 32, **options)
