"""Physical dispatch and chronological HBM / mesh arbitration."""

from collections import defaultdict
from dataclasses import replace

import numpy as np
import pytest

import minitriton as mt
from minitriton.npu.mlir import verify_npu_ir

INTERVAL = mt.NPUSimulationOptions(sram_access_model="interval")


def run(shape, hw, mode="linear", **opts):
    shape = tuple(shape)
    m, n, k = shape
    fixed = dict(block_m=32, block_n=32, block_k=16, num_stages=2, swizzle=True, split_k=1)
    mm = mt.compile_npu_matmul(*shape, hw=hw, core_mapping=mode, cost_model=True, **(fixed | opts))
    rng = np.random.default_rng(5)
    a = rng.standard_normal((m, k), dtype=np.float32)
    b = rng.standard_normal((k, n), dtype=np.float32)
    expected = a @ b
    bias = None
    if mm.epilogue.bias == "column":
        bias = rng.standard_normal(n, dtype=np.float32)
        expected = np.maximum(expected + bias, 0)
    out = np.full_like(expected, np.nan)
    stats = mm.run(a, b, out, trace=True, simulation=INTERVAL, bias=bias)
    np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4)
    assert mm.run(a, b, out, bias=bias, simulation=INTERVAL) == stats
    assert stats.total_cycles == max(e.ready_cycle for e in stats.timeline) == max(stats.core_cycles)
    for field in ("total_cycles", "dma_wait_stall_cycles", "dma_queue_stall_cycles", "output_wait_cycles",
                  "hbm_wait_cycles", "link_wait_cycles", "hbm_bytes_read", "reduction_cycles",
                  "bank_write_stall_cycles", "bank_conflict_stall_cycles", "multicast_saved_bytes"):
        assert getattr(mm.estimated_cost, field) == getattr(stats, field), field
    slots = defaultdict(int)
    for e in stats.timeline:
        key = e.core, e.resource
        assert slots[key] <= e.start_cycle
        slots[key] = e.end_cycle
    hbm = [e for e in stats.timeline if e.resource == "HBM"]
    links = [e for e in stats.timeline if e.resource.startswith("LINK.")]
    assert sum(e.nbytes for e in hbm) == stats.hbm_bytes_read + stats.hbm_bytes_written
    assert sum(e.duration for e in hbm) == mm.estimated_cost.hbm_service_cycles
    assert sum(e.nbytes for e in links) == mm.estimated_cost.noc_bytes == stats.noc_bytes
    assert sum(e.start_cycle - e.issue_cycle for e in hbm) == stats.hbm_wait_cycles
    assert sum(e.start_cycle - e.issue_cycle for e in links) == stats.link_wait_cycles
    busy = [r.busy_cycles for r in stats.resource_stats if r.resource.startswith("LINK.")]
    assert max(busy, default=0) == mm.estimated_cost.busiest_link_cycles
    return mm, stats


def test_xy_links_are_directed_and_mapping_moves_work_toward_hbm():
    fabric = mt.NPUFabricConfig(memory_node=3)
    assert list(fabric.route(3, 0)) == [(3, 2), (2, 0)]
    assert list(fabric.route(0, 3)) == [(0, 1), (1, 3)]
    hw = mt.NPUMatMulHWConfig(num_cores=4, fabric=fabric)
    _, linear = run((32, 32, 64), hw)
    mm, compact = run((32, 32, 64), hw, "auto")
    assert mm.grid.core_mapping == "compact"
    assert mm.grid.core_order == (3, 1, 2, 0)
    assert mm.grid.assignments == ((0, 0, 3),)
    assert compact.noc_bytes == 0 and linear.noc_bytes == 40960
    assert compact.total_cycles == 820 < linear.total_cycles == 1020
    with pytest.raises(ValueError, match="physical core mapping"):
        verify_npu_ir(mm.npuir.replace("npu.core_mapping = 1", "npu.core_mapping = 0"))


def test_hbm_serves_earlier_requests_first_and_links_serialize_independently():
    hw = mt.NPUMatMulHWConfig(num_cores=4, fabric=mt.NPUFabricConfig())
    _, stats = run((64, 64, 64), hw)
    events = [e for e in stats.timeline if e.resource == "HBM"]
    assert [e.issue_cycle for e in events] == sorted(e.issue_cycle for e in events)
    assert {e.peer for e in events[:8]} == set(range(4))
    assert all(e.issue_cycle == 0 for e in events[:8])
    assert stats.hbm_wait_cycles > 0
    slow_mesh = mt.NPUFabricConfig(hbm_bytes_per_cycle=1024, link_bytes_per_cycle=8)
    _, congested = run((64, 64, 64), replace(hw, fabric=slow_mesh))
    assert congested.link_wait_cycles > stats.link_wait_cycles
    assert congested.hbm_wait_cycles < stats.hbm_wait_cycles
    assert congested.total_cycles > stats.total_cycles


def test_partial_mesh_concurrent_stores_queue_and_split_k():
    hw = mt.NPUMatMulHWConfig(num_cores=5, fabric=mt.NPUFabricConfig(mesh_cols=3, memory_node=4),
                              dma_channels=2, dma_queue_depth=1, sram=mt.NPUSRAMConfig(),
                              shared_sram_bytes=4 * 64 * 83)
    mm, s = run((78, 213, 83), hw, "snake", split_k=2, output_stages=2, input_reuse="a",
                memory_policy="shared_a", tail_policy="shrink", epilogue=mt.MatMulEpilogue("column", "relu"))
    assert mm.grid.core_order == (0, 1, 2, 4, 3)
    assert s.dma_queue_stall_cycles > 0 and s.reduction_bytes == 4 * 78 * 213
    assert s.vmem_reused_bytes > 0
    # The release signal waits for the HBM write, including the return route.
    release = defaultdict(int)
    for e in s.timeline:
        if e.opcode == "npu.hbm_write":
            release[e.peer, e.output_slot] = e.end_cycle
        elif e.opcode == "npu.dma_load_2d":
            assert e.issue_cycle >= release[e.core, e.output_slot]


@pytest.mark.usefixtures("interval_autotune")
def test_adaptive_routes_and_async_output_slots_under_contention():
    hw = mt.NPUMatMulHWConfig(
        num_cores=5, dma_channels=2, dma_queue_depth=2, dma_startup_cycles=0, vpu_width=2,
        fabric=mt.NPUFabricConfig(mesh_cols=3, memory_node=4, hbm_bytes_per_cycle=1024,
                                  link_bytes_per_cycle=16),
    )
    mm, stats = run((81, 127, 33), hw, noc_routing="auto", multicast=True, num_stages=3,
                    output_stages=2, tail_policy="shrink", epilogue=mt.MatMulEpilogue("column", "relu"),
                    autotune=True)
    assert stats.multicast_saved_bytes > 0 and stats.output_wait_cycles > 0
    assert stats.dma_queue_stall_cycles > 0 and stats.link_wait_cycles > stats.hbm_wait_cycles > 0
    assert mm.grid.noc_routing == "adaptive"
    assert {t.candidate.noc_routing for t in mm.autotune_results} == {"xy", "yx", "adaptive"}
    for trial in mm.autotune_results:
        assert trial.candidate.total_cycles == trial.stats.total_cycles
        assert trial.candidate.link_wait_cycles == trial.stats.link_wait_cycles
        assert trial.candidate.hbm_wait_cycles == trial.stats.hbm_wait_cycles
    assert mm.tuning_summary.winner_predicted_rank == 1


@pytest.mark.usefixtures("interval_autotune")
def test_split_k_ranking_across_pipeline_depths_and_mapping():
    hw = mt.NPUMatMulHWConfig(num_cores=4, dma_channels=2, dma_queue_depth=1,
                              fabric=mt.NPUFabricConfig(memory_node=3))
    mm = mt.compile_npu_matmul(49, 61, 77, hw=hw, block_m=32, block_n=32, block_k=16,
                               swizzle=True, tail_policy="shrink", core_mapping="auto",
                               output_stages=2, autotune=True)
    assert len(mm.autotune_results) == 3 * 3 * 4  # mappings, pipeline depths, K partitions
    assert mm.tuning_summary.winner_predicted_rank == 1
    for trial in mm.autotune_results:
        assert trial.candidate.total_cycles == trial.stats.total_cycles
        assert trial.candidate.dma_wait_stall_cycles == trial.stats.dma_wait_stall_cycles
        assert trial.candidate.dma_queue_stall_cycles == trial.stats.dma_queue_stall_cycles
        assert trial.candidate.output_wait_cycles == trial.stats.output_wait_cycles


def test_invalid_fabric_options():
    with pytest.raises(ValueError, match="mesh_cols"):
        mt.NPUFabricConfig(mesh_cols=0)
    with pytest.raises(ValueError, match="memory_node"):
        mt.compile_npu_matmul(32, 32, 32, hw=mt.NPUMatMulHWConfig(fabric=mt.NPUFabricConfig(memory_node=1)))
    # The default chip now has a real mesh and accepts placement search.
    assert mt.compile_npu_matmul(32, 32, 32, core_mapping="auto").grid.core_order == (0,)


def test_greedy_placement_accounts_for_first_transfer_distance():
    # The local placement clock must favor the memory node once the first
    # three tiles have been assigned. Final scoring also includes contention.
    hw = mt.NPUMatMulHWConfig(
        num_cores=3, dma_startup_cycles=0, dma_queue_depth=2, shared_sram_bytes=12672,
        fabric=mt.NPUFabricConfig(mesh_cols=3, memory_node=2, link_bytes_per_cycle=8),
    )
    kernel = mt.compile_npu_matmul(
        72, 64, 33, block_m=16, block_n=48, block_k=16, split_k=1, num_stages=4,
        swizzle=False, cost_model=True, hw=hw, tail_policy="shrink", memory_policy="shared_b",
        input_reuse="b", output_stages=2, noc_routing="yx", multicast=True,
        epilogue=mt.MatMulEpilogue("matrix"), prefetch_distance=0,
    )
    assert kernel.grid.balanced
    assert [core for _, _, core in kernel.grid.assignments] == [0, 1, 2, 2, 2, 2, 2, 1, 2, 2]
    a, b = np.ones((72, 33), "f"), np.ones((33, 64), "f")
    out = np.empty((72, 64), "f")
    stats = kernel.run(a, b, out, bias=np.ones_like(out), simulation=INTERVAL)
    np.testing.assert_array_equal(out, 34)
    assert stats.total_cycles == kernel.estimated_cost.total_cycles == 5319
