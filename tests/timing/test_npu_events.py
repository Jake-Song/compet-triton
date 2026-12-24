"""Resource ordering, completion tickets and L3/L4 timing regressions."""

from collections import defaultdict

import numpy as np
import pytest

import minitriton as mt
from examples.npu_memory import branches
from mininpu.events import EventEngine
from tests.simulation import INTERVAL


def check_timeline(stats, cycles):
    events = stats.timeline
    assert max(e.ready_cycle for e in events) == cycles
    assert list(events) == sorted(events, key=lambda e: e.start_cycle)
    available = defaultdict(int)
    busy = defaultdict(int)
    for e in events:
        key = (e.core, e.resource)
        assert 0 <= e.issue_cycle <= e.start_cycle <= e.end_cycle <= e.ready_cycle
        if e.resource != "VPU":
            assert available[key] <= e.start_cycle
        # Pipelined vectors may overlap. Only count newly occupied cycles.
        busy[key] += max(0, e.end_cycle - max(e.start_cycle, available[key]))
        available[key] = max(available[key], e.end_cycle)
    assert {(s.core, s.resource): (s.busy_cycles, s.available_cycle) for s in stats.resource_stats} == {
        key: (busy[key], end) for key, end in available.items()
    }


def test_barrier_only_joins_selected_cores_and_collective_waits_for_all():
    engine = EventEngine(3, trace=True)
    engine.issue(0, "DMA_LD", "load", 10, asynchronous=True, min_latency=40)
    engine.issue(0, "VPU", "add", 5)
    engine.issue(1, "VPU", "add", 20)
    engine.issue(2, "VPU", "add", 60)
    engine.barrier((0, 1))
    assert engine.core_cycles == (40, 40, 60)
    assert engine.issue(1, "DMA_ST", "store", 5) == 45
    assert engine.issue(None, "SHARED_DMA", "stage", 12) == 72
    assert engine.core_cycles == (72, 72, 72)
    assert engine.issue(0, "DMA_LD", "load", 10) == 82
    assert engine.issue(1, "DMA_LD", "load", 10) == 82
    assert [e.start_cycle for e in engine.timeline] == [0, 0, 0, 0, 40, 60, 72, 72]


def test_invalid_events_cannot_change_clocks_or_reserve_units():
    engine = EventEngine(2, trace=True)
    with pytest.raises(ValueError, match="nonnegative"):
        engine.issue(0, "VPU", "add", -1)
    with pytest.raises(ValueError, match="core"):
        engine.barrier((0, -1))
    with pytest.raises(ValueError, match="synchronous"):
        engine.issue(None, "SHARED_DMA", "stage", 1, asynchronous=True)
    assert engine.core_cycles == (0, 0)
    assert not engine.timeline and not engine.resource_stats


def test_matmul_prefetch_tickets_and_slot_reuse():
    hw = mt.NPUTargetConfig(
        sram=mt.NPUSRAMConfig(read_ports=2, write_ports=2),
        fabric=mt.NPUFabricConfig(hbm_bytes_per_cycle=256))
    kernel = mt.compile_npu_matmul(32, 32, 64, num_stages=3, hw=hw)
    a = np.ones((32, 64), dtype=np.float32)
    out = np.empty((32, 32), dtype=np.float32)
    stats = kernel.run(a, a.T, out, trace=True, simulation=INTERVAL)
    np.testing.assert_array_equal(out, 64)
    check_timeline(stats, stats.total_cycles)
    loads = [e for e in stats.timeline if e.resource == "DMA_LD"]
    waits = [e for e in stats.timeline if e.resource == "CTRL"]
    mxu = [e for e in stats.timeline if e.resource == "MXU"]
    # The startup latency is a floor on readiness, not an exclusive bus reservation.
    assert [(e.issue_cycle, e.start_cycle, e.end_cycle, e.ready_cycle) for e in loads] == [
        (16, 16, 80, 100), (32, 80, 144, 144), (48, 144, 208, 208), (180, 208, 272, 272),
    ]
    assert [e.duration for e in waits] == [100, 0, 0, 0]
    assert loads[1].start_cycle < mxu[0].start_cycle < loads[1].end_cycle
    reads = [e for e in stats.timeline if e.opcode == "npu.hbm_read"]
    assert reads[3].issue_cycle == mxu[0].end_cycle
    assert reads[3].end_cycle == loads[3].issue_cycle
    for t, (load, wait, compute) in enumerate(zip(loads, waits, mxu, strict=True)):
        assert load.k_tile == wait.k_tile == compute.k_tile == t
        assert load.slot == wait.slot == compute.slot == t % 3
        assert load.ready_cycle <= wait.end_cycle == compute.start_cycle
    assert kernel.run(a, a.T, out, simulation=INTERVAL) == stats
    assert kernel.last_stats.timeline == ()
    assert kernel.run(a, a.T, out, trace=True, simulation=INTERVAL).timeline == stats.timeline


def test_shared_panels_split_k_and_epilogue_are_ordered():
    m, n, k = 65, 64, 49
    hw = mt.NPUMatMulHWConfig(num_cores=4, shared_sram_bytes=4 * k * 96)
    kernel = mt.compile_npu_matmul(m, n, k, hw=hw, split_k=2, tail_policy="shrink",
                                   swizzle=False, epilogue=mt.MatMulEpilogue("column", "relu"))
    a = np.ones((m, k), dtype=np.float32)
    b = np.ones((k, n), dtype=np.float32)
    out = np.empty((m, n), dtype=np.float32)
    stats = kernel.run(a, b, out, bias=np.ones(n, dtype=np.float32), trace=True, simulation=INTERVAL)
    np.testing.assert_array_equal(out, k + 1)
    check_timeline(stats, stats.total_cycles)
    events = stats.timeline
    stages = [e for e in events if e.resource == "SHARED_DMA"]
    assert len(stages) == 3
    assert sum(e.duration for e in stages) == stats.shared_load_cycles
    assert sum(e.duration for e in events if e.resource == "MXU") == (
        stats.mxu_compute_cycles + stats.bank_conflict_stall_cycles
    )
    assert sum(e.duration for e in events if e.opcode == "npu.reduce") == stats.reduction_cycles
    assert sum(e.shared_bytes for e in events) == stats.shared_bytes_read
    assert sum(e.nbytes - e.shared_bytes for e in events
               if e.resource in ("SHARED_DMA", "DMA_LD")) == stats.hbm_bytes_read
    previous = 0
    for row, stage in enumerate(stages):
        group = [e for e in events if e.tile[0] == row]
        panel = group[0]
        assert panel.opcode == "npu.hbm_read" and panel.start_cycle == previous
        assert stage.core is None and stage.start_cycle == panel.end_cycle
        assert min(e.start_cycle for e in group if e.core is not None) == stage.end_cycle
        previous = max(e.end_cycle for e in group)
        for col in range(2):
            tile = [e for e in group if e.tile == (row, col)]
            partials = [e for e in tile if e.resource == "MXU"]
            assert len({e.core for e in partials}) == 2
            tail = [e for e in tile if e.k_tile is None and e.core is not None]
            assert [e.resource for e in tail] == ["INTERCONNECT", "VPU", "DMA_LD", "VPU", "VPU", "DMA_ST"]
            # Include the reduction route, bias read and final write to HBM.
            chain = [e for e in tile if e.k_tile is None and e.start_cycle >= max(p.end_cycle for p in partials)]
            assert chain[0].issue_cycle == max(e.end_cycle for e in partials)
            assert chain[-1].opcode == "npu.hbm_write"
            assert all(x.end_cycle == y.issue_cycle for x, y in zip(chain, chain[1:]))


@pytest.mark.parametrize("capacity", [8192, 2560, 1536, 1024])
def test_vector_bundle_barriers_and_spill_timing(capacity):
    x = np.arange(1003, dtype=np.float32)
    out = np.empty_like(x)
    hw = mt.NPUTargetConfig(tile_elems=128, vmem_size_bytes=capacity, allow_spill=True)
    kernel = branches.compile(x, out, len(x), BLOCK_SIZE=512, target="npu", npu_config=hw)
    stats = kernel.launch(2, [x, out, len(x)], trace=True)
    np.testing.assert_array_equal(out, 3 * x + 2)
    assert stats.vliw_cycles == max(stats.core_cycles)
    assert stats.vliw_cycles <= stats.unpipelined_cycles
    check_timeline(stats, stats.vliw_cycles)
    assert sum(e.duration for e in stats.timeline if e.resource != "CTRL") == stats.unpipelined_cycles
    vector_time = sum(e.duration for e in stats.timeline if e.resource == "VPU")
    busy = sum(r.busy_cycles for r in stats.resource_stats if r.resource == "VPU")
    assert vector_time - busy == stats.vpu_overlap_cycles
    assert sum(e.nbytes for e in stats.timeline if e.resource == "DMA_LD") == stats.dma_bytes_read
    assert sum(e.nbytes for e in stats.timeline if e.resource == "DMA_ST") == stats.dma_bytes_written
    spills = [e for e in stats.timeline if e.opcode in ("npu.spill", "npu.reload")]
    assert sum(e.duration for e in spills) == stats.spill_cycles
    if capacity == 1024:
        assert [e.nbytes for e in spills[-2:]] == [107 * 4, 107 * 4]
    bundles = defaultdict(list)
    for e in stats.timeline:
        bundles[e.block, e.bundle].append(e)
    previous = 0
    for group in bundles.values():
        assert min(e.issue_cycle for e in group) == previous
        assert all(e.issue_cycle >= previous for e in group)
        previous = max(e.end_cycle for e in group)
    if kernel.double_buffered:
        assert {e.resource for e in bundles[0, 2]} == {"HBM", "DMA_LD", "VPU", "DMA_ST"}
    assert kernel.launch(2, [x, out, len(x)]) == stats
    assert kernel.last_sim_stats.timeline == ()


def test_low_level_fabric_api_uses_native_completion_tickets():
    from mininpu.fabric import FabricEngine

    hw = mt.NPUMatMulHWConfig(num_cores=2, fabric=mt.NPUFabricConfig(), dma_queue_depth=1)
    engine = FabricEngine(hw, trace=True)
    first = engine.load(1, "load", 2, nbytes=128, min_latency=12)
    second = engine.load(1, "load", 2, nbytes=128)
    engine.wait(1, first)
    engine.wait(1, second)
    engine.finish()
    assert engine.core_cycles == (0, 19)
    assert engine.input_wait == 7 and engine.queue_stalls == 12
    assert engine.link_bytes == 256
    assert [e.start_cycle for e in engine.timeline if e.resource == "HBM"] == [0, 12]
