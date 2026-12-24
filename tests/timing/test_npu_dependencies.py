"""Independent timelines for queue, SRAM, DMA and mesh dependency edges."""

from dataclasses import replace

import numpy as np
import pytest

import minitriton as mt
from mininpu.events import EventEngine, critical_path
from mininpu.stats import GraphStats
from tests.simulation import INTERVAL


def check_chain(stats):
    timeline = stats.timeline
    profile = mt.profile_npu(stats)
    by_id = {e.event_id: e for e in timeline}
    assert sorted(by_id) == list(range(1, len(timeline) + 1))
    for event in timeline:
        for parent, cycle in zip(event.dependency_ids, event.dependency_cycles, strict=True):
            assert parent < event.event_id
            assert cycle <= by_id[parent].ready_cycle
            assert cycle <= (event.end_cycle if event.resource == "CTRL" else event.start_cycle)
        assert event.port_stall_cycles <= event.start_cycle - event.issue_cycle
    cursor = 0
    for step in profile.critical_path:
        assert step.start_cycle == cursor < step.end_cycle
        event = by_id[step.event_id]
        assert event.resource != "CTRL"
        assert step.end_cycle <= event.ready_cycle
        cursor = step.end_cycle
    assert cursor == profile.total_cycles
    assert stats.port_stall_cycles == profile.port_stall_cycles == sum(e.port_stall_cycles for e in timeline)


def test_release_and_result_are_distinct_edges():
    engine = EventEngine(trace=True)
    engine.load(0, "first", 10, min_latency=100)
    second = engine.load(0, "second", 12)
    engine.wait(0, second)
    events = engine.timeline
    load = next(e for e in events if e.opcode == "second")
    wait = next(e for e in events if e.resource == "CTRL")
    assert load.stall_reason == "resource_busy" and load.dependency_cycles == (10,)
    assert [(s.start_cycle, s.end_cycle) for s in critical_path(events, wait.event_id)] == [(0, 10), (10, 22)]
    assert [(s.reason, s.end_cycle) for s in critical_path(events)] == [("service", 10), ("latency", 100)]


@pytest.mark.parametrize("trace", [True, False])
@pytest.mark.parametrize("ports,expected", [(1, 10), (2, 0)])
def test_core_private_port_arbitration(ports, expected, trace):
    engine = EventEngine(2, trace=trace, sram=mt.NPUSRAMConfig(banks=4, read_ports=ports))
    # Addresses 0 and 16 alias bank zero, address 4 belongs to bank one.
    def submit(core, unit, cycles, mode, addr):
        return engine.issue(core, unit, unit, cycles, asynchronous=True, accesses=((mode, addr, addr+4),))

    assert submit(0, "MXU", 10, "R", 0) == 10
    assert submit(0, "DMA_LD", 9, "W", 16) == 9
    assert submit(0, "DMA_ST", 5, "R", 4) == 5
    assert submit(1, "VPU", 6, "R", 16) == 6
    assert submit(0, "VPU", 6, "R", 16) == 6 + expected
    assert engine.port_stalls == expected
    if trace and expected:
        event = next(e for e in engine.timeline if e.resource == "VPU" and e.core == 0)
        assert (event.port_bank, event.port_access, event.stall_reason) == (0, "R", "sram_port")
        assert event.dependency_ids == (1,) and event.dependency_cycles == (10,)


def test_future_reservation_accepts_earlier_gap_and_queues_overlapping_beat():
    engine = EventEngine(trace=True, sram=mt.NPUSRAMConfig())
    args = dict(asynchronous=True, accesses=(("W", 0, 4),))
    assert engine.issue(0, "VPU", "later", 10, after=5, **args) == 15
    assert engine.issue(0, "DMA_LD", "early", 5, **args) == 5
    assert engine.issue(0, "MXU", "blocked", 2, **args) == 17
    assert engine.port_stalls == 15
    assert [e.start_cycle for e in engine.timeline] == [0, 5, 15]


def test_mesh_wait_breakdown_and_graph_fences():
    hw = mt.NPUMatMulHWConfig(num_cores=4, dma_channels=2, dma_queue_depth=3,
                              pe_dataflow="output_stationary", sram=mt.NPUSRAMConfig(), fabric=mt.NPUFabricConfig())
    kernel = mt.compile_npu_matmul(64, 128, 64, hw=hw, epilogue=mt.MatMulEpilogue(activation="relu"))
    a, b = np.ones((64, 64), "f"), np.ones((64, 128), "f")
    stats = kernel.run(a, b, np.empty_like(b), trace=True, simulation=INTERVAL)
    wait = next(e for e in stats.timeline if e.core == 1 and e.resource == "CTRL")
    assert wait.stall_reason == "dma_input"
    path = critical_path(stats.timeline, wait.event_id)
    assert wait.duration == sum(t.end_cycle - t.start_cycle for t in path)
    resources = {e.event_id: e.resource for e in stats.timeline}
    assert [(resources[t.event_id], t.end_cycle-t.start_cycle) for t in path] == [
        ("HBM", 64), ("HBM", 64), ("HBM", 64), ("LINK.0->1", 34), ("DMA_LD", 64)]
    check_chain(stats)
    check_chain(GraphStats((stats, stats)))


@pytest.mark.parametrize("cols", [1, 2])
@pytest.mark.parametrize("split", [1, 2])
def test_contention_cost_and_execution_match(cols, split):
    hw = mt.NPUMatMulHWConfig(num_cores=2, dma_channels=2, dma_queue_depth=1,
                              fabric=mt.NPUFabricConfig(mesh_cols=cols),
                              sram=mt.NPUSRAMConfig())
    kernel = mt.compile_npu_matmul(65, 75, 83, hw=hw, cost_model=True, tail_policy="shrink",
                                   num_stages=3, output_stages=2, split_k=split, swizzle=True,
                                   block_m=32, block_n=32, block_k=16,
                                   epilogue=mt.MatMulEpilogue("column", "relu"))
    a, b = np.ones((65, 83), "f"), np.ones((83, 75), "f")
    bias, out = np.ones(75, "f"), np.empty((65, 75), "f")
    stats = kernel.run(a, b, out, bias=bias, trace=True, simulation=INTERVAL)
    assert stats == kernel.run(a, b, out, bias=bias, simulation=INTERVAL)
    np.testing.assert_array_equal(out, 84)
    assert kernel.estimated_cost.total_cycles == stats.total_cycles
    assert any(e.stall_reason == "dma_queue" for e in stats.timeline)
    check_chain(stats)


def test_distinct_local_tickets_for_simultaneous_loads():
    hw = mt.NPUMatMulHWConfig(dma_channels=2, sram=mt.NPUSRAMConfig(write_ports=2))
    kernel = mt.compile_npu_matmul(32, 32, 32, hw=hw)
    a = np.ones((32, 32), "f")
    stats = kernel.run(a, a, np.empty_like(a), simulation=mt.NPUSimulationOptions(trace=True, hbm_contention=False))
    loads = [e for e in stats.timeline if e.resource.startswith("DMA_LD")]
    assert len(loads) == 2 and loads[0].ready_cycle == loads[1].ready_cycle
    for e in stats.timeline:
        if e.opcode == "npu.wait":
            assert loads[e.k_tile].event_id in e.dependency_ids
    check_chain(stats)
    with pytest.raises(ValueError, match="port_contention"):
        replace(mt.NPUSimulationOptions(), sram_port_contention=1)
