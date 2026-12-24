"""The PE datapath, the ISA clock and the MLIR tile cost must agree."""

from collections import Counter
from dataclasses import replace
import json

import numpy as np
import pytest

from mininpu import NPUSimulator, PEUpdate, Program
import minitriton as mt
from minitriton.npu.mlir import verify_npu_ir
from tests.simulation import INTERVAL, replay_interval


FLOWS = ("output_stationary", "weight_stationary")


def single(m, n, k, dim, flow):
    return mt.compile_npu_matmul(
        m, n, k, hw=mt.NPUMatMulHWConfig(mxu_dim=dim, pe_dataflow=flow),
        block_m=m, block_n=n, block_k=k, num_stages=1, swizzle=False, cost_model=True,
    )


def check_cost(kernel, stats):
    for field in ("total_cycles", "mxu_compute_cycles", "mxu_tiles", "pe_preload_cycles",
                  "pe_wavefront_cycles", "bank_conflict_stall_cycles", "dma_wait_stall_cycles",
                  "output_wait_cycles", "hbm_wait_cycles", "link_wait_cycles", "reduction_cycles"):
        assert getattr(kernel.estimated_cost, field) == getattr(stats, field), field
    events = [e for e in stats.timeline if e.resource == "MXU"]
    assert sum(e.duration - e.bank_stall_cycles for e in events) == stats.mxu_compute_cycles
    assert sorted(e.pe_index for e in events) == list(range(len(events)))
    assert all(e.pe_dim == stats.mxu_dim and e.pe_dataflow == stats.pe_dataflow for e in events)
    assert all(e.pe_shape is None for e in stats.timeline if e.resource != "MXU")
    return events


@pytest.mark.parametrize("flow", FLOWS)
def test_two_by_two_wavefront_and_registers(flow):
    kernel = single(2, 2, 2, 2, flow)
    a = np.array([[1, 2], [3, 4]], np.float32)
    b, out, updates = a + 4, np.zeros_like(a), []
    stats = kernel.run(a, b, out, trace=True, simulation=INTERVAL, on_pe_update=updates.append)
    np.testing.assert_array_equal(out, [[19, 22], [43, 50]])
    event, = check_cost(kernel, stats)
    assert event.pe_shape == (2, 2, 2)
    assert all(isinstance(u, PEUpdate) and (u.core, u.pc, u.pe_index) == (event.core, event.pc, 0)
               for u in updates)
    assert stats.mxu_tiles == 1 and stats.executed_macs == 8
    assert stats.pe_wavefront_cycles == 2
    start = 2 if flow == "weight_stationary" else 0
    assert stats.pe_preload_cycles == start
    assert stats.mxu_compute_cycles == 4 + start
    assert stats.pe_idle_slots == 8 + start * 4
    assert stats.pe_utilization == 8 / (4 * (4 + start))
    counts = Counter(u.cycle - start for u in updates if not u.preload)
    assert counts == {0: 1, 1: 3, 2: 3, 3: 1}
    cells = {(u.cycle, u.row, u.col): u for u in updates}
    assert len(cells) == len(updates)
    if start:
        # B[1,0] enters at the top and moves south as B[0,0] arrives.
        assert cells[0, 0, 0].b == cells[1, 1, 0].b == 7
        assert cells[1, 0, 0].b == 5
        assert sum(u.preload for u in updates) == 6
        # The running sum moves down. The weight at (0,0) stays put.
        assert cells[2, 0, 0].partial_out == cells[3, 1, 0].partial_in == 5
        assert cells[3, 1, 0].partial_out == 19
        assert cells[2, 0, 0].b == cells[3, 0, 0].b == 5
    else:
        # A moves east, B moves south, and the running sum stays put.
        assert cells[0, 0, 0].a == cells[1, 0, 1].a == 1
        assert cells[0, 0, 0].b == cells[1, 1, 0].b == 5
        assert cells[0, 0, 0].partial_out == cells[1, 0, 0].partial_in == 5
        assert cells[1, 0, 0].partial_out == 19
    assert cells[3 + start, 1, 1].partial_out == 50
    assert kernel.run(a, b, out, simulation=INTERVAL) == stats


@pytest.mark.parametrize("flow", FLOWS)
@pytest.mark.parametrize("m,n,k,dim", [(1, 1, 1, 16), (3, 2, 5, 1), (5, 7, 8, 3), (9, 3, 1, 4)])
def test_every_mac_once_and_in_order_across_partial_arrays(flow, m, n, k, dim):
    kernel = single(m, n, k, dim, flow)
    rng = np.random.default_rng(17)
    a = rng.standard_normal((m, k), dtype=np.float32)
    b = rng.standard_normal((k, n), dtype=np.float32)
    out, sums = np.empty((m, n), "f"), np.zeros((m, n), "f")
    next_k, updates = np.zeros((m, n), int), []
    stats = kernel.run(a, b, out, trace=True, simulation=INTERVAL, on_pe_update=updates.append)
    check_cost(kernel, stats)
    ticks = tiles = shifts = extra = 0
    weights = flow == "weight_stationary"
    for y in range(0, k if weights else m, dim):
        for x in range(0, n, dim):
            rows = min(dim, (k if weights else m) - y)
            cols = min(dim, n - x)
            ticks += m if weights else k
            extra += rows + cols - 2
            shifts += rows if weights else 0
            tiles += 1
    assert (stats.mxu_tiles, stats.pe_preload_cycles, stats.pe_wavefront_cycles) == (tiles, shifts, extra)
    assert stats.mxu_compute_cycles == ticks + shifts + extra
    assert {u.cycle for u in updates} == set(range(stats.mxu_compute_cycles))
    assert len({(u.cycle, u.row, u.col) for u in updates}) == len(updates)
    for u in updates:
        assert u.b == b[u.k, u.n]
        assert u.col == u.n % dim
        if u.preload:
            assert weights
            continue
        assert u.row == (u.k if weights else u.m) % dim
        assert u.a == a[u.m, u.k]
        assert u.k == next_k[u.m, u.n]
        assert u.partial_in == sums[u.m, u.n]
        sums[u.m, u.n] += a[u.m, u.k] * b[u.k, u.n]
        assert u.partial_out == sums[u.m, u.n]
        next_k[u.m, u.n] += 1
    np.testing.assert_array_equal(next_k, k)
    np.testing.assert_array_equal(out, sums)
    assert stats.pe_idle_slots + m * n * k == dim**2 * stats.mxu_compute_cycles


@pytest.mark.parametrize("flow", FLOWS)
@pytest.mark.parametrize("tail", ["shrink", "pad"])
def test_split_k_and_bank_stalls_use_the_executed_extent(flow, tail):
    hw = mt.NPUMatMulHWConfig(
        mxu_dim=3, pe_dataflow=flow, num_cores=4, fabric=mt.NPUFabricConfig(memory_node=3),
        dma_channels=2, dma_queue_depth=1, sram=mt.NPUSRAMConfig(banks=4),
    )
    kernel = mt.compile_npu_matmul(
        13, 17, 21, block_m=6, block_n=8, block_k=8, hw=hw, swizzle=True, split_k=2,
        cost_model=True, num_stages=2, tail_policy=tail, output_stages=2,
        weight_packing=tail == "shrink", epilogue=mt.MatMulEpilogue("column", "relu"),
    )
    rng = np.random.default_rng(29)
    a, b, bias = [rng.standard_normal(s, dtype="f") for s in ((13, 21), (21, 17), 17)]
    out = np.full((13, 17), np.nan, "f")
    stats = kernel.run(a, b, out, bias=bias, trace=True, simulation=INTERVAL)
    events = check_cost(kernel, stats)
    assert {e.instruction for e in events} == {"MXU.MATMUL", "MXU.MMA"}
    assert stats.reduction_cycles > 0 and stats.bank_conflict_stall_cycles > 0
    assert stats.executed_macs == (13 * 17 * 21 if tail == "shrink" else 18 * 24 * 24)
    assert stats.executed_macs == sum(m * n * k for m, n, k in (e.pe_shape for e in events))
    assert stats.pe_utilization == stats.executed_macs / (9 * stats.mxu_compute_cycles)
    assert stats.total_cycles == max(e.ready_cycle for e in stats.timeline)
    np.testing.assert_allclose(out, np.maximum(a @ b + bias, 0), atol=1e-5)
    # Replay exactly the same instructions with the original scalar datapath.
    sim = NPUSimulator(replace(hw, pe_dataflow="throughput")).load_binary(kernel.binary)
    baseline = sim.bind_inputs(A=a, B=b, bias=bias).run(simulation=INTERVAL)
    np.testing.assert_array_equal(sim.read_output(), out)
    assert baseline.pe_utilization is None
    assert baseline.hbm_bytes_read == stats.hbm_bytes_read
    assert baseline.mxu_compute_cycles < stats.mxu_compute_cycles


@pytest.mark.parametrize("flow", FLOWS)
def test_standalone_replay_old_image_and_validation(flow):
    kernel = single(2, 2, 2, 2, "throughput")
    program = Program.decode(kernel.binary)
    assert "pe_dataflow" not in program.header["hw"]
    args = dict(A=np.eye(2, dtype="f"), B=np.ones((2, 2), "f"))
    sim = NPUSimulator().load_binary(kernel.binary).bind_inputs(args)
    baseline = sim.run(trace=True)
    assert baseline.mxu_compute_cycles == 2 and baseline.pe_idle_slots is None
    assert all(e.pe_dataflow is None for e in baseline.timeline)
    with pytest.raises(ValueError, match="on_pe_update"):
        sim.run(on_pe_update=list.append)
    with pytest.raises(TypeError, match="on_pe_update"):
        sim.run(on_pe_update=True)
    override = replace(kernel.hw, pe_dataflow=flow)
    sim = NPUSimulator(override).load_binary(kernel.binary).bind_inputs(args)
    updates = []
    stats = sim.run(on_pe_update=updates.append)
    assert not stats.timeline and sum(not u.preload for u in updates) == 8
    np.testing.assert_array_equal(sim.read_output(), args["B"])
    detailed = single(2, 2, 2, 2, flow)
    assert NPUSimulator().load_binary(detailed.binary).bind_inputs(args).run() == stats
    attr = f"npu.pe_dataflow = {FLOWS.index(flow) + 1}"
    assert attr in detailed.npuir
    with pytest.raises(ValueError, match="PE dataflow"):
        verify_npu_ir(detailed.npuir.replace(attr, "npu.pe_dataflow = 9"))
    with pytest.raises(ValueError, match="pe_dataflow"):
        replace(kernel.hw, pe_dataflow="unknown")
    program.header["hw"]["pe_dataflow"] = "unknown"
    with pytest.raises(ValueError, match="pe_dataflow"):
        NPUSimulator().load_binary(program.encode()).bind_inputs(args).run()


@pytest.mark.parametrize("flow", FLOWS)
def test_explicit_tile_dot_uses_the_same_array(flow):
    @mt.jit
    def scaled_tile(a, b, out):
        x = mt.load_tile(a, (0, 0), (4, 8))
        w = mt.load_tile(b, (0, 0), (8, 4))
        mt.store_tile(out, (0, 0), mt.dot(x, w) * 3.0)

    hw = mt.NPUMatMulHWConfig(mxu_dim=3, pe_dataflow=flow)
    a = np.arange(32, dtype="f").reshape(4, 8)
    b, out = a.reshape(8, 4), np.empty((4, 4), "f")
    kernel = scaled_tile.compile(a, b, out, npu_config=hw)
    stats = kernel.launch((1,), [a, b, out], trace=True)
    np.testing.assert_array_equal(out, (a @ b) * 3)
    assert stats.vpu_compute_cycles > 0 and stats.executed_macs == 128
    assert stats.pe_dataflow == flow
    reference = single(4, 4, 8, 3, flow).estimated_cost
    assert stats.mxu_compute_cycles == reference.mxu_compute_cycles
    assert stats.mxu_tiles == reference.mxu_tiles
    assert [e.pe_shape for e in stats.timeline if e.resource == "MXU"] == [(4, 4, 8)]


@pytest.mark.parametrize("flow", FLOWS)
def test_cost_model_matches_all_executed_candidates(flow):
    hw = mt.NPUMatMulHWConfig(mxu_dim=4, pe_dataflow=flow)
    kernel = mt.compile_npu_matmul(17, 14, 19, hw=hw, tail_policy="shrink", autotune=True)
    assert len(kernel.autotune_results) == len(kernel.cost_candidates) == 108
    for trial in kernel.autotune_results:
        replay = replay_interval(kernel, trial.candidate)
        assert replay.pe_dataflow == trial.stats.pe_dataflow == flow
        for field in ("mxu_compute_cycles", "mxu_tiles", "pe_wavefront_cycles", "pe_preload_cycles",
                      "total_cycles"):
            assert getattr(trial.candidate, field) == getattr(replay, field), field


@pytest.mark.parametrize("m,k,expected", [(32, 8, (88, 54)), (8, 32, (46, 120))])
def test_dataflow_tradeoff_depends_on_which_axis_is_long(m, k, expected):
    times = []
    for flow in FLOWS:
        kernel = single(m, 8, k, 8, flow)
        out = np.empty((m, 8), dtype="f")
        stats = kernel.run(np.ones((m, k), "f"), np.ones((k, 8), "f"), out)
        np.testing.assert_array_equal(out, k)
        times.append(stats.mxu_compute_cycles)
    assert tuple(times) == expected


def test_profile_linked_graph_uses_global_pcs_and_only_exports_metadata(tmp_path):
    import torch

    class Block(torch.nn.Module):
        def forward(self, x, w, z):
            return torch.relu(x @ w) @ z

    hw = mt.NPUMatMulHWConfig(mxu_dim=2, pe_dataflow="weight_stationary")
    args = (torch.ones(4, 4), torch.eye(4), torch.ones(4, 4))
    program = mt.compile_torch(Block(), *args, hw=hw, tile=(4, 4, 4), num_stages=1)
    sim = NPUSimulator().load_binary(program.kernel.binary).bind_inputs(*args)
    updates = []
    stats = sim.run(trace=True, simulation=INTERVAL, on_pe_update=updates.append)
    np.testing.assert_array_equal(sim.read_output(), Block()(*args).numpy())
    pcs = {u.pc for u in updates}
    assert len(pcs) == 2
    assert pcs == {e.pc for e in stats.timeline if e.resource == "MXU"}
    pe = mt.profile_npu(stats).pe
    assert pe.executed_macs == sum(not u.preload for u in updates) == 128
    assert pe.utilization == 0.5 and pe.idle_slots == 128
    assert pe.preload_cycles == pe.wavefront_cycles == 16
    html = mt.write_npu_timeline(stats, tmp_path / "pe.html").read_text(encoding="utf-8")
    data = json.loads(html.split('<script type="application/json" id="data">')[1].split("</script>")[0])
    assert data["profile"]["pe"]["mxu_tiles"] == 8
    assert [e["pe_shape"] for e in data["events"] if e["pe_dataflow"]] == [[4, 4, 4]] * 2
    assert "partial_in" not in html and "partial_out" not in html
