"""Counters, standalone timelines and simulation feedback for MLIR schedules."""

from dataclasses import replace
import json

import numpy as np
import pytest

import minitriton as mt
from examples.npu_memory import branches

INTERVAL = mt.NPUSimulationOptions(sram_access_model="interval")


def read_report(path):
    text = path.read_text(encoding="utf-8")
    assert "__NPU_DATA__" not in text
    assert "<script src=" not in text
    return json.loads(text.split('<script type="application/json" id="data">')[1].split("</script>")[0])


def check_counters(stats):
    # Independent cycle-by-cycle reference for the interval sweep, including
    # concurrent DMA channels and inactive cores.
    profile = mt.profile_npu(stats)
    assert profile.dma_queue_stall_cycles == sum(
        e.duration for e in stats.timeline if e.opcode == "npu.dma_queue_wait"
    )
    assert profile.bank_read_stall_cycles + profile.bank_write_stall_cycles == sum(
        e.bank_stall_cycles for e in stats.timeline
    )
    for core in profile.cores:
        active = [set() for _ in range(profile.total_cycles)]
        for e in stats.timeline:
            if e.core == core.core and e.resource != "CTRL":
                for i in range(e.start_cycle, e.end_cycle):
                    active[i].add(e.resource.split(".")[0])
        assert core.active_cycles == sum(bool(t) for t in active)
        assert core.idle_cycles == active.count(set())
        assert core.dma_compute_overlap_cycles == sum(
            bool(t & {"DMA_LD", "DMA_ST"} and t & {"MXU", "VPU"}) for t in active
        )
        assert core.mxu_vpu_overlap_cycles == sum({"MXU", "VPU"} <= t for t in active)
        assert core.mxu_vpu_store_overlap_cycles == sum({"MXU", "VPU", "DMA_ST"} <= t for t in active)
    assert sum(r.operations for r in profile.resources) == len(stats.timeline)
    for r in profile.resources:
        ops = [e for e in stats.timeline if (e.core, e.resource) == (r.core, r.resource)]
        assert r.operations == len(ops)
        assert r.busy_cycles == sum(e.duration for e in ops)
        assert r.idle_cycles + r.busy_cycles == profile.total_cycles
        assert r.utilization == r.busy_cycles / profile.total_cycles
        assert r.queue_cycles == sum(e.start_cycle - e.issue_cycle for e in ops)
        assert r.bank_stall_cycles == sum(e.bank_stall_cycles for e in ops)
        assert r.transferred_bytes == sum(e.nbytes for e in ops)
    return profile


def test_overlap_counts_time_once_and_excludes_control_waits():
    hw = mt.NPUMatMulHWConfig(vpu_width=4, dma_bytes_per_cycle=128,
                              sram=mt.NPUSRAMConfig(read_ports=2, write_ports=2),
                              fabric=mt.NPUFabricConfig(hbm_bytes_per_cycle=256))
    mm = mt.compile_npu_matmul(32, 256, 16, hw=hw, num_stages=1, output_stages=3,
                               epilogue=mt.MatMulEpilogue(activation="relu"))
    a, b = np.ones((32, 16), "f"), np.ones((16, 256), "f")
    stats = mm.run(a, b, np.empty((32, 256), "f"), trace=True, simulation=INTERVAL)
    profile = check_counters(stats)
    assert profile.total_cycles == 2360
    core, = profile.cores
    assert core.active_cycles == 2276
    assert core.mxu_vpu_store_overlap_cycles == 192
    assert core.mxu_vpu_overlap_cycles == 448
    assert core.dma_compute_overlap_cycles == 1148


def test_vector_timeline_accepts_kernel_and_stats(tmp_path):
    x = np.arange(1003, dtype=np.float32)
    out = np.empty_like(x)
    hw = mt.NPUTargetConfig(tile_elems=128, sram=mt.NPUSRAMConfig(read_ports=2, write_ports=2))
    kernel = branches.compile(x, out, len(x), BLOCK_SIZE=512, target="npu", npu_config=hw)
    path = tmp_path / "reports" / "vector.html"
    with pytest.raises(ValueError, match="trace=True"):
        mt.write_npu_timeline(kernel, path)
    stats = kernel.launch(2, [x, out, len(x)])
    with pytest.raises(ValueError, match="trace=True"):
        mt.profile_npu(stats)
    assert not path.exists()
    stats = kernel.launch(2, [x, out, len(x)], trace=True, simulation=INTERVAL)
    profile = check_counters(stats)
    assert profile.total_cycles == stats.vliw_cycles
    assert profile.hbm_bytes_read == profile.hbm_bytes_written == x.nbytes
    assert sum(r.bank_stall_cycles for r in profile.resources) == (
        stats.bank_read_stall_cycles + stats.bank_write_stall_cycles
    )
    assert mt.write_npu_timeline(kernel, str(path)) == path
    data = read_report(path)
    assert not data["matrix"] and "tuning" not in data
    assert len(data["events"]) == len(stats.timeline)
    assert data["profile"]["cores"][0]["dma_compute_overlap_cycles"] == 30
    # Event labels must never terminate the embedded JSON script.
    label = "</script><script>throw 1</script>"
    altered = replace(stats, timeline=(replace(stats.timeline[0], opcode=label), *stats.timeline[1:]))
    assert read_report(mt.write_npu_timeline(altered, path))["events"][0]["opcode"] == label


def test_top_k_reorders_predictions_and_exports_only_evaluated_trials(tmp_path):
    hw = mt.NPUMatMulHWConfig(num_cores=4, dma_channels=2, dma_queue_depth=3,
                              sram=mt.NPUSRAMConfig(), fabric=mt.NPUFabricConfig(memory_node=3))
    fixed = dict(hw=hw, swizzle=True, block_m=32, block_n=32, block_k=16, split_k=1,
                 num_stages=2, core_mapping="auto")
    shape = (65, 96, 83)
    static = mt.compile_npu_matmul(*shape, cost_model=True, **fixed)
    assert static.tuning_summary is None
    assert [(c.core_mapping, c.total_cycles) for c in static.cost_candidates] == [
        ("compact", 4404), ("linear", 4840), ("snake", 4960)
    ]
    # A preference inside the slack window deliberately moves linear ahead
    # of compact. Exercise tuning's reordering independently of model error.
    fixed["hints"] = mt.MatMulHints(core_mapping="linear", slack_percent=10)
    hinted = mt.compile_npu_matmul(*shape, cost_model=True, **fixed)
    tuned = mt.compile_npu_matmul(*shape, autotune_top_k=2, **fixed)
    full = mt.compile_npu_matmul(*shape, autotune=True, **fixed)
    assert hinted.cost_candidates == tuned.cost_candidates == full.cost_candidates
    assert full.tuning_summary.evaluated_count == 3
    assert tuned.last_stats is None
    summary = tuned.tuning_summary
    assert (summary.evaluated_count, summary.candidate_count, summary.winner_predicted_rank) == (2, 3, 2)
    assert (summary.baseline_cycles, summary.winner_cycles) == (5852, 5000)
    assert summary.speedup == 5852 / 5000
    assert tuned.estimated_cost == full.estimated_cost == static.cost_candidates[0]
    assert tuned.grid.core_mapping == "compact"
    assert [t.predicted_rank for t in tuned.autotune_results] == [2, 1]
    assert all(not t.stats.timeline for t in tuned.autotune_results)
    # Static costs use interval timing while the autotuner measures cycle timing.
    assert [t.stats.total_cycles for t in full.autotune_results] == [5000, 5852, 5948]
    errors = [100 * (estimated - actual) / actual
              for estimated, actual in [(4404, 5000), (4840, 5852), (4960, 5948)]]
    assert [t.prediction_error_pct for t in full.autotune_results] == pytest.approx(errors)
    assert summary.mean_absolute_error_pct == pytest.approx(sum(map(abs, errors[:2])) / 2)
    a, b = np.ones((65, 83), "f"), np.ones((83, 96), "f")
    out = np.empty((65, 96), "f")
    stats = tuned.run(a, b, out, trace=True)
    np.testing.assert_array_equal(out, 83)
    assert stats.total_cycles == summary.winner_cycles
    profile = check_counters(stats)
    hbm, = [r for r in profile.resources if r.resource == "HBM"]
    assert hbm.queue_cycles == stats.hbm_wait_cycles
    assert hbm.transferred_bytes == profile.hbm_bytes_read + profile.hbm_bytes_written
    data = read_report(mt.write_npu_timeline(tuned, tmp_path / "matrix.html"))
    assert data["shape"] == list(shape)
    assert data["order"] == list(tuned.grid.core_order)
    assert data["fabric"]["memory_node"] == 3
    assert data["hbmWait"] == stats.hbm_wait_cycles
    assert data["tuning"]["evaluated_count"] == len(data["trials"]) == 2
    assert data["trials"][0]["rank"] == 2
    assert data["trials"][0]["measured"] == stats.total_cycles
    assert data["trials"][0]["estimated"] == tuned.estimated_cost.total_cycles


@pytest.mark.parametrize("value", [False, True, 0, -1, 2.5])
def test_invalid_autotune_limit(value):
    with pytest.raises(ValueError, match="autotune_top_k"):
        mt.compile_npu_matmul(32, 32, 16, autotune_top_k=value)


def test_trial_limit_larger_than_search_space_and_idle_cores():
    hw = mt.NPUMatMulHWConfig(num_cores=3)
    mm = mt.compile_npu_matmul(32, 32, 16, hw=hw, block_m=32, block_n=32, block_k=16,
                               swizzle=True, num_stages=1, split_k=1, autotune=True, autotune_top_k=20)
    assert mm.tuning_summary == mt.MatMulTuningSummary(1, 1, 1, 552, 552, 100 * (552 - 424) / 552)
    a = np.ones((32, 16), "f")
    stats = mm.run(a, a.T, np.empty((32, 32), "f"), trace=True)
    assert [c.active_cycles for c in check_counters(stats).cores] == [424, 0, 0]
