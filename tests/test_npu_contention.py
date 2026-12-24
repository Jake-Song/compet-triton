"""Independent contention models on one binary, including overlapping resource events."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

import minitriton as mt
from mininpu import NPUSimulator, Program
from minitriton.profiler import _add

INTERVAL = mt.NPUSimulationOptions(sram_access_model="interval")

FLAGS = ("hbm_contention", "noc_contention", "sram_bank_conflicts", "sram_port_contention")


def test_explicit_memory_hardware_and_legacy_header_replay():
    chip = mt.NPUHardwareSpec()
    assert chip.fabric == mt.NPUFabricConfig()
    assert chip.core.vmem.layout == mt.NPUSRAMConfig()
    with pytest.raises(TypeError, match="NPUFabricConfig"):
        replace(chip, fabric=None)
    with pytest.raises(TypeError, match="NPUSRAMConfig"):
        mt.VMEMConfig(layout=None)
    for flag in FLAGS:
        with pytest.raises(ValueError, match=flag):
            mt.NPUSimulationOptions(**{flag: 1})
    image = Program.decode(mt.compile_npu_matmul(32, 32, 64).binary)
    hw = image.header["hw"]
    assert hw["fabric"] == chip.fabric.v1_config()
    assert hw["sram"] == dict(banks=32, read_ports=1, write_ports=1, lanes=16,
                              port_width_bytes=4, read_latency=1, write_latency=1)
    x = np.ones((32, 64), "f")

    def run():
        return NPUSimulator().load_binary(image.encode()).bind_inputs(A=x, B=x.T).run(simulation=INTERVAL)

    current = run()
    assert current.port_stall_cycles > 0
    hw["sram"]["port_contention"] = False
    assert run() == current
    hw["fabric"] = hw["sram"] = None
    assert run() == current
    del hw["fabric"], hw["sram"]
    assert run() == current


@pytest.mark.parametrize("kind", ["gemm", "vector"])
def test_all_contention_combinations_on_same_image(kind):
    # Slow shared links and narrow banks exercise every wait even when
    # serialization elsewhere changes the arrival order.
    chip = mt.NPUHardwareSpec(
        num_cores=4,
        core=mt.NPUCoreConfig(dma=mt.DMAConfig(channels=2),
                              vmem=mt.VMEMConfig(layout=mt.NPUSRAMConfig(banks=8))),
        fabric=mt.NPUFabricConfig(hbm=mt.HBMConfig(bytes_per_cycle=128),
                                  noc=mt.NoCConfig(link_bytes_per_cycle=32)),
    )
    if kind == "gemm":
        kernel = mt.compile_npu_matmul(64, 64, 64, hw=chip, block_m=32, block_n=32, block_k=16,
                                        num_stages=3, split_k=1, swizzle=False, cost_model=True)
        x = np.ones((64, 64), "f")
        args, grid, expected = (x, x, np.empty_like(x)), 1, 64
    else:
        x = np.ones(2048, "f")
        args, grid, expected = (x, x, np.empty_like(x), x.size), 4, 2
        kernel = _add.compile(*args, BLOCK_SIZE=512, npu_config=chip)
    sim = NPUSimulator().load_binary(kernel.binary).bind_inputs(*args)
    baseline = sim.run(grid=grid, simulation=INTERVAL)
    if kind == "gemm":
        assert baseline.total_cycles == kernel.estimated_cost.total_cycles
    assert baseline.contention == dict.fromkeys(FLAGS, True)
    for flags in product((False, True), repeat=4):
        options = replace(INTERVAL, trace=True, **dict(zip(FLAGS, flags)))
        args[2].fill(np.nan)
        stats = sim.run(grid=grid, simulation=options)
        np.testing.assert_array_equal(args[2], expected)
        assert stats == sim.run(grid=grid, simulation=replace(options, trace=False))
        assert stats.contention == options.contention()
        read = stats.bank_conflict_stall_cycles if kind == "gemm" else stats.bank_read_stall_cycles
        waits = (stats.hbm_wait_cycles, stats.link_wait_cycles, read, stats.port_stall_cycles)
        assert tuple(value > 0 for value in waits) == flags
        assert (stats.bank_write_stall_cycles > 0) == options.sram_bank_conflicts
        assert stats.noc_bytes == baseline.noc_bytes > 0
        profile = mt.profile_npu(stats)
        assert sum(step.end_cycle - step.start_cycle for step in profile.critical_path) == profile.total_cycles
        assert all(0 <= r.utilization <= 1 for r in profile.resources)
        events = stats.timeline
        hbm = [e for e in events if e.resource == "HBM"]
        links = [e for e in events if e.resource.startswith("LINK.")]
        assert sum(e.nbytes for e in hbm) == profile.hbm_bytes_read + profile.hbm_bytes_written > 0
        assert all(e.duration == (e.nbytes + 127) // 128 for e in hbm)
        assert all(e.duration == 2 + (e.nbytes + 31) // 32 for e in links)
        assert sum(e.start_cycle - e.issue_cycle for e in hbm) == stats.hbm_wait_cycles
        assert sum(e.start_cycle - e.issue_cycle for e in links) == stats.link_wait_cycles
        assert all(max(e.dependency_cycles, default=0) <= e.start_cycle for e in hbm + links)
    assert sim.program.encode() == kernel.binary
    assert sim.run(grid=grid, simulation=INTERVAL) == baseline
