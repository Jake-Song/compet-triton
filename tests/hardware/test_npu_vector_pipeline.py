"""Per-core vector issue, physical VMEM hazards and result availability."""

from dataclasses import replace

import numpy as np
import pytest

import minitriton as mt
from mininpu import Program
from mininpu.events import critical_path
from tests.simulation import INTERVAL


ISOLATED = replace(INTERVAL, trace=True, sram_port_contention=False, sram_bank_conflicts=False)
UNITS = mt.VPUConfig(
    sfu=mt.ExecutionUnitConfig(width=4, latency=8, initiation_interval=2),
    fp_alu=mt.ExecutionUnitConfig(width=4, latency=3),
    fma=mt.ExecutionUnitConfig(width=4, latency=4),
)


def hardware(width=2, ports=1, cores=1, vpu=UNITS):
    return mt.NPUHardwareSpec(num_cores=cores, core=mt.NPUCoreConfig(
        vpu=vpu, control=mt.ControlUnitConfig(vpu_issue_width=width),
        vmem=mt.VMEMConfig(layout=mt.NPUSRAMConfig(read_ports=ports, write_ports=ports))))


def run(*commands, chip=None, options=ISOLATED, n=4, grid=1):
    hw = (chip or hardware()).v1_config()
    p = Program(dict(name="pipeline", hw=hw, args=[], outputs=[], counters="tile", vmem=512))
    for op, *args in commands:
        if not args:
            p.emit(op)
        else:
            p.emit(f"VPU.V{op}.F32", *args, desc=dict(shape=[n], arity=len(args) - 1))
    p.emit("HALT")
    return mt.NPUSimulator().load_binary(p.encode()).run(grid=grid, simulation=options)


EXP = ("EXP", 64, 0)
ADD = ("ADD", 96, 0, 32)
FMA = ("FMA", 160, 0, 32, 0)


def test_coissue_shared_read_and_join():
    ops = EXP, ADD, ("ADD", 128, 64, 96)
    stats = run(*ops)
    exp, add, consume = stats.timeline
    assert [(e.start_cycle, e.end_cycle) for e in stats.timeline] == [(0, 8), (0, 3), (8, 11)]
    assert not add.dependency_ids
    assert consume.stall_reason == "vpu_dependency"
    assert consume.dependency_ids == (exp.event_id, add.event_id)
    assert [s.event_id for s in critical_path(stats.timeline)] == [exp.event_id, consume.event_id]
    assert (stats.total_cycles, stats.vpu_compute_cycles, stats.resource_stats[0].busy_cycles) == (11, 14, 11)
    assert (stats.vpu_coissued_instructions, stats.vpu_overlap_cycles) == (1, 3)
    assert run(*ops, options=replace(ISOLATED, trace=False)) == stats
    serial = run(*ops, options=replace(ISOLATED, vpu_pipelining=False))
    assert serial.total_cycles == 14 and not serial.vpu_overlap_cycles


@pytest.mark.parametrize("second", [
    ("ADD", 96, 76, 32),  # RAW, only the final word of EXP's result
    ("ADD", 12, 32, 96),  # WAR
    ("ADD", 52, 32, 96),  # WAW
])
def test_partial_vmem_alias(second):
    first, last = run(EXP, second).timeline
    assert last.start_cycle == first.ready_cycle == 8
    assert last.stall_reason == "vpu_dependency"
    assert last.dependency_ids == (first.event_id,)


@pytest.mark.parametrize("width,starts,coissued", [(1, [0, 1, 2], 0), (2, [0, 0, 1], 1), (3, [0, 0, 0], 2)])
def test_issue_slots_per_core(width, starts, coissued):
    stats = run(EXP, ADD, FMA, chip=hardware(width=width, cores=2), grid=2)
    assert stats.vpu_coissued_instructions == 2 * coissued
    assert stats.core_cycles == (8, 8)
    for core in range(2):
        events = [e for e in stats.timeline if e.core == core]
        assert [e.start_cycle for e in events] == starts
        if width < 3:
            assert events[-1].stall_reason == "vpu_issue_width"


def test_same_unit_accepts_next_vector_after_last_group():
    stats = run(EXP, ("EXP", 96, 32), n=8)
    first, last = stats.timeline
    assert (first.duration, last.start_cycle, last.end_cycle) == (10, 4, 14)
    assert last.stall_reason == "vpu_pipeline"
    assert last.dependency_cycles == (4,)
    assert stats.vpu_overlap_cycles == 6
    assert [(s.start_cycle, s.end_cycle) for s in critical_path(stats.timeline)] == [(0, 4), (4, 14)]


def test_in_order_and_synchronization():
    # FMA cannot bypass an earlier dependent ADD. They can issue together at 8.
    stats = run(EXP, ("ADD", 96, 64, 32), FMA)
    assert [e.start_cycle for e in stats.timeline] == [0, 8, 8]
    assert stats.timeline[-1].stall_reason == "vpu_issue_order"
    # Both consumers must retain the dependency on the same producer.
    exp, add, fma = run(EXP, ("ADD", 96, 64, 32), ("FMA", 160, 64, 32, 0)).timeline
    assert add.start_cycle == fma.start_cycle == exp.end_cycle
    assert add.dependency_ids == fma.dependency_ids == (exp.event_id,)
    for barrier in ("FENCE", "SYNC.BARRIER", "MOV"):
        stats = run(EXP, ADD, (barrier,), FMA)
        assert stats.timeline[-1].start_cycle == 8
        assert stats.total_cycles == 12


def test_sram_read_and_delayed_write_windows():
    opts = replace(ISOLATED, sram_port_contention=True)
    first, second = run(EXP, ADD, options=opts).timeline
    assert second.start_cycle == 1 < first.end_cycle
    assert (second.stall_reason, second.port_access, second.port_stall_cycles) == ("sram_port", "R", 1)
    assert run(EXP, ADD, options=opts, chip=hardware(ports=2)).vpu_coissued_instructions == 1
    # Disjoint source banks, identical destination banks but distinct writeback times.
    add = ("ADD", 192, 16, 32)
    assert run(EXP, add, options=opts).vpu_coissued_instructions == 1
    same = replace(UNITS, fp_alu=replace(UNITS.fp_alu, latency=8))
    first, second = run(EXP, add, chip=hardware(vpu=same), options=opts).timeline
    assert second.start_cycle == 1
    assert (second.port_access, second.port_stall_cycles, second.dependency_cycles) == ("W", 1, (1,))


@mt.jit
def branches(x, y, out, n, BLOCK: mt.constexpr):
    i = mt.program_id(0) * BLOCK + mt.arange(0, BLOCK)
    a = mt.load(x + i, mask=i < n)
    b = mt.load(y + i, mask=i < n)
    mt.store(out + i, mt.exp(a) + mt.abs(b), mask=i < n)


def test_compiled_bundle_replay_and_port_arbitration():
    x = np.linspace(-1, 1, 64, dtype=np.float32)
    out = np.empty_like(x)
    args = [x, x, out, x.size]
    k = branches.compile(*args, BLOCK=64, npu_config=hardware(ports=2), target="npu", tile_elems=64)
    results = []
    for pipelined in (True, False):
        out.fill(np.nan)
        opts = replace(INTERVAL, trace=True, vpu_pipelining=pipelined)
        stats = k.launch(1, args, simulation=opts)
        np.testing.assert_allclose(out, np.exp(x) + np.abs(x), rtol=1e-5)
        exp, absolute, add = (e for e in stats.timeline if e.resource == "VPU")
        assert exp.bundle == absolute.bundle == add.bundle
        assert add.start_cycle == max(exp.ready_cycle, absolute.ready_cycle)
        assert stats.unpipelined_cycles == sum(e.duration for e in stats.timeline)
        overlap = max(0, min(exp.end_cycle, absolute.end_cycle) - max(exp.start_cycle, absolute.start_cycle))
        assert stats.vpu_overlap_cycles == overlap
        assert (overlap > 0) == pipelined
        results.append(stats)
        assert stats == mt.NPUSimulator().load_binary(k.binary).bind_inputs(*args).run(simulation=opts)
    parallel, serial = results
    assert serial.vliw_cycles == parallel.vliw_cycles + parallel.vpu_overlap_cycles


def test_issue_configuration_validation():
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="vpu_issue_width"):
            hardware(width=bad)
    with pytest.raises(ValueError, match="vpu_pipelining"):
        mt.NPUSimulationOptions(vpu_pipelining=1)


def test_ready_first_issue_queue_and_scoreboard():
    ops = EXP, ("ADD", 96, 64, 32), FMA, ("ADD", 192, 96, 160)
    opts = replace(ISOLATED, vpu_out_of_order=True)
    stats = run(*ops, options=opts)
    assert [(e.pc, e.start_cycle) for e in stats.timeline] == [(0, 0), (2, 0), (1, 8), (3, 11)]
    assert stats.vpu_reordered_instructions == sum(e.vpu_reordered for e in stats.timeline) == 1
    assert stats.total_cycles == 14 < run(*ops).total_cycles
    assert run(*ops, options=replace(opts, trace=False)) == stats

    def limited(**values):
        chip = hardware()
        core = replace(chip.core, control=replace(chip.core.control, **values))
        result = run(*ops, chip=replace(chip, core=core), options=opts)
        assert sum(s.end_cycle - s.start_cycle for s in critical_path(result.timeline)) == result.total_cycles
        return result

    assert limited(vpu_queue_depth=0, scoreboard_entries=0) == stats
    shallow = limited(vpu_queue_depth=1)
    assert shallow.vpu_reordered_instructions == shallow.vpu_coissued_instructions == 0
    assert shallow.vpu_queue_stall_cycles == 1 + 9 + 10
    assert shallow.timeline[2].stall_reason == "vpu_queue"
    serial = limited(scoreboard_entries=1)
    assert not serial.vpu_overlap_cycles
    assert serial.timeline[2].stall_reason == "vpu_scoreboard"
    assert serial.vpu_scoreboard_stall_cycles == 3


@pytest.mark.parametrize("younger", [
    ("FMA", 160, 108, 0, 0),  # RAW with the last word of the waiting ADD
    ("FMA", 44, 0, 0, 0),     # WAR
    ("FMA", 108, 0, 0, 0),    # WAW
])
def test_ready_first_issue_protects_unissued_operands(younger):
    opts = replace(ISOLATED, vpu_out_of_order=True)
    for last in [(younger,), (("FENCE",), FMA)]:
        stats = run(EXP, ("ADD", 96, 64, 32), *last, options=opts)
        assert [e.pc for e in stats.timeline[:2]] == [0, 1]
        assert stats.timeline[-1].start_cycle >= stats.timeline[1].ready_cycle
        assert not stats.vpu_reordered_instructions


def test_register_forwarding_visibility_eviction_and_barrier():
    opts = replace(ISOLATED, sram_access_model="cycle", vector_forwarding=True)
    use = ("ADD", 96, 64, 32)

    def execute(*ops, **values):
        chip = hardware()
        core = replace(chip.core, register_file=mt.RegisterFileConfig(**values))
        return run(*ops, chip=replace(chip, core=core), options=opts)

    stats = execute(EXP, use)
    exp, add = stats.timeline
    assert add.start_cycle == exp.ready_cycle - 1 and add.stall_reason == "vpu_forward"
    assert add.dependency_cycles == (add.start_cycle,)
    assert stats.vpu_forwarded_bytes == 16 and add.vpu_sram_read_bytes == 16
    assert stats.vpu_sram_write_bytes == 32
    assert execute(EXP, use, forwarding_latency=2).vpu_forwarded_bytes == 0
    assert execute(EXP, use, vector_registers=0).vpu_forwarded_bytes == 0
    assert execute(EXP, FMA, use, vector_registers=1).vpu_forwarded_bytes == 0
    assert execute(EXP, ("FENCE",), use).vpu_forwarded_bytes == 0
    assert execute(EXP, use, vector_register_bytes=4, vector_registers=3).vpu_forwarded_bytes == 0


def test_two_forwarded_inputs_keep_both_edges_and_use_register_ports():
    opts = replace(ISOLATED, sram_access_model="cycle", vector_forwarding=True)
    chip = hardware(vpu=replace(UNITS, fp_alu=replace(UNITS.fp_alu, latency=8)))
    layout = mt.NPUSRAMConfig(write_latency=5)
    core = replace(chip.core, vmem=mt.VMEMConfig(layout=layout))
    ops = EXP, ADD, ("FMA", 160, 64, 96, 64)

    def execute(ports):
        regs = mt.RegisterFileConfig(vector_write_ports=2, vector_read_ports=ports)
        return run(*ops, chip=replace(chip, core=replace(core, register_file=regs)), options=opts)

    fast = execute(2)
    first, second, use = fast.timeline
    assert use.start_cycle < min(first.ready_cycle, second.ready_cycle)
    assert use.dependency_ids == (first.event_id, second.event_id)
    assert use.dependency_cycles == (9, 9)
    assert use.vpu_forwarded_bytes == 48 and use.vpu_sram_read_bytes == 0
    slow = execute(1)
    assert slow.vpu_register_stall_cycles == 1
    assert slow.total_cycles == fast.total_cycles + 1
