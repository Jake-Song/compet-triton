"""Cycle-level VPU operand supply, writeback and integration with the ISA."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

import minitriton as mt
from mininpu import Program
from mininpu.events import critical_path
from minitriton.profiler import simulate


CYCLE = mt.NPUSimulationOptions(trace=True, sram_access_model="cycle")
EXP = ("VPU.VEXP.F32", 2048, 0)
ADD = ("VPU.VADD.F32", 3072, 0, 1024)
FMA = ("VPU.VFMA.F32", 4096, 0, 512, 1024)


def image(*ops, n=128, layout=mt.NPUSRAMConfig(), unit=mt.ExecutionUnitConfig()):
    chip = mt.NPUHardwareSpec(core=mt.NPUCoreConfig(
        vmem=mt.VMEMConfig(layout=layout),
        vpu=mt.VPUConfig(sfu=unit, fp_alu=unit, fma=unit, permutation=unit)))
    p = Program(dict(name="sram", hw=chip.v1_config(), args=[], outputs=[], counters="tile", vmem=8192))
    for opcode, *args in ops:
        desc = dict(shape=[n], arity=len(args) - 1)
        if isinstance(args[-1], dict):
            extra = args.pop()
            desc.update(arity=len(args) - 1, **extra)
        p.emit(opcode, *args, desc=desc)
    p.emit("HALT")
    return mt.NPUSimulator().load_binary(p.encode())


def check_transfers(stats, capacity):
    traffic = Counter()
    total_read = total_write = 0
    for e in stats.timeline:
        if e.resource == "VPU" and e.execution_unit:
            assert e.vpu_groups
        assert all(0 <= fetch <= execute <= write <= ready <= e.duration
                   for fetch, execute, write, ready in e.vpu_groups)
        read = sum(r * 4 for _, r, _ in e.sram_transfers)
        write = sum(w * 4 for _, _, w in e.sram_transfers)
        assert read == e.vpu_sram_read_bytes + e.mxu_sram_read_bytes + e.dma_sram_read_bytes
        assert write == e.vpu_sram_write_bytes + e.mxu_sram_write_bytes + e.dma_sram_write_bytes
        total_read += read
        total_write += write
        for t, r, w in e.sram_transfers:
            assert 0 <= t < e.duration
            traffic[e.core, e.start_cycle + t, "read"] += r
            traffic[e.core, e.start_cycle + t, "write"] += w
    assert total_read == stats.vpu_sram_read_bytes + stats.mxu_sram_read_bytes + stats.dma_sram_read_bytes
    assert total_write == stats.vpu_sram_write_bytes + stats.mxu_sram_write_bytes + stats.dma_sram_write_bytes
    assert max(traffic.values()) <= capacity
    path = critical_path(stats.timeline)
    assert sum(s.end_cycle - s.start_cycle for s in path) == stats.total_cycles


@pytest.mark.parametrize("command,read_ticks", [(EXP, 4), (ADD, 8), (FMA, 12)])
def test_absolute_bandwidth_and_latency(command, read_ticks):
    sim = image(command)
    stats = sim.run(simulation=CYCLE)
    e, = stats.timeline
    assert e.vpu_groups == ((0, read_ticks, read_ticks + 1, read_ticks + 5),)
    assert stats.total_cycles == read_ticks + 5
    assert stats.vpu_input_wait_cycles == read_ticks
    assert stats.vpu_compute_cycles == 1
    assert stats.bank_read_stall_cycles == stats.port_stall_cycles == 0
    check_transfers(stats, 32)
    assert stats == sim.run(simulation=replace(CYCLE, trace=False))
    ideal = sim.run(simulation=replace(CYCLE, sram_bank_conflicts=False, sram_port_contention=False))
    assert ideal.total_cycles == stats.total_cycles
    assert sim.run().sram_access_model == "interval"


def test_partial_grants_and_delayed_consumer():
    # EXP reads banks 0..3. Independent ABS reads 2..5, so banks 4,5
    # can deliver immediately. Both instructions are issued on cycle zero.
    abs_op = ("VPU.VABS.F32", 3072, 8)
    consume = ("VPU.VADD.F32", 4096, 2048, 3072)
    sim = image(EXP, abs_op, consume, n=4, layout=mt.NPUSRAMConfig(banks=8))
    stats = sim.run(simulation=CYCLE)
    exp, absolute, add = stats.timeline
    assert exp.start_cycle == absolute.start_cycle == 0
    assert absolute.sram_transfers[:2] == ((0, 2, 0), (1, 2, 0))
    assert absolute.port_stall_cycles == 1
    assert add.start_cycle == absolute.ready_cycle == 4
    assert add.stall_reason == "vpu_dependency"
    check_transfers(stats, 8)
    serial = sim.run(simulation=replace(CYCLE, vpu_pipelining=False))
    assert serial.timeline[1].start_cycle == exp.ready_cycle
    assert serial.vpu_coissued_instructions == 0
    ideal = sim.run(simulation=replace(CYCLE, sram_port_contention=False))
    assert ideal.timeline[1].vpu_groups == ((0, 1, 2, 3),)
    assert ideal.port_stall_cycles == 0
    assert ideal.bank_read_stall_cycles == 1  # Both inputs to ADD still alias banks.


def test_physical_stride_and_port_width():
    # A stride of four words on four banks routes the full vector to bank 0.
    reindex = ("REINDEX", 1024, 0, dict(inputs=[[16]], strides=[4]))
    layout = mt.NPUSRAMConfig(banks=4)
    sim = image(reindex, layout=layout, n=4)
    stats = sim.run(simulation=CYCLE)
    assert stats.vpu_input_wait_cycles == 4 and stats.bank_read_stall_cycles == 3
    assert stats.total_cycles == 6
    assert sim.run(simulation=replace(CYCLE, sram_bank_conflicts=False)).total_cycles == 3
    for key, value in (("read_ports", 2), ("port_width_bytes", 8)):
        wider = image(reindex, layout=replace(layout, **{key: value}), n=4).run(simulation=CYCLE)
        assert wider.total_cycles == 4
        assert wider.bank_read_stall_cycles == 1


def test_fifo_credits_survive_group_and_instruction_boundaries():
    slow = mt.NPUSRAMConfig(read_latency=3)
    narrow = mt.ExecutionUnitConfig(width=4)
    deep = replace(narrow, operand_buffer_depth=3)
    assert image(EXP, layout=slow, n=12, unit=narrow).run(simulation=CYCLE).total_cycles == 11
    assert image(EXP, layout=slow, n=12, unit=deep).run(simulation=CYCLE).total_cycles == 7
    slow = mt.NPUSRAMConfig(write_latency=5)
    for ops, n in [([EXP], 8), ([EXP, ("VPU.VEXP.F32", 3072, 32)], 4)]:
        stalled = image(*ops, layout=slow, n=n, unit=narrow).run(simulation=CYCLE)
        free = image(*ops, layout=slow, n=n, unit=replace(narrow, result_buffer_depth=2)).run(simulation=CYCLE)
        assert stalled.vpu_output_stall_cycles > 0 and stalled.total_cycles == 12
        assert free.vpu_output_stall_cycles == 0 and free.total_cycles < stalled.total_cycles
        check_transfers(stalled, 32)


def test_broadcast_integer_and_constant_traffic():
    op = ("ADD", 2048, 0, 1024, dict(dtype="i64", inputs=[[1], [4]], input_types=["i64", "i64"]))
    stats = image(op, n=4).run(simulation=CYCLE)
    assert stats.vpu_sram_read_bytes == 64 and stats.vpu_sram_write_bytes == 32
    assert stats.vpu_input_wait_cycles == 5  # Four broadcast loads plus one colliding word per bank.
    fill = image(("VFILL", 0, dict(value=1)), n=4).run(simulation=CYCLE)
    assert fill.vpu_sram_read_bytes == 0
    assert fill.timeline[0].vpu_groups == ((0, 0, 1, 2),)


def test_attention_same_binary_issue_and_data_supply():
    from examples.flash_attention import flash_attention_tiled

    rng = np.random.default_rng(7)
    q, k, v = (rng.standard_normal((rows, 32), dtype=np.float32) for rows in (17, 49, 49))
    kernel = flash_attention_tiled.compile(q, k, v, np.empty_like(q), 17, 49, 32,
                                           BM=16, BN=16, SCALE=32**-0.5)
    scores = (q @ k.T) * 32**-0.5
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    expected = (weights / weights.sum(axis=1, keepdims=True)) @ v
    for ports in (1, 2):
        layout = mt.NPUSRAMConfig(read_ports=ports, write_ports=ports)
        chip = mt.NPUHardwareSpec(core=mt.NPUCoreConfig(vmem=mt.VMEMConfig(layout=layout)))
        sim = mt.NPUSimulator(chip).load_binary(kernel.binary).bind_inputs(Q=q, K=k, V=v)
        stats = sim.run(grid=2, simulation=CYCLE)
        np.testing.assert_allclose(sim.read_output(), expected, atol=1e-4, rtol=1e-4)
        check_transfers(stats, 32 * ports)
        assert stats.vpu_coissued_instructions > 0
        options = replace(CYCLE, vector_forwarding=True, vpu_out_of_order=True)
        optimized = sim.run(grid=2, simulation=options)
        np.testing.assert_allclose(sim.read_output(), expected, atol=1e-5, rtol=1e-5)
        check_transfers(optimized, 32 * ports)
        assert optimized.total_cycles < stats.total_cycles
        assert optimized.vpu_reordered_instructions > 0
        assert optimized.vpu_forwarded_bytes == stats.vpu_sram_read_bytes - optimized.vpu_sram_read_bytes > 0
        assert optimized == sim.run(grid=2, simulation=replace(options, trace=False))
        if ports == 2:
            exp, sub = [e for e in stats.timeline if e.pc in (42, 43)][:2]
            assert exp.start_cycle == sub.start_cycle
            assert exp.vpu_sram_read_bytes + sub.vpu_sram_read_bytes == 1152
            assert exp.vpu_groups[0][1] == 2 and sub.vpu_groups[0][1] == 5
            assert sub.ready_cycle - exp.start_cycle == 8


def test_web_sram_timing_and_bundle():
    config = dict(kind="vector", size=1003, chunk=128, channels=2, bandwidth=64,
                  parallel_math=True, sram_access_model="cycle")
    data = simulate(config)
    assert data["sramAccessModel"] == "cycle"
    assert any(e["sram_transfers"] and e["vpu_groups"] for e in data["events"])
    assert simulate(dict(config, port_width_bytes=8))["sram"]["port_width_bytes"] == 8
    with pytest.raises(ValueError):
        simulate(dict(config, sram_access_model="other"))


def test_reject_invalid_cycle_settings():
    for cls, option, value in [(mt.NPUSimulationOptions, "sram_access_model", "invalid"),
                               (mt.NPUSRAMConfig, "port_width_bytes", 6),
                               (mt.NPUSRAMConfig, "read_latency", 0),
                               (mt.NPUSRAMConfig, "write_latency", True),
                               (mt.ExecutionUnitConfig, "result_buffer_depth", 0),
                               (mt.ExecutionUnitConfig, "operand_buffer_depth", False)]:
        with pytest.raises(ValueError, match=option):
            cls(**{option: value})


def test_dma_and_vector_share_the_same_calendar():
    config = dict(kind="vector", size=1003, chunk=128, channels=2, bandwidth=64,
                  parallel_math=True, sram_access_model="cycle", dma_access_model="interval")
    events = simulate(config)["events"]
    # Every tile here touches all 32 banks. A DMA reserves one port per
    # bank for its transfer beats, excluding the channel startup latency.
    vpu, dma = set(), set()
    for e in events:
        start = e["start_cycle"]
        if e["resource"].startswith("DMA"):
            direction = "W" if e["resource"].startswith("DMA_LD") else "R"
            dma.update((start + beat, direction) for beat in range((e["nbytes"] + 63) // 64))
        for tick, reads, writes in e["sram_transfers"]:
            if reads:
                vpu.add((start + tick, "R"))
            if writes:
                vpu.add((start + tick, "W"))
    assert vpu and dma and vpu.isdisjoint(dma)
    assert any(e["port_stall_cycles"] for e in events if e["resource"].startswith("DMA"))
    other = simulate(dict(config, sram_port_contention=False))
    assert all(not e["port_stall_cycles"] for e in other["events"])


def test_cycle_mode_replays_legacy_hardware_and_preserves_binary():
    sim = image(EXP, ADD)
    baseline = sim.run(simulation=CYCLE)
    program = sim.program
    hw = program.header["hw"]
    for field in ("dma_burst_bytes", "dma_sram_bytes_per_cycle", "dma_fifo_depth",
                  "mxu_a_fifo_depth", "mxu_b_fifo_depth"):
        del hw[field]
    for field in ("scoreboard_entries", "vpu_queue_depth"):
        del hw["control"][field]
    hw["register_file"] = dict(scalar_registers=0)
    for field in ("read_latency", "write_latency", "port_width_bytes"):
        del hw["sram"][field]
    for unit in hw["vpu_units"].values():
        del unit["operand_buffer_depth"], unit["result_buffer_depth"]
    old = program.encode()
    replay = mt.NPUSimulator().load_binary(old)
    assert replay.run(simulation=CYCLE) == baseline
    assert replay.program.encode() == old


def test_dma_cycle_grants_and_masked_load_fill():
    config = dict(kind="vector", size=1003, chunk=128, channels=2, bandwidth=64,
                  startup=0, hbm=256, parallel_math=True, sram_access_model="cycle",
                  vector_forwarding=True, vpu_out_of_order=True)
    data = simulate(config)
    assert data["vectorForwarding"] and data["vpuOutOfOrder"]
    assert data["dmaAccessModel"] == "cycle"
    events = data["events"]
    loads = [e for e in events if e["resource"].startswith("DMA_LD")]
    assert sum(e["nbytes"] for e in loads) == 2 * 1003 * 4
    assert sum(e["dma_sram_write_bytes"] for e in loads) == 2 * 1024 * 4
    assert sum(e["dma_sram_read_bytes"] for e in events) == 1003 * 4
    assert any(e["port_stall_cycles"] for e in loads)
    grants = Counter()
    for e in events:
        for tick, r, w in e["sram_transfers"]:
            grants[e["start_cycle"] + tick, "R"] += r
            grants[e["start_cycle"] + tick, "W"] += w
    assert max(grants.values()) == 32
    ideal = simulate(dict(config, sram_port_contention=False))
    assert all(not e["port_stall_cycles"] for e in ideal["events"])


@pytest.mark.parametrize("flow", ["throughput", "output_stationary", "weight_stationary"])
def test_array_clock_stops_for_operands_and_dma_credits(flow):
    core = mt.NPUCoreConfig(
        mxu=mt.MXUConfig(dim=4, dataflow=flow),
        vmem=mt.VMEMConfig(layout=mt.NPUSRAMConfig(banks=8, read_latency=4, write_latency=3)),
        dma=mt.DMAConfig(startup_cycles=0, bytes_per_cycle=32))
    chip = mt.NPUHardwareSpec(core=core)
    kernel = mt.compile_npu_matmul(7, 5, 9, hw=chip, block_m=8, block_n=8, block_k=8, swizzle=False)
    a = np.arange(63, dtype=np.float32).reshape(7, 9)
    b = np.arange(45, dtype=np.float32).reshape(9, 5)

    def execute(depth, dma_depth, **kwargs):
        mxu = replace(core.mxu, a_fifo_depth=depth, b_fifo_depth=depth)
        dma = replace(core.dma, fifo_depth=dma_depth, **kwargs)
        hw = replace(chip, core=replace(core, mxu=mxu, dma=dma))
        sim = mt.NPUSimulator(hw).load_binary(kernel.binary).bind_inputs(A=a, B=b)
        updates = []
        options = replace(CYCLE, check_bits=True, on_pe_update=updates.append if flow != "throughput" else None)
        stats = sim.run(simulation=options)
        np.testing.assert_array_equal(sim.read_output(), a @ b)
        check_transfers(stats, 8)
        ticks = {e.pe_index: e.mxu_ticks for e in stats.timeline if e.mxu_ticks}
        assert ticks and stats.mxu_input_stall_cycles > 0
        if flow != "throughput":
            assert updates and all(u.cycle in ticks[u.pe_index] for u in updates)
            assert any(u.preload for u in updates) == (flow == "weight_stationary")
        assert stats == sim.run(simulation=replace(CYCLE, trace=False))
        return stats

    shallow, buffered, deep = execute(1, 1), execute(4, 1), execute(4, 4)
    assert shallow.mxu_input_stall_cycles > buffered.mxu_input_stall_cycles
    assert buffered.dma_fifo_stall_cycles > deep.dma_fifo_stall_cycles
    assert shallow.total_cycles > buffered.total_cycles > deep.total_cycles
    assert execute(4, 4, burst_bytes=32).dma_fifo_stall_cycles > deep.dma_fifo_stall_cycles
    assert execute(4, 4, sram_bytes_per_cycle=4).total_cycles > deep.total_cycles


@pytest.mark.parametrize("cls,settings", [
    (mt.MXUConfig, dict(a_fifo_depth=0)),
    (mt.DMAConfig, dict(fifo_depth=False)),
    (mt.DMAConfig, dict(sram_bytes_per_cycle=3)),
    (mt.DMAConfig, dict(burst_bytes=0)),
    (mt.RegisterFileConfig, dict(vector_register_bytes=2)),
    (mt.RegisterFileConfig, dict(vector_write_ports=0)),
    (mt.ControlUnitConfig, dict(scoreboard_entries=-1)),
    (mt.NPUSimulationOptions, dict(mxu_input_model="broken")),
    (mt.NPUSimulationOptions, dict(dma_access_model="broken")),
    (mt.NPUSimulationOptions, dict(vector_forwarding=True)),
    (mt.NPUSimulationOptions, dict(vpu_out_of_order=True, vpu_pipelining=False)),
])
def test_pipeline_option_validation(cls, settings):
    with pytest.raises(ValueError):
        cls(**settings)


def test_mxu_supply_bound_and_independent_mode_selection():
    # At one word per bank, 2 * 4 * 256 input words need at least 512 cycles.
    core = mt.NPUCoreConfig(mxu=mt.MXUConfig(dim=4, dataflow="output_stationary"),
                            vmem=mt.VMEMConfig(layout=mt.NPUSRAMConfig(banks=4, write_ports=8)))
    kernel = mt.compile_npu_matmul(4, 4, 256, hw=mt.NPUHardwareSpec(core=core),
                                   block_m=4, block_n=4, block_k=256, swizzle=False)
    sim = mt.NPUSimulator().load_binary(kernel.binary).bind_inputs(
        A=np.ones((4, 256), "f"), B=np.ones((256, 4), "f"))
    for mxu in ("interval", "cycle"):
        for dma in ("interval", "cycle"):
            options = mt.NPUSimulationOptions(trace=True, mxu_input_model=mxu, dma_access_model=dma)
            stats = sim.run(simulation=options)
            np.testing.assert_array_equal(sim.read_output(), 256)
            assert bool(stats.dma_sram_write_bytes) == (dma == "cycle")
            assert stats.store_cycles == sum(e.duration for e in stats.timeline if e.resource == "DMA_ST")
            product, = [e for e in stats.timeline if e.opcode == "npu.mxu_matmul"]
            if mxu == "cycle":
                assert product.mxu_sram_read_bytes == 4 * (2 * 4 * 256 + 16)
                assert product.duration >= 512
                assert len(product.mxu_ticks) == 256 + 3 + 3
                assert product.duration == 4 + product.mxu_input_stall_cycles + len(product.mxu_ticks) + 1
            else:
                assert not product.mxu_ticks and product.duration == 322


def test_dma_prefetch_overlaps_compute_only_with_a_free_stage():
    core = mt.NPUCoreConfig(mxu=mt.MXUConfig(dim=4, dataflow="output_stationary"),
                            vmem=mt.VMEMConfig(layout=mt.NPUSRAMConfig(banks=4, write_ports=8)))
    totals = []
    for stages in (1, 2):
        kernel = mt.compile_npu_matmul(16, 16, 64, hw=mt.NPUHardwareSpec(core=core), num_stages=stages,
                                       block_m=16, block_n=16, block_k=16, swizzle=False)
        out = np.empty((16, 16), "f")
        stats = kernel.run(np.ones((16, 64), "f"), np.ones((64, 16), "f"), out, simulation=CYCLE)
        np.testing.assert_array_equal(out, 64)
        loads = [e for e in stats.timeline if e.resource == "DMA_LD"]
        products = [e for e in stats.timeline if e.mxu_ticks]
        assert len(loads) == len(products) == 4
        assert all(a.ready_cycle <= b.start_cycle for a, b in zip(loads, products))
        assert all(b.end_cycle <= a.start_cycle for a, b in zip(loads[stages:], products))
        assert any(b.start_cycle < a.start_cycle < b.end_cycle for b in products for a in loads) == (stages == 2)
        totals.append(stats.total_cycles)
    assert totals[0] > totals[1]
