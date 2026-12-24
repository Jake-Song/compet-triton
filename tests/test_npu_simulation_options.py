"""Run controls are independent of the compiler cache, schedule and chip."""

from dataclasses import replace

import numpy as np
import pytest
import torch

import minitriton as mt
from examples.flash_attention import flash_attention_tiled
from mininpu import HazardError, NPUSimulationOptions, NPUSimulator
from minitriton.profiler import _add


@mt.jit
def _product(a, b, out):
    mt.store(out, mt.dot(a, b))


def test_default_cycle_timing_and_interval_replay():
    kernel = mt.compile_npu_matmul(16, 16, 16, block_m=16, block_n=16, block_k=16,
                                   num_stages=1, split_k=1, swizzle=True, autotune=True)
    x = np.ones((16, 16), "f")
    out = np.empty_like(x)
    stats = kernel.run(x, x, out)
    assert stats.sram_access_model == stats.mxu_input_model == stats.dma_access_model == "cycle"
    assert stats.mxu_sram_read_bytes > 0 and stats.dma_sram_write_bytes > 0
    assert stats == kernel.autotune_results[0].stats
    assert stats == kernel.run(x, x, out, simulation=NPUSimulationOptions(sram_access_model="cycle"))
    np.testing.assert_array_equal(out, 16)
    out.fill(np.nan)
    legacy = kernel.run(x, x, out, simulation=NPUSimulationOptions(sram_access_model="interval"))
    assert legacy.sram_access_model == legacy.mxu_input_model == legacy.dma_access_model == "interval"
    assert legacy.mxu_sram_read_bytes == legacy.dma_sram_write_bytes == 0
    assert legacy.total_cycles == kernel.estimated_cost.total_cycles
    np.testing.assert_array_equal(out, 16)


def test_simulation_controls_and_keyword_precedence():
    assert mt.NPUSimulationOptions is NPUSimulationOptions
    hw = mt.NPUHardwareSpec(core=mt.NPUCoreConfig(mxu=mt.MXUConfig(dataflow="output_stationary")))
    kernel = mt.compile_npu_matmul(8, 8, 8, hw=hw)
    x = np.ones((8, 8), "f")
    sim = NPUSimulator().load_binary(kernel.binary).bind_inputs(A=x, B=x)
    baseline = sim.run()
    updates = []
    options = NPUSimulationOptions(trace=True, check_bits=True, on_pe_update=updates.append)
    stats = sim.run(simulation=options)
    assert stats.total_cycles == baseline.total_cycles
    assert updates and stats.timeline and sim.history
    np.testing.assert_array_equal(sim.read_output(), 8)
    silent = sim.run(simulation=options, trace=False)
    assert not silent.timeline and sim.history is None and options.trace
    with pytest.raises(HazardError, match="budget"):
        kernel.run(x, x, x.copy(), simulation=NPUSimulationOptions(max_steps=1))
    assert sim.run(simulation=NPUSimulationOptions(max_steps=1), max_steps=1000) == baseline


def test_dsl_reuses_matrix_and_vector_code_across_runs():
    x = np.ones(64, "f")
    out = np.empty_like(x)
    options = mt.NPUSimulationOptions(trace=True, check_bits=True, noc_contention=False, sram_port_contention=False)
    for kernel, args, kwargs, expected in (
        (_add, (x, x, out, x.size), dict(BLOCK_SIZE=64), 2),
        (_product, (x.reshape(8, 8), x.reshape(8, 8), out.reshape(8, 8)), {}, 8),
    ):
        compiled = kernel[1](*args, **kwargs)
        assert not compiled.last_sim_stats.timeline
        out.fill(0)
        traced = kernel[1](*args, **kwargs, simulation=options)
        assert traced is compiled and traced.last_sim_stats.timeline
        assert traced.last_sim_stats.contention == options.contention()
        np.testing.assert_array_equal(out, expected)


def test_graph_options_reach_all_stages_and_replay():
    class Projection(torch.nn.Module):
        def forward(self, x, w):
            return torch.nn.functional.silu(x @ w)

    x, w = torch.ones(8, 32), torch.ones(32, 16)
    program = mt.compile_torch(Projection(), x, w)
    options = mt.NPUSimulationOptions(trace=True, hbm_contention=False, sram_bank_conflicts=False)
    torch.testing.assert_close(program(x, w, simulation=options), Projection()(x, w))
    stats = program.kernel.last_sim_stats
    assert len(stats.stages) == 2 and all(s.timeline for s in stats.stages)
    assert all(s.contention == options.contention() for s in stats.stages)
    assert stats.hbm_wait_cycles == stats.bank_read_stall_cycles == stats.bank_write_stall_cycles == 0
    sim = NPUSimulator().load_binary(program.binary).bind_inputs(x, w)
    assert sim.run(simulation=options) == stats
    assert sim.stats().timeline == stats.timeline
    with pytest.raises(HazardError, match="budget"):
        program(x, w, simulation=replace(options, max_steps=1))


def test_attention_can_trace_and_check_instruction_budget_separately():
    x = np.ones((16, 16), "f")
    out = np.empty_like(x)
    args = (x, x, x, out, 16, 16, 16)
    kernel = flash_attention_tiled.compile(*args, BM=16, BN=16, SCALE=0.25)
    options = mt.NPUSimulationOptions(trace=True, sram_bank_conflicts=False, noc_contention=False)
    stats = kernel.launch(1, args, simulation=options)
    assert stats.timeline and stats.contention == options.contention()
    assert stats.bank_read_stall_cycles == stats.bank_write_stall_cycles == 0
    assert kernel.launch(1, args).bank_read_stall_cycles > 0
    np.testing.assert_array_equal(out, x)
    with pytest.raises(HazardError, match="budget"):
        kernel.launch(1, args, simulation=replace(options, max_steps=1))


def test_invalid_simulation_options():
    for field, value in (("trace", 1), ("check_bits", "on"), ("max_steps", 0), ("max_steps", True)):
        with pytest.raises(ValueError, match=field):
            NPUSimulationOptions(**{field: value})
    with pytest.raises(TypeError, match="on_pe_update"):
        NPUSimulationOptions(on_pe_update=1)
    with pytest.raises(TypeError, match="NPUSimulationOptions"):
        NPUSimulator().run(simulation=mt.NPUCompilerPolicy())
