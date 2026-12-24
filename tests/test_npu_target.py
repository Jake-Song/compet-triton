"""One hardware description follows a kernel through scheduling and binary replay."""

from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

import minitriton as mt
from examples.flash_attention import flash_attention_tiled
from mininpu import Program
from minitriton.profiler import _add

INTERVAL = mt.NPUSimulationOptions(sram_access_model="interval")


@mt.jit
def product(a, b, out):
    mt.store(out, mt.dot(a, b))


def hardware(kernel):
    return Program.decode(kernel.binary).header["hw"]


def test_shared_defaults_and_legacy_constructor():
    hw = mt.NPUTargetConfig()
    assert asdict(hw) == asdict(mt.NPUMatMulHWConfig())
    assert (hw.vmem_size_bytes, hw.dma_startup_cycles, hw.bank_conflict_penalty) == (65536, 100, 4)
    assert mt.NPUMatMulHWConfig("old", 8192, 8).mxu_dim == 8
    assert mt.NPUTargetConfig("old", 8192, 8).vpu_width == 8
    x = np.ones(512, "f")
    vector = _add.compile(x, x, x.copy(), x.size, BLOCK_SIZE=512)
    matrix = mt.compile_npu_matmul(32, 32, 32)
    assert hardware(vector) == hardware(matrix)


@pytest.mark.parametrize("config", [mt.NPUTargetConfig, mt.NPUMatMulHWConfig])
def test_common_target_for_dsl_and_static_cost(config):
    hw = config(vmem_size_bytes=49152, vpu_width=16, vpu_op_latency=7, dma_startup_cycles=37,
                num_cores=2, dma_channels=2, dma_queue_depth=2, sram=mt.NPUSRAMConfig(),
                bank_conflict_penalty=3, fabric=mt.NPUFabricConfig(memory_node=1))
    x = np.ones(256, "f")
    out = np.empty_like(x)
    vector = _add[2](x, x, out, len(x), BLOCK_SIZE=128, npu_config=hw, trace=True, simulation=INTERVAL)
    np.testing.assert_array_equal(out, 2)
    vs = vector.last_sim_stats
    assert len(mt.profile_npu(vs).cores) == len(vs.core_cycles) == 2
    assert {e.core for e in vs.timeline if e.resource == "VPU"} == {0, 1}
    assert all(e.duration - e.bank_stall_cycles == 8 + 7 for e in vs.timeline if e.resource == "VPU")
    assert vs.vpu_vector_ops == 16
    a = x.reshape(16, 16)
    dot = product[1](a, a, out.reshape(16, 16), npu_config=hw)
    np.testing.assert_array_equal(out, 16)
    attention = flash_attention_tiled.compile(a, a, a, a.copy(), 16, 16, 16, BM=16, BN=16, SCALE=0.25,
                                               npu_config=hw)
    assert hardware(dot) == hardware(vector) == hardware(attention)
    k = mt.compile_npu_matmul(16, 16, 32, hw=hw, cost_model=True, split_k=2, block_m=16, block_n=16,
                              block_k=16, epilogue=mt.MatMulEpilogue(activation="relu"))
    b = np.ones((16, 32), "f")
    stats = k.run(b, b.T.copy(), out.reshape(16, 16), trace=True, simulation=INTERVAL)
    np.testing.assert_array_equal(out, 32)
    assert [e.duration for e in stats.timeline if e.resource == "VPU"] == [16 + 7, 16 + 7]
    assert stats.total_cycles == k.estimated_cost.total_cycles


def test_mixed_graph_keeps_device_across_entries():
    class Projection(torch.nn.Module):
        def forward(self, x, w):
            return torch.nn.functional.silu(x @ w)

    hw = mt.NPUTargetConfig(num_cores=2, vpu_op_latency=3, fabric=mt.NPUFabricConfig(), tile_elems=64)
    x, w = torch.ones(8, 32), torch.ones(32, 16)
    model = Projection()
    program = mt.compile_torch(model, x, w, hw=hw)
    torch.testing.assert_close(program(x, w, trace=True), model(x, w))
    matrix, vector = Program.decode(program.kernel.binary).header["entries"]
    assert matrix["program"]["hw"] == vector["program"]["hw"] == hardware(mt.compile_npu_matmul(8, 16, 32, hw=hw))
    stats = program.kernel.last_sim_stats.stages[-1]
    assert all(stats.core_cycles) and len(stats.core_cycles) == 2
    assert any(e.resource == "HBM" for e in stats.timeline)


def test_vector_timing_includes_hbm_service_with_legacy_keywords():
    hw = replace(mt.NPUTargetConfig(), dma_startup_cycles=20, vpu_op_latency=4, bank_conflict_penalty=1,
                 vmem_size_bytes=32768)
    x = np.ones(128, "f")
    kernel = _add[1](x, x, x.copy(), len(x), BLOCK_SIZE=128, npu_config=hw, simulation=INTERVAL)
    # The second HBM read overlaps the first local DMA. The write follows the store.
    assert kernel.last_sim_stats.hbm_wait_cycles == 8
    assert kernel.last_sim_stats.vliw_cycles == 3 * (20 + 8) + 2 * 8 + 4 + 1


def test_component_spec_and_flat_v1_build_identical_binaries():
    chip = mt.NPUHardwareSpec(
        num_cores=2,
        core=mt.NPUCoreConfig(
            mxu=mt.MXUConfig(dim=8, dataflow="weight_stationary", mac="fma"),
            vpu=mt.VPUConfig(width=32, op_latency=3),
            vmem=mt.VMEMConfig(size_bytes=49152, layout=mt.NPUSRAMConfig(banks=16), bank_conflict_penalty=2),
            dma=mt.DMAConfig(channels=2, queue_depth=3, bytes_per_cycle=32, startup_cycles=52),
        ),
        shared_sram=mt.SharedSRAMConfig(size_bytes=8192, bytes_per_cycle=128),
        interconnect=mt.InterconnectConfig(startup_cycles=10, bytes_per_cycle=64),
        fabric=mt.NPUFabricConfig(hbm=mt.HBMConfig(memory_node=1, bytes_per_cycle=128),
                                  noc=mt.NoCConfig(mesh_cols=1, link_bytes_per_cycle=48, hop_cycles=3)),
    )
    flat = mt.NPUMatMulHWConfig(
        num_cores=2, mxu_dim=8, pe_dataflow="weight_stationary", pe_mac="fma",
        vpu_width=32, vpu_op_latency=3, vmem_size_bytes=49152, sram=mt.NPUSRAMConfig(banks=16),
        bank_conflict_penalty=2, dma_channels=2, dma_queue_depth=3, dma_bytes_per_cycle=32,
        dma_startup_cycles=52, shared_sram_bytes=8192, shared_bytes_per_cycle=128,
        interconnect_startup_cycles=10, interconnect_bytes_per_cycle=64,
        fabric=mt.NPUFabricConfig(1, 1, 128, 48, 3),
    )
    assert chip == flat.hardware
    compiled = mt.compile_npu_matmul(16, 16, 16, hw=chip, memory_policy="direct")
    assert compiled.binary == mt.compile_npu_matmul(16, 16, 16, hw=flat, memory_policy="direct").binary
    assert hardware(compiled) == chip.v1_config()
    x = np.ones((16, 16), "f")
    stats = compiled.run(x, x, np.empty_like(x))
    sim = mt.NPUSimulator(chip).load_binary(compiled.binary).bind_inputs(A=x, B=x)
    assert sim.run() == stats
    np.testing.assert_array_equal(sim.read_output(), 16)
    # Replaying at the default MXU setting must reset the previous encoded dataflow.
    default = mt.NPUSimulator(mt.NPUHardwareSpec(num_cores=2)).load_binary(compiled.binary)
    assert default.bind_inputs(A=x, B=x).run().pe_dataflow == "throughput"


def test_compiler_policy_and_component_overrides_are_independent():
    chip = mt.NPUHardwareSpec(core=mt.NPUCoreConfig(dma=mt.DMAConfig(channels=2)))
    target = mt.NPUTargetConfig(hardware=chip, policy=mt.NPUCompilerPolicy(tile_elems=128, allow_spill=True))
    faster = replace(target, dma_bytes_per_cycle=128)
    assert faster.hardware.core.dma == mt.DMAConfig(channels=2, bytes_per_cycle=128)
    assert faster.hardware.core.vmem is chip.core.vmem
    assert faster.policy is target.policy
    single = replace(target, dma_channels=1)
    assert single.hardware == mt.NPUHardwareSpec()
    assert single.policy is target.policy
    x = np.ones(512, "f")
    # Buffer alignment is part of the JIT cache key. Only vary the target.
    out = np.empty_like(x)
    kernels = [_add.compile(x, x, out, len(x), BLOCK_SIZE=512, npu_config=config)
               for config in (chip, target, faster)]
    assert kernels[0].ir.num_subtiles == 2
    assert kernels[1].ir.num_subtiles == 4
    assert hardware(kernels[0]) == hardware(kernels[1])
    assert hardware(kernels[2]) == dict(hardware(kernels[1]), dma_bytes_per_cycle=128)
    assert not set(asdict(target.policy)).intersection(hardware(kernels[0]))
    assert kernels[0] is _add.compile(x, x, out, len(x), BLOCK_SIZE=512, npu_config=chip)


@pytest.mark.parametrize("key,value", [("dma_channels", True), ("allow_spill", 0), ("tile_elems", 256.0)])
def test_cache_hit_cannot_bypass_target_validation(key, value):
    x = np.ones(64, "f")
    args = x, x, x.copy(), x.size
    valid = _add.compile(*args, BLOCK_SIZE=64)
    invalid = mt.NPUTargetConfig(**{key: value})
    with pytest.raises(ValueError, match=key):
        _add.compile(*args, BLOCK_SIZE=64, npu_config=invalid)
    assert _add.compile(*args, BLOCK_SIZE=64) is valid


def test_component_validation_is_shared_by_compiler_and_replay():
    chip = mt.NPUHardwareSpec(core=mt.NPUCoreConfig(dma=mt.DMAConfig(channels=0)))
    with pytest.raises(ValueError, match="dma_channels"):
        mt.compile_npu_matmul(8, 8, 8, hw=chip)
    x = np.ones(128, "f")
    with pytest.raises(ValueError, match="dma_channels"):
        _add.compile(x, x, x.copy(), x.size, BLOCK_SIZE=128, npu_config=chip)
    k = mt.compile_npu_matmul(8, 8, 8)
    a = np.ones((8, 8), "f")
    with pytest.raises(ValueError, match="dma_channels"):
        mt.NPUSimulator(chip).load_binary(k.binary).bind_inputs(A=a, B=a).run()
    with pytest.raises(TypeError, match="allow_spill"):
        mt.NPUHardwareSpec(allow_spill=True)
