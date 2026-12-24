"""Physical execution units, instruction costs and per-entry resource limits."""

from dataclasses import asdict, replace

import numpy as np
import pytest

import minitriton as mt
from mininpu import Program, assemble
from tests.simulation import INTERVAL


@mt.jit
def math_kernel(x, y, out, n, BLOCK: mt.constexpr):
    i = mt.program_id(0) * BLOCK + mt.arange(0, BLOCK)
    a = mt.load(x + i, mask=i < n)
    b = mt.load(y + i, mask=i < n)
    mt.store(out + i, mt.exp(mt.fma(a, b, a)) + b, mask=i < n)


@mt.jit
def typed_kernel(x, out, indices):
    a = mt.load_tile(x, (0, 0), (4, 8))
    mt.store(out, mt.sum(mt.trans(a), axis=1))
    mt.store(indices, mt.arange(0, 8) + 2)


def vector_costs(stats):
    return [(e.execution_unit, e.duration - e.bank_stall_cycles)
            for e in stats.timeline if e.resource == "VPU"]


def test_vpu_pipelines_replay_and_jit_cache():
    unit = mt.ExecutionUnitConfig
    vpu = mt.VPUConfig(fp_alu=unit(width=8, count=2, latency=3),
                       fma=unit(width=4, count=2, latency=4, initiation_interval=2),
                       sfu=unit(width=4, latency=12, initiation_interval=3))
    chip = mt.NPUHardwareSpec(core=mt.NPUCoreConfig(vpu=vpu))
    x = np.linspace(-1, 1, 64, dtype=np.float32)
    out = np.empty_like(x)
    args = x, x, out, x.size
    kernel = math_kernel[1](*args, BLOCK=64, npu_config=chip, trace=True, simulation=INTERVAL)
    stats = kernel.last_sim_stats
    np.testing.assert_allclose(out, np.exp(x * x + x) + x, rtol=1e-5, atol=2e-7)
    assert vector_costs(stats) == [("fma", 18), ("sfu", 57), ("fp_alu", 6)]
    assert stats.vpu_vector_ops == 8 + 16 + 4
    assert "VPU.VEXP.F32.W4 " in kernel.npuasm
    assert "VPU.VFMA.F32.W8 " in kernel.npuasm
    assert "VPU.VADD.F32.W16 " in kernel.npuasm
    assert assemble(kernel.npuasm) == kernel.binary
    image = Program.decode(kernel.binary)
    assert image.header["hw"]["vpu_units"] == asdict(vpu)
    assert mt.NPUSimulator().load_binary(kernel.binary).bind_inputs(*args).run(simulation=INTERVAL) == stats

    faster = replace(chip, core=replace(chip.core, vpu=replace(vpu, sfu=unit(width=16, latency=2))))
    sim = mt.NPUSimulator(faster).load_binary(kernel.binary).bind_inputs(*args)
    assert vector_costs(sim.run(trace=True, simulation=INTERVAL)) == [("fma", 18), ("sfu", 5), ("fp_alu", 6)]
    assert sim.program.encode() == kernel.binary
    assert math_kernel.compile(*args, BLOCK=64, npu_config=faster) is not kernel
    assert math_kernel.compile(*args, BLOCK=64, npu_config=chip) is kernel

    # Old images broadcast width and extra latency to every unit.
    hw = image.header["hw"]
    for key in ("vpu_units", "control", "scalar", "register_file"):
        del hw[key]
    legacy = mt.NPUSimulator().load_binary(image.encode()).bind_inputs(*args)
    assert vector_costs(legacy.run(trace=True, simulation=INTERVAL)) == [("fma", 6), ("sfu", 6), ("fp_alu", 6)]


def test_permutation_integer_and_reduction_pipelines():
    vpu = mt.VPUConfig(
        permutation=mt.ExecutionUnitConfig(width=8, latency=3),
        reduction=mt.ExecutionUnitConfig(width=4, latency=4, initiation_interval=2),
        int_alu=mt.ExecutionUnitConfig(width=2, latency=3),
    )
    x = np.arange(32, dtype=np.float32).reshape(4, 8)
    out, ids = np.empty(8, "f"), np.empty(8, np.int32)
    chip = mt.NPUHardwareSpec(core=mt.NPUCoreConfig(vpu=vpu))
    k = typed_kernel[1](x, out, ids, trace=True, simulation=INTERVAL, npu_config=chip)
    np.testing.assert_equal(out, x.sum(axis=0))
    np.testing.assert_equal(ids, np.arange(8) + 2)
    costs = vector_costs(k.last_sim_stats)
    assert ("permutation", 6) in costs
    assert ("reduction", 20) in costs  # 8 input groups and 2 tree levels.
    assert ("int_alu", 6) in costs


def test_fp_alu_matches_gemm_scheduler_for_epilogue_and_split_k():
    vpu = mt.VPUConfig(fp_alu=mt.ExecutionUnitConfig(width=8, count=2, latency=4, initiation_interval=3),
                       reduction=mt.ExecutionUnitConfig(width=1, latency=50))
    chip = mt.NPUHardwareSpec(num_cores=2, core=mt.NPUCoreConfig(vpu=vpu))
    k = mt.compile_npu_matmul(16, 16, 32, hw=chip, block_m=16, block_n=16, block_k=16,
                               cost_model=True, split_k=2, epilogue=mt.MatMulEpilogue("column", "relu"))
    x = np.ones((16, 32), "f")
    out = np.empty((16, 16), "f")
    stats = k.run(x, x.T.copy(), out, bias=np.ones(16, "f"), trace=True, simulation=INTERVAL)
    np.testing.assert_equal(out, 33)
    assert vector_costs(stats) == [("fp_alu", 49)] * 3
    assert stats.total_cycles == k.estimated_cost.total_cycles


def control_program(chip):
    p = Program(dict(name="control", hw=chip.v1_config(), args=[], outputs=[], counters="tile", vmem=0))
    p.emit("MOV", 0, imm=1)
    p.emit("LOOP", 1, imm=2)
    p.emit("LOOP", 2, imm=3)
    p.emit("MUL", 3, 1, 2)
    p.emit("DIV", 3, 3, 0)
    p.emit("ENDLOOP")
    p.emit("ENDLOOP")
    p.emit("BR", a=0, flags=1, imm=9)
    p.emit("MOV", 0, imm=0)
    p.emit("HALT")
    return p


def test_control_scalar_and_register_file_limits():
    core = mt.NPUCoreConfig(
        control=mt.ControlUnitConfig(branch_latency=5, loop_latency=2, loop_stack_depth=2, instruction_capacity=10),
        scalar=mt.ScalarUnitConfig(alu_latency=1, mul_latency=3, div_latency=7),
        register_file=mt.RegisterFileConfig(scalar_registers=4),
    )
    chip = mt.NPUHardwareSpec(core=core)
    binary = control_program(chip).encode()
    sim = mt.NPUSimulator().load_binary(binary)
    stats = sim.run(trace=True)
    assert stats.total_cycles == 1 + 11 * 2 + 6 * (3 + 7) + 5
    assert {e.resource for e in stats.timeline} == {"SCALAR", "CONTROL"}
    assert stats == sim.run()
    assert mt.NPUSimulator(mt.NPUHardwareSpec()).load_binary(binary).run().total_cycles == 0
    for key, smaller in [
        ("loop_stack_depth", replace(core, control=replace(core.control, loop_stack_depth=1))),
        ("instruction_capacity", replace(core, control=replace(core.control, instruction_capacity=9))),
        ("scalar_registers", replace(core, register_file=mt.RegisterFileConfig(scalar_registers=3))),
    ]:
        hw = replace(chip, core=smaller)
        with pytest.raises(ValueError, match=key):
            control_program(hw).encode()
        with pytest.raises(ValueError, match=key):
            mt.NPUSimulator(hw).load_binary(binary).run()


@pytest.mark.parametrize("cls, key, invalid", [
    (mt.ExecutionUnitConfig, "width", 0),
    (mt.ExecutionUnitConfig, "latency", 0),
    (mt.ExecutionUnitConfig, "count", True),
    (mt.ExecutionUnitConfig, "initiation_interval", -1),
    (mt.ScalarUnitConfig, "alu_latency", -1),
    (mt.ControlUnitConfig, "branch_latency", 1.5),
    (mt.RegisterFileConfig, "scalar_registers", -1),
])
def test_invalid_unit_fields(cls, key, invalid):
    with pytest.raises(ValueError, match=key):
        cls(**{key: invalid})


def test_flat_vpu_overrides_keep_unrelated_pipeline_settings():
    vpu = mt.VPUConfig(sfu=mt.ExecutionUnitConfig(width=8, count=2, latency=9, initiation_interval=3))
    assert replace(vpu, width=64).sfu == mt.ExecutionUnitConfig(width=64, latency=9, initiation_interval=3)
    assert replace(vpu, op_latency=2).sfu == replace(vpu.sfu, latency=3)
    with pytest.raises(TypeError, match="sfu"):
        mt.VPUConfig(sfu=None)
    with pytest.raises(ValueError, match="width"):
        mt.VPUConfig(width=None)
    with pytest.raises(ValueError, match="count"):
        mt.ExecutionUnitConfig(width=2**30, count=2)


def test_partial_unit_table_cannot_silently_fall_back():
    image = control_program(mt.NPUHardwareSpec())
    del image.header["hw"]["vpu_units"]["sfu"]
    with pytest.raises(ValueError, match="vpu_units"):
        mt.NPUSimulator().load_binary(image.encode()).run()


def test_attention_hardware_and_profile(tmp_path):
    import json
    from examples.flash_attention import flash_attention_tiled
    from minitriton.npu.profile import timeline_data

    core = mt.NPUCoreConfig(
        vpu=mt.VPUConfig(sfu=mt.ExecutionUnitConfig(width=16, latency=12)),
        control=mt.ControlUnitConfig(loop_stack_depth=1, instruction_capacity=64, branch_latency=2),
        scalar=mt.ScalarUnitConfig(alu_latency=1, mul_latency=2),
        register_file=mt.RegisterFileConfig(scalar_registers=128),
    )
    chip = mt.NPUHardwareSpec(core=core)
    q, kv = np.ones((17, 32), "f"), np.ones((49, 32), "f")
    args = q, kv, kv, np.empty_like(q), 17, 49, 32
    kernel = flash_attention_tiled.compile(*args, BM=16, BN=16, SCALE=32**-0.5, npu_config=chip)
    stats = kernel.launch(2, args, trace=True)
    np.testing.assert_array_equal(args[3], q)
    # Compare with the same SFU and default scalar/control timing on this image.
    baseline = mt.NPUHardwareSpec(core=mt.NPUCoreConfig(vpu=core.vpu))
    sim = mt.NPUSimulator(baseline).load_binary(kernel.binary).bind_inputs(Q=q, K=kv, V=kv)
    assert stats.total_cycles > sim.run(grid=2).total_cycles
    np.testing.assert_array_equal(sim.read_output(), args[3])
    data = timeline_data(kernel)
    assert data["vpuUnits"]["sfu"] == asdict(core.vpu.sfu)
    assert data["control"] == asdict(core.control)
    assert data["scalar"] == asdict(core.scalar)
    assert data["registerFile"] == asdict(core.register_file)
    assert sum(e["execution_unit"] == "sfu" for e in data["events"]) == 18
    path = tmp_path / "attention.html"
    mt.write_npu_timeline(kernel, path)
    embedded = path.read_text().split('id="data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded)["vpuUnits"] == data["vpuUnits"]
