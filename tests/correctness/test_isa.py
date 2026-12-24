"""The bytes, including changed bytes, must determine the result of execution."""

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

import minitriton as mt
from examples.flash_attention import flash_attention_tiled
from examples.npu_frontends import add
from mininpu import HazardError, NPUSimulator, Program, assemble, disassemble
from mininpu.isa import CODES, HEADER, WORD
from tests.simulation import INTERVAL


def roundtrip(kernel):
    binary = kernel.binary
    assert WORD.size == 32
    assert Program.decode(binary).encode() == binary
    assert assemble(kernel.npuasm) == binary
    return binary


def change(binary, opcode, **kw):
    prog = Program.decode(binary)
    pc = next(i for i, inst in enumerate(prog.code) if inst.op == opcode)
    prog.code[pc] = replace(prog.code[pc], **kw)
    return prog.encode()


def test_assembly_edit_and_word_patch():
    a = np.arange(19, dtype=np.float32)
    b = np.ones_like(a)
    out = np.zeros_like(a)
    binary = roundtrip(add[2](a, b, out, len(a), BLOCK_SIZE=16, tile_elems=8))
    np.testing.assert_equal(out, a + b)
    asm = disassemble(binary).replace("VPU.VADD.F32", "VPU.VSUB.F32")
    raw = bytearray(binary)
    _, size, count = HEADER.unpack_from(raw)
    for pc in range(count):
        start = HEADER.size + size + WORD.size * pc
        if WORD.unpack_from(raw, start)[0] == CODES["VPU.VADD.F32"]:
            raw[start : start + 2] = CODES["VPU.VSUB.F32"].to_bytes(2, "little")
    assert assemble(asm) == raw
    sim = NPUSimulator().load_binary(raw).bind_inputs(a, b, out, len(a))
    stats = sim.run(grid=2, trace=True)
    np.testing.assert_equal(out, a - b)
    assert all(e.pc is not None for e in stats.timeline)
    assert sum(s[2] == "VPU.VSUB.F32" for s in sim.history) == 4
    raw[-32:-30] = b"\xff\xff"
    with pytest.raises(ValueError, match="opcode"):
        sim.load_binary(raw)
    with pytest.raises(ValueError, match="length"):
        sim.load_binary(raw[:-1])


def test_matrix_isa_mutation_and_wait():
    k = mt.compile_npu_matmul(16, 16, 32, block_m=16, block_n=16, block_k=16)
    binary = roundtrip(k)
    x = np.ones((16, 32), np.float32)

    def execute(data):
        sim = NPUSimulator().load_binary(data).bind_inputs(A=x, B=x.T)
        sim.run()
        return sim.read_output()

    np.testing.assert_equal(execute(binary), 32)
    np.testing.assert_equal(execute(change(binary, "MXU.MMA", op="NOP")), 16)
    with pytest.raises(HazardError, match="WAIT"):
        execute(change(binary, "WAIT", op="NOP"))
    with pytest.raises(MemoryError, match="VMEM"):
        execute(change(binary, "MXU.MMA", dst=0xFFFFFFF0))
    with pytest.raises(HazardError):
        execute(change(binary, "WAIT", token=9999))


def attention(n=3):
    q = np.ones((1, 1), np.float32)
    k = np.zeros((n, 1), np.float32)
    k[-1] = np.log(2)
    v = np.array([[2], [4], [9]], np.float32) if n == 3 else np.ones_like(k)
    kernel = flash_attention_tiled.compile(q, k, v, q.copy(), 1, n, 1, BM=1, BN=2, SCALE=1.0)
    return kernel, dict(Q=q, K=k, V=v)


def test_attention_loop_mask_scale_and_vmem():
    kernel, inputs = attention()
    binary = roundtrip(kernel)
    assert "scf.for" in kernel.npuir and "scf.if" in kernel.npuir
    assert "scf.for" in mt_verify(kernel.npuir)
    larger = attention(8192)[0]
    assert len(Program.decode(larger.binary).code) == len(Program.decode(binary).code)
    assert larger.total_vmem_bytes == kernel.total_vmem_bytes

    def execute(data):
        sim = NPUSimulator().load_binary(data).bind_inputs(inputs)
        sim.run(trace=True)
        return sim.read_output().item()

    assert execute(binary) == 6
    assert execute(change(binary, "LOOP", imm=1)) == 3
    assert execute(change(binary, "BR", flags=0)) == pytest.approx(4.8)
    prog = Program.decode(binary)
    pc = next(
        i
        for i, inst in enumerate(prog.code)
        if inst.op == "MOV" and type(inst.desc["value"]) is float and inst.desc["value"] == 1.0
    )
    prog.code[pc] = replace(prog.code[pc], desc=dict(value=0.0))
    assert execute(prog.encode()) == pytest.approx(5.0)


def mt_verify(ir):
    from minitriton.npu.mlir import verify_npu_ir

    return verify_npu_ir(ir)


def test_standalone_replay(tmp_path):
    kernel, _ = attention()
    kernel.binary.save(tmp_path / "attn.npubin")
    image = mt.compile_npu_matmul(7, 5, 16).binary
    image.save(tmp_path / "matrix.npubin")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path
import numpy as np
from mininpu import NPUSimulator
base = Path(sys.argv[1])
machine = NPUSimulator().load_binary(base/'attn.npubin')
machine.bind_inputs(Q=[[1]], K=[[0], [0], [np.log(2)]], V=[[2],[4],[9]])
machine.run()
assert machine.read_output().item() == 6
machine.load_binary(base/'matrix.npubin').bind_inputs(A=np.ones((7,16)), B=np.ones((16,5)))
machine.run()
np.testing.assert_equal(machine.read_output(), 16)
assert not any(k.startswith(('minitriton', 'torch', 'iree')) for k in sys.modules)
""",
            str(tmp_path),
        ],
        check=True,
    )


def test_graph_linked_image_and_transpose():
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Module):
        def forward(self, x, w, bias):
            y = x @ w.T
            return y, torch.relu(y + bias), x

    x, w, b = torch.randn(35, 17), torch.randn(37, 17), torch.randn(37)
    model = Model()
    kernel = mt.compile_torch(model, x, w, b)
    binary = roundtrip(kernel)
    assert any(i.op == "TRANSPOSE" for i in Program.decode(binary).code)
    sim = NPUSimulator().load_binary(binary).bind_inputs(x, w, b)
    stats = sim.run(trace=True)
    for key, val in zip(sim.h["outputs"], model(x, w, b), strict=True):
        np.testing.assert_allclose(sim.read_output(key), val.numpy(), atol=1e-4, rtol=1e-4)
    assert stats.timeline and all(e.pc is not None for e in stats.timeline)


def test_handwritten_and_deadlock():
    p = Program(
        dict(
            name="product",
            hw={"vmem_size_bytes": 48, "vpu_width": 8, "dma_startup_cycles": 5, "dma_bytes_per_cycle": 16},
            args=["a", "b", "out"],
            outputs=["out"],
            counters="tile",
            vmem=48,
            shapes={k: [2, 2] for k in ("a", "b", "out")},
        )
    )
    for k, offset in (("a", 0), ("b", 16)):
        p.emit("DMA.LD.2D", offset, desc=dict(binding=k, origin=[0, 0], shape=[2, 2]))
    p.emit("MXU.MATMUL", 32, 0, 16, desc=dict(shape=[2, 2], width=2))
    p.emit("DMA.ST.2D", 32, desc=dict(binding="out", origin=[0, 0], shape=[2, 2]))
    p.emit("HALT")
    a = np.arange(4, dtype=np.float32).reshape(2, 2)
    sim = NPUSimulator().load_binary(assemble(p.assembly())).bind_inputs(a, a)
    sim.run()
    np.testing.assert_equal(sim.read_output(), a @ a)
    with pytest.raises(HazardError, match="deadlock"):
        sim.load_binary(change(p.encode(), "MXU.MATMUL", op="BR")).bind_inputs(a, a).run(max_steps=10)


def test_cli_roundtrip_and_replay(tmp_path):
    import json

    kernel, inputs = attention()
    kernel.binary.save(tmp_path / "a.npubin")
    np.savez(tmp_path / "in.npz", **inputs)

    def cli(mode, *args):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mininpu",
                mode,
                *(tmp_path / arg if not arg.startswith("--") else arg for arg in args),
            ],
            check=True,
        )

    cli("disasm", "a.npubin", "a.npuasm")
    cli("asm", "a.npuasm", "b.npubin")
    assert (tmp_path / "b.npubin").read_bytes() == kernel.binary
    cli("run", "b.npubin", "in.npz", "out.npz", "--trace", "events.json",
        "--no-hbm-contention", "--no-sram-bank-conflicts", "--no-vpu-pipelining",
        "--mxu-input-model=interval",
        "--vector-forwarding")
    with np.load(tmp_path / "out.npz") as outputs:
        assert outputs["Out"].item() == 6
    events = json.loads((tmp_path / "events.json").read_text())
    assert events["sramAccessModel"] == events["dmaAccessModel"] == "cycle"
    assert events["mxuInputModel"] == "interval"
    cli("run", "b.npubin", "in.npz", "out.npz", "--trace", "legacy.json", "--sram-access-model=interval")
    legacy = json.loads((tmp_path / "legacy.json").read_text())
    assert legacy["sramAccessModel"] == legacy["mxuInputModel"] == legacy["dmaAccessModel"] == "interval"
    assert events["vectorForwarding"] and not events["vpuOutOfOrder"]
    assert events["vpuPipelining"] is False
    assert events["vpuCoissued"] == events["vpuOverlap"] == 0
    assert events["contention"] == dict(hbm_contention=False, noc_contention=True,
                                        sram_bank_conflicts=False, sram_port_contention=True)
    assert len([i for i in events["issued"] if i[2] == "MXU.MATMUL"]) == 4
    assert any(e["accesses"] and e["instruction"] == "MXU.MATMUL" for e in events["events"])


def test_multicore_tickets_and_slot_hazards():
    hw = mt.NPUMatMulHWConfig(num_cores=4, fabric=mt.NPUFabricConfig())
    k = mt.compile_npu_matmul(
        32, 32, 256, hw=hw, block_m=32, block_n=32, block_k=16, split_k=4, num_stages=2, cost_model=True
    )
    a = np.ones((32, 256), np.float32)
    binary = roundtrip(k)
    sim = NPUSimulator().load_binary(binary).bind_inputs(A=a, B=a.T)
    stats = sim.run(trace=True)
    np.testing.assert_equal(sim.read_output(), 256)
    # HBM service alone misses the dependency chain through reduction and store.
    hbm = [e for e in stats.timeline if e.resource == "HBM"]
    assert stats.total_cycles > sum(e.duration for e in hbm) == k.estimated_cost.hbm_service_cycles
    assert stats.hbm_wait_cycles == sum(e.start_cycle - e.issue_cycle for e in hbm) > 0
    interval = sim.run(simulation=INTERVAL)
    assert interval.total_cycles == k.estimated_cost.total_cycles
    assert stats.hbm_bytes_read == k.estimated_cost.hbm_bytes_read == 65536
    assert stats.noc_bytes == k.estimated_cost.noc_bytes == 81920
    assert interval.hbm_wait_cycles == k.estimated_cost.hbm_wait_cycles
    assert stats.reduction_bytes == 3 * 32 * 32 * 4
    assert {e.core for e in stats.timeline if e.instruction == "MXU.MMA" and e.resource == "MXU"} == set(range(4))
    corrupted = change(binary, "REDUCE.ADD.F32", op="NOP")
    sim.load_binary(corrupted).bind_inputs(A=a, B=a.T).run()
    np.testing.assert_equal(sim.read_output(), 192)

    k = mt.compile_npu_matmul(96, 32, 32, block_m=32, block_n=32, block_k=16, output_stages=2)
    a = np.ones((96, 32), np.float32)
    with pytest.raises(HazardError, match="Output slot"):
        sim.load_binary(change(k.binary, "WAIT_OUTPUT", op="NOP")).bind_inputs(A=a, B=a[:32]).run()


def test_long_online_softmax():
    rng = np.random.default_rng(7)
    shapes = []
    for n in (128, 8192):
        q, k, v = [rng.standard_normal((m, 32), dtype=np.float32) for m in (1, n, n)]
        out = np.empty_like(q)
        scale = 1 / 32**0.5
        kernel = flash_attention_tiled[1](q, k, v, out, 1, n, 32, BM=16, BN=16, SCALE=scale)
        logits = (q @ k.T) * scale
        p = np.exp(logits - logits.max())
        np.testing.assert_allclose(out, (p / p.sum()) @ v, rtol=1e-4, atol=1e-4)
        shapes.append((len(Program.decode(kernel.binary).code), kernel.total_vmem_bytes))
    assert shapes[0] == shapes[1]


def test_row_grid_and_vliw_barrier():
    @mt.jit
    def rows(x, out):
        mt.store(out, mt.mean(mt.load(x), axis=1))

    x = np.arange(32, dtype=np.float32).reshape(4, 8)
    image = roundtrip(rows.compile(x, np.empty(4, np.float32)))
    sim = NPUSimulator().load_binary(image).bind_inputs(x=x)
    sim.run()
    np.testing.assert_allclose(sim.read_output(), x.mean(axis=1))
    bad = change(image, "SYNC.BARRIER", op="NOP")
    with pytest.raises(HazardError, match="barrier"):
        sim.load_binary(bad).bind_inputs(x=x).run()


def test_integer_mask_in_explicit_tile():
    @mt.jit
    def masked(x, out):
        tile = mt.load_tile(x, (0, 0), (2, 4))
        valid = (mt.arange(0, 4) + 1) < 3
        mt.store_tile(out, (0, 0), mt.where(valid, tile, -1.0))

    x = np.arange(8, dtype=np.float32).reshape(2, 4)
    out = np.empty_like(x)
    masked[1](x, out)
    np.testing.assert_equal(out, [[0, 1, -1, -1], [4, 5, -1, -1]])


def test_simultaneous_loop_yield():
    @mt.jit
    def rotate(x, y, dst, other):
        a = mt.load_tile(x, (0, 0), (2, 4))
        b = mt.load_tile(y, (0, 0), (2, 4))
        for j in range(3):
            saved = a
            a = b
            b = saved
        mt.store_tile(dst, (0, 0), a)
        mt.store_tile(other, (0, 0), b)

    x = np.arange(8, dtype=np.float32).reshape(2, 4)
    a, b = np.empty_like(x), np.empty_like(x)
    rotate[1](x, -x, a, b)
    np.testing.assert_equal(a, -x)
    np.testing.assert_equal(b, x)


def test_replay_retimes_the_same_binary_with_hardware_override():
    # Neither the original MLIR scores nor the original HW settings may
    # override the commands actually issued by the C++ interpreter.
    opts = dict(block_m=32, block_n=32, block_k=16, num_stages=2, swizzle=True,
                cost_model=True, split_k=1)
    k = mt.compile_npu_matmul(32, 32, 64, **opts)
    slow = replace(k.hw, dma_bytes_per_cycle=8, dma_queue_depth=1)
    expected = mt.compile_npu_matmul(32, 32, 64, hw=slow, **opts).estimated_cost
    a = np.ones((32, 64), "f")
    sim = NPUSimulator(slow).load_binary(k.binary).bind_inputs(A=a, B=a.T)
    actual = sim.run(trace=True, simulation=INTERVAL)
    assert actual.total_cycles == expected.total_cycles > k.estimated_cost.total_cycles
    assert actual.dma_queue_stall_cycles == expected.dma_queue_stall_cycles > 0
    np.testing.assert_array_equal(sim.read_output(), 64)
    altered = change(k.binary, "MXU.MMA", op="NOP")
    replay = sim.load_binary(altered).bind_inputs(A=a, B=a.T).run(simulation=INTERVAL)
    assert replay.mxu_compute_cycles == actual.mxu_compute_cycles - 64
    np.testing.assert_array_equal(sim.read_output(), 48)
