"""Fixed bit patterns distinguish rounding points even when allclose succeeds."""

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

import minitriton as mt
from mininpu import (
    BitMismatch,
    NPUSimulator,
    PEUpdate,
    Program,
    assert_bit_exact,
    reference,
)
from mininpu import _ieee as fp


def f32(*words):
    return np.array(words, dtype=np.uint32).view(np.float32)


@mt.jit
def bmm(a, b, out):
    mt.store(out, mt.bmm(a, b))


@mt.jit
def fused(a, b, c, out, n, BLOCK: mt.constexpr):
    i = mt.program_id(0) * BLOCK + mt.arange(0, BLOCK)
    x = mt.load(a + i, mask=i < n)
    y = mt.load(b + i, mask=i < n)
    z = mt.load(c + i, mask=i < n)
    mt.store(out + i, mt.fma(x, y, z), mask=i < n)


@mt.jit
def convert(x, out, DT: mt.constexpr):
    mt.store(out, mt.cast(mt.load(x), DT).to(mt.float32))


def test_comparison_detects_one_bit_signed_zero_and_payload():
    a = f32(0, 0x7FC00011, 0x3F800000, 0x7F800000).reshape(2, 2)
    b = a.copy()
    assert_bit_exact(a.T, b.T)
    b[1, 0] = f32(0x3F800001)[0]
    with pytest.raises(BitMismatch, match="expected 0x3f800000, got 0x3f800001") as error:
        assert_bit_exact(b.T, a.T)
    assert error.value.index == (0, 1)
    with pytest.raises(BitMismatch, match="0x80000000"):
        assert_bit_exact(np.float32(-0.0), np.float32(0.0))
    with pytest.raises(BitMismatch, match="0x7fc00011"):
        assert_bit_exact(f32(0x7FC00012), f32(0x7FC00011))
    with pytest.raises(AssertionError, match="float32"):
        assert_bit_exact(a.astype(np.float16), a)
    with pytest.raises(AssertionError, match="expected"):
        assert_bit_exact(a.ravel(), a)


def test_signaling_nan_numeric_transfer_vs_raw_bitcast():
    @mt.jit
    def kernel(x, raw, negated, restored):
        a = mt.load(x)
        b = mt.bitcast(mt.load(raw), mt.float32)
        mt.store(negated, -a)
        mt.store(restored, mt.bitcast(b, mt.int32))

    x = f32(0x7F800101, 0xFFC00011, 0xFF800011, 0x80000000)
    raw = x.view(np.int32).copy()
    negated, restored = np.empty_like(x), np.empty_like(raw)
    kernel[1](x, raw, negated, restored, check_bits=True)
    assert_bit_exact(negated, f32(0xFFC00101, 0x7FC00011, 0x7FC00011, 0))
    assert_bit_exact(restored, raw)


def test_exact_fma_cancellation_and_double_rounding():
    # 1.5*(1+2^-23) is a midpoint. Even binary64 loses the final -2^-149.
    a = f32(0x3F800001, 0x3F800001, 0x7F7FFFFF, 1, 3)
    b = f32(0x3F7FFFFE, 0x3FC00000, 0x40000000, 0x3F000000, 0x3F000000)
    c = f32(0xBF800000, 0x80000001, 0xFF7FFFFF, 0, 0)
    expected = f32(0xA8800000, 0x3FC00001, 0x7F7FFFFF, 0, 2)
    assert_bit_exact(reference.fma(a, b, c), expected)
    out = np.empty_like(a)
    k = fused[1](a, b, c, out, len(a), BLOCK=8, check_bits=True)
    assert "VPU.VFMA.F32" in k.npuasm
    assert_bit_exact(out, expected)


def test_exact_special_values_and_gradual_underflow():
    assert fp.add(0x3F800000, 0x33800000) == 0x3F800000
    assert fp.add(0x3F800001, 0x33800000) == 0x3F800002
    assert fp.add(0x00800000, 0x807FFFFF) == 1
    assert fp.add(0x80000000, 0x80000000) == 0x80000000
    assert fp.mul(0x80000001, 0x3F000000) == 0x80000000
    assert fp.mul(0x7F7FFFFF, 0x40000000) == fp.INF
    assert fp.fma(0, fp.INF, fp.ONE) == fp.NAN
    assert fp.fma(fp.INF, fp.ONE, fp.INF | fp.SIGN) == fp.NAN
    assert fp.fma(fp.SIGN, fp.ONE, fp.SIGN) == fp.SIGN
    assert fp.div(fp.ONE, 0x40400000) == 0x3EAAAAAB
    assert fp.div(fp.ONE, fp.SIGN) == fp.SIGN | fp.INF
    assert fp.div(0, 0) == fp.NAN


@pytest.mark.parametrize("fmt,dt", [("f16", mt.float16), ("bf16", mt.bfloat16)])
def test_conversion_ties_overflow_and_signed_zero(fmt, dt):
    x = f32(
        0x3F808000,
        0x3F818000,
        0x3F801000,
        0x3F803000,
        0x80000000,
        0x33000000,
        0x33C00000,
        0x00008000,
        0x00018000,
        0x7F7FFFFF,
        0x7FC00000,
    )
    expected = reference.cast(x, fmt)
    if fmt == "f16":
        assert expected.view(np.uint16)[[2, 3, 4, 5, 6, 9, 10]].tolist() == [
            0x3C00,
            0x3C02,
            0x8000,
            0,
            2,
            0x7C00,
            0x7E00,
        ]
    else:
        assert expected.view(np.uint32)[[0, 1, 4, 7, 8, 9, 10]].tolist() == [
            0x3F800000,
            0x3F820000,
            0x80000000,
            0,
            0x00020000,
            0x7F800000,
            0x7FC00000,
        ]
    out = np.empty_like(x)
    convert[1](x, out, dt, check_bits=True)
    assert_bit_exact(out, expected.astype(np.float32))


@pytest.mark.parametrize("flow", ["throughput", "output_stationary", "weight_stationary"])
@pytest.mark.parametrize("mac,word", [("fma", 0xA8800000), ("mul_add", 0)])
def test_pe_rounding_point_independent_of_dataflow(flow, mac, word):
    a = f32(0xBF800000, 0x3F800001).reshape(1, 1, 2)
    b = f32(0x3F800000, 0x3F7FFFFE).reshape(1, 2, 1)
    hw = mt.NPUMatMulHWConfig(pe_dataflow=flow, pe_mac=mac, mxu_dim=1)
    for bk, bits in [(2, word), (1, 0)]:
        out = np.full((1, 1, 1), np.nan, "f")
        k = bmm[1](a, b, out, npu_config=hw, tile=(1, 1, bk), check_bits=True)
        assert_bit_exact(out, f32(bits).reshape(out.shape))
        assert_bit_exact(out, reference.matmul(a, b, block_k=bk, pe_mac=mac))
        assert Program.decode(k.binary).header["hw"].get("pe_mac", "mul_add") == mac


def test_signed_zero_on_fused_underflow_with_and_without_tile_accumulation():
    a = f32(0x80000001).reshape(1, 1, 1)
    b = np.full_like(a, 0.25)
    hw = mt.NPUMatMulHWConfig(pe_mac="fma")
    for bk, sign in [(None, fp.SIGN), (1, 0)]:
        out = np.empty_like(a)
        options = {} if bk is None else {"tile": (1, 1, bk)}
        bmm[1](a, b, out, npu_config=hw, check_bits=True, **options)
        assert_bit_exact(out, f32(sign).reshape(out.shape))
        assert_bit_exact(out, reference.matmul(a, b, block_k=bk, pe_mac="fma"))


@pytest.mark.parametrize("fmt", ["f16", "bf16"])
def test_every_narrow_encoding(fmt):
    raw = np.arange(65536, dtype=np.uint16)
    wide = np.array([fp.widen(int(w), fmt) for w in raw], np.uint32)
    expected = (
        raw.astype(np.uint32) << 16
        if fmt == "bf16"
        else raw.view(np.float16).astype(np.float32).view(np.uint32)
    )
    assert_bit_exact(wide, expected)
    canonical = 0x7FC0 if fmt == "bf16" else 0x7E00
    back = np.array([fp.narrow(int(w), fmt) for w in wide], np.uint16)
    assert_bit_exact(back, np.where((wide & fp.MAG) > fp.INF, np.uint16(canonical), raw))


def test_order_is_taken_from_the_binary_without_touching_outputs():
    a = np.array([[[-(2**24), 0, 2**24, 1]]], "f")
    b = np.ones((1, 4, 1), "f")
    for bk, expected in [(4, 1), (2, 0)]:
        dst = np.zeros((1, 1, 1), "f")
        k = bmm[1](a, b, dst, tile=(1, 1, bk))
        dst.fill(-7)
        sim = NPUSimulator().load_binary(k.binary).bind_inputs(a, b, dst)
        ref = sim.reference()["out"]
        assert ref.item() == expected and dst.item() == -7
        stats = sim.run(check_bits=True)
        assert not stats.timeline
        assert_bit_exact(dst, ref)
        assert sim.run() == stats


@pytest.mark.parametrize("tail", ["pad", "shrink"])
@pytest.mark.parametrize("mac", ["mul_add", "fma"])
def test_split_k_and_epilogue_with_physical_layout(tail, mac):
    rng = np.random.default_rng(17)
    a, b, bias = [rng.standard_normal(shape, dtype="f") for shape in ((7, 33), (33, 9), 9)]
    hw = mt.NPUMatMulHWConfig(
        num_cores=4,
        mxu_dim=3,
        pe_dataflow="weight_stationary",
        pe_mac=mac,
    )
    k = mt.compile_npu_matmul(
        7,
        9,
        33,
        hw=hw,
        block_m=4,
        block_n=8,
        block_k=8,
        split_k=2,
        swizzle=True,
        tail_policy=tail,
        output_stages=2,
        weight_packing=tail == "shrink",
        epilogue=mt.MatMulEpilogue("column", "relu"),
    )
    ref = reference.matmul(a, b, block_k=8, split_k=2, pe_mac=mac, bias=bias, activation="relu")
    out = np.empty_like(ref)
    updates = []
    stats = k.run(a, b, out, bias=bias, trace=True, check_bits=True, on_pe_update=updates.append)
    assert_bit_exact(out, ref)
    assert len([u for u in updates if not u.preload]) == stats.executed_macs
    assert k.run(a, b, out, bias=bias, trace=True) == stats
    assert "REDUCE.ADD.F32" in k.npuasm


def test_partition_order_not_flat_dot():
    a = np.array([[-(2**24), 0, 2**24, 1]], np.float32)
    b = np.ones((4, 1), np.float32)
    assert reference.matmul(a, b, block_k=1, split_k=1).item() == 1
    assert reference.matmul(a, b, block_k=1, split_k=2).item() == 0


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_broadcast_batch_mixed_precision(dtype):
    @mt.jit
    def broadcast(a, b, out):
        mt.store(out, mt.load(a) @ mt.load(b))

    rng = np.random.default_rng(222)
    a, b = [rng.standard_normal(shape).astype(dtype) for shape in ((2, 1, 3, 7), (1, 3, 7, 4))]
    out = np.empty((2, 3, 3, 4), dtype)
    k = broadcast[1](a, b, out, check_bits=True)
    ref = reference.matmul(a, b, out_dtype="f16" if dtype == np.float16 else "f32")
    assert_bit_exact(out, ref)
    assert_bit_exact(NPUSimulator().load_binary(k.binary).bind_inputs(a, b).reference()["out"], ref)


def test_bfloat16_input_and_storage():
    torch = pytest.importorskip("torch")
    a = torch.arange(21).reshape(1, 3, 7).div(7).bfloat16()
    b = torch.arange(14).reshape(1, 7, 2).div(13).bfloat16()
    out = torch.empty((1, 3, 2), dtype=torch.bfloat16)
    bmm[1](a, b, out, tile=(2, 2, 3), check_bits=True)
    assert_bit_exact(out, reference.matmul(a, b, block_k=3, out_dtype="bf16"))


def test_intermediate_and_final_faults_are_detected_before_copyout(monkeypatch):
    from mininpu import _native

    a = np.ones((1, 2, 3), "f")
    b = np.ones((1, 3, 2), "f")
    output = np.full((1, 2, 2), -99, "f")
    k = bmm.compile(a, b, output)
    sim = NPUSimulator().load_binary(k.binary).bind_inputs(a, b, output)
    run = _native.run

    def bad_mxu(*args):
        def corrupt(core, pc, values):
            values.view(np.uint32)[2] ^= np.uint32(1)
            args[-1](core, pc, values)

        return run(*args[:-1], corrupt)

    monkeypatch.setattr(_native, "run", bad_mxu)
    with pytest.raises(BitMismatch, match=r"PC \d+ MXU.BATCH core 0.*0x40400000.*0x40400001") as err:
        sim.run(check_bits=True)
    assert err.value.index == (1, 0)
    np.testing.assert_array_equal(output, -99)

    def bad_store(*args):
        result = run(*args)
        args[3]["out"].view(np.uint32)[0, 1, 0] ^= np.uint32(1)
        return result

    monkeypatch.setattr(_native, "run", bad_store)
    with pytest.raises(BitMismatch, match="HBM out"):
        sim.run(check_bits=True)
    np.testing.assert_array_equal(output, -99)

    monkeypatch.setattr(_native, "run", lambda *a: pytest.fail("native code used by reference"))
    assert_bit_exact(sim.reference()["out"], np.full_like(output, 3.0))


def test_reference_follows_edited_opcode_not_kernel_metadata():
    a = np.full((1, 1, 2), 2, "f")
    b = np.ones((1, 2, 1), "f")
    k = bmm[1](a, b, np.empty((1, 1, 1), "f"), tile=(1, 1, 1))
    p = Program.decode(k.binary)
    pc = next(j for j, i in enumerate(p.code) if i.op == "VPU.VADD.F32")
    p.code[pc] = replace(p.code[pc], op="VPU.VSUB.F32")
    sim = NPUSimulator().load_binary(p.encode()).bind_inputs(a, b)
    assert sim.reference()["out"].item() == -4
    sim.run(check_bits=True)
    with pytest.raises(BitMismatch):
        assert_bit_exact(sim.read_output(), reference.matmul(a, b, block_k=1))


def test_unsupported_op_does_not_fall_back_to_tolerance():
    @mt.jit
    def kernel(a, out):
        mt.store(out, mt.exp(mt.load(a)))

    x = np.zeros(2, "f")
    out = np.full_like(x, -1.0)
    with pytest.raises(NotImplementedError, match=r"PC \d+ VPU.VEXP.F32"):
        kernel[1](x, out, check_bits=True)
    np.testing.assert_array_equal(out, -1.0)
    kernel[1](x, out)
    np.testing.assert_array_equal(out, 1.0)


def test_checked_cli(tmp_path):
    a = np.ones((1, 2, 3), "f")
    b = np.ones((1, 3, 2), "f")
    k = bmm.compile(a, b, np.empty((1, 2, 2), "f"))
    image, inputs, outputs = (tmp_path / n for n in ("matrix.bin", "in.npz", "out.npz"))
    k.binary.save(image)
    np.savez(inputs, a=a, b=b)
    executed = subprocess.run(
        [sys.executable, "-m", "mininpu", "run", image, inputs, outputs, "--check-bits"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Bit-exact verification passed" in executed.stdout
    with np.load(outputs) as result:
        assert_bit_exact(result["out"], reference.matmul(a, b))


def test_bfloat16_output_preserves_dma_nan_bits():
    torch = pytest.importorskip("torch")

    @mt.jit
    def store(x, out):
        mt.store(out, mt.cast(mt.load(x), mt.bfloat16))

    x = f32(0x7FC12345, 0xFFC12345, 0xFF800000, 0x80000000, 0x3F808000)
    dst = torch.empty(len(x), dtype=torch.bfloat16)
    store[1](x, dst, check_bits=True)
    assert dst.view(torch.int16).numpy().view(np.uint16).tolist() == [
        0x7FC0,
        0x7FC0,
        0xFF80,
        0x8000,
        0x3F80,
    ]
    assert_bit_exact(dst, reference.cast(x, "bf16"))


def test_square_root_and_ordered_reduction():
    @mt.jit
    def kernel(x, out, sums):
        a = mt.load(x)
        mt.store(out, mt.sqrt(a))
        mt.store(sums, mt.sum(a, axis=1))

    x = np.array([[2**24, 1, 1, 1], [2, 4, 2**-148, 0]], np.float32)
    out, sums = np.empty_like(x), np.empty(2, np.float32)
    kernel[1](x, out, sums, check_bits=True)
    assert_bit_exact(out, np.sqrt(x))
    assert_bit_exact(sums, np.array([2**24, 6], np.float32))


def test_vpu_rounding_remainder_and_special_values():
    @mt.jit
    def kernel(x, low, high, nearest, trunc, rem):
        v = mt.load(x)
        mt.store(low, mt.floor(v))
        mt.store(high, mt.ceil(v))
        mt.store(nearest, mt.round(v))
        mt.store(trunc, mt.trunc(v))
        mt.store(rem, mt.fmod(v, 2.0))

    x = np.array([-2.5, -1.5, -0.5, -0.0, 0.5, 1.5, 2.5, np.inf], np.float32)
    out = [np.empty_like(x) for _ in range(5)]
    kernel[1](x, *out, check_bits=True)
    assert_bit_exact(out[2], np.array([-2.0, -2.0, -0.0, -0.0, 0.0, 2.0, 2.0, np.inf], np.float32))
    assert_bit_exact(out[4], np.array([-0.5, -1.5, -0.5, -0.0, 0.5, 1.5, 0.5, np.nan], np.float32))


def test_stable_topk_retains_signed_zeros_nan_payloads_and_indices():
    @mt.jit
    def kernel(x, out, indices, scan):
        top, idx = mt.topk(mt.load(x), 4, largest=True)
        mt.store(out, top)
        mt.store(indices, idx)
        mt.store(scan, mt.cumsum(idx))

    x = f32(0x80000000, 0, 0x7FC00123, 0xBF800000, 0x7FC00055)
    out = np.empty(4, np.float32)
    idx, scan = np.empty(4, np.int32), np.empty(4, np.int32)
    kernel[1](x, out, idx, scan, check_bits=True)
    assert_bit_exact(out, x[[2, 4, 0, 1]])
    assert_bit_exact(idx, np.array([2, 4, 0, 1], np.int32))
    assert_bit_exact(scan, np.array([2, 6, 6, 7], np.int32))


def test_bad_pe_step_is_located_even_if_final_result_is_correct(monkeypatch):
    from mininpu import _native

    a = np.ones((1, 1, 3), np.float32)
    b = np.ones((1, 3, 1), np.float32)
    hw = mt.NPUMatMulHWConfig(pe_dataflow="weight_stationary", mxu_dim=1)
    k = bmm[1](a, b, np.empty((1, 1, 1), "f"), npu_config=hw)
    run = _native.run

    def corrupt_step(*args):
        def emit(*fields):
            update = PEUpdate(*fields)
            if not update.preload and update.k == 1:
                bad = np.nextafter(np.float32(update.partial_out), np.float32(3))
                update = update._replace(partial_out=bad)
            args[-2](*update)

        return run(*args[:-2], emit, args[-1])

    monkeypatch.setattr(_native, "run", corrupt_step)
    sim = NPUSimulator().load_binary(k.binary).bind_inputs(a, b)
    with pytest.raises(BitMismatch, match=r"MXU.BATCH.*partial_out K=1.*0x40000001"):
        sim.run(check_bits=True)


def test_linked_reference_and_checked_graph():
    torch = pytest.importorskip("torch")

    class Net(torch.nn.Module):
        def forward(self, x, w, bias, v):
            return torch.relu(x @ w + bias) @ v

    args = tuple(
        torch.arange(n * m, dtype=torch.float32).reshape(n, m) / 7
        for n, m in [(5, 9), (9, 7), (1, 7), (7, 3)]
    )
    args = (*args[:2], args[2].reshape(-1), args[3])
    program = mt.compile_torch(Net(), *args, tile=(4, 4, 4))
    out = program(*args, check_bits=True)
    sim = NPUSimulator().load_binary(program.binary).bind_inputs(*args)
    expected = sim.reference()
    assert len(sim.h["entries"]) == 2
    assert_bit_exact(out, expected[sim.h["outputs"][0]])


def test_invalid_policy_and_options():
    with pytest.raises(ValueError, match="pe_mac"):
        mt.NPUMatMulHWConfig(pe_mac="auto")
    with pytest.raises(ValueError, match="check_bits"):
        NPUSimulator().run(check_bits=1)
    a = np.ones((1, 1), "f")
    for option in ({"block_k": 0}, {"split_k": 2}, {"pe_mac": "unknown"}):
        with pytest.raises(ValueError):
            reference.matmul(a, a, **option)
