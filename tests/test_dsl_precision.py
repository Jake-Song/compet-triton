"""DMA widths, conversions, exact integer indices, and mixed-precision matmuls."""

import numpy as np
import pytest

import minitriton as mt
from mininpu import NPUSimulator


@mt.jit
def mixed_gemm(a, b, out):
    mt.store(out, mt.dot(a, b))


@mt.jit
def cast_through(x, out, DT: mt.constexpr):
    v = mt.load(x)
    rounded = mt.cast(v, DT)
    mt.store(out, rounded.to(mt.float32))


def test_half_rounding_subnormals_and_overflow():
    x = np.array([0., -0., 1.00048828125, 1.00146484375, 2.0**-24,
                  2.0**-25, 3 * 2.0**-25, -1.0e-6, 65504., 65520., np.nan, np.inf], np.float32)
    out = np.empty_like(x)
    kernel = cast_through[1](x, out, mt.float16)
    with np.errstate(over="ignore"):
        ref = x.astype(np.float16).astype(np.float32)
    np.testing.assert_array_equal(out, ref)
    np.testing.assert_array_equal(np.signbit(out), np.signbit(ref))
    assert "CAST" in kernel.npuasm
    assert "f16" in kernel.ttir


def test_half_input_fp32_accumulation_and_bytes():
    a = np.array([[4096, 1, -4096], [2048, 1, -2048]], np.float16)
    b = np.ones((3, 5), np.float16)
    out = np.empty((2, 5), np.float32)
    kernel = mixed_gemm[1](a, b, out)
    np.testing.assert_array_equal(out, np.ones_like(out))
    stats = kernel.last_sim_stats
    assert stats.hbm_bytes_read == a.nbytes + b.nbytes
    assert stats.hbm_bytes_written == out.nbytes
    assert stats.executed_macs == 2 * 3 * 5
    assert "MXU.MATMUL" in kernel.npuasm
    with pytest.raises(TypeError, match="float16"):
        kernel.launch(1, [a.astype(np.float32), b, out])


def test_bfloat16_binding_roundtrip():
    torch = pytest.importorskip("torch")
    torch.manual_seed(31)
    a = torch.randn((5, 17)).to(torch.bfloat16)
    b = torch.randn((17, 5)).to(torch.bfloat16)
    out = torch.empty((5, 5), dtype=torch.float32)
    kernel = mixed_gemm[1](a, b, out)
    torch.testing.assert_close(out, a.float() @ b.float())
    assert kernel.last_sim_stats.hbm_bytes_read == 2 * (a.numel() + b.numel())
    x = torch.randn((8, 11))
    y = torch.empty_like(x)
    cast_through[1](x, y, mt.bfloat16)
    torch.testing.assert_close(y, x.bfloat16().float(), atol=0, rtol=0)
    dst = torch.empty((5, 5), dtype=torch.bfloat16)
    k = mixed_gemm[1](a, b, dst)
    torch.testing.assert_close(dst, out.bfloat16(), atol=0, rtol=0)
    assert k.last_sim_stats.hbm_bytes_written == 2 * dst.numel()


def test_low_precision_explicit_tiles():
    @mt.jit
    def kernel(x, y, out):
        a = mt.load_tile(x, (0, 0), (4, 8))
        b = mt.load_tile(y, (0, 0), (8, 4))
        acc = mt.zeros((4, 4), dtype=mt.float32)
        acc += mt.dot(a, b)
        mt.store_tile(out, (0, 0), acc)

    x = np.arange(21, dtype=np.float16).reshape(3, 7)
    y = np.full((7, 3), .0625, dtype=np.float16)
    out = np.empty((3, 3), np.float16)
    kernel = kernel[1](x, y, out)
    np.testing.assert_array_equal(out, (x.astype(np.float32) @ y.astype(np.float32)).astype(np.float16))
    stats = kernel.last_sim_stats
    assert stats.hbm_bytes_read == x.nbytes + y.nbytes
    assert stats.hbm_bytes_written == out.nbytes


def test_int_conversion_and_bitcast():
    @mt.jit
    def kernel(x, i, b, y):
        a = mt.load(x)
        mt.store(i, mt.cast(a, mt.int32))
        bits = mt.bitcast(a, mt.int32)
        mt.store(b, bits)
        mt.store(y, mt.bitcast(bits, mt.float32))

    x = np.array([-2.75, 2.75, 0., -0., 13.25], np.float32)
    i = np.empty_like(x, dtype=np.int32)
    b = np.empty_like(i)
    y = np.empty_like(x)
    k = kernel[1](x, i, b, y)
    np.testing.assert_array_equal(i, x.astype(np.int32))
    np.testing.assert_array_equal(b, x.view(np.int32))
    np.testing.assert_array_equal(y, x)
    sim = NPUSimulator().load_binary(k.binary).bind_inputs(x=x)
    sim.run()
    np.testing.assert_array_equal(sim.read_output("b"), x.view(np.int32))


def test_masked_fp16_vector():
    @mt.jit
    def kernel(x, y, n):
        i = mt.program_id(0) * 8 + mt.arange(0, 8)
        a = mt.load(x+i, mask=i<n, other=0.0).to(mt.float32)
        mt.store(y+i, a * 0.25 + 1.0, mask=i<n)

    x = np.linspace(-3, 3, 13, dtype=np.float16)
    y = np.zeros_like(x)
    k = kernel[2](x, y, len(x))
    np.testing.assert_array_equal(y, (x.astype(np.float32)*0.25+1).astype(np.float16))
    assert k.last_sim_stats.hbm_bytes_written == x.nbytes


def test_int64_registers_and_full_preserve_low_bits():
    @mt.jit
    def kernel(x, out, constants):
        i = mt.program_id()
        mt.store(out + i, mt.load(x + i) + 1)
        mt.store(constants + mt.arange(0, 4), mt.full((4,), 9007199254740993, dtype=mt.int64))

    x = np.array([2**53 + 1, -2**60 + 13, 2**61], dtype=np.int64)
    out = np.zeros_like(x)
    constants = np.empty(4, np.int64)
    kernel[3](x, out, constants)
    np.testing.assert_equal(out, x+1)
    np.testing.assert_equal(constants, 2**53 + 1)


def test_fp16_reduction_retains_fp32_partial_and_replay_storage_dtype():
    @mt.jit
    def kernel(x, out, copied):
        v = mt.load(x)
        mt.store(out, mt.sum(v))
        mt.store(copied, v)

    x = np.array([[4096., 1.], [65504., 65504.]], np.float16)
    out = np.zeros(2, np.float32)
    k = kernel[1](x, out, np.empty_like(x))
    np.testing.assert_equal(out, x.sum(-1, dtype=np.float32))
    sim = NPUSimulator().load_binary(k.binary).bind_inputs(x=x)
    sim.run()
    assert sim.read_output("copied").dtype == np.float16
    np.testing.assert_equal(sim.read_output("copied"), x)


def test_scalar_and_tensor_casts_with_mixed_arithmetic():
    @mt.jit
    def kernel(x, out, bits, converted):
        i = mt.program_id()
        a = mt.load(x + i)
        mt.store(bits + i, mt.bitcast(a, mt.int32))
        mt.store(converted + i, mt.cast(a, mt.int32))
        j = i * 4 + mt.arange(0, 4)
        mt.store(out + j, j * 0.25 + a)

    x = np.array([1.25, -2.75, -0.0], np.float32)
    out = np.empty((12,), np.float32)
    bits = np.empty_like(x, np.int32)
    converted = np.empty_like(bits)
    kernel[3](x, out, bits, converted)
    np.testing.assert_equal(out, np.repeat(x, 4) + np.arange(12)*.25)
    np.testing.assert_equal(bits, x.view(np.int32))
    np.testing.assert_equal(converted, x.astype(np.int32))
