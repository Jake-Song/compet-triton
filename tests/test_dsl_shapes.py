"""Shape transforms lower to typed VMEM operations in the standalone ISA."""

import numpy as np
import pytest

import minitriton as mt
from mininpu import NPUSimulator, assemble, disassemble


def test_nd_view_permutation_and_slicing():
    @mt.jit
    def kernel(x, out, other, z):
        a = mt.load(x)
        b = mt.reshape(a, (2, -1, 4))
        c = mt.permute(b, (2, 0, 1))
        mt.store(out, c[::-1, None, ..., 1:])
        mt.store(other, mt.slice(b, (1, 0, 3), (1, 2, 2), (1, 2, -2)))
        mt.store(z, mt.flatten(c, 1, 2).view(2, 12))

    x = np.arange(24, dtype=np.float32)
    y = x.reshape(2, 3, 4)
    t = y.transpose(2, 0, 1)
    out = np.empty((4, 1, 2, 2), np.float32)
    other = np.empty((1, 2, 2), np.float32)
    z = np.empty((2, 12), np.float32)
    k = kernel[1](x, out, other, z, trace=True)
    np.testing.assert_array_equal(out, t[::-1, None, ..., 1:])
    np.testing.assert_array_equal(other, y[1:2, ::2, 3::-2])
    np.testing.assert_array_equal(z, t.reshape(2, 12))
    assert "REINDEX" in k.npuasm and "RESHAPE" in k.npuasm
    sim = NPUSimulator().load_binary(assemble(disassemble(k.binary))).bind_inputs(x=x)
    sim.run()
    np.testing.assert_array_equal(sim.read_output("out"), out)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32])
def test_stack_split_cat_repeat(dtype):
    @mt.jit
    def kernel(x, y, pair, out, alt):
        a = mt.load(x)
        b = mt.load(y)
        joined = mt.join(a, b)
        u, v = mt.split(joined)
        mt.store(pair, mt.interleave(u, v))
        ab = mt.cat([a, b], axis=1)
        l, r = mt.split(ab, (3, 5), axis=-1)
        mt.store(out, mt.cat((r, l), axis=-1))
        t = mt.stack([v, u], axis=0)
        mt.store(alt, mt.repeat(mt.flip(t, 2), (1, 2, 1)))

    x = np.arange(8, dtype=dtype).reshape((2, 4))
    if dtype == np.int64:
        x += 2**40
    y = x + 9
    joined = np.stack((x, y), axis=-1)
    ab = np.concatenate((x, y), axis=1)
    pair, out, alt = np.empty_like(ab), np.empty_like(ab), np.empty((2, 4, 4), dtype)
    kernel[1](x, y, pair, out, alt)
    np.testing.assert_array_equal(pair, joined.reshape(2, 8))
    np.testing.assert_array_equal(out, np.concatenate((ab[:, 3:], ab[:, :3]), 1))
    np.testing.assert_array_equal(alt, np.tile(np.stack((y, x), axis=0)[:, :, ::-1], (1, 2, 1)))


def test_implicit_and_explicit_broadcast():
    @mt.jit
    def kernel(x, y, out, aux):
        a = mt.expand_dims(mt.load(x), 1)
        b = mt.unsqueeze(mt.load(y), 0)
        u, v = mt.broadcast(a, b)
        mt.store(out, u + v)
        mt.store(aux, mt.broadcast_to(mt.squeeze(a, axis=1)[:, None, :], (2, 5, 4)))

    x = np.arange(8, dtype=np.float32).reshape((2, 4))
    y = np.arange(3, dtype=np.float32).reshape((3, 1))
    out = np.empty((2, 3, 4), np.float32)
    aux = np.empty((2, 5, 4), np.float32)
    kernel[1](x, y, out, aux)
    np.testing.assert_array_equal(out, x[:, None] + y[None, :])
    np.testing.assert_array_equal(aux, np.broadcast_to(x[:, None], aux.shape))


def test_vector_offsets_2d_with_composed_masks():
    @mt.jit
    def kernel(x, out, m, n):
        rows = mt.program_id(0) * 4 + mt.arange(0, 4)[:, None]
        cols = mt.arange(0, 8)[None, :]
        offset = rows*n + cols
        mask = (rows < m) & ~(cols >= n)
        values = mt.load(x + offset, mask=mask)
        mt.store(out + offset, mt.where((values > 8.0) | (values < 3.0), -1.0, values), mask=mask)

    x = np.arange(35, dtype=np.float32)
    out = np.zeros_like(x)
    kernel[2](x, out, 7, 5)
    np.testing.assert_array_equal(out, np.where((x > 8) | (x < 3), -1, x))


def test_shape_errors_at_compile_time():
    @mt.jit
    def invalid(x, y, MODE: mt.constexpr):
        a = mt.load(x)
        if MODE == 0:
            b = mt.reshape(a, (3, -1))
        if MODE == 1:
            b = mt.permute(a, (0, 0))
        if MODE == 2:
            b = a[:, 7]
        if MODE == 3:
            b = mt.broadcast_to(a, (5, 5))
        mt.store(y, b)

    x = np.zeros((2, 4), np.float32)
    for mode in range(4):
        with pytest.raises((IndexError, ValueError)):
            invalid.compile(x, x, mode)
