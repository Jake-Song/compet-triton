"""The same elementary operations run on VLIW bundles and typed tiles."""

import math

import numpy as np
import pytest

import minitriton as mt


@mt.jit
def elementary(x, out, n, OP: mt.constexpr, TILE: mt.constexpr):
    if TILE:
        a = mt.reshape(mt.load(x), (4, 8))
    else:
        i = mt.program_id(0)*8 + mt.arange(0, 8)
        a = mt.load(x+i, mask=i<n, other=1.0)
    if OP == 0:
        y = mt.sin(a)
    if OP == 1:
        y = mt.cos(a)
    if OP == 2:
        y = mt.tan(a)
    if OP == 3:
        y = mt.asin(a)
    if OP == 4:
        y = mt.acos(a)
    if OP == 5:
        y = mt.atan(a)
    if OP == 6:
        y = mt.sinh(a)
    if OP == 7:
        y = mt.cosh(a)
    if OP == 8:
        y = mt.erf(a)
    if OP == 9:
        y = mt.erfc(a)
    if OP == 10:
        y = mt.exp2(a)
    if OP == 11:
        y = mt.log2(a)
    if OP == 12:
        y = mt.expm1(a)
    if OP == 13:
        y = mt.log1p(a)
    if OP == 14:
        y = mt.reciprocal(a)
    if OP == 15:
        y = mt.floor(a)
    if OP == 16:
        y = mt.ceil(a)
    if OP == 17:
        y = mt.round(a)
    if OP == 18:
        y = mt.trunc(a)
    if OP == 19:
        y = mt.sign(a)
    if OP == 20:
        y = mt.isinf(a)
    if OP == 21:
        y = mt.isnan(a)
    if OP == 22:
        y = mt.atan2(a, 0.3)
    if OP == 23:
        y = mt.fmod(a, 0.3)
    if TILE:
        mt.store(out, y)
    else:
        mt.store(out+i, y, mask=i<n)


FUNCTIONS = [
    ("sin", np.sin),
    ("cos", np.cos),
    ("tan", np.tan),
    ("asin", np.arcsin),
    ("acos", np.arccos),
    ("atan", np.arctan),
    ("sinh", np.sinh),
    ("cosh", np.cosh),
    ("erf", lambda a: np.vectorize(math.erf)(a)),
    ("erfc", lambda a: np.vectorize(math.erfc)(a)),
    ("exp2", np.exp2),
    ("log2", np.log2),
    ("expm1", np.expm1),
    ("log1p", np.log1p),
    ("reciprocal", np.reciprocal),
    ("floor", np.floor),
    ("ceil", np.ceil),
    ("round", np.round),
    ("trunc", np.trunc),
    ("sign", np.sign),
    ("isinf", np.isinf),
    ("isnan", np.isnan),
    ("atan2", lambda a: np.arctan2(a, 0.3)),
    ("fmod", lambda a: np.fmod(a, 0.3)),
]


@pytest.mark.parametrize("tile", [True, False])
@pytest.mark.parametrize("op", range(len(FUNCTIONS)), ids=[name for name, _ in FUNCTIONS])
def test_elementary_functions(op, tile):
    name, f = FUNCTIONS[op]
    x = np.linspace(-.76, .97, 32 if tile else 29, dtype=np.float32)
    if name == "log2":
        x = np.abs(x)
    if name in ("round", "trunc", "floor", "ceil"):
        x[:6] = [-2.5, -1.5, -.5, .5, 1.5, 2.5]
    if name in ("isinf", "isnan"):
        x[:3] = [np.nan, np.inf, -np.inf]
    if tile:
        x = x.reshape(4, 8)
    out = np.empty_like(x)
    kernel = elementary[1 if tile else 4](x, out, x.size, op, tile)
    np.testing.assert_allclose(out, f(x), atol=1e-6, rtol=2e-6)
    assert "VPU.V" + name.upper() + ".F32" in kernel.npuasm
    if not tile:
        assert isinstance(kernel, mt.CompiledNPUKernel)


def test_exact_gelu_and_rotary_embedding():
    @mt.jit
    def kernel(x, angle, out, gelu):
        a = mt.load(x)
        t = mt.load(angle)
        u, v = mt.split(a, 4)
        c = mt.cos(t)
        s = mt.sin(t)
        mt.store(out, mt.cat((u*c - v*s, v*c + u*s), axis=1))
        mt.store(gelu, mt.gelu(a, approximate="none"))

    rng = np.random.default_rng(34)
    x = rng.standard_normal((5, 8), dtype=np.float32)
    angles = rng.standard_normal((5, 4), dtype=np.float32)
    out = np.empty_like(x)
    gelu = np.empty_like(x)
    kernel[1](x, angles, out, gelu)
    u, v = np.split(x, 2, axis=1)
    c, s = np.cos(angles), np.sin(angles)
    ref = np.concatenate((u*c-v*s, v*c+u*s), axis=1)
    np.testing.assert_allclose(out, ref, atol=1e-6)
    np.testing.assert_allclose(gelu, .5*x*(1+np.vectorize(math.erf)(x/np.sqrt(2.))), atol=1e-6)


def test_signed_floor_division_and_remainder():
    @mt.jit
    def kernel(x, y, div, rem):
        a = mt.load(x)
        b = mt.load(y)
        mt.store(div, a // b)
        mt.store(rem, a % b)

    a = np.array([-3.5, -1., 0, 2., 3.5], np.float32)
    b = np.array([2, -2, 1, 3, -3], np.float32)
    div, rem = np.empty_like(a), np.empty_like(b)
    kernel[1](a, b, div, rem)
    np.testing.assert_equal(div, a // b)
    np.testing.assert_equal(rem, a % b)


def test_axis_normalization_with_affine_parameters():
    @mt.jit
    def kernel(x, w, b, y, z):
        a = mt.load(x)
        mt.store(y, mt.layernorm(a, weight=w, bias=b))
        mt.store(z, mt.rmsnorm(a, axis=0, weight=mt.load(w)))

    x = np.arange(15, dtype=np.float32).reshape(3, 5)
    w = np.arange(5, dtype=np.float32)
    b = np.array([1., 3., -1., -3., 5.], np.float32)
    y, z = np.empty_like(x), np.empty_like(x)
    kernel[1](x, w, b, y, z)
    ref = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(y, ref * w + b, atol=1e-6)
    np.testing.assert_allclose(z, x / np.sqrt((x*x).mean(0) + 1e-5) * w, atol=1e-6)


@pytest.mark.parametrize("shape", [(8,), (2, 4)])
def test_softplus_stays_finite_at_large_magnitude(shape):
    @mt.jit
    def kernel(x, out):
        mt.store(out, mt.softplus(mt.load(x), beta=2.0, threshold=3.0))

    x = np.array([-1000, -5, -1, 0, 0.5, 1.5, 1.6, 1000], np.float32).reshape(shape)
    out = np.empty_like(x)
    kernel[1](x, out)
    np.testing.assert_allclose(out, np.where(2*x > 3, x, np.logaddexp(0, 2*x) / 2), rtol=1e-6)
