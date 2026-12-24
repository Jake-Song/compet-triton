"""Axis, shape, ordering and masked-tail contracts for collective instructions."""

import numpy as np
import pytest

import minitriton as mt
from mininpu import NPUSimulator

INTERVAL = mt.NPUSimulationOptions(sram_access_model="interval")


@mt.jit
def stats(x, total, avg, hi, lo, which_hi, which_lo, product, AXIS: mt.constexpr):
    a = mt.load(x)
    mt.store(total, mt.sum(a, axis=AXIS, keepdims=True))
    mt.store(avg, mt.mean(a, axis=AXIS, keepdims=True))
    mt.store(hi, mt.max(a, axis=AXIS, keepdims=True))
    mt.store(lo, mt.min(a, axis=AXIS, keepdims=True))
    mt.store(which_hi, mt.argmax(a, axis=AXIS))
    mt.store(which_lo, mt.argmin(a, axis=AXIS))
    mt.store(product, mt.prod(a, axis=AXIS))


@pytest.mark.parametrize("axis", [0, 1, -1, -2, -3])
def test_axis_reductions(axis):
    x = np.random.default_rng(17).uniform(.25, 2, size=(4, 5, 7)).astype(np.float32)
    expected = [f(x, axis=axis, keepdims=True) for f in (np.sum, np.mean, np.max, np.min)]
    expected.extend(f(x, axis=axis) for f in (np.argmax, np.argmin, np.prod))
    outs = [np.empty_like(ref) for ref in expected]
    kernel = stats[1](x, *outs, axis)
    assert "REDUCE_ARGMIN" in kernel.npuasm
    for got, ref in zip(outs, expected):
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)


def test_compact_column_sum():
    @mt.jit
    def kernel(x, out):
        mt.store(out, mt.sum(mt.load(x), axis=0))

    x = np.arange(15, dtype=np.float32).reshape(3, 5)
    out = np.empty(5, np.float32)
    kernel[1](x, out)
    np.testing.assert_array_equal(out, x.sum(axis=0))


def test_column_norms_statistics_and_logic():
    @mt.jit
    def kernel(x, s, r, l, v, std, log, logs, any_, all_):
        a = mt.load(x)
        mt.store(s, mt.softmax(a, axis=0))
        mt.store(r, mt.rmsnorm(a, axis=0))
        mt.store(l, mt.layernorm(a, axis=0))
        mt.store(v, mt.var(a, axis=0))
        mt.store(std, mt.std(a, axis=0, correction=1))
        mt.store(log, mt.logsumexp(a, axis=0))
        mt.store(logs, mt.log_softmax(a, axis=0))
        mt.store(any_, mt.any(a > 0.0, axis=0))
        mt.store(all_, mt.all(a > 0.0, axis=0))

    x = np.random.default_rng(41).standard_normal((5, 8), dtype=np.float32)
    x[:, 1] = -1
    x[:, 2] = 1
    e = np.exp(x - x.max(axis=0))
    ref = [e/e.sum(axis=0), x/np.sqrt((x*x).mean(axis=0)+1e-5),
           (x-x.mean(axis=0))/np.sqrt(x.var(axis=0)+1e-5), x.var(axis=0),
           x.std(axis=0, ddof=1), np.logaddexp.reduce(x, axis=0), np.log(e/e.sum(axis=0)),
           np.any(x > 0, axis=0), np.all(x > 0, axis=0)]
    outs = [np.empty_like(v) for v in ref]
    kernel[1](x, *outs)
    for got, expected in zip(outs, ref):
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("largest", [True, False])
def test_topk_stable_ties_sort_and_binary(axis, largest):
    @mt.jit
    def kernel(x, scores, ids, sorted_values, order, AX: mt.constexpr, BIG: mt.constexpr):
        a = mt.load(x)
        v, i = mt.topk(a, 2, axis=AX, largest=BIG)
        mt.store(scores, v)
        mt.store(ids, i)
        mt.store(sorted_values, mt.sort(a, axis=AX, descending=BIG))
        mt.store(order, mt.argsort(a, axis=AX, descending=BIG))

    a = np.array([[1, 5, 4, 5], [1, 3, 4, 0], [9, 9, 1, 5]], np.float32)
    idx = np.argsort(-a if largest else a, axis=axis, kind="stable")
    ref = np.take_along_axis(a, idx, axis=axis)
    top = np.take(ref, [0, 1], axis=axis)
    outputs = [np.empty_like(top), np.empty(top.shape, np.int32), np.empty_like(a), np.empty_like(idx)]
    k = kernel[1](a, *outputs, axis, largest)
    np.testing.assert_array_equal(outputs[0], top)
    np.testing.assert_array_equal(outputs[1], np.take(idx, [0, 1], axis=axis))
    np.testing.assert_array_equal(outputs[2], ref)
    np.testing.assert_array_equal(outputs[3], idx)
    sim = NPUSimulator().load_binary(k.binary).bind_inputs(x=a)
    sim.run()
    np.testing.assert_array_equal(sim.read_output("ids"), outputs[1])


def test_scan_modes():
    @mt.jit
    def kernel(x, out, prod, rev, hi, lo):
        a = mt.load_tile(x, (0, 0), (3, 4))
        mt.store_tile(out, (0, 0), mt.cumsum(a, axis=0))
        mt.store_tile(prod, (0, 0), mt.cumprod(a))
        mt.store_tile(rev, (0, 0), mt.scan(a, op="sum", reverse=True, exclusive=True))
        mt.store_tile(hi, (0, 0), mt.cummax(a))
        mt.store_tile(lo, (0, 0), mt.cummin(a))

    a = np.array([[2, 3, -1, -2], [1, 2, 3, 2], [2, -3, -5, 4]], np.int32)
    outputs = [np.empty_like(a) for _ in range(5)]
    kernel[1](a, *outputs)
    expected = [a.cumsum(axis=0), a.cumprod(axis=1), a[:, ::-1].cumsum(axis=1)[:, ::-1]-a,
                np.maximum.accumulate(a, axis=1), np.minimum.accumulate(a, axis=1)]
    for got, ref in zip(outputs, expected):
        np.testing.assert_array_equal(got, ref)


def test_masked_argmax_skips_padding():
    @mt.jit
    def kernel(x, out, n):
        p = mt.program_id(0)
        i = p * 8 + mt.arange(0, 8)
        a = mt.load(x+i, mask=i<n, other=0.0)
        mt.store(out+p, mt.argmax(a))

    x = -np.arange(1, 14, dtype=np.float32)[::-1].copy()
    out = np.empty(2, np.int32)
    k = kernel[2](x, out, x.size)
    np.testing.assert_array_equal(out, [7, 4])
    sim = NPUSimulator().load_binary(k.binary).bind_inputs(x=x, n=x.size)
    sim.run(grid=2)
    np.testing.assert_array_equal(sim.read_output(), out)


def test_associative_scan_and_compact_reductions():
    @mt.jit
    def kernel(x, y, local, total, keep):
        a = mt.load(x)
        mt.store(y, mt.associative_scan(a, -1, mt.maximum, reverse=True))
        mt.store(local, mt.reduce(a, 1, "sum"))
        mt.store(total, mt.sum(a, axis=None))
        mt.store(keep, mt.reduce(a, None, mt.minimum, keep_dims=True))

    x = np.random.default_rng(4).standard_normal((4, 7), dtype=np.float32)
    y = np.empty_like(x)
    local = np.empty(4, np.float32)
    total, keep = np.empty(1, np.float32), np.empty((1, 1), np.float32)
    kernel[1](x, y, local, total, keep)
    np.testing.assert_equal(y, np.maximum.accumulate(x[:, ::-1], axis=-1)[:, ::-1])
    np.testing.assert_allclose(local, x.sum(axis=-1), atol=1e-6)
    np.testing.assert_allclose(total[0], x.sum(), atol=1e-6)
    np.testing.assert_equal(keep[0, 0], x.min())


def test_compact_reduction_cost_and_untyped_v1_replay():
    from mininpu import Program

    @mt.jit
    def kernel(x, out):
        a = mt.load_tile(x, (0, 0), (16, 16))
        mt.store_tile(out, (0, 0), mt.sum(a, axis=1, keepdims=True))

    x = np.arange(256, dtype=np.float32).reshape(16, 16)
    out = np.empty((16, 1), np.float32)
    k = kernel[1](x, out, npu_config=mt.NPUMatMulHWConfig(vpu_width=128), simulation=INTERVAL)
    np.testing.assert_equal(out, x.sum(1, keepdims=True))
    # Two input vectors plus four stages in the reduction tree.
    assert k.last_sim_stats.vpu_compute_cycles == 6
    legacy = Program.decode(k.binary)
    del legacy.header["dtypes"]
    for inst in legacy.code:
        inst.desc.pop("input_types", None)
        inst.desc.pop("dtype", None)
    sim = NPUSimulator().load_binary(legacy.encode()).bind_inputs(x=x)
    assert sim.run(simulation=INTERVAL).vpu_compute_cycles == 5
    np.testing.assert_array_equal(sim.read_output(), out)
