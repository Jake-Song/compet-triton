"""End-to-end DSL coverage across TTIR, native NPU passes and the simulators."""

import numpy as np
import pytest

import minitriton as mt
import minitriton.language as tl


@mt.jit
def tiled(A, B, C, M, N, K, BM: mt.constexpr, BN: mt.constexpr, BK: mt.constexpr):
    pid_m = mt.program_id(0)
    pid_n = mt.program_id(1)
    acc = mt.zeros((BM, BN))
    for k in range(0, K, BK):
        a = mt.load_tile(A, (pid_m * BM, k), (BM, BK))
        b = mt.load_tile(B, (k, pid_n * BN), (BK, BN))
        acc += mt.dot(a, b)
    mt.store_tile(C, (pid_m * BM, pid_n * BN), acc)


@mt.jit
def plain(a, b, out):
    mt.store(out, mt.dot(a, b))


def data(m=35, n=21, k=49):
    rng = np.random.default_rng(27)
    return (rng.standard_normal((m, k), dtype=np.float32), rng.standard_normal((k, n), dtype=np.float32),
            np.empty((m, n), np.float32))


def test_explicit_tile_loop():
    a, b, out = data()
    args = [a, b, out, 35, 21, 49]
    kernel = tiled[3, 2](*args, BM=16, BN=16, BK=8, num_stages=2)
    np.testing.assert_allclose(out, a @ b, atol=1e-4, rtol=1e-4)
    assert kernel.ttir.count("tt.dot") == 7
    assert "tt.store_tile" in kernel.ttir
    assert kernel.ttir_pass_trace[-1].pass_name == "ttir.lift_tiles"
    assert kernel.pass_trace == plain.compile(a, b, out, tile=(16, 16, 8), num_stages=2).pass_trace
    with pytest.raises(ValueError, match="grid"):
        kernel.launch(1, args)
    with pytest.raises(ValueError, match="full K"):
        tiled.compile(*args[:-1], 32, 16, 16, 8)
    with pytest.raises(ValueError, match="conflicts"):
        tiled.compile(*args, 16, 16, 8, tile=(32, 32, 16))


@mt.jit
def elementwise(x, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, mask=i < n)
    b = tl.log(tl.exp(tl.minimum(tl.abs(-a), 2.0)))
    c = tl.sqrt(tl.pow(b, 2.0)) * tl.rsqrt(b + 1.0)
    tl.store(out + i, tl.tanh(c) + tl.silu(a) + tl.gelu(a), mask=i < n)


def test_vpu_elementwise_native():
    x = np.linspace(-4, 4, 1003, dtype=np.float32)
    out = np.empty_like(x)
    kernel = elementwise[2](x, out, len(x), 512)
    b = np.minimum(np.abs(x), 2)
    gelu = 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))
    expected = np.tanh(b / np.sqrt(b + 1)) + x / (1 + np.exp(-x)) + gelu
    np.testing.assert_allclose(out, expected, atol=2e-6)
    for name in ("exp", "log", "min", "neg", "abs", "pow", "tanh", "sigmoid", "sqrt", "rsqrt"):
        assert f"npu.vpu_{name}" in kernel.npuir


@mt.jit
def softmax(x, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, mask=i < n)
    tl.store(out + i, tl.softmax(a, axis=0), mask=i < n)


@mt.jit
def reduce_block(x, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, mask=i < n)
    tl.store(out + pid, tl.sum(a, axis=0))


def test_masked_block_reductions():
    x = np.linspace(-1010, -990, 700, dtype=np.float32)
    out = np.empty_like(x)
    kernel = softmax[2](x, out, len(x), 512)
    assert kernel.ir.num_subtiles == 1
    sums = np.empty(2, np.float32)
    reduction = reduce_block[2](x, sums, len(x), 512)
    assert reduction.last_sim_stats.dma_bytes_written == 8
    for i, row in enumerate((x[:512], x[512:])):
        weights = np.exp(row - row.max())
        np.testing.assert_allclose(out[i * 512:(i + 1) * 512], weights / weights.sum(), atol=1e-7)
        np.testing.assert_allclose(sums[i], row.sum())


@mt.jit
def graph(a, b, c, d, bias, out):
    x = mt.dot(a, b)
    y = mt.dot(c, d)
    z = (x + y) / 2.0 - mt.load(bias)
    mt.store(out, mt.silu(z))


def test_graph_with_two_dots_and_broadcast():
    a, b, out = data()
    c, d, _ = data(k=31)
    bias = np.arange(21, dtype=np.float32)
    args = [a, b, c, d, bias, out]
    kernel = graph.compile(*args, tile=(16, 16, 8))
    stats = kernel.launch(1, args, trace=True)
    z = (a @ b + c @ d) / 2 - bias
    np.testing.assert_allclose(out, z / (1 + np.exp(-z)), atol=1e-4, rtol=1e-4)
    assert len(stats.stages) == 3
    assert stats.timeline[-1].end_cycle == stats.total_cycles
    assert stats.stages[-1].dma_bytes_read == 3 * out.nbytes


@mt.jit
def rows(x, out):
    v = mt.load(x)
    mt.store(out, mt.mean(v - mt.min(v, axis=1), axis=1))


def test_whole_matrix_row_reduction():
    a, _, _ = data()
    out = np.empty(35, dtype=np.float32)
    rows[1](a, out)
    np.testing.assert_allclose(out, a.mean(axis=1) - a.min(axis=1), rtol=1e-5)


def test_hard_options_and_bounded_preferences():
    args = data(64, 64, 64)
    hw = mt.NPUMatMulHWConfig(bank_conflict_penalty=0)
    config = dict(tile=(32, 32, 16), num_stages=2, npu_config=hw)
    k0, k1 = [plain.compile(*args, **config, hints=mt.MatMulHints(swizzle=flag, slack_percent=0))
              for flag in (False, True)]
    assert k0 is not k1 and k0.estimated_cost.total_cycles == k1.estimated_cost.total_cycles
    assert not k0.estimated_cost.swizzle and k1.estimated_cost.swizzle
    assert 'npu.hint_swizzle = 1' in k1.pass_trace[0].ir_text
    hints = mt.MatMulHints(tile=(4096, 4096, 256), swizzle=True, split_k=20, num_stages=8)
    pinned = plain.compile(*args, **config, swizzle=False, hints=hints)
    assert all(c.tile == config["tile"] and c.num_stages == 2 and not c.swizzle for c in pinned.cost_candidates)
    auto = plain.compile(*args, hints=hints)
    assert auto.estimated_cost.tile != hints.tile
    assert auto.estimated_cost.total_cycles <= min(c.total_cycles for c in auto.cost_candidates) * 1.05
    with pytest.raises(MemoryError):
        plain.compile(*args, tile=hints.tile)
    with pytest.raises(ValueError, match="slack"):
        mt.MatMulHints(slack_percent=-1)


def test_dsl_autotune_and_split_k():
    a, b, out = data()
    hw = mt.NPUMatMulHWConfig(num_cores=2, shared_sram_bytes=32768, dma_channels=2,
                              sram=mt.NPUSRAMConfig(), fabric=mt.NPUFabricConfig())
    options = dict(npu_config=hw, tile=(16, 16, 8), split_k=2, memory_policy="auto",
                   output_stages=None, core_mapping="auto", tail_policy="shrink",
                   input_reuse="auto", autotune_top_k=3)
    k = plain[1](a, b, out, **options)
    assert k is plain.compile(a, b, out, **options)
    assert k.split_k == 2 and len(k.autotune_results) == 3
    assert k.last_stats.total_cycles == min(t.stats.total_cycles for t in k.autotune_results)
    np.testing.assert_allclose(out, a @ b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("reuse", ["a", "b"])
def test_panel_affinity_avoids_redundant_hbm_reads(reuse):
    a, b, out = data(128, 128, 128)
    opts = dict(npu_config=mt.NPUMatMulHWConfig(num_cores=4), tile=(32, 32, 16),
                num_stages=2, swizzle=True, split_k=1, input_reuse=reuse, cost_model=True)
    baseline = plain[1](a, b, out, **opts, load_balance=False)
    selected = plain[1](a, b, out, **opts)
    assert selected.grid.panel_affinity and not baseline.grid.panel_affinity
    assert selected.estimated_cost.total_cycles == selected.last_stats.total_cycles <= baseline.last_stats.total_cycles
    assert selected.last_stats.hbm_bytes_read < baseline.last_stats.hbm_bytes_read
    assert selected.last_stats.hbm_bytes_read == selected.estimated_cost.hbm_bytes_read
    np.testing.assert_allclose(out, a @ b, atol=1e-4, rtol=1e-4)


def test_tiled_bias_activation_and_edges():
    @mt.jit
    def bias_relu(a, b, bias, out, K: mt.constexpr):
        i = mt.program_id(0) * 16
        j = mt.program_id(1) * 16
        acc = mt.zeros((16, 16))
        for k in range(0, K, 16):
            x = mt.load_tile(a, (i, k), (16, 16))
            y = mt.load_tile(b, (k, j), (16, 16))
            acc = acc + mt.dot(x, y)
        z = mt.load_tile(bias, (j,), (16,))
        mt.store_tile(out, (i, j), mt.relu(acc + z))

    a, b, out = data()
    bias = np.arange(21, dtype=np.float32)
    kernel = bias_relu[3, 2](a, b, bias, out, K=49, tail_policy="shrink")
    assert kernel.epilogue == mt.MatMulEpilogue("column", "relu")
    np.testing.assert_allclose(out, np.maximum(a @ b + bias, 0), atol=1e-4, rtol=1e-4)


def test_tiled_rejects_shifted_k():
    @mt.jit
    def wrong(a, b, out):
        i = mt.program_id(0) * 16
        j = mt.program_id(1) * 16
        acc = mt.zeros((16, 16))
        for k in range(0, 49, 16):
            x = mt.load_tile(a, (i, k + 1), (16, 16))
            y = mt.load_tile(b, (k, j), (16, 16))
            acc += mt.dot(x, y)
        mt.store_tile(out, (i, j), acc)

    with pytest.raises(ValueError, match="K tile offsets"):
        wrong.compile(*data())
