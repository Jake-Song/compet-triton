"""Tests for DSL op expansion, general TTIR->NPU lowering, DSL policy directives,
L5-L8 pass advancements, and general explicit tile programming."""

from __future__ import annotations

import numpy as np
import pytest

import minitriton as mt
import minitriton.language as tl
from minitriton.npu.mlir import verify_npu_ir


# ---------------------------------------------------------------------------
# 1. DSL basic operation expansion
# ---------------------------------------------------------------------------

@mt.jit
def leaky_clamp_kernel(x, y, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, mask=i < n, other=0.0)
    b = tl.load(y + i, mask=i < n, other=1.0)
    leaky = tl.where(a > 0.0, a, 0.1 * a)
    clamped = tl.clamp(leaky, -1.5, 2.0)
    out_val = tl.fma(clamped, b, tl.where(a == b, 1.0, 0.0))
    tl.store(out + i, +out_val, mask=i < n)


def test_dsl_cmpf_where_clamp_fma_and_mask_other():
    rng = np.random.default_rng(11)
    x = rng.uniform(-3.0, 3.0, size=600).astype(np.float32)
    y = rng.uniform(-1.0, 2.0, size=600).astype(np.float32)
    y[:10] = x[:10]
    out = np.empty_like(x)
    kernel = leaky_clamp_kernel[2](x, y, out, len(x), BLOCK=512)

    leaky = np.where(x > 0.0, x, 0.1 * x)
    clamped = np.clip(leaky, -1.5, 2.0)
    expected = clamped * y + np.where(x == y, 1.0, 0.0)
    np.testing.assert_allclose(out, expected, atol=1e-5)
    assert "npu.vpu_cmpgt" in kernel.npuir
    assert "npu.vpu_cmpeq" in kernel.npuir
    assert "npu.vpu_select" in kernel.npuir
    assert "npu.vpu_fma" in kernel.npuir
    assert verify_npu_ir(kernel.npuir).strip() == kernel.npuir.strip()


@mt.jit
def norms_2d(x, out_rms, out_ln):
    v = mt.load(x)
    mt.store(out_rms, mt.rmsnorm(v, eps=1e-5))
    mt.store(out_ln, mt.layernorm(v, eps=1e-5))


def test_dsl_rmsnorm_layernorm_and_multi_output_graph():
    rng = np.random.default_rng(12)
    x = rng.standard_normal((16, 32), dtype=np.float32)
    out_rms = np.empty_like(x)
    out_ln = np.empty_like(x)
    kernel = norms_2d[1](x, out_rms, out_ln, trace=True)

    rms_ref = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)
    centered = x - np.mean(x, axis=-1, keepdims=True)
    ln_ref = centered / np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(out_rms, rms_ref, atol=1e-5)
    np.testing.assert_allclose(out_ln, ln_ref, atol=1e-5)
    assert len(kernel.outputs) == 2
    profile = mt.profile_npu(kernel.last_sim_stats)
    assert profile.total_cycles == kernel.last_sim_stats.total_cycles > 0


@mt.jit
def masked_other_kernel(x, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, mask=i < n, other=5.0)
    tl.store(out + i, a + 1.0, mask=i < n)


def test_masked_load_other_value_preserved():
    x = np.arange(300, dtype=np.float32)
    out = np.empty_like(x)
    kernel = masked_other_kernel[1](x, out, len(x), BLOCK=512)
    np.testing.assert_allclose(out, x + 1.0)
    assert "other =" in kernel.npuir


# ---------------------------------------------------------------------------
# 2. General TTIR -> NPU Dialect lowering
# ---------------------------------------------------------------------------

@mt.jit
def two_layer_mlp(x, w1, b1, w2, b2, out):
    h = mt.relu(mt.dot(x, w1) + mt.load(b1))
    y = mt.dot(h, w2) + mt.load(b2)
    mt.store(out, y)


def test_graph_fuses_dot_bias_relu_in_mlp():
    rng = np.random.default_rng(13)
    x = rng.standard_normal((32, 48), dtype=np.float32)
    w1 = rng.standard_normal((48, 32), dtype=np.float32)
    b1 = rng.standard_normal((32,), dtype=np.float32)
    w2 = rng.standard_normal((32, 16), dtype=np.float32)
    b2 = rng.standard_normal((16,), dtype=np.float32)
    out = np.empty((32, 16), dtype=np.float32)

    kernel = two_layer_mlp[1](x, w1, b1, w2, b2, out, tile=(16, 16, 16))
    expected = np.maximum(x @ w1 + b1, 0.0) @ w2 + b2
    np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4)
    # Both layers fuse their bias/relu into MXU epilogues: 2 stages total, not 4.
    assert len(kernel.stages) == 2
    assert kernel.stages[0].kernel.epilogue == mt.MatMulEpilogue("column", "relu")
    assert kernel.stages[1].kernel.epilogue == mt.MatMulEpilogue("column", "none")


@mt.jit
def transposed_linear_and_scaled_bias(x, w, b, out):
    scaled_b = mt.load(b) * 2.0
    mt.store(out, mt.dot(x, mt.trans(w)) + scaled_b)


def test_graph_transpose_and_1d_bias_stage():
    rng = np.random.default_rng(14)
    x = rng.standard_normal((24, 32), dtype=np.float32)
    w = rng.standard_normal((16, 32), dtype=np.float32)
    b = rng.standard_normal((16,), dtype=np.float32)
    out = np.empty((24, 16), dtype=np.float32)

    kernel = transposed_linear_and_scaled_bias[1](x, w, b, out, tile=(16, 16, 16))
    np.testing.assert_allclose(out, x @ w.T + b * 2.0, atol=1e-4, rtol=1e-4)
    assert "npu.dma_transpose" in kernel.npuir


@mt.jit
def post_reduction_2d(x, out):
    v = mt.load(x)
    mt.store(out, mt.sqrt(mt.mean(v * v, axis=1) + 1e-5))


@mt.jit
def post_reduction_1d(x, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, mask=i < n)
    tl.store(out + pid, tl.sqrt(tl.mean(a * a, axis=0) + 1e-5))


def test_post_reduction_expressions_to_1d_output():
    rng = np.random.default_rng(15)
    x2 = rng.standard_normal((19, 25), dtype=np.float32)
    out2 = np.empty(19, dtype=np.float32)
    post_reduction_2d[1](x2, out2)
    np.testing.assert_allclose(out2, np.sqrt(np.mean(x2 * x2, axis=1) + 1e-5), rtol=1e-5)

    x1 = rng.standard_normal(700, dtype=np.float32)
    out1 = np.empty(2, dtype=np.float32)
    post_reduction_1d[2](x1, out1, len(x1), BLOCK=512)
    expected = np.array([np.sqrt(np.mean(x1[:512] ** 2) + 1e-5), np.sqrt(np.mean(x1[512:] ** 2) + 1e-5)])
    np.testing.assert_allclose(out1, expected, rtol=1e-5)


@mt.jit
def shared_subgraph_multi_output(x, w1, w2, out_h, out_y):
    h = mt.silu(mt.dot(x, w1))
    y = mt.dot(h, w2)
    mt.store(out_h, h)
    mt.store(out_y, y)


def test_shared_subgraph_multi_output_executes_shared_stage_once():
    rng = np.random.default_rng(16)
    x = rng.standard_normal((16, 32), dtype=np.float32)
    w1 = rng.standard_normal((32, 24), dtype=np.float32)
    w2 = rng.standard_normal((24, 16), dtype=np.float32)
    out_h = np.empty((16, 24), dtype=np.float32)
    out_y = np.empty((16, 16), dtype=np.float32)

    kernel = shared_subgraph_multi_output[1](x, w1, w2, out_h, out_y, tile=(16, 16, 16))
    raw_h = x @ w1
    ref_h = raw_h / (1.0 + np.exp(-raw_h))
    np.testing.assert_allclose(out_h, ref_h, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(out_y, ref_h @ w2, atol=1e-4, rtol=1e-4)
    # Stage 0: dot(x, w1), Stage 1: silu(stage0), Stage 2: dot(stage1, w2) — shared stages run once.
    assert len(kernel.stages) == 3


# ---------------------------------------------------------------------------
# 3. DSL hardware optimization policy directives
# ---------------------------------------------------------------------------

@mt.jit(cost_model=True, tail_policy="shrink", input_reuse="auto")
def policy_decorated_matmul(a, b, c):
    mt.store(c, mt.dot(a, b))


def test_decorator_level_policy_and_callsite_override():
    rng = np.random.default_rng(17)
    a = rng.standard_normal((35, 49), dtype=np.float32)
    b = rng.standard_normal((49, 21), dtype=np.float32)
    c = np.empty((35, 21), dtype=np.float32)

    k_default = policy_decorated_matmul[1](a, b, c, trace=True)
    np.testing.assert_allclose(c, a @ b, atol=1e-4, rtol=1e-4)
    assert k_default.grid.shrink is True
    assert k_default.estimated_cost is not None
    assert len(k_default.last_stats.timeline) > 0

    k_override = policy_decorated_matmul.compile(a, b, c, tail_policy="pad", tile=(16, 16, 16))
    assert k_override.grid.shrink is False
    assert (k_override.ir.block_m, k_override.ir.block_n, k_override.ir.block_k) == (16, 16, 16)


def test_hints_in_compile_npu_matmul():
    hw = mt.NPUMatMulHWConfig(num_cores=4, fabric=mt.NPUFabricConfig(mesh_cols=2))
    hints = mt.MatMulHints(output_stages=2, noc_routing="adaptive", slack_percent=10)
    k = mt.compile_npu_matmul(64, 64, 64, hw=hw, output_stages=None,
                              noc_routing="auto", hints=hints)
    assert k.estimated_cost is not None
    assert "npu.hint_outputs = 2" in k.pass_trace[0].ir_text
    assert "npu.hint_routing = 2" in k.pass_trace[0].ir_text


# ---------------------------------------------------------------------------
# 4. L5-L8 optimization pass advancements
# ---------------------------------------------------------------------------

def test_l5_weight_packing_eliminates_b_bank_conflicts():
    rng = np.random.default_rng(18)
    a = rng.standard_normal((64, 64), dtype=np.float32)
    b = rng.standard_normal((64, 64), dtype=np.float32)
    out_raw = np.empty((64, 64), dtype=np.float32)
    out_pack = np.empty((64, 64), dtype=np.float32)

    hw = mt.NPUMatMulHWConfig(bank_conflict_penalty=8)
    k_raw = mt.compile_npu_matmul(64, 64, 64, hw=hw, block_m=32, block_n=32, block_k=16,
                                  swizzle=False, num_stages=2, weight_packing=False)
    k_pack = mt.compile_npu_matmul(64, 64, 64, hw=hw, block_m=32, block_n=32, block_k=16,
                                   swizzle=False, num_stages=2, weight_packing=True)
    k_auto = mt.compile_npu_matmul(64, 64, 64, hw=hw, block_m=32, block_n=32, block_k=16,
                                   swizzle=False, num_stages=2, weight_packing="auto")

    s_raw = k_raw.run(a, b, out_raw)
    s_pack = k_pack.run(a, b, out_pack)
    np.testing.assert_allclose(out_pack, a @ b, atol=1e-4, rtol=1e-4)
    assert k_pack.grid.weight_packing is True
    assert k_auto.grid.weight_packing is True
    assert s_pack.bank_conflicts_b == 1
    assert s_pack.bank_conflict_stall_cycles < s_raw.bank_conflict_stall_cycles
    assert k_auto.estimated_cost.total_cycles == s_pack.total_cycles
    assert "Weight_Packing=PREPACKED" in k_pack.npuasm
    assert verify_npu_ir(k_pack.npuir).strip() == k_pack.npuir.strip()


def test_l6_panel_multicast_reduces_hbm_reads_and_matches_cost_model():
    rng = np.random.default_rng(19)
    a = rng.standard_normal((64, 64), dtype=np.float32)
    b = rng.standard_normal((64, 128), dtype=np.float32)
    out_base = np.empty((64, 128), dtype=np.float32)
    out_mcast = np.empty((64, 128), dtype=np.float32)

    hw = mt.NPUMatMulHWConfig(num_cores=4, dma_bytes_per_cycle=16, interconnect_bytes_per_cycle=128)
    k_base = mt.compile_npu_matmul(64, 128, 64, hw=hw, block_m=32, block_n=32, block_k=16,
                                   num_stages=2, swizzle=True, multicast=False, cost_model=True)
    k_mcast = mt.compile_npu_matmul(64, 128, 64, hw=hw, block_m=32, block_n=32, block_k=16,
                                    num_stages=2, swizzle=True, multicast=True, cost_model=True)
    k_auto = mt.compile_npu_matmul(64, 128, 64, hw=hw, block_m=32, block_n=32, block_k=16,
                                   num_stages=2, swizzle=True, multicast="auto")

    s_base = k_base.run(a, b, out_base)
    s_mcast = k_mcast.run(a, b, out_mcast)
    np.testing.assert_allclose(out_mcast, a @ b, atol=1e-4, rtol=1e-4)
    assert s_mcast.multicast is True
    assert s_mcast.multicast_saved_bytes > 0
    assert s_mcast.hbm_bytes_read < s_base.hbm_bytes_read
    assert s_mcast.total_cycles < s_base.total_cycles
    assert k_mcast.estimated_cost.total_cycles == s_mcast.total_cycles
    assert k_mcast.estimated_cost.hbm_bytes_read == s_mcast.hbm_bytes_read
    assert k_mcast.estimated_cost.multicast_saved_bytes == s_mcast.multicast_saved_bytes
    assert k_auto.grid.multicast is True


def test_l6_l8_dma_descriptors_and_hardware_sync_ids():
    k = mt.compile_npu_matmul(64, 64, 128, block_m=32, block_n=32, block_k=16, num_stages=2)
    # 8 K-tiles reuse 2 slots -> 2 load_a + 2 load_b + 1 store_c = 5 unique descriptors!
    assert len(k.dma_descriptors) == 5
    load_descs = [d for d in k.dma_descriptors if d.direction.startswith("load_")]
    assert all(d.reuse_count == 4 for d in load_descs)
    assert all(d.sync_id in (0, 1) for d in load_descs)
    assert "sync_id = 0" in k.npuir and "sync_id = 1" in k.npuir
    assert verify_npu_ir(k.npuir).strip() == k.npuir.strip()
    # Verifier must reject mismatched sync_id between dma_load_2d and wait.
    bad_ir = k.npuir.replace("sync_id = 0", "sync_id = 9", 1)
    with pytest.raises(ValueError, match="sync_id"):
        verify_npu_ir(bad_ir)


@mt.jit
def wide_branch_tree(x, y, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, mask=i < n)
    b = tl.load(y + i, mask=i < n)
    # Source order keeps t1, t2, t3, t4 all live simultaneously before combining.
    t1 = a + 1.0
    t2 = b + 2.0
    t3 = a * 3.0
    t4 = b * 4.0
    u1 = t1 * 2.0 + 5.0
    u2 = t2 * 3.0 + 6.0
    u3 = t3 * 4.0 + 7.0
    u4 = t4 * 5.0 + 8.0
    tl.store(out + i, (u1 + u2) + (u3 + u4), mask=i < n)


def test_l7_vpu_instruction_reordering_reduces_peak_vmem():
    rng = np.random.default_rng(20)
    x = rng.standard_normal(512, dtype=np.float32)
    y = rng.standard_normal(512, dtype=np.float32)
    out0 = np.empty_like(x)
    out1 = np.empty_like(x)

    k0 = wide_branch_tree[1](x, y, out0, len(x), BLOCK=512, tile_elems=256, reorder_vpu=False)
    k1 = wide_branch_tree[1](x, y, out1, len(x), BLOCK=512, tile_elems=256, reorder_vpu=True)
    np.testing.assert_allclose(out0, out1, atol=1e-5)
    assert k1.total_vmem_bytes < k0.total_vmem_bytes
    assert k1.memory_plan.peak_live_bytes < k0.memory_plan.peak_live_bytes
    assert verify_npu_ir(k1.npuir).strip() == k1.npuir.strip()


def test_l7_independent_prefetch_distance():
    rng = np.random.default_rng(21)
    a = rng.standard_normal((32, 128), dtype=np.float32)
    b = rng.standard_normal((128, 32), dtype=np.float32)
    out = np.empty((32, 32), dtype=np.float32)

    hw = mt.NPUMatMulHWConfig(dma_queue_depth=1)
    k_d0 = mt.compile_npu_matmul(32, 32, 128, hw=hw, block_m=32, block_n=32, block_k=16,
                                 num_stages=3, prefetch_distance=0, cost_model=True)
    k_d1 = mt.compile_npu_matmul(32, 32, 128, hw=hw, block_m=32, block_n=32, block_k=16,
                                 num_stages=3, prefetch_distance=1, cost_model=True)
    k_auto = mt.compile_npu_matmul(32, 32, 128, hw=hw, block_m=32, block_n=32, block_k=16,
                                   num_stages=3, prefetch_distance="auto")

    s0 = k_d0.run(a, b, out)
    np.testing.assert_allclose(out, a @ b, atol=1e-4, rtol=1e-4)
    s1 = k_d1.run(a, b, out)
    np.testing.assert_allclose(out, a @ b, atol=1e-4, rtol=1e-4)

    assert k_d0.grid.prefetch_distance == 0
    assert k_d1.grid.prefetch_distance == 1
    assert k_d0.estimated_cost.total_cycles == s0.total_cycles
    assert k_d1.estimated_cost.total_cycles == s1.total_cycles
    assert s1.total_cycles < s0.total_cycles
    assert k_auto.estimated_cost.total_cycles <= s1.total_cycles
    assert verify_npu_ir(k_d1.npuir).strip() == k_d1.npuir.strip()


def test_l8_noc_routing_xy_yx_adaptive_and_auto():
    rng = np.random.default_rng(22)
    a = rng.standard_normal((64, 64), dtype=np.float32)
    b = rng.standard_normal((64, 64), dtype=np.float32)
    hw = mt.NPUMatMulHWConfig(
        num_cores=4,
        fabric=mt.NPUFabricConfig(mesh_cols=2, memory_node=0, hbm_bytes_per_cycle=64,
                                  link_bytes_per_cycle=32, hop_cycles=2),
    )
    for mode in ("xy", "yx", "adaptive", "auto"):
        out = np.empty((64, 64), dtype=np.float32)
        k = mt.compile_npu_matmul(64, 64, 64, hw=hw, block_m=32, block_n=32, block_k=16,
                                  num_stages=2, noc_routing=mode)
        stats = k.run(a, b, out, trace=True)
        np.testing.assert_allclose(out, a @ b, atol=1e-4, rtol=1e-4)
        assert stats.noc_routing in ("xy", "yx", "adaptive")
        if mode != "auto":
            assert stats.noc_routing == mode
        assert f"routing={stats.noc_routing}" in k.npuasm
        assert verify_npu_ir(k.npuir).strip() == k.npuir.strip()


# ---------------------------------------------------------------------------
# 5. General explicit tile programming for complex operations
# ---------------------------------------------------------------------------

@mt.jit
def flash_attention_tiled(Q, K, V, Out, M, N, D, BM: mt.constexpr, BN: mt.constexpr, SCALE: mt.constexpr):
    pid_m = mt.program_id(0)
    q = mt.load_tile(Q, (pid_m * BM, 0), (BM, D))
    m_i = mt.full((BM, 1), -1e9)
    l_i = mt.zeros((BM, 1))
    acc = mt.zeros((BM, D))
    for j in range(0, N, BN):
        k = mt.load_tile(K, (j, 0), (BN, D))
        v = mt.load_tile(V, (j, 0), (BN, D))
        s = mt.dot(q, mt.trans(k)) * SCALE
        m_new = mt.maximum(m_i, mt.max(s, axis=1, keepdims=True))
        p = mt.exp(s - m_new)
        alpha = mt.exp(m_i - m_new)
        l_i = l_i * alpha + mt.sum(p, axis=1, keepdims=True)
        acc = acc * alpha + mt.dot(p, v)
        m_i = m_new
    mt.store_tile(Out, (pid_m * BM, 0), acc / l_i)


def test_explicit_tile_flash_attention():
    rng = np.random.default_rng(23)
    m, n, d = 32, 48, 32
    q = rng.standard_normal((m, d), dtype=np.float32)
    k = rng.standard_normal((n, d), dtype=np.float32)
    v = rng.standard_normal((n, d), dtype=np.float32)
    out = np.empty((m, d), dtype=np.float32)
    scale = float(1.0 / np.sqrt(d))

    hw = mt.NPUMatMulHWConfig(num_cores=2, vmem_size_bytes=64 * 1024)
    kernel = flash_attention_tiled[2](q, k, v, out, m, n, d, BM=16, BN=16, SCALE=scale,
                                      npu_config=hw, trace=True)

    scores = (q @ k.T) * scale
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
    expected = probs @ v
    np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4)

    stats = kernel.last_sim_stats
    assert stats.programs_executed == 2
    assert stats.mxu_compute_cycles > 0 and stats.vpu_compute_cycles > 0
    assert "npu.mxu_tile_matmul" in kernel.npuir
    assert "npu.dma_load_tile" in kernel.npuir
    assert "npu.dma_store_tile" in kernel.npuir
    profile = mt.profile_npu(stats)
    assert profile.total_cycles == stats.total_cycles > 0


@mt.jit
def tiled_swiglu_mlp(X, W1, W3, W2, Out, K1, K2, BM: mt.constexpr, BN: mt.constexpr, BK: mt.constexpr):
    pid_m = mt.program_id(0)
    gate = mt.zeros((BM, K2))
    up = mt.zeros((BM, K2))
    for k in range(0, K1, BK):
        x = mt.load_tile(X, (pid_m * BM, k), (BM, BK))
        w1 = mt.load_tile(W1, (k, 0), (BK, K2))
        w3 = mt.load_tile(W3, (k, 0), (BK, K2))
        gate += mt.dot(x, w1)
        up += mt.dot(x, w3)
    hidden = mt.silu(gate) * up
    w2 = mt.load_tile(W2, (0, 0), (K2, BN))
    mt.store_tile(Out, (pid_m * BM, 0), mt.dot(hidden, w2))


def test_explicit_tile_fused_swiglu_mlp():
    rng = np.random.default_rng(24)
    x = rng.standard_normal((32, 32), dtype=np.float32)
    w1 = rng.standard_normal((32, 16), dtype=np.float32)
    w3 = rng.standard_normal((32, 16), dtype=np.float32)
    w2 = rng.standard_normal((16, 16), dtype=np.float32)
    out = np.empty((32, 16), dtype=np.float32)

    tiled_swiglu_mlp[2](x, w1, w3, w2, out, 32, 16, BM=16, BN=16, BK=16)
    g = x @ w1
    expected = ((g / (1.0 + np.exp(-g))) * (x @ w3)) @ w2
    np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4)


@mt.jit
def tiled_softmax_and_rowmax(X, Out, RowMax, M, N, BM: mt.constexpr):
    pid = mt.program_id(0)
    x = mt.load_tile(X, (pid * BM, 0), (BM, N))
    rmax = mt.max(x, axis=1, keepdims=True)
    mt.store_tile(Out, (pid * BM, 0), mt.softmax(x, axis=1))
    mt.store_tile(RowMax, (pid * BM, 0), rmax)


def test_explicit_tile_no_dot_multi_output_and_vmem_check():
    rng = np.random.default_rng(25)
    x = rng.standard_normal((25, 32), dtype=np.float32)
    out = np.empty_like(x)
    rmax = np.empty((25, 1), dtype=np.float32)

    tiled_softmax_and_rowmax[2](x, out, rmax, 25, 32, BM=16)
    shifted = x - x.max(axis=-1, keepdims=True)
    expected = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(out, expected, atol=1e-5)
    np.testing.assert_allclose(rmax, x.max(axis=-1, keepdims=True), atol=1e-5)

    tiny_hw = mt.NPUMatMulHWConfig(vmem_size_bytes=512)
    with pytest.raises(MemoryError, match="VMEM overflow"):
        tiled_softmax_and_rowmax.compile(x, out, rmax, 25, 32, BM=16, npu_config=tiny_hw)
