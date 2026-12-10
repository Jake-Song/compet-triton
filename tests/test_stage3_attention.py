"""Stage 3 Turing sm_75 Register-Resident FlashAttention Forward tests (causal & non-causal, D=64/128)."""

import math
import pytest
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ctriton import CompileOptions, compile_triton_kernel


@triton.jit
def flash_attn_fwd_kernel(
    Q, K, V, Out,
    sm_scale,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H

    q_base = Q + off_z * stride_qz + off_h * stride_qh
    k_base = K + off_z * stride_kz + off_h * stride_kh
    v_base = V + off_z * stride_vz + off_h * stride_vh
    o_base = Out + off_z * stride_oz + off_h * stride_oh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kk
    v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vk

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    lo = 0
    hi = (start_m + 1) * BLOCK_M if IS_CAUSAL else N_CTX
    hi = min(hi, N_CTX)

    for start_n in range(lo, hi, BLOCK_N):
        k = tl.load(k_ptrs, mask=(start_n + offs_n[:, None]) < N_CTX, other=0.0)
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        if IS_CAUSAL:
            causal_mask = offs_m[:, None] >= (start_n + offs_n[None, :])
            qk = tl.where(causal_mask & ((start_n + offs_n[None, :]) < N_CTX), qk, -1.0e6)
        else:
            qk = tl.where((start_n + offs_n[None, :]) < N_CTX, qk, -1.0e6)

        m_ij = tl.max(qk, 1)
        m_new = tl.maximum(m_i, m_ij)
        p = tl.exp(qk - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]

        v = tl.load(v_ptrs, mask=(start_n + offs_n[:, None]) < N_CTX, other=0.0)
        acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_new

        k_ptrs += BLOCK_N * stride_kn
        v_ptrs += BLOCK_N * stride_vn

    acc = acc / l_i[:, None]
    o_ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(o_ptrs, acc.to(tl.float16), mask=offs_m[:, None] < N_CTX)


@pytest.mark.parametrize("Z,H,N_CTX,D", [
    (2, 4, 128, 64),
    (2, 4, 512, 64),
    (1, 4, 300, 64),
    (2, 4, 256, 128),
])
@pytest.mark.parametrize("causal", [False, True])
def test_flash_attention_correctness(Z: int, H: int, N_CTX: int, D: int, causal: bool) -> None:
    torch.manual_seed(0)
    q = torch.randn((Z, H, N_CTX, D), device="cuda", dtype=torch.float16) * 0.5
    k = torch.randn((Z, H, N_CTX, D), device="cuda", dtype=torch.float16) * 0.5
    v = torch.randn((Z, H, N_CTX, D), device="cuda", dtype=torch.float16) * 0.5
    out = torch.empty_like(q)
    sm_scale = 1.0 / math.sqrt(D)
    BM, BN = 64, 64

    art = compile_triton_kernel(
        flash_attn_fwd_kernel,
        q, k, v, out,
        sm_scale,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        Z, H, N_CTX,
        BLOCK_M=BM, BLOCK_N=BN, HEAD_DIM=D, IS_CAUSAL=causal,
        options=CompileOptions(backend="direct"),
    )
    assert "mma.sync.aligned.m16n8k8" in art.kernel.ptx
    assert "ex2.approx.ftz.f32" in art.kernel.ptx
    assert "shfl.sync.bfly.b32" in art.kernel.ptx

    grid = (triton.cdiv(N_CTX, BM), Z * H)
    art.kernel[grid](
        q, k, v, out,
        sm_scale,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        Z, H, N_CTX,
        BM, BN, D, causal,
    )
    torch.cuda.synchronize()
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal, scale=sm_scale).half()
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
