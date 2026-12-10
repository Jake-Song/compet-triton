"""Stage 3 Benchmark Suite: FlashAttention Forward (Triton vs ctriton vs PyTorch SDPA on sm_75)."""

from __future__ import annotations

import math
import os
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from benchmarks.harness import ComparisonResult, benchmark_fn, check_correctness, format_results_table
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


def run_stage3_benchmarks() -> tuple[list[ComparisonResult], list[str]]:
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.abspath(".ctriton_cache/triton"))
    results: list[ComparisonResult] = []
    notes: list[str] = []

    cases = [
        # (Z, H, N_CTX, D, causal)
        (4, 8, 512, 64, False),
        (4, 8, 1024, 64, False),
        (4, 8, 2048, 64, False),
        (4, 8, 1024, 64, True),
        (4, 8, 2048, 64, True),
        (2, 8, 1024, 128, False),
        (2, 8, 1024, 128, True),
    ]

    for Z, H, N_CTX, D, causal in cases:
        torch.manual_seed(0)
        q = torch.randn((Z, H, N_CTX, D), device="cuda", dtype=torch.float16) * 0.5
        k = torch.randn((Z, H, N_CTX, D), device="cuda", dtype=torch.float16) * 0.5
        v = torch.randn((Z, H, N_CTX, D), device="cuda", dtype=torch.float16) * 0.5
        out_t = torch.empty_like(q)
        out_c = torch.empty_like(q)
        sm_scale = 1.0 / math.sqrt(D)
        BM, BN = 64, 64
        grid = (triton.cdiv(N_CTX, BM), Z * H)

        # Standard FlashAttention FLOPs: 4 * Z * H * N_CTX^2 * D (halved for causal)
        flops = 4 * Z * H * N_CTX * N_CTX * D
        if causal:
            flops //= 2

        t0 = time.perf_counter()
        t_comp = flash_attn_fwd_kernel[grid](
            q, k, v, out_t,
            sm_scale,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out_t.stride(0), out_t.stride(1), out_t.stride(2), out_t.stride(3),
            Z, H, N_CTX,
            BLOCK_M=BM, BLOCK_N=BN, HEAD_DIM=D, IS_CAUSAL=causal,
            num_warps=4, num_stages=1,
        )
        t_comp_ms = (time.perf_counter() - t0) * 1000.0

        art = compile_triton_kernel(
            flash_attn_fwd_kernel,
            q, k, v, out_c,
            sm_scale,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out_c.stride(0), out_c.stride(1), out_c.stride(2), out_c.stride(3),
            Z, H, N_CTX,
            BLOCK_M=BM, BLOCK_N=BN, HEAD_DIM=D, IS_CAUSAL=causal,
            options=CompileOptions(),
        )
        art.kernel[grid](
            q, k, v, out_c,
            sm_scale,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out_c.stride(0), out_c.stride(1), out_c.stride(2), out_c.stride(3),
            Z, H, N_CTX,
            BM, BN, D, causal,
        )
        torch.cuda.synchronize()
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=sm_scale)
        ok, max_abs, max_rel = check_correctness(out_c, ref, atol=2e-2, rtol=2e-2)

        t_bench = benchmark_fn(
            lambda: flash_attn_fwd_kernel[grid](
                q, k, v, out_t,
                sm_scale,
                q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                out_t.stride(0), out_t.stride(1), out_t.stride(2), out_t.stride(3),
                Z, H, N_CTX,
                BLOCK_M=BM, BLOCK_N=BN, HEAD_DIM=D, IS_CAUSAL=causal,
                num_warps=4, num_stages=1,
            ),
            warmup=10,
            rep=30,
            flops=flops,
        )
        c_bench = benchmark_fn(
            lambda: art.kernel[grid](
                q, k, v, out_c,
                sm_scale,
                q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                out_c.stride(0), out_c.stride(1), out_c.stride(2), out_c.stride(3),
                Z, H, N_CTX,
                BM, BN, D, causal,
            ),
            warmup=10,
            rep=30,
            flops=flops,
        )
        sdpa_bench = benchmark_fn(
            lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=sm_scale),
            warmup=10,
            rep=30,
            flops=flops,
        )

        tag = "causal" if causal else "full"
        results.append(
            ComparisonResult(
                name=f"flash_attn ({tag})",
                shape_desc=f"B={Z},H={H},L={N_CTX},D={D}",
                triton=t_bench,
                ctriton=c_bench,
                max_abs_err=max_abs,
                max_rel_err=max_rel,
                passed=ok,
                triton_regs=getattr(t_comp, "n_regs", None),
                ctriton_regs=art.kernel.stats.registers,
                triton_spills=getattr(t_comp, "n_spills", None),
                ctriton_spills=art.kernel.stats.spill_stores,
                ctriton_smem=art.kernel.stats.smem_bytes,
                triton_compile_ms=t_comp_ms,
                ctriton_compile_ms=art.total_compile_ms,
                ref_timing=sdpa_bench,
            )
        )
        notes.append(
            f"flash_attn({tag}) L={N_CTX},D={D}: PyTorch SDPA={sdpa_bench.tflops:.2f} TFLOPS ({sdpa_bench.median_ms:.3f}ms) | "
            f"ctriton={c_bench.tflops:.2f} TFLOPS ({c_bench.median_ms:.3f}ms) | "
            f"spills(T/C)={getattr(t_comp,'n_spills',0)}/{art.kernel.stats.spill_stores} | "
            f"smem={art.kernel.stats.smem_bytes}B"
        )
    return results, notes


if __name__ == "__main__":
    res, notes = run_stage3_benchmarks()
    print(format_results_table(res))
    print("\n--- PyTorch SDPA Reference & Resource Details ---")
    for n in notes:
        print(n)
