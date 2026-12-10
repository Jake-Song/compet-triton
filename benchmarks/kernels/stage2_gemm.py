"""Stage 2 Fair Best-Tuned Benchmark Suite: FP16 Tensor Core GEMM (Triton Best vs ctriton Best vs cuBLAS)."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from benchmarks.harness import ComparisonResult, benchmark_fn, check_correctness, format_results_table
from ctriton import CompileOptions, compile_triton_kernel
from ctriton.autotune import autotune_gemm


@triton.jit
def matmul_swizzle_f32acc(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + stride_cm * offs_am[:, None] + stride_cn * offs_bn[None, :]
    c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N)
    tl.store(c_ptrs, acc.to(tl.float16), mask=c_mask)


@triton.jit
def matmul_swizzle_f16acc(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float16)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + stride_cm * offs_am[:, None] + stride_cn * offs_bn[None, :]
    c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


TRITON_SM75_CONFIGS = [
    (64, 64, 32, 8, 4, 2),
    (64, 64, 32, 8, 4, 3),
    (128, 64, 32, 8, 4, 2),
    (64, 128, 32, 8, 4, 2),
    (128, 128, 32, 8, 4, 2),
    (128, 128, 32, 8, 8, 2),
    (128, 64, 64, 8, 4, 2),
]

CTRITON_SM75_CONFIGS = [
    ({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(num_stages=2, warps_m=2, warps_n=2)),
    ({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(num_stages=2, warps_m=2, warps_n=2)),
    ({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(num_stages=2, warps_m=2, warps_n=2)),
    ({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(num_stages=2, warps_m=2, warps_n=4)),
    ({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(num_stages=2, warps_m=4, warps_n=2)),
    ({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(num_stages=2, warps_m=2, warps_n=4, maxrregcount=128)),
    ({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(num_stages=2, warps_m=4, warps_n=2, maxrregcount=128)),
    ({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(num_stages=2, warps_m=4, warps_n=2)),
]


def _tune_triton(kfn, a, b, c, M, N, K):
    best_ms = float("inf")
    best_cfg = None
    best_compiled = None
    for BM, BN, BK, GM, nw, st in TRITON_SM75_CONFIGS:
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        try:
            comp = kfn[grid](
                a, b, c, M, N, K,
                a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUP_M=GM,
                num_warps=nw, num_stages=st,
            )
            # Skip catastrophically slow spilling configs during search
            if getattr(comp, "n_spills", 0) > 128:
                continue
            t = benchmark_fn(
                lambda BM=BM, BN=BN, BK=BK, GM=GM, nw=nw, st=st, grid=grid: kfn[grid](
                    a, b, c, M, N, K,
                    a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                    BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUP_M=GM,
                    num_warps=nw, num_stages=st,
                ),
                warmup=8,
                rep=20,
            )
            if t.median_ms < best_ms:
                best_ms = t.median_ms
                best_cfg = (BM, BN, BK, GM, nw, st)
                best_compiled = comp
        except Exception:
            continue
    return best_cfg, best_compiled


def run_stage2_benchmarks() -> tuple[list[ComparisonResult], list[str]]:
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.abspath(".ctriton_cache/triton"))
    results: list[ComparisonResult] = []
    notes: list[str] = []

    cases = [
        ("gemm_f32acc", matmul_swizzle_f32acc, 1024, 1024, 1024),
        ("gemm_f32acc", matmul_swizzle_f32acc, 2048, 2048, 2048),
        ("gemm_f32acc", matmul_swizzle_f32acc, 4096, 4096, 4096),
        ("gemm_f32acc", matmul_swizzle_f32acc, 512, 4096, 4096),
        ("gemm_f16acc", matmul_swizzle_f16acc, 2048, 2048, 2048),
        ("gemm_f16acc", matmul_swizzle_f16acc, 4096, 4096, 4096),
    ]

    for name, kfn, M, N, K in cases:
        torch.manual_seed(0)
        a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.1
        c_t = torch.empty((M, N), device="cuda", dtype=torch.float16)
        c_c = torch.empty((M, N), device="cuda", dtype=torch.float16)
        flops = 2 * M * N * K

        # 1. Tune Triton best config on sm_75
        t_cfg, t_comp = _tune_triton(kfn, a, b, c_t, M, N, K)
        assert t_cfg is not None
        BM_t, BN_t, BK_t, GM_t, nw_t, st_t = t_cfg
        grid_t = (triton.cdiv(M, BM_t) * triton.cdiv(N, BN_t),)

        # 2. Tune ctriton best config on sm_75
        tune_c = autotune_gemm(
            kfn, a, b, c_c,
            grid_fn=lambda kw: (triton.cdiv(M, kw["BLOCK_M"]) * triton.cdiv(N, kw["BLOCK_N"]),),
            configs=CTRITON_SM75_CONFIGS,
            warmup=8,
            rep=20,
        )
        art = tune_c.best_artifacts
        kw_c = tune_c.best_kwargs
        grid_c = (triton.cdiv(M, kw_c["BLOCK_M"]) * triton.cdiv(N, kw_c["BLOCK_N"]),)

        # Verify correctness of ctriton winner
        art.kernel[grid_c](
            a, b, c_c, M, N, K,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1), c_c.stride(0), c_c.stride(1),
            kw_c["BLOCK_M"], kw_c["BLOCK_N"], kw_c["BLOCK_K"], kw_c["GROUP_M"],
        )
        torch.cuda.synchronize()
        ref = torch.matmul(a, b)
        ok, max_abs, max_rel = check_correctness(c_c, ref, atol=5e-2, rtol=5e-2)

        # Final high-rep fair timing
        t_bench = benchmark_fn(
            lambda: kfn[grid_t](
                a, b, c_t, M, N, K,
                a.stride(0), a.stride(1), b.stride(0), b.stride(1), c_t.stride(0), c_t.stride(1),
                BLOCK_M=BM_t, BLOCK_N=BN_t, BLOCK_K=BK_t, GROUP_M=GM_t,
                num_warps=nw_t, num_stages=st_t,
            ),
            warmup=15,
            rep=50,
            flops=flops,
        )
        c_bench = benchmark_fn(
            lambda: art.kernel[grid_c](
                a, b, c_c, M, N, K,
                a.stride(0), a.stride(1), b.stride(0), b.stride(1), c_c.stride(0), c_c.stride(1),
                kw_c["BLOCK_M"], kw_c["BLOCK_N"], kw_c["BLOCK_K"], kw_c["GROUP_M"],
            ),
            warmup=15,
            rep=50,
            flops=flops,
        )
        ref_bench = benchmark_fn(lambda: torch.matmul(a, b), warmup=15, rep=50, flops=flops)

        results.append(
            ComparisonResult(
                name=name,
                shape_desc=f"{M}x{N}x{K}",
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
                ctriton_compile_ms=art.total_compile_ms,
                ref_timing=ref_bench,
            )
        )
        notes.append(
            f"{name} {M}x{N}x{K}: TritonBest=({BM_t}x{BN_t}x{BK_t},w={nw_t},st={st_t},sp={getattr(t_comp,'n_spills',0)}) "
            f"| ctritonBest=({kw_c['BLOCK_M']}x{kw_c['BLOCK_N']}x{kw_c['BLOCK_K']},wm={tune_c.best_options.warps_m}x{tune_c.best_options.warps_n},mr={tune_c.best_options.maxrregcount},sp={art.kernel.stats.spill_stores}) "
            f"| cuBLAS={ref_bench.tflops:.2f} TFLOPS"
        )

    return results, notes


if __name__ == "__main__":
    res, notes = run_stage2_benchmarks()
    print(format_results_table(res))
    print("\n--- Winning Configs & cuBLAS Ceiling ---")
    for n in notes:
        print(n)
