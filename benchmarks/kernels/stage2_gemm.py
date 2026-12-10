"""Stage 2 Fair Best-Tuned Benchmark Suite: FP16 Tensor Core GEMM (Triton Best vs ctriton Best vs cuBLAS)."""

from __future__ import annotations

import os
import time
from functools import partial

import torch
import triton
import triton.language as tl

from benchmarks.diagnostics import (
    compare, compare_fixed, compile_triton, ctriton_diagnostics, first_call_ms, triton_diagnostics,
)
from benchmarks.harness import ComparisonResult, TuningTiming, benchmark_fn, format_results_table
from ctriton import CompileOptions
from ctriton.autotune import autotune_gemm
from ctriton.compiler import CompilerBackend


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
    ({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(backend="direct", num_stages=2, warps_m=2, warps_n=2)),
    ({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(backend="direct", num_stages=2, warps_m=2, warps_n=2)),
    ({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(backend="direct", num_stages=2, warps_m=2, warps_n=2)),
    ({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(backend="direct", num_stages=2, warps_m=2, warps_n=4)),
    ({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(backend="direct", num_stages=2, warps_m=4, warps_n=2)),
    ({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(backend="direct", num_stages=2, warps_m=2, warps_n=4, maxrregcount=128)),
    ({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(backend="direct", num_stages=2, warps_m=4, warps_n=2, maxrregcount=128)),
    ({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, CompileOptions(backend="direct", num_stages=2, warps_m=4, warps_n=2)),
]


def _tune_triton(kfn, args, validate, flush_l2):
    _, _, _, M, N, _ = args[:6]
    start = time.perf_counter()
    best_ms = float("inf")
    best = None
    measured = 0
    for BM, BN, BK, GM, nw, st in TRITON_SM75_CONFIGS:
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        config = dict(BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUP_M=GM, num_warps=nw, num_stages=st)
        try:
            compiled, compile_timing = compile_triton(kfn, grid, args, config)
            launch = partial(kfn[grid], *args, **config)
            host_ms = first_call_ms(launch)
            if not validate():
                continue
            timing = benchmark_fn(launch, warmup=8, rep=20, flush_l2=flush_l2)
            measured += 1
            if timing.median_ms < best_ms:
                best_ms = timing.median_ms
                best = launch, triton_diagnostics(compiled, compile_timing, grid, config, host_ms)
        except Exception:
            continue
    if best is None:
        raise RuntimeError("All Triton GEMM tuning configurations failed")
    launch, diagnostics = best
    tuning = TuningTiming((time.perf_counter() - start) * 1000, len(TRITON_SM75_CONFIGS), measured)
    return launch, diagnostics, tuning


def run_stage2_benchmarks(
    *, mode: str = "tuned", flush_l2: bool = True, backend: CompilerBackend = "triton",
) -> tuple[list[ComparisonResult], list[str]]:
    if mode not in ("fixed", "tuned", "both"):
        raise ValueError(f"Unsupported GEMM comparison mode: {mode}")
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.abspath(".ctriton_cache/triton"))
    results: list[ComparisonResult] = []
    notes: list[str] = []
    if backend == "triton":
        ctriton_configs = [
            (
                {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": gm},
                CompileOptions(num_warps=warps, num_stages=stages),
            )
            for bm, bn, bk, gm, warps, stages in TRITON_SM75_CONFIGS
        ]
    else:
        ctriton_configs = CTRITON_SM75_CONFIGS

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
        out_t = torch.empty((M, N), device="cuda", dtype=torch.float16)
        out_c = torch.empty_like(out_t)
        ref = (a.float() @ b.float()).to(out_t.dtype)
        ref_buffer = torch.empty_like(out_t)
        atol, rtol = 5e-2, 5e-2
        shape = f"{M}x{N}x{K}"
        args_t = (a, b, out_t, M, N, K, *a.stride(), *b.stride(), *out_t.stride())
        args_c = (a, b, out_c, M, N, K, *a.stride(), *b.stride(), *out_c.stride())

        def grid_fn(config):
            return (triton.cdiv(M, config["BLOCK_M"]) * triton.cdiv(N, config["BLOCK_N"]),)

        bench_options = dict(
            atol=atol, rtol=rtol, flops=2 * M * N * K, warmup=15, rep=50, flush_l2=flush_l2,
            reference_launch=partial(torch.matmul, a, b, out=ref_buffer),
        )

        if mode in ("fixed", "both"):
            constexprs, opts = ctriton_configs[0]
            warps = opts.num_warps if opts.num_warps is not None else opts.warps_m * opts.warps_n
            result = compare_fixed(
                name, shape, kfn, grid_fn(constexprs), args_t, args_c, constexprs,
                {"num_warps": warps, "num_stages": opts.num_stages}, opts,
                out_t, out_c, ref, **bench_options,
            )
            results.append(result)
            notes.append(f"{name} {shape} (fixed) | cuBLAS {result.ref_timing.median_ms:.3f} ms")

        if mode not in ("tuned", "both"):
            continue

        launch_t, diag_t, tuning_t = _tune_triton(
            kfn, args_t, lambda: torch.allclose(out_t, ref, atol=atol, rtol=rtol), flush_l2,
        )
        start = time.perf_counter()
        tune_c = autotune_gemm(
            kfn, a, b, out_c, grid_fn, ctriton_configs, warmup=8, rep=20, flush_l2=flush_l2,
            validate=lambda: torch.allclose(out_c, ref, atol=atol, rtol=rtol),
        )
        tuning_c = TuningTiming(
            (time.perf_counter() - start) * 1000, len(ctriton_configs), len(tune_c.all_trials),
        )
        art, config_c = tune_c.best_artifacts, tune_c.best_kwargs
        grid_c = grid_fn(config_c)
        launch_c = partial(art.kernel[grid_c], *args_c, *config_c.values())
        diag_c = ctriton_diagnostics(art, grid_c, config_c, tune_c.best_options, tune_c.first_call_host_ms)

        # The last candidate may have overwritten the outputs of the winners.
        launch_t()
        launch_c()
        result = compare(
            name, shape, launch_t, launch_c, diag_t, diag_c, out_t, out_c, ref,
            mode="tuned", triton_tuning=tuning_t, ctriton_tuning=tuning_c, **bench_options,
        )
        results.append(result)
        notes.append(
            f"{name} {shape} (tuned) | Triton {diag_t.config} | ctriton {config_c} "
            f"| cuBLAS {result.ref_timing.median_ms:.3f} ms"
        )

    return results, notes


if __name__ == "__main__":
    res, notes = run_stage2_benchmarks()
    print(format_results_table(res))
    print("\n--- Winning Configs & cuBLAS Ceiling ---")
    for n in notes:
        print(n)
