"""Stage 1 Benchmark Suite: Vector Add, Fused Elementwise, Softmax, RMSNorm, LayerNorm (Triton vs ctriton)."""

from __future__ import annotations

import os
import time

import torch
import triton
import triton.language as tl

from benchmarks.harness import ComparisonResult, benchmark_fn, check_correctness, format_results_table
from ctriton import CompileOptions, compile_triton_kernel


@triton.jit
def vec_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


@triton.jit
def fused_silu_mul_kernel(a_ptr, b_ptr, c_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    c = tl.load(c_ptr + offsets, mask=mask)
    s = a + b
    silu = s / (1.0 + tl.exp(-s))
    tl.store(out_ptr + offsets, silu * c, mask=mask)


@triton.jit
def softmax_kernel(out_ptr, in_ptr, in_stride, out_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    row_start = in_ptr + row_idx * in_stride
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    row = tl.load(row_start + cols, mask=mask, other=-float("inf"))
    row_minus_max = row - tl.max(row, axis=0)
    num = tl.exp(row_minus_max)
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row_idx * out_stride + cols, num / den, mask=mask)


@triton.jit
def rmsnorm_kernel(x_ptr, w_ptr, y_ptr, row_stride, n_cols, eps, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row_idx * row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(mean_sq + eps)
    y = x * rstd * w
    tl.store(y_ptr + row_idx * row_stride + cols, y, mask=mask)


@triton.jit
def layernorm_kernel(x_ptr, w_ptr, b_ptr, y_ptr, row_stride, n_cols, eps, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row_idx * row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / n_cols
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    y = diff * rstd * w + bias
    tl.store(y_ptr + row_idx * row_stride + cols, y, mask=mask)


def _triton_regs(compiled) -> int | None:
    try:
        return int(compiled.n_regs)
    except Exception:
        return None


def _triton_spills(compiled) -> int | None:
    try:
        return int(compiled.n_spills)
    except Exception:
        return None


def run_stage1_benchmarks(same_config: bool = True) -> list[ComparisonResult]:
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.abspath(".ctriton_cache/triton"))
    results: list[ComparisonResult] = []

    # 1. Vector Add (FP32 & FP16)
    for dtype, tag in [(torch.float32, "fp32"), (torch.float16, "fp16")]:
        n = 16 * 1024 * 1024  # 16M elements (192MB fp32 / 96MB fp16)
        BLOCK_SIZE = 1024
        num_warps = 4
        x = torch.randn(n, device="cuda", dtype=dtype)
        y = torch.randn(n, device="cuda", dtype=dtype)
        out_t = torch.empty_like(x)
        out_c = torch.empty_like(x)
        grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)

        t0 = time.perf_counter()
        triton_compiled = vec_add_kernel[grid](x, y, out_t, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
        triton_compile_ms = (time.perf_counter() - t0) * 1000.0

        opts = CompileOptions(num_warps=num_warps if same_config else None)
        art = compile_triton_kernel(vec_add_kernel, x, y, out_c, n, BLOCK_SIZE=BLOCK_SIZE, options=opts)
        art.kernel[grid](x, y, out_c, n, BLOCK_SIZE)
        torch.cuda.synchronize()

        ok, max_abs, max_rel = check_correctness(out_c, x + y, atol=1e-4, rtol=1e-3)
        bytes_moved = 3 * n * x.element_size()
        t_bench = benchmark_fn(lambda: vec_add_kernel[grid](x, y, out_t, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps), bytes_moved=bytes_moved)
        c_bench = benchmark_fn(lambda: art.kernel[grid](x, y, out_c, n, BLOCK_SIZE), bytes_moved=bytes_moved)
        results.append(
            ComparisonResult(
                name=f"vec_add ({tag})",
                shape_desc=f"N={n//1024//1024}M, B={BLOCK_SIZE}",
                triton=t_bench,
                ctriton=c_bench,
                max_abs_err=max_abs,
                max_rel_err=max_rel,
                passed=ok,
                triton_regs=_triton_regs(triton_compiled),
                ctriton_regs=art.kernel.stats.registers,
                triton_spills=_triton_spills(triton_compiled),
                ctriton_spills=art.kernel.stats.spill_stores,
                ctriton_smem=art.kernel.stats.smem_bytes,
                triton_compile_ms=triton_compile_ms,
                ctriton_compile_ms=art.total_compile_ms,
            )
        )

    # 2. Fused Elementwise (SiLU(a+b)*c)
    n = 16 * 1024 * 1024
    BLOCK_SIZE = 1024
    num_warps = 4
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    c = torch.randn(n, device="cuda", dtype=torch.float32)
    out_t = torch.empty_like(a)
    out_c = torch.empty_like(a)
    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)

    triton_compiled = fused_silu_mul_kernel[grid](a, b, c, out_t, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
    opts = CompileOptions(num_warps=num_warps if same_config else None)
    art = compile_triton_kernel(fused_silu_mul_kernel, a, b, c, out_c, n, BLOCK_SIZE=BLOCK_SIZE, options=opts)
    art.kernel[grid](a, b, c, out_c, n, BLOCK_SIZE)
    torch.cuda.synchronize()
    ref = torch.nn.functional.silu(a + b) * c
    ok, max_abs, max_rel = check_correctness(out_c, ref, atol=1e-4, rtol=1e-3)
    bytes_moved = 4 * n * 4
    t_bench = benchmark_fn(lambda: fused_silu_mul_kernel[grid](a, b, c, out_t, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps), bytes_moved=bytes_moved)
    c_bench = benchmark_fn(lambda: art.kernel[grid](a, b, c, out_c, n, BLOCK_SIZE), bytes_moved=bytes_moved)
    results.append(
        ComparisonResult(
            name="fused_silu_mul",
            shape_desc=f"N=16M, B={BLOCK_SIZE}",
            triton=t_bench,
            ctriton=c_bench,
            max_abs_err=max_abs,
            max_rel_err=max_rel,
            passed=ok,
            triton_regs=_triton_regs(triton_compiled),
            ctriton_regs=art.kernel.stats.registers,
            triton_spills=_triton_spills(triton_compiled),
            ctriton_spills=art.kernel.stats.spill_stores,
        )
    )

    # 3. Fused Softmax
    for rows, cols, nw in [(4096, 1024, 4), (4096, 4096, 8), (4096, 1536, 4)]:
        BLOCK_SIZE = triton.next_power_of_2(cols)
        x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        out_t = torch.empty_like(x)
        out_c = torch.empty_like(x)
        grid = (rows,)

        triton_compiled = softmax_kernel[grid](out_t, x, x.stride(0), out_t.stride(0), cols, BLOCK_SIZE=BLOCK_SIZE, num_warps=nw)
        opts = CompileOptions(num_warps=nw if same_config else None)
        art = compile_triton_kernel(softmax_kernel, out_c, x, x.stride(0), out_c.stride(0), cols, BLOCK_SIZE=BLOCK_SIZE, options=opts)
        art.kernel[grid](out_c, x, x.stride(0), out_c.stride(0), cols, BLOCK_SIZE)
        torch.cuda.synchronize()
        ref = torch.softmax(x, dim=-1)
        ok, max_abs, max_rel = check_correctness(out_c, ref, atol=1e-4, rtol=1e-3)
        bytes_moved = 2 * rows * cols * 4
        t_bench = benchmark_fn(lambda: softmax_kernel[grid](out_t, x, x.stride(0), out_t.stride(0), cols, BLOCK_SIZE=BLOCK_SIZE, num_warps=nw), bytes_moved=bytes_moved)
        c_bench = benchmark_fn(lambda: art.kernel[grid](out_c, x, x.stride(0), out_c.stride(0), cols, BLOCK_SIZE), bytes_moved=bytes_moved)
        results.append(
            ComparisonResult(
                name="softmax",
                shape_desc=f"{rows}x{cols} (B={BLOCK_SIZE})",
                triton=t_bench,
                ctriton=c_bench,
                max_abs_err=max_abs,
                max_rel_err=max_rel,
                passed=ok,
                triton_regs=_triton_regs(triton_compiled),
                ctriton_regs=art.kernel.stats.registers,
                triton_spills=_triton_spills(triton_compiled),
                ctriton_spills=art.kernel.stats.spill_stores,
            )
        )

    # 4. RMSNorm & LayerNorm
    for rows, cols, nw in [(4096, 1024, 4), (4096, 4096, 8)]:
        BLOCK_SIZE = triton.next_power_of_2(cols)
        x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        w = torch.randn(cols, device="cuda", dtype=torch.float32)
        b_vec = torch.randn(cols, device="cuda", dtype=torch.float32)
        eps = 1e-5
        grid = (rows,)

        # RMSNorm
        y_t = torch.empty_like(x)
        y_c = torch.empty_like(x)
        triton_compiled = rmsnorm_kernel[grid](x, w, y_t, x.stride(0), cols, eps, BLOCK_SIZE=BLOCK_SIZE, num_warps=nw)
        art = compile_triton_kernel(rmsnorm_kernel, x, w, y_c, x.stride(0), cols, eps, BLOCK_SIZE=BLOCK_SIZE, options=CompileOptions(num_warps=nw if same_config else None))
        art.kernel[grid](x, w, y_c, x.stride(0), cols, eps, BLOCK_SIZE)
        torch.cuda.synchronize()
        ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w
        ok, max_abs, max_rel = check_correctness(y_c, ref, atol=1e-4, rtol=1e-3)
        bytes_moved = (2 * rows * cols + cols) * 4
        t_bench = benchmark_fn(lambda: rmsnorm_kernel[grid](x, w, y_t, x.stride(0), cols, eps, BLOCK_SIZE=BLOCK_SIZE, num_warps=nw), bytes_moved=bytes_moved)
        c_bench = benchmark_fn(lambda: art.kernel[grid](x, w, y_c, x.stride(0), cols, eps, BLOCK_SIZE), bytes_moved=bytes_moved)
        results.append(
            ComparisonResult(
                name="rmsnorm",
                shape_desc=f"{rows}x{cols} (B={BLOCK_SIZE})",
                triton=t_bench,
                ctriton=c_bench,
                max_abs_err=max_abs,
                max_rel_err=max_rel,
                passed=ok,
                triton_regs=_triton_regs(triton_compiled),
                ctriton_regs=art.kernel.stats.registers,
                triton_spills=_triton_spills(triton_compiled),
                ctriton_spills=art.kernel.stats.spill_stores,
            )
        )

        # LayerNorm
        y_t = torch.empty_like(x)
        y_c = torch.empty_like(x)
        triton_compiled = layernorm_kernel[grid](x, w, b_vec, y_t, x.stride(0), cols, eps, BLOCK_SIZE=BLOCK_SIZE, num_warps=nw)
        art = compile_triton_kernel(layernorm_kernel, x, w, b_vec, y_c, x.stride(0), cols, eps, BLOCK_SIZE=BLOCK_SIZE, options=CompileOptions(num_warps=nw if same_config else None))
        art.kernel[grid](x, w, b_vec, y_c, x.stride(0), cols, eps, BLOCK_SIZE)
        torch.cuda.synchronize()
        ref = torch.nn.functional.layer_norm(x, (cols,), w, b_vec, eps)
        ok, max_abs, max_rel = check_correctness(y_c, ref, atol=1e-4, rtol=1e-3)
        bytes_moved = (2 * rows * cols + 2 * cols) * 4
        t_bench = benchmark_fn(lambda: layernorm_kernel[grid](x, w, b_vec, y_t, x.stride(0), cols, eps, BLOCK_SIZE=BLOCK_SIZE, num_warps=nw), bytes_moved=bytes_moved)
        c_bench = benchmark_fn(lambda: art.kernel[grid](x, w, b_vec, y_c, x.stride(0), cols, eps, BLOCK_SIZE), bytes_moved=bytes_moved)
        results.append(
            ComparisonResult(
                name="layernorm",
                shape_desc=f"{rows}x{cols} (B={BLOCK_SIZE})",
                triton=t_bench,
                ctriton=c_bench,
                max_abs_err=max_abs,
                max_rel_err=max_rel,
                passed=ok,
                triton_regs=_triton_regs(triton_compiled),
                ctriton_regs=art.kernel.stats.registers,
                triton_spills=_triton_spills(triton_compiled),
                ctriton_spills=art.kernel.stats.spill_stores,
            )
        )

    return results


if __name__ == "__main__":
    res = run_stage1_benchmarks(same_config=True)
    print(format_results_table(res))
