"""Stage 1 Benchmark Suite: Vector Add, Fused Elementwise, Softmax, RMSNorm, LayerNorm (Triton vs ctriton)."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from benchmarks.diagnostics import compare_fixed
from benchmarks.harness import ComparisonResult, format_results_table
from ctriton import CompileOptions
from ctriton.compiler import CompilerBackend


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


def run_stage1_benchmarks(
    same_config: bool = True, *, flush_l2: bool = True, backend: CompilerBackend = "triton",
) -> list[ComparisonResult]:
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.abspath(".ctriton_cache/triton"))
    torch.manual_seed(0)
    results: list[ComparisonResult] = []

    def measure(name, shape, fn, grid, args_t, args_c, out_t, out_c, ref, block, warps, logical_bytes):
        options = CompileOptions(num_warps=warps if same_config else None, backend=backend)
        results.append(compare_fixed(
            name, shape, fn, grid, args_t, args_c,
            {"BLOCK_SIZE": block}, {"num_warps": warps}, options,
            out_t, out_c, ref, atol=1e-4, rtol=1e-3,
            bytes_moved=logical_bytes, flush_l2=flush_l2,
            mode="fixed" if same_config else "ctriton-default-warps",
        ))

    for dtype, tag in [(torch.float32, "fp32"), (torch.float16, "fp16")]:
        n, block, warps = 16 * 1024 * 1024, 1024, 4
        x = torch.randn(n, device="cuda", dtype=dtype)
        y = torch.randn_like(x)
        out_t, out_c = torch.empty_like(x), torch.empty_like(x)
        measure(
            f"vec_add ({tag})", f"N={n // (1024 * 1024)}M, B={block}",
            vec_add_kernel, (triton.cdiv(n, block),),
            (x, y, out_t, n), (x, y, out_c, n), out_t, out_c, x + y,
            block, warps, 3 * n * x.element_size(),
        )

    n, block, warps = 16 * 1024 * 1024, 1024, 4
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    b, c = torch.randn_like(a), torch.randn_like(a)
    out_t, out_c = torch.empty_like(a), torch.empty_like(a)
    measure(
        "fused_silu_mul", f"N=16M, B={block}", fused_silu_mul_kernel, (triton.cdiv(n, block),),
        (a, b, c, out_t, n), (a, b, c, out_c, n), out_t, out_c,
        torch.nn.functional.silu(a + b) * c, block, warps, 4 * n * a.element_size(),
    )
    del a, b, c, out_t, out_c

    for rows, cols, warps in [(4096, 1024, 4), (4096, 4096, 8), (4096, 1536, 4)]:
        block = triton.next_power_of_2(cols)
        x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        out_t, out_c = torch.empty_like(x), torch.empty_like(x)
        measure(
            "softmax", f"{rows}x{cols} (B={block})", softmax_kernel, (rows,),
            (out_t, x, x.stride(0), out_t.stride(0), cols), (out_c, x, x.stride(0), out_c.stride(0), cols),
            out_t, out_c, torch.softmax(x, dim=-1), block, warps, 2 * x.numel() * x.element_size(),
        )

    for rows, cols, warps in [(4096, 1024, 4), (4096, 4096, 8)]:
        block = triton.next_power_of_2(cols)
        x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        w = torch.randn(cols, device="cuda", dtype=x.dtype)
        b = torch.randn_like(w)
        eps = 1e-5
        out_t, out_c = torch.empty_like(x), torch.empty_like(x)
        shape = f"{rows}x{cols} (B={block})"
        rms_ref = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * w
        measure(
            "rmsnorm", shape, rmsnorm_kernel, (rows,),
            (x, w, out_t, x.stride(0), cols, eps), (x, w, out_c, x.stride(0), cols, eps),
            out_t, out_c, rms_ref, block, warps, (2 * x.numel() + cols) * x.element_size(),
        )
        del rms_ref
        measure(
            "layernorm", shape, layernorm_kernel, (rows,),
            (x, w, b, out_t, x.stride(0), cols, eps), (x, w, b, out_c, x.stride(0), cols, eps),
            out_t, out_c, torch.nn.functional.layer_norm(x, (cols,), w, b, eps),
            block, warps, (2 * x.numel() + 2 * cols) * x.element_size(),
        )

    return results


if __name__ == "__main__":
    res = run_stage1_benchmarks(same_config=True)
    print(format_results_table(res))
