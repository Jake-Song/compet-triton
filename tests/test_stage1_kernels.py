"""End-to-end Stage 1 correctness and optimization tests on RTX 2080 SUPER (sm_75)."""

import pytest
import torch
import triton
import triton.language as tl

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


@pytest.mark.parametrize("n", [1024, 100_003, 1_048_576])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_vector_add(n: int, dtype: torch.dtype) -> None:
    BLOCK_SIZE = 1024
    x = torch.randn(n, device="cuda", dtype=dtype)
    y = torch.randn(n, device="cuda", dtype=dtype)
    out = torch.empty_like(x)

    art = compile_triton_kernel(vec_add_kernel, x, y, out, n, BLOCK_SIZE=BLOCK_SIZE,
                                options=CompileOptions(backend="direct", verify_ir=True))
    # Verify 128-bit vectorization was emitted!
    assert "ld.global" in art.kernel.ptx
    assert ".v4." in art.kernel.ptx

    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    art.kernel[grid](x, y, out, n, BLOCK_SIZE)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, x + y, atol=1e-5 if dtype == torch.float32 else 1e-3, rtol=1e-5 if dtype == torch.float32 else 1e-3)


def test_fused_silu_mul() -> None:
    n = 262_144
    BLOCK_SIZE = 1024
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    c = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty_like(a)

    art = compile_triton_kernel(fused_silu_mul_kernel, a, b, c, out, n, BLOCK_SIZE=BLOCK_SIZE,
                                options=CompileOptions(backend="direct"))
    assert "ex2.approx.ftz.f32" in art.kernel.ptx
    assert ".v4.f32" in art.kernel.ptx

    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    art.kernel[grid](a, b, c, out, n, BLOCK_SIZE)
    torch.cuda.synchronize()
    ref = torch.nn.functional.silu(a + b) * c
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("rows,cols", [(64, 256), (128, 777), (64, 1024), (32, 4096)])
def test_softmax(rows: int, cols: int) -> None:
    BLOCK_SIZE = triton.next_power_of_2(cols)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)

    art = compile_triton_kernel(
        softmax_kernel, out, x, x.stride(0), out.stride(0), cols, BLOCK_SIZE=BLOCK_SIZE,
        options=CompileOptions(backend="direct", verify_ir=True),
    )
    # Verify fast exp2 + FMA fusion + hoisted rcp + warp shuffle!
    assert "ex2.approx.ftz.f32" in art.kernel.ptx
    assert "shfl.sync.bfly.b32" in art.kernel.ptx
    assert "rcp.rn.f32" in art.kernel.ptx

    art.kernel[(rows,)](out, x, x.stride(0), out.stride(0), cols, BLOCK_SIZE)
    torch.cuda.synchronize()
    ref = torch.softmax(x, dim=-1)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("rows,cols", [(64, 768), (64, 1024), (32, 4096)])
def test_rmsnorm(rows: int, cols: int) -> None:
    BLOCK_SIZE = triton.next_power_of_2(cols)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    w = torch.randn(cols, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    eps = 1e-5

    art = compile_triton_kernel(
        rmsnorm_kernel, x, w, y, x.stride(0), cols, eps, BLOCK_SIZE=BLOCK_SIZE,
        options=CompileOptions(backend="direct"),
    )
    assert "rsqrt.approx.ftz.f32" in art.kernel.ptx

    art.kernel[(rows,)](x, w, y, x.stride(0), cols, eps, BLOCK_SIZE)
    torch.cuda.synchronize()
    ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w
    torch.testing.assert_close(y, ref, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("rows,cols", [(64, 768), (64, 1024), (32, 4096)])
def test_layernorm(rows: int, cols: int) -> None:
    BLOCK_SIZE = triton.next_power_of_2(cols)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    w = torch.randn(cols, device="cuda", dtype=torch.float32)
    b = torch.randn(cols, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    eps = 1e-5

    art = compile_triton_kernel(
        layernorm_kernel, x, w, b, y, x.stride(0), cols, eps, BLOCK_SIZE=BLOCK_SIZE,
        options=CompileOptions(backend="direct"),
    )
    assert "rsqrt.approx.ftz.f32" in art.kernel.ptx

    art.kernel[(rows,)](x, w, b, y, x.stride(0), cols, eps, BLOCK_SIZE)
    torch.cuda.synchronize()
    ref = torch.nn.functional.layer_norm(x, (cols,), w, b, eps)
    torch.testing.assert_close(y, ref, atol=1e-4, rtol=1e-3)
