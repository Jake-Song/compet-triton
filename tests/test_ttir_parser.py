"""Tests for Triton frontend bridge (AST -> raw TTIR) and TTIR -> CompetIR parser."""

import torch
import triton
import triton.language as tl

from ctriton.frontend.triton_bridge import extract_raw_ttir
from ctriton.ir.types import F16, F32, I32, PointerType, TensorType


@triton.jit
def _sample_add(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


@triton.jit
def _sample_softmax(out_ptr, in_ptr, in_stride, out_stride, n_cols, BLOCK_SIZE: tl.constexpr):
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
def _sample_matmul(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c_ptrs = c_ptr + offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn
    c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N)
    tl.store(c_ptrs, acc.to(tl.float16), mask=c_mask)


def test_parse_add_kernel() -> None:
    x = torch.randn(1024, device="cuda")
    y = torch.randn(1024, device="cuda")
    out = torch.empty_like(x)
    ext = extract_raw_ttir(_sample_add, x, y, out, 1024, BLOCK_SIZE=1024)
    fn = ext.module.kernel
    assert fn.name == "_sample_add"
    assert len(fn.params) == 4
    assert fn.params[0].type == PointerType(F32)
    assert fn.params[0].meta.get("divisibility") == 16
    assert ext.constexpr_values == {"BLOCK_SIZE": 1024}
    opcodes = [op.opcode for op in fn.walk_ops()]
    assert "tt.get_program_id" in opcodes
    assert "tt.make_range" in opcodes
    assert "tt.load" in opcodes
    assert "arith.addf" in opcodes
    assert "tt.store" in opcodes


def test_parse_softmax_kernel() -> None:
    inp = torch.randn(16, 512, device="cuda")
    out = torch.empty_like(inp)
    ext = extract_raw_ttir(_sample_softmax, out, inp, inp.stride(0), out.stride(0), 512, BLOCK_SIZE=512)
    fn = ext.module.kernel
    reduces = [op for op in fn.walk_ops() if op.opcode == "tt.reduce"]
    assert len(reduces) == 2
    assert reduces[0].attrs["combiner"] == "max"
    assert reduces[1].attrs["combiner"] == "add"
    assert any(op.opcode == "math.exp" for op in fn.walk_ops())


def test_parse_matmul_kernel() -> None:
    a = torch.randn(64, 64, device="cuda", dtype=torch.float16)
    b = torch.randn(64, 64, device="cuda", dtype=torch.float16)
    c = torch.empty(64, 64, device="cuda", dtype=torch.float16)
    ext = extract_raw_ttir(
        _sample_matmul, a, b, c, 64, 64, 64,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_M=64, BLOCK_N=64, BLOCK_K=32,
    )
    fn = ext.module.kernel
    # stride_ak=1, stride_bn=1, stride_cn=1 are elided by Triton specialization
    assert len(ext.runtime_arg_indices) == 9
    fors = [op for op in fn.walk_ops() if op.opcode == "scf.for"]
    dots = [op for op in fn.walk_ops() if op.opcode == "tt.dot"]
    assert len(fors) == 1
    assert len(dots) == 1
    assert dots[0].result.type == TensorType((64, 64), F32)
