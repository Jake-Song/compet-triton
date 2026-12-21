"""MiniTriton DSL compilation and default NPU launch."""

from __future__ import annotations

import pytest
import torch

import minitriton as mt
import minitriton.language as tl


@mt.jit
def vector_add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


@pytest.mark.parametrize("n_elements,block_size", [
    (98432, 1024), (1024, 512), (1003, 256), (17, 64), (4098, 512),
])
def test_vector_add_default_target(n_elements, block_size):
    torch.manual_seed(42)
    x = torch.randn(n_elements, dtype=torch.float32)
    y = torch.randn(n_elements, dtype=torch.float32)
    out = torch.empty_like(x)

    grid = (_cdiv(n_elements, block_size),)
    compiled = vector_add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=block_size)

    # Layer 1 & 2: Raw TTIR & Optimized TTIR
    assert "tt.func public @vector_add_kernel" in compiled.raw_ttir
    assert "tt.get_program_id x" in compiled.ttir
    assert "tt.make_range" in compiled.ttir
    assert "tt.load" in compiled.ttir
    assert "arith.addf" in compiled.ttir
    assert "tt.store" in compiled.ttir

    assert isinstance(compiled, mt.CompiledNPUKernel)
    assert compiled is vector_add_kernel.compile(x, y, out, n_elements, BLOCK_SIZE=block_size, target="npu")
    assert compiled.last_sim_stats.dma_bytes_written == n_elements * 4
    torch.testing.assert_close(out, x + y, atol=0, rtol=0)
