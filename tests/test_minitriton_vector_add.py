"""End-to-end tests for MiniTriton layered compiler (AST -> TTIR -> TTGIR -> LLIR -> PTX -> CUBIN -> SASS -> GPU)."""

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


@pytest.mark.parametrize(
    "n_elements,block_size,num_warps,expected_spt",
    [
        (98432, 1024, 4, 4),   # aligned & divisible by 16 -> 128-bit v4 coalesced loads/stores
        (1024, 512, 4, 4),     # exact single-tile v4 per thread (128 * 4 = 512)
        (1003, 256, 4, 1),     # odd tail size -> CoalescePass falls back to scalar sizePerThread=[1]
        (17, 64, 4, 1),        # BLOCK_SIZE < num_threads (64 < 128) -> inactive threads safely masked
        (4098, 512, 4, 2),     # divisible by 2 only -> 64-bit v2 loads/stores
    ],
)
def test_vector_add_all_layers_and_gpu_correctness(
    n_elements: int,
    block_size: int,
    num_warps: int,
    expected_spt: int,
) -> None:
    torch.manual_seed(42)
    x = torch.randn(n_elements, device="cuda", dtype=torch.float32)
    y = torch.randn(n_elements, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)

    grid = (_cdiv(n_elements, block_size),)
    compiled = vector_add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=block_size, num_warps=num_warps)

    # Layer 1 & 2: Raw TTIR & Optimized TTIR
    assert "tt.func public @vector_add_kernel" in compiled.raw_ttir
    assert "tt.get_program_id x" in compiled.ttir
    assert "tt.make_range" in compiled.ttir
    assert "tt.load" in compiled.ttir
    assert "arith.addf" in compiled.ttir
    assert "tt.store" in compiled.ttir

    # Layer 3: TTGIR layout & Coalesce pass verification
    assert f"sizePerThread = [{expected_spt}]" in compiled.ttgir
    assert f'"ttg.num-warps" = {num_warps} : i32' in compiled.ttgir
    assert "ttg.convert_layout" not in compiled.ttgir  # RemoveLayoutConversions cleaned up all boundaries
    pass_names = [s.pass_name for s in compiled.ttgir_pass_trace]
    assert pass_names[:3] == [
        "ttir.convert_to_ttgpuir",
        "ttgpuir.coalesce",
        "ttgpuir.remove_layout_conversions",
    ]

    # Layer 4: Thread-level LLIR
    assert "@llvm.nvvm.read.ptx.sreg.ctaid.x()" in compiled.llir
    assert "@llvm.nvvm.read.ptx.sreg.tid.x()" in compiled.llir
    assert f"@minitriton.pred.load.v{expected_spt}" in compiled.llir
    assert f"@minitriton.pred.store.v{expected_spt}" in compiled.llir

    # Layer 5: PTX
    assert ".visible .entry vector_add_kernel(" in compiled.ptx
    if expected_spt == 4:
        assert "ld.global.v4.f32" in compiled.ptx
        assert "st.global.v4.f32" in compiled.ptx
    elif expected_spt == 2:
        assert "ld.global.v2.f32" in compiled.ptx
        assert "st.global.v2.f32" in compiled.ptx
    else:
        assert "ld.global.f32" in compiled.ptx
        assert "st.global.f32" in compiled.ptx

    # Layer 6 & 7: CUBIN + SASS
    assert len(compiled.cubin) > 0
    assert compiled.ptxas_stats.registers > 0
    assert "FADD" in compiled.sass
    assert "EXIT" in compiled.sass
    if expected_spt == 4:
        assert "LDG.E.128" in compiled.sass
        assert "STG.E.128" in compiled.sass
    elif expected_spt == 2:
        assert "LDG.E.64" in compiled.sass
        assert "STG.E.64" in compiled.sass
    else:
        assert "LDG.E" in compiled.sass
        assert "STG.E" in compiled.sass

    # Layer 8: Numerical correctness on GPU
    torch.testing.assert_close(out, x + y, atol=0.0, rtol=0.0)
