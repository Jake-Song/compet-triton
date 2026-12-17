"""Tests for 2D MatMul hardware-aware MLIR optimizations:
  1. 2D Tiling (`mlir.tiling_2d`)
  2. XOR Bank-Conflict Swizzling (`mlir.swizzle_shared`)
  3. Multi-Buffering (`mlir.multi_buffer`: Single / Double / Triple buffering)
  4. Software DMA Pipelining (`mlir.dma_pipeline`)

Verified via LLVM FileCheck, real RTX 2080 SUPER GPU execution, and NPU cycle-model simulator.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import minitriton as mt
from minitriton.testing import filecheck


def test_filecheck_matmul_4_stage_mlir_pipeline() -> None:
    ir, trace = mt.run_matmul_mlir_pipeline(
        m=128,
        n=128,
        k=128,
        block_m=32,
        block_n=32,
        block_k=16,
        swizzle=True,
        num_stages=3,
    )

    assert [s.pass_name for s in trace] == [
        "input.linalg_matmul",
        "mlir.tiling_2d",
        "mlir.swizzle_shared",
        "mlir.multi_buffer",
        "mlir.dma_pipeline",
    ]

    # Bank conflicts strictly eliminated: A (8->1), B (16->1)
    assert ir.bank_conflicts_a_before == 8
    assert ir.bank_conflicts_b_before == 16
    assert ir.bank_conflicts_a_after == 1
    assert ir.bank_conflicts_b_after == 1

    # FileCheck final pipelined, triple-buffered, swizzled MLIR
    filecheck(
        ir.dump(),
        r"""
        // CHECK: #swizzle_a = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 16, order = [1, 0]}>
        // CHECK: #swizzle_b = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 16, order = [1, 0]}>
        // CHECK: module attributes {M = 128 : i32, N = 128 : i32, K = 128 : i32, tiled = true, num_stages = 3 : i32, sram_bytes = 12288 : i32, pipelined = true}
        // CHECK: ttg.local_alloc : () -> !ttg.memdesc<3x32x16xf32, #swizzle_a, #sram> // 6144B, bank_conflicts: 8 -> 1
        // CHECK: ttg.local_alloc : () -> !ttg.memdesc<3x16x32xf32, #swizzle_b, #sram> // 6144B, bank_conflicts: 16 -> 1
        // CHECK: --- [prologue] ---
        // CHECK: ttg.async_copy_global_to_local %A[%pid_m, 0] -> %smem_a[0]
        // CHECK: ttg.async_copy_global_to_local %A[%pid_m, 16] -> %smem_a[1]
        // CHECK: --- [steady] ---
        // CHECK: ttg.async_wait {num = 1 : i32}
        // CHECK: tt.dot %a_tile, %b_tile, %cur
        // CHECK: --- [epilogue] ---
        // CHECK: ttg.async_wait {num = 0 : i32}
        """,
    )


@pytest.mark.parametrize(
    "m,n,k,num_stages,swizzle",
    [
        (128, 128, 128, 1, False),  # Baseline: single-buffered, unswizzled
        (128, 128, 128, 1, True),   # Swizzled only
        (128, 128, 128, 2, True),   # Double-buffered + swizzled
        (128, 128, 128, 3, True),   # Triple-buffered + swizzled
        (77, 53, 85, 3, True),      # Unaligned odd dimensions with triple-buffering & swizzle
    ],
)
def test_gpu_matmul_real_sm75_execution(m: int, n: int, k: int, num_stages: int, swizzle: bool) -> None:
    torch.manual_seed(0)
    a = torch.randn(m, k, device="cuda", dtype=torch.float32)
    b = torch.randn(k, n, device="cuda", dtype=torch.float32)
    c = torch.empty(m, n, device="cuda", dtype=torch.float32)

    compiled = mt.compile_gpu_matmul(m, n, k, num_stages=num_stages, swizzle=swizzle, arch="sm_75")
    compiled.run(a, b, c)

    # Check PTX reflects multi-buffer sizing & XOR swizzling
    expected_smem_a = num_stages * 32 * 16 * 4
    assert f"smem_a[{expected_smem_a}]" in compiled.ptx
    if swizzle:
        assert "xor.b32" in compiled.ptx
    else:
        assert "xor.b32" not in compiled.ptx

    # Check real SASS instructions
    assert "FFMA" in compiled.sass
    assert "BAR.SYNC" in compiled.sass
    assert "LDS" in compiled.sass
    assert "STS" in compiled.sass

    expected = torch.matmul(a, b)
    torch.testing.assert_close(c, expected, atol=1e-4, rtol=1e-4)


def test_npu_matmul_progressive_optimization_speedup_and_accuracy() -> None:
    rng = np.random.default_rng(7)
    m, n, k = 64, 64, 160  # 10 K-tiles of BK=16 so multi-buffering steady state shines
    a = rng.standard_normal((m, k)).astype(np.float32)
    b = rng.standard_normal((k, n)).astype(np.float32)
    expected = a @ b

    hw = mt.NPUMatMulHWConfig(
        vmem_size_bytes=64 * 1024,
        mxu_dim=16,
        dma_startup_cycles=100,
        dma_bytes_per_cycle=64,
        bank_conflict_penalty=4,
    )

    configs = [
        ("s1_noswz", 1, False),
        ("s1_swz", 1, True),
        ("s2_swz", 2, True),
        ("s3_swz", 3, True),
    ]
    results: dict[str, mt.NPUMatMulStats] = {}

    for label, stages, swz in configs:
        c = np.empty((m, n), dtype=np.float32)
        compiled = mt.compile_npu_matmul(m, n, k, num_stages=stages, swizzle=swz, hw=hw)
        stats = compiled.run(a, b, c)
        np.testing.assert_allclose(c, expected, atol=1e-4, rtol=1e-4)
        results[label] = stats

    # 1. Swizzling eliminates all SRAM bank conflict stalls
    assert results["s1_noswz"].bank_conflict_stall_cycles > 0
    assert results["s1_swz"].bank_conflict_stall_cycles == 0

    # 2. Strict monotonic cycle improvement: S=1(no swz) > S=1(swz) > S=2(double) > S=3(triple)!
    assert results["s1_noswz"].total_cycles > results["s1_swz"].total_cycles
    assert results["s1_swz"].total_cycles > results["s2_swz"].total_cycles
    assert results["s2_swz"].total_cycles > results["s3_swz"].total_cycles

    # 3. MXU utilization rises monotonically with each optimization
    assert results["s3_swz"].mxu_utilization > results["s2_swz"].mxu_utilization > results["s1_swz"].mxu_utilization


def test_npu_matmul_unaligned_and_sram_overflow() -> None:
    rng = np.random.default_rng(99)
    a = rng.standard_normal((77, 85)).astype(np.float32)
    b = rng.standard_normal((85, 53)).astype(np.float32)
    c = np.empty((77, 53), dtype=np.float32)

    compiled = mt.compile_npu_matmul(77, 53, 85, num_stages=3, swizzle=True)
    compiled.run(a, b, c)
    np.testing.assert_allclose(c, a @ b, atol=1e-4, rtol=1e-4)

    # Tiny VMEM budget cannot fit triple-buffering -> must fail at MultiBufferPass!
    tiny_hw = mt.NPUMatMulHWConfig(vmem_size_bytes=10 * 1024)
    with pytest.raises(MemoryError, match="MultiBufferPass SRAM overflow"):
        mt.compile_npu_matmul(64, 64, 128, num_stages=3, swizzle=True, hw=tiny_hw)
