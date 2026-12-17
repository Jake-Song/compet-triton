"""Hardware-aware MLIR optimization passes for 2D MatMul:
  1. `Tiling2DPass`     : 2D output + K-reduction tiling (`scf.for %k = 0 to K step BK`)
  2. `SwizzlePass`      : XOR bank-conflict elimination (`#ttg.swizzled_shared`)
  3. `MultiBufferPass`  : N-stage ring-buffer SRAM/SMEM allocation (Double/Triple buffering)
  4. `DMAPipelinePass`  : Software pipelining (Prologue prefetches + Steady overlapped DMA/Dot + Epilogue)
"""

from __future__ import annotations

import copy

from minitriton.ir.matmul_ir import (
    MatMulIR,
    MatMulPipelineStage,
    SwizzleEncoding,
    analyze_sram_bank_conflicts,
)
from minitriton.passes.pass_manager import PassSnapshot


def _run_tiling_2d(mod: MatMulIR, block_m: int, block_n: int, block_k: int) -> MatMulIR:
    mod.block_m = block_m
    mod.block_n = block_n
    mod.block_k = block_k
    mod.tiled = True
    mod.num_stages = 1
    mod.smem_a_bytes = block_m * block_k * 4
    mod.smem_b_bytes = block_k * block_n * 4
    mod.total_sram_bytes = mod.smem_a_bytes + mod.smem_b_bytes

    # Baseline bank conflicts before swizzling (column access across 32 SRAM banks)
    mod.bank_conflicts_a_before = analyze_sram_bank_conflicts(block_m, block_k, access_pattern="column", swizzle=None)
    mod.bank_conflicts_b_before = analyze_sram_bank_conflicts(block_k, block_n, access_pattern="column", swizzle=None)
    mod.bank_conflicts_a_after = mod.bank_conflicts_a_before
    mod.bank_conflicts_b_after = mod.bank_conflicts_b_before
    return mod


def _run_swizzle(mod: MatMulIR, enable_swizzle: bool) -> MatMulIR:
    if not enable_swizzle:
        mod.swizzle_a = None
        mod.swizzle_b = None
        mod.bank_conflicts_a_after = mod.bank_conflicts_a_before
        mod.bank_conflicts_b_after = mod.bank_conflicts_b_before
        return mod

    # Pick XOR phase width <= min(16, cols) so `col ^ (row % max_phase)` is bijective
    phase_a = min(16, mod.block_k)
    phase_b = min(16, mod.block_n)
    mod.swizzle_a = SwizzleEncoding(vec=1, per_phase=1, max_phase=phase_a, order=(1, 0))
    mod.swizzle_b = SwizzleEncoding(vec=1, per_phase=1, max_phase=phase_b, order=(1, 0))

    mod.bank_conflicts_a_after = analyze_sram_bank_conflicts(
        mod.block_m, mod.block_k, access_pattern="column", swizzle=mod.swizzle_a
    )
    mod.bank_conflicts_b_after = analyze_sram_bank_conflicts(
        mod.block_k, mod.block_n, access_pattern="column", swizzle=mod.swizzle_b
    )
    return mod


def _run_multi_buffer(mod: MatMulIR, num_stages: int, sram_budget_bytes: int) -> MatMulIR:
    if num_stages < 1:
        raise ValueError(f"num_stages must be >= 1, got {num_stages}")
    smem_a = num_stages * mod.block_m * mod.block_k * 4
    smem_b = num_stages * mod.block_k * mod.block_n * 4
    total = smem_a + smem_b
    if total > sram_budget_bytes:
        raise MemoryError(
            f"MultiBufferPass SRAM overflow: num_stages={num_stages} requires {total} bytes "
            f"(budget={sram_budget_bytes} bytes)"
        )
    mod.num_stages = num_stages
    mod.smem_a_bytes = smem_a
    mod.smem_b_bytes = smem_b
    mod.total_sram_bytes = total
    return mod


def _run_dma_pipeline(mod: MatMulIR) -> MatMulIR:
    s = mod.num_stages
    a_enc = ", #swizzle_a" if mod.swizzle_a is not None else ""
    b_enc = ", #swizzle_b" if mod.swizzle_b is not None else ""

    if s == 1:
        mod.pipelined = False
        mod.pipeline_stages = []
        return mod

    prefetch_count = s - 1
    in_flight_after_wait = max(0, s - 2)

    prologue_ops: list[str] = []
    for p in range(prefetch_count):
        k_off = p * mod.block_k
        prologue_ops.append(
            f"ttg.async_copy_global_to_local %A[%pid_m, {k_off}] -> %smem_a[{p}] "
            f": tensor<{mod.block_m}x{mod.block_k}xf32{a_enc}>"
        )
        prologue_ops.append(
            f"ttg.async_copy_global_to_local %B[{k_off}, %pid_n] -> %smem_b[{p}] "
            f": tensor<{mod.block_k}x{mod.block_n}xf32{b_enc}>"
        )
        prologue_ops.append("ttg.async_commit_group")

    steady_ops = [
        f"%acc = scf.for %t = 0 to {mod.num_k_tiles} step 1 iter_args(%cur = %acc_init) {{",
        f"  %cur_slot = arith.remsi %t, {s} : i32",
        f"  %next_t = arith.addi %t, {prefetch_count} : i32",
        f"  %next_slot = arith.remsi %next_t, {s} : i32",
        f"  ttg.async_wait {{num = {in_flight_after_wait} : i32}}  // keep {in_flight_after_wait} prefetches in flight",
        f"  // Overlapped async DMA prefetch for future tile %next_t into ring slot %next_slot",
        f"  scf.if (%next_t < {mod.num_k_tiles}) {{",
        f"    ttg.async_copy_global_to_local %A[%pid_m, %next_t*{mod.block_k}] -> %smem_a[%next_slot]",
        f"    ttg.async_copy_global_to_local %B[%next_t*{mod.block_k}, %pid_n] -> %smem_b[%next_slot]",
        "    ttg.async_commit_group",
        "  }",
        f"  %a_tile = ttg.local_load %smem_a[%cur_slot] : tensor<{mod.block_m}x{mod.block_k}xf32{a_enc}>",
        f"  %b_tile = ttg.local_load %smem_b[%cur_slot] : tensor<{mod.block_k}x{mod.block_n}xf32{b_enc}>",
        f"  %next = tt.dot %a_tile, %b_tile, %cur : tensor<{mod.block_m}x{mod.block_k}xf32> * tensor<{mod.block_k}x{mod.block_n}xf32> -> tensor<{mod.block_m}x{mod.block_n}xf32>",
        "  scf.yield %next",
        "}",
    ]

    epilogue_ops = [
        "ttg.async_wait {num = 0 : i32}  // drain remaining pipeline stages",
    ]

    mod.pipelined = True
    mod.pipeline_stages = [
        MatMulPipelineStage("prologue", prologue_ops),
        MatMulPipelineStage("steady", steady_ops),
        MatMulPipelineStage("epilogue", epilogue_ops),
    ]
    return mod


def run_matmul_mlir_pipeline(
    m: int,
    n: int,
    k: int,
    *,
    name: str = "matmul_kernel",
    block_m: int = 32,
    block_n: int = 32,
    block_k: int = 16,
    swizzle: bool = True,
    num_stages: int = 2,
    sram_budget_bytes: int = 48 * 1024,
) -> tuple[MatMulIR, list[PassSnapshot]]:
    """Run all 4 hardware-aware MLIR MatMul passes and return the final IR + per-pass trace."""
    mod = MatMulIR(name=name, m=m, n=n, k=k)
    trace: list[PassSnapshot] = [PassSnapshot("input.linalg_matmul", mod.dump())]

    mod = _run_tiling_2d(copy.deepcopy(mod), block_m, block_n, block_k)
    trace.append(PassSnapshot("mlir.tiling_2d", mod.dump()))

    mod = _run_swizzle(mod, enable_swizzle=swizzle)
    trace.append(PassSnapshot("mlir.swizzle_shared", mod.dump()))

    mod = _run_multi_buffer(mod, num_stages=num_stages, sram_budget_bytes=sram_budget_bytes)
    trace.append(PassSnapshot("mlir.multi_buffer", mod.dump()))

    mod = _run_dma_pipeline(mod)
    trace.append(PassSnapshot("mlir.dma_pipeline", mod.dump()))

    return mod, trace
