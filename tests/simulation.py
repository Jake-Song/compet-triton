"""Explicit timing for static cost comparisons and interval-specific tests."""

import numpy as np

import minitriton as mt
from mininpu import NPUSimulationOptions

INTERVAL = NPUSimulationOptions(sram_access_model="interval")


def replay_interval(kernel, candidate):
    """Replay one pinned schedule for comparisons with the static GEMM model.

    The original autotune trial keeps its default cycle timing and ranking.
    """
    ir = kernel.ir
    bm, bn, bk = candidate.tile
    fixed = mt.compile_npu_matmul(
        ir.m, ir.n, ir.k, hw=kernel.hw, epilogue=kernel.epilogue,
        block_m=bm, block_n=bn, block_k=bk, num_stages=candidate.num_stages,
        swizzle=candidate.swizzle, split_k=candidate.split_k,
        tail_policy="shrink" if kernel.grid.shrink else "pad",
        memory_policy=candidate.memory_policy, input_reuse=candidate.input_reuse,
        output_stages=candidate.output_stages, core_mapping=candidate.core_mapping,
        noc_routing=candidate.noc_routing, weight_packing=candidate.weight_packing,
        multicast=candidate.multicast, prefetch_distance=candidate.prefetch_distance,
    )
    a = np.ones((ir.m, ir.k), "f")
    b = np.ones((ir.k, ir.n), "f")
    out = np.full((ir.m, ir.n), np.nan, "f")
    bias_shape = ir.n if kernel.epilogue.bias == "column" else out.shape
    bias = None if kernel.epilogue.bias == "none" else np.ones(bias_shape, "f")
    stats = fixed.run(a, b, out, bias=bias, simulation=INTERVAL)
    np.testing.assert_array_equal(out, ir.k + (bias is not None))
    assert stats.total_cycles == candidate.total_cycles
    return stats
