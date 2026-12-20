"""Build standalone matrix and vector NPU profiles in build/npu/."""

from pathlib import Path

import numpy as np

import minitriton as mt
from examples.npu_memory import branches


def matrix_demo(directory):
    hw = mt.NPUMatMulHWConfig(num_cores=4, dma_channels=2, dma_queue_depth=3,
                              sram=mt.NPUSRAMConfig(), fabric=mt.NPUFabricConfig(memory_node=3))
    m, n, k = 65, 96, 83
    kernel = mt.compile_npu_matmul(
        m, n, k, hw=hw, tail_policy="shrink", input_reuse="auto", output_stages=None,
        core_mapping="auto", autotune_top_k=12, epilogue=mt.MatMulEpilogue("column", "relu"),
    )
    rng = np.random.default_rng(37)
    a, b = (rng.standard_normal(shape, dtype=np.float32) for shape in ((m, k), (k, n)))
    bias = rng.standard_normal(n, dtype=np.float32)
    out = np.empty((m, n), dtype=np.float32)
    stats = kernel.run(a, b, out, bias=bias, trace=True)
    np.testing.assert_allclose(out, np.maximum(a @ b + bias, 0), atol=1e-4, rtol=1e-4)
    tuning = kernel.tuning_summary
    assert tuning.winner_cycles == stats.total_cycles
    print(f"Matmul M={m} N={n} K={k}, {tuning.evaluated_count}/{tuning.candidate_count} trials")
    print(f"Static choice {tuning.baseline_cycles} -> tuned {tuning.winner_cycles} cycles, "
          f"mean absolute prediction error {tuning.mean_absolute_error_pct:.2f}%")
    print(mt.write_npu_timeline(kernel, directory / "matrix.html"))


def vector_demo(directory):
    x = np.arange(1003, dtype=np.float32)
    out = np.empty_like(x)
    cfg = mt.NPUTargetConfig(tile_elems=128, sram=mt.NPUSRAMConfig())
    kernel = branches.compile(x, out, len(x), BLOCK_SIZE=512, target="npu", npu_config=cfg)
    stats = kernel.launch(2, [x, out, len(x)], trace=True)
    np.testing.assert_array_equal(out, 3 * x + 2)
    profile = mt.profile_npu(stats)
    print(f"Vector N={len(x)}, {stats.vliw_cycles} cycles, "
          f"DMA and VPU overlap {profile.cores[0].dma_compute_overlap_cycles} cycles")
    print(mt.write_npu_timeline(kernel, directory / "vector.html"))


if __name__ == "__main__":
    output = Path("build/npu")
    matrix_demo(output)
    vector_demo(output)
