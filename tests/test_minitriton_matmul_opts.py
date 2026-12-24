"""Native NPU MatMul tiling, layout, buffering and DMA scheduling."""

import numpy as np
import pytest

import minitriton as mt


def test_native_matmul_passes():
    kernel = mt.compile_npu_matmul(128, 128, 128, num_stages=3, swizzle=True)
    stages = {s.pass_name: s.ir_text for s in kernel.pass_trace}
    assert list(stages) == ["npu.matmul", "npu.tile", "npu.layout", "npu.allocate", "npu.pipeline"]
    assert "phase_a = 16" in stages["npu.layout"]
    assert "memref<3x32x16xf32>" in stages["npu.allocate"]
    assert "memref<3x16x32xf32>" in stages["npu.allocate"]
    assert kernel.npuir.count('"npu.mxu_matmul"') == 8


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
        sram=mt.NPUSRAMConfig(read_ports=2, write_ports=2),
        fabric=mt.NPUFabricConfig(hbm_bytes_per_cycle=256),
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
        stats = compiled.run(a, b, c, simulation=mt.NPUSimulationOptions(sram_access_model="interval"))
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
