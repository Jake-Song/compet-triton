"""Check the MLIR candidate ranking against independent fixed-schedule runs."""

import numpy as np
import pytest

import minitriton as mt
from minitriton.npu.matmul_npu import MatMulEpilogue
from minitriton.npu.mlir import verify_npu_ir

INTERVAL = mt.NPUSimulationOptions(sram_access_model="interval")


def check_cost(cost, stats):
    assert cost.total_cycles == stats.total_cycles
    assert cost.vmem_bytes == stats.vmem_used_bytes
    assert cost.num_stages == stats.num_stages
    assert cost.swizzle == stats.swizzled
    assert cost.mxu_compute_cycles == stats.mxu_compute_cycles
    assert cost.dma_wait_stall_cycles == stats.dma_wait_stall_cycles
    assert cost.bank_conflict_stall_cycles == stats.bank_conflict_stall_cycles
    assert cost.epilogue_cycles == stats.epilogue_cycles


@pytest.mark.parametrize("shape,ep", [
    ((64, 64, 128), MatMulEpilogue()),
    ((77, 53, 85), MatMulEpilogue("column", "relu")),
])
def test_rank_all_candidates_against_simulator(shape, ep):
    m, n, k = shape
    rng = np.random.default_rng(42)
    a = rng.standard_normal((m, k), dtype=np.float32)
    b = rng.standard_normal((k, n), dtype=np.float32)
    bias = rng.standard_normal(n, dtype=np.float32) if ep.bias == "column" else None
    expected = a @ b
    if bias is not None:
        expected = np.maximum(expected + bias, 0)
    out = np.empty_like(expected)
    selected = mt.compile_npu_matmul(*shape, cost_model=True, epilogue=ep)
    assert selected.last_stats is None
    assert len({(c.tile, c.num_stages, c.swizzle) for c in selected.cost_candidates}) == 108
    best = selected.estimated_cost
    assert f"npu.estimated_cycles = {best.total_cycles} : i64" in selected.pass_trace[1].ir_text
    assert verify_npu_ir(selected.npuir).strip() == selected.npuir.strip()
    stats = selected.run(a, b, out, bias=bias, simulation=INTERVAL)
    np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4)
    check_cost(best, stats)
    measured = []
    for cost in selected.cost_candidates:
        bm, bn, bk = cost.tile
        fixed = mt.compile_npu_matmul(*shape, block_m=bm, block_n=bn, block_k=bk,
                                      num_stages=cost.num_stages, swizzle=cost.swizzle, epilogue=ep)
        stats = fixed.run(a, b, out, bias=bias, simulation=INTERVAL)
        np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4)
        check_cost(cost, stats)
        measured.append((stats.total_cycles, stats.vmem_used_bytes))
    assert measured == sorted(measured)
    assert (best.total_cycles, best.vmem_bytes) == min(measured)
    assert any(c.total_cycles == best.total_cycles and c.vmem_bytes > best.vmem_bytes
               for c in selected.cost_candidates)


def test_pinned_parameters_and_layout_legality():
    kernel = mt.compile_npu_matmul(17, 25, 37, block_n=15, num_stages=4, cost_model=True)
    assert {c.tile[0] for c in kernel.cost_candidates} == {16, 32, 64}
    assert all(c.tile[1] == 15 and c.num_stages == 4 and not c.swizzle for c in kernel.cost_candidates)
    assert kernel.ir.swizzle_a is None and "SRAM_Layout=LINEAR" in kernel.npuasm
    with pytest.raises(ValueError, match="XOR"):
        mt.compile_npu_matmul(17, 25, 37, block_n=15, swizzle=True, cost_model=True)
    fixed = mt.compile_npu_matmul(17, 25, 37, block_m=32, block_n=16, block_k=32,
                                  swizzle=False, num_stages=1, cost_model=True)
    assert len(fixed.cost_candidates) == 1
    assert fixed.estimated_cost.tile == (32, 16, 32)
    assert not fixed.estimated_cost.swizzle and fixed.estimated_cost.num_stages == 1


def test_capacity_fallback_and_matrix_bias():
    hw = mt.NPUMatMulHWConfig(vmem_size_bytes=2048, mxu_dim=16, vpu_width=7,
                              dma_bytes_per_cycle=11, dma_startup_cycles=0, bank_conflict_penalty=2)
    ep = MatMulEpilogue("matrix", "maxnum")
    kernel = mt.compile_npu_matmul(23, 19, 33, hw=hw, cost_model=True, epilogue=ep)
    assert all(c.vmem_bytes <= 2048 for c in kernel.cost_candidates)
    assert kernel.estimated_cost.tile[2] < hw.mxu_dim
    a, b, bias = (np.ones(shape, dtype=np.float32) for shape in ((23, 33), (33, 19), (23, 19)))
    out = np.empty_like(bias)
    stats = kernel.run(a, b, out, bias=bias, simulation=INTERVAL)
    np.testing.assert_array_equal(out, a @ b + bias)
    check_cost(kernel.estimated_cost, stats)
    # The A/B pair fits with C, but the full matrix bias needs more space.
    with pytest.raises(MemoryError, match="VMEM"):
        mt.compile_npu_matmul(23, 19, 33, block_m=16, block_n=24, block_k=2,
                              num_stages=1, epilogue=ep, hw=hw, cost_model=True)


def test_dma_latency_changes_preferred_slot_count():
    def choose(startup):
        hw = mt.NPUMatMulHWConfig(dma_startup_cycles=startup, dma_bytes_per_cycle=1024)
        kernel = mt.compile_npu_matmul(32, 32, 128, block_m=32, block_n=32, block_k=16,
                                       hw=hw, cost_model=True)
        return kernel.estimated_cost

    assert choose(0).num_stages == 2
    assert choose(100).num_stages == 3
    with pytest.raises(ValueError, match="positive"):
        mt.compile_npu_matmul(32, 32, 128, hw=mt.NPUMatMulHWConfig(dma_bytes_per_cycle=0), cost_model=True)
