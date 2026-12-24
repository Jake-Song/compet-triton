"""L4 physical placement, live ranges, spill traffic and panel selection."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

import minitriton as mt
from examples.npu_memory import branches
from minitriton.frontend.ast_to_ttir import ParamSpec
from minitriton.ir.types import F32, I32, PointerType
from minitriton.npu.mlir import verify_npu_ir

INTERVAL = mt.NPUSimulationOptions(sram_access_model="interval")


def run_branches(capacity=8192, *, width=128, reuse=True, spill=True):
    cfg = mt.NPUTargetConfig(tile_elems=width, vmem_size_bytes=capacity, allow_spill=spill, bank_aware=False)
    params = [ParamSpec(key, PointerType(F32), None) for key in ("x", "out")]
    params.append(ParamSpec("n", I32, None))
    kernel = mt.compile_npu_kernel(branches.fn, params, {"BLOCK_SIZE": 4 * width},
                                   npu_config=cfg, reuse_intermediate_buffers=reuse)
    # Two blocks. The last DMA moves less than a full tile.
    x = np.random.default_rng(55).standard_normal(8 * width - 3, dtype=np.float32)
    out = np.full(x.size + 5, -1000, dtype=np.float32)
    base = x + 1
    stats = kernel.launch(2, [x, out, len(x)], simulation=INTERVAL)
    np.testing.assert_array_equal(out[:x.size], (base + 2) + (base - 3) + base)
    np.testing.assert_array_equal(out[x.size:], -1000)
    assert stats.vmem_used_bytes == kernel.total_vmem_bytes <= capacity
    assert stats.spill_storage_bytes == kernel.memory_plan.spill_bytes
    for a, b in combinations(kernel.memory_plan.buffers, 2):
        if a.space != b.space or a.end < b.begin or b.end < a.begin:
            continue
        assert (a.offset_bytes + a.size_bytes <= b.offset_bytes or
                b.offset_bytes + b.size_bytes <= a.offset_bytes)
    return kernel


def test_dag_last_consumer_and_dma_lifetimes():
    dedicated = run_branches(reuse=False)
    kernel = run_branches()
    plan = kernel.memory_plan
    assert kernel.total_vmem_bytes == plan.peak_live_bytes == 6 * 512
    assert dedicated.total_vmem_bytes == 12 * 512
    assert kernel.double_buffered and not plan.serial
    assert plan.padding_bytes == plan.spill_bytes == 0
    source, base, left, right, joined, final = [v for v in plan.buffers if v.tile == 0]
    assert base.begin < left.begin < right.begin < joined.begin <= base.end < final.begin
    assert base.offset_bytes == final.offset_bytes
    assert left.end < joined.begin and left.offset_bytes == joined.offset_bytes
    # Input of tile 1 starts before the current VPU finishes; tile 0's
    # output remains live until its asynchronous store retires.
    next_input, next_base, *_ = [v for v in plan.buffers if v.tile == 1]
    assert next_input.begin < source.end
    assert next_base.begin < final.end
    assert next_base.offset_bytes != final.offset_bytes
    for snapshot in kernel.npu_pass_trace:
        assert verify_npu_ir(snapshot.ir_text).strip() == snapshot.ir_text.strip()


def test_compact_aligned_slots_and_no_trailing_padding():
    width = 8
    cap = 5 * 64 + 4 * width
    kernel = run_branches(cap, width=width, spill=False)
    plan = kernel.memory_plan
    assert plan.padding_bytes == 5 * (64 - 4 * width)
    assert kernel.total_vmem_bytes == plan.peak_live_bytes + plan.padding_bytes == cap
    assert {v.offset_bytes for v in plan.buffers} == set(range(0, 6 * 64, 64))
    with pytest.raises(MemoryError, match="VMEM overflow"):
        run_branches(cap - 1, width=width, spill=False)


def test_overflow_serial_fallback_then_private_spill_with_tail():
    pipeline = run_branches().last_sim_stats
    serial = run_branches(1536)
    kernel = run_branches(1024)
    result = kernel.last_sim_stats
    assert not serial.double_buffered and not kernel.double_buffered
    assert serial.memory_plan.serial and kernel.memory_plan.serial
    assert serial.memory_plan.spill_bytes == serial.last_sim_stats.spill_cycles == 0
    assert kernel.memory_plan.spill_bytes == 512
    assert kernel.npuir.count('"npu.spill"') == kernel.npuir.count('"npu.reload"') == 4
    assert "DMA.SPILL" in kernel.npuasm and "DMA.RELOAD" in kernel.npuasm
    assert {b.offset_bytes for b in kernel.memory_plan.buffers if b.space == "hbm"} == {0}
    nbytes = (8 * 128 - 3) * 4
    assert result.spill_bytes_written == result.spill_bytes_read == nbytes
    assert result.dma_bytes_written == result.dma_bytes_read == 2 * nbytes
    assert result.spill_cycles == 2 * 8 * (kernel.target.dma_startup_cycles + 8)
    # In addition to local DMA, each spill and reload crosses the HBM port.
    hbm_cycles_per_tile = 512 // kernel.target.hardware.fabric.hbm.bytes_per_cycle
    assert result.vliw_cycles == serial.last_sim_stats.vliw_cycles + result.spill_cycles + 2 * 8 * hbm_cycles_per_tile
    assert serial.last_sim_stats.vliw_cycles > pipeline.vliw_cycles
    for snapshot in kernel.npu_pass_trace:
        assert verify_npu_ir(snapshot.ir_text).strip() == snapshot.ir_text.strip()
    with pytest.raises(MemoryError, match="simultaneous operands"):
        run_branches(1023)
    with pytest.raises(MemoryError, match="VMEM overflow"):
        run_branches(1024, spill=False)


@mt.jit
def reread_input(x, y, out, n, BLOCK_SIZE: mt.constexpr):
    i = mt.program_id(0) * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    a = mt.load(x + i, mask=i < n)
    b = mt.load(y + i, mask=i < n)
    t = a + b
    u = t - b
    mt.store(out + i, u + a, mask=i < n)


def test_clean_input_is_reread_without_spilling():
    x, y = np.random.default_rng(1).standard_normal((2, 1003), dtype=np.float32)
    out = np.empty_like(x)
    hw = mt.NPUTargetConfig(vmem_size_bytes=1024, tile_elems=128, allow_spill=True)
    kernel = reread_input[(2,)](x, y, out, len(x), BLOCK_SIZE=512, target="npu", npu_config=hw)
    np.testing.assert_array_equal(out, (x + y) - y + x)
    assert kernel.last_sim_stats.input_reread_bytes == x.nbytes
    assert kernel.last_sim_stats.dma_bytes_read == 3 * x.nbytes
    assert kernel.last_sim_stats.spill_bytes_written == kernel.memory_plan.spill_bytes == 0


def test_verifier_rejects_live_overlap_and_corrupt_spill():
    source = run_branches().npuir
    with pytest.raises(ValueError, match="overlapping live"):
        verify_npu_ir(source.replace("offset = 1536", "offset = 1024", 1))
    with pytest.raises(ValueError, match="buffer lifetime"):
        verify_npu_ir(source.replace("live_begin = 0", "live_begin = 1", 1))
    source = run_branches(1024).npuir
    with pytest.raises(ValueError, match="out-of-bounds"):
        verify_npu_ir(source.replace("hbm_offset = 0", "hbm_offset = 512", 1))
    with pytest.raises(ValueError, match="step order"):
        verify_npu_ir(source.replace("step = 2", "step = 1", 1))
    with pytest.raises(ValueError, match="allocation statistics"):
        verify_npu_ir(source.replace("npu.peak_live_bytes = 1024 : i64, ", ""))
    with pytest.raises(ValueError, match="tile shape"):
        verify_npu_ir(source.replace("npu.block = 512", "npu.block = 1024"))
    with pytest.raises(ValueError, match="memory fallback"):
        verify_npu_ir(source.replace("npu.reuse = 1", "npu.reuse = 0"))
    with pytest.raises(ValueError, match="final vector store"):
        lines = source.splitlines()
        del lines[max(i for i, line in enumerate(lines) if '"npu.dma_store"' in line)]
        verify_npu_ir("\n".join(lines))


@mt.jit
def repeated_reload(x, out, n, BLOCK_SIZE: mt.constexpr):
    i = mt.program_id(0) * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    a = mt.load(x + i, mask=i < n)
    b = a + 1.0
    c = b + 2.0
    d = c + 3.0
    e = d + 4.0
    mt.store(out + i, e + d + c + b + c + d + b, mask=i < n)


def test_overlapping_hbm_lifetimes_keep_one_backing_copy_per_value():
    x = np.arange(99, dtype=np.float32)
    out = np.empty_like(x)
    hw = mt.NPUTargetConfig(tile_elems=128, vmem_size_bytes=1024, allow_spill=True)
    kernel = repeated_reload[(1,)](x, out, len(x), BLOCK_SIZE=128, target="npu", npu_config=hw)
    np.testing.assert_array_equal(out, 7 * x + 30)
    stats = kernel.last_sim_stats
    assert stats.spill_storage_bytes == 3 * 512
    assert stats.spill_bytes_written == 3 * x.nbytes
    assert stats.spill_bytes_read == 5 * x.nbytes
    with pytest.raises(ValueError, match="overlapping live buffers"):
        verify_npu_ir(kernel.npuir.replace("hbm_offset = 512", "hbm_offset = 0", 1))


@pytest.mark.parametrize("shape,promote", [((32, 256, 256), "shared_a"), ((256, 32, 256), "shared_b")])
def test_promotion_respects_reuse_capacity_and_transfer_cost(shape, promote):
    hw = mt.NPUMatMulHWConfig(shared_sram_bytes=32768, dma_bytes_per_cycle=16,
                              sram=mt.NPUSRAMConfig(read_ports=2, write_ports=2),
                              fabric=mt.NPUFabricConfig(hbm_bytes_per_cycle=256))
    slow = mt.compile_npu_matmul(*shape, hw=hw, memory_policy="auto")
    fast = mt.compile_npu_matmul(*shape, hw=replace(hw, dma_bytes_per_cycle=64), memory_policy="auto")
    assert {c.memory_policy for c in slow.cost_candidates} == {"direct", promote}
    assert slow.grid.memory_policy == promote
    assert fast.grid.memory_policy == "direct"
    assert slow.estimated_cost.hbm_bytes_read < fast.estimated_cost.hbm_bytes_read
    for kernel in (slow, fast):
        m, n, k = shape
        rng = np.random.default_rng(8)
        a = rng.standard_normal((m, k), dtype=np.float32)
        b = rng.standard_normal((k, n), dtype=np.float32)
        out = np.empty((m, n), dtype=np.float32)
        stats = kernel.run(a, b, out, simulation=INTERVAL)
        np.testing.assert_allclose(out, a @ b, atol=1e-4, rtol=1e-4)
        assert stats.total_cycles == kernel.estimated_cost.total_cycles
        assert stats.hbm_bytes_read == kernel.estimated_cost.hbm_bytes_read
        assert stats.shared_sram_used_bytes == kernel.estimated_cost.shared_sram_bytes
        assert stats.shared_bytes_read == (8 * 32768 if kernel is slow else 0)
    with pytest.raises(MemoryError, match="shared SRAM"):
        mt.compile_npu_matmul(*shape, hw=hw, memory_policy="shared")


@pytest.mark.usefixtures("interval_autotune")
def test_autotune_executes_each_placement_with_split_k_and_edges():
    hw = mt.NPUMatMulHWConfig(num_cores=3, shared_sram_bytes=4 * 53 * (64 + 41))
    kernel = mt.compile_npu_matmul(69, 41, 53, block_m=32, block_n=32, block_k=16,
                                   swizzle=True, num_stages=2, split_k=2, hw=hw,
                                   tail_policy="shrink", autotune=True, memory_policy="auto",
                                   epilogue=mt.MatMulEpilogue("matrix", "relu"))
    assert {t.candidate.memory_policy for t in kernel.autotune_results} == {
        "direct", "shared_a", "shared_b", "shared"
    }
    for trial in kernel.autotune_results:
        cost, stats = trial.candidate, trial.stats
        assert cost.memory_policy == stats.memory_policy
        assert cost.hbm_bytes_read == stats.hbm_bytes_read
        assert cost.shared_sram_bytes == stats.shared_sram_used_bytes <= hw.shared_sram_bytes
        assert cost.total_cycles == stats.total_cycles
    assert kernel.estimated_cost.total_cycles == min(t.stats.total_cycles for t in kernel.autotune_results)


def test_promotion_requires_reuse_inside_a_group_unless_pinned():
    hw = mt.NPUMatMulHWConfig(shared_sram_bytes=4 * 64 * (32 + 32))
    auto = mt.compile_npu_matmul(64, 64, 64, hw=hw, memory_policy="auto")
    # Sharing both panels would leave space for just one output tile per group.
    assert {c.memory_policy for c in auto.cost_candidates} == {"direct", "shared_a", "shared_b"}
    both = mt.compile_npu_matmul(64, 64, 64, hw=hw, memory_policy="shared")
    assert both.grid.memory_policy == "shared" and both.grid.group == (1, 1)
    empty = mt.compile_npu_matmul(64, 64, 64, memory_policy="auto")
    assert empty.grid.memory_policy == "direct" and empty.estimated_cost.shared_sram_bytes == 0


def test_promotion_legality_and_verifier():
    hw = mt.NPUMatMulHWConfig(shared_sram_bytes=8192)
    kernel = mt.compile_npu_matmul(32, 128, 64, hw=hw, memory_policy="shared_a")
    assert "shared[A," in kernel.npuasm and "hbm[B," in kernel.npuasm
    assert verify_npu_ir(kernel.npuir).strip() == kernel.npuir.strip()
    with pytest.raises(ValueError, match="exceeds shared SRAM"):
        verify_npu_ir(kernel.npuir.replace("npu.promotion = 1", "npu.promotion = 3"))
    with pytest.raises(ValueError, match="memory_policy"):
        mt.compile_npu_matmul(32, 128, 64, memory_policy="invalid")
    with pytest.raises(MemoryError, match="shared SRAM"):
        mt.compile_npu_matmul(32, 128, 64, memory_policy="shared_a")


def test_reuse_expired_input_keeps_the_dma_pipeline():
    full = run_branches()
    compact = run_branches(2560)
    assert compact.memory_plan.compact_inputs and not compact.memory_plan.serial
    assert compact.double_buffered and compact.total_vmem_bytes == 2560
    assert compact.last_sim_stats.vliw_cycles == full.last_sim_stats.vliw_cycles
    assert compact.last_sim_stats.spill_storage_bytes == 0
    assert compact.last_sim_stats.dma_bytes_read == full.last_sim_stats.dma_bytes_read


@mt.jit
def copy_tile(x, out, n, BLOCK_SIZE: mt.constexpr):
    i = mt.program_id(0) * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    mt.store(out + i, mt.load(x + i, mask=i < n), mask=i < n)


@pytest.mark.parametrize("reuse", [True, False])
def test_direct_copy_lives_until_store_completion(reuse):
    params = [ParamSpec(key, PointerType(F32), None) for key in ("x", "out")]
    params.append(ParamSpec("n", I32, None))
    kernel = mt.compile_npu_kernel(copy_tile.fn, params, {"BLOCK_SIZE": 1024},
                                   reuse_intermediate_buffers=reuse)
    x = np.arange(1003, dtype=np.float32)
    out = np.empty_like(x)
    kernel.launch(1, [x, out, len(x)])
    np.testing.assert_array_equal(out, x)
    assert kernel.total_vmem_bytes == 3 * 256 * 4
