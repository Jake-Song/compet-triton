"""Physical SRAM addressing, contention and MLIR bank-aware placement."""

from dataclasses import replace

import numpy as np
import pytest

import minitriton as mt
from minitriton.npu.mlir import verify_npu_ir
from tests.simulation import INTERVAL


@mt.jit
def add(x, y, out, n, BLOCK_SIZE: mt.constexpr):
    i = mt.program_id(0) * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    a = mt.load(x + i, mask=i < n)
    b = mt.load(y + i, mask=i < n)
    mt.store(out + i, a + b, mask=i < n)


def test_read_and_write_ports_are_independent():
    hw = mt.NPUSRAMConfig(banks=4, read_ports=2)
    assert [hw.bank(i * 4) for i in range(6)] == [0, 1, 2, 3, 0, 1]
    assert hw.stalls([0, 16, 32, 4]) == 1
    assert hw.stalls([0, 16, 32, 4], write=True) == 2
    assert hw.contiguous([0, 16], 5, width=4) == 0
    with pytest.raises(ValueError, match="aligned"):
        hw.bank(3)
    for key in ("banks", "read_ports", "write_ports", "lanes"):
        with pytest.raises(ValueError):
            mt.NPUSRAMConfig(**{key: 0})


@pytest.mark.parametrize("bk", [16, 32])
def test_padding_reduces_conflicts_within_vmem_budget(bk):
    x = np.ones((32, 128), dtype=np.float32)
    out = np.empty((32, 32), dtype=np.float32)

    def run(aware, cap=65536, ports=1):
        hw = mt.NPUMatMulHWConfig(vmem_size_bytes=cap, sram=mt.NPUSRAMConfig(read_ports=ports, write_ports=ports))
        kernel = mt.compile_npu_matmul(32, 32, 128, block_m=32, block_n=32, block_k=bk,
                                       num_stages=2, swizzle=True, hw=hw, cost_model=True, bank_aware=aware)
        s = kernel.run(x, x.T, out, trace=True, simulation=INTERVAL)
        np.testing.assert_array_equal(out, 128)
        for key in ("total_cycles", "bank_padding_bytes", "bank_write_stall_cycles", "bank_conflict_stall_cycles"):
            assert getattr(s, key) == getattr(kernel.estimated_cost, key)
        assert sum(e.bank_stall_cycles for e in s.timeline) == s.bank_write_stall_cycles + s.bank_conflict_stall_cycles
        return kernel, s

    _, plain = run(False)
    kernel, optimized = run(True)
    assert plain.bank_padding_bytes == optimized.bank_write_stall_cycles == 0
    assert optimized.bank_padding_bytes == 64
    assert plain.bank_write_stall_cycles > 0
    assert optimized.total_cycles < plain.total_cycles
    if bk == 32:
        assert optimized.bank_conflict_stall_cycles == 0
        assert run(True, ports=2)[1].bank_padding_bytes == 0
    assert run(True, cap=plain.vmem_used_bytes)[1].bank_padding_bytes == 0
    with pytest.raises(ValueError, match="bank padding"):
        verify_npu_ir(kernel.npuir.replace("npu.bank_padding = 64", "npu.bank_padding = 0"))


def test_vector_stride_preserves_alignment_and_tail_mask():
    x = np.arange(1003, dtype=np.float32)
    out = np.empty_like(x)
    results = []
    for aware, cap in [(False, 4096), (True, 4096), (True, 3072)]:
        hw = mt.NPUTargetConfig(tile_elems=128, vmem_size_bytes=cap, sram=mt.NPUSRAMConfig(),
                                bank_aware=aware, dma_startup_cycles=0, dma_bytes_per_cycle=1024,
                                bank_conflict_penalty=1, vpu_op_latency=4)
        kernel = add.compile(x, x, out, len(x), BLOCK_SIZE=512, target="npu", npu_config=hw)
        stats = kernel.launch(2, [x, x, out, len(x)], trace=True, simulation=INTERVAL)
        np.testing.assert_array_equal(out, x + x)
        assert all(b.offset_bytes % 64 == 0 for b in kernel.memory_plan.buffers)
        assert stats.dma_bytes_written == x.nbytes
        assert sum(e.bank_stall_cycles for e in stats.timeline) == stats.bank_read_stall_cycles
        # The pipelined VPU releases read ports before writeback. In serial
        # mode it holds both directions for the original full service time.
        serial = kernel.launch(2, [x, x, out, len(x)], simulation=replace(INTERVAL, vpu_pipelining=False))
        assert stats.vliw_cycles < serial.vliw_cycles
        results.append((stats, serial))
    (plain, plain_serial), (padded, padded_serial), (constrained, constrained_serial) = results
    assert constrained.vmem_used_bytes == plain.vmem_used_bytes < padded.vmem_used_bytes
    assert constrained.bank_read_stall_cycles == plain.bank_read_stall_cycles > padded.bank_read_stall_cycles == 0
    assert padded.vliw_cycles < plain.vliw_cycles == constrained.vliw_cycles
    assert padded_serial.vliw_cycles < plain_serial.vliw_cycles == constrained_serial.vliw_cycles


def test_matrix_bank_probe_matches_isa_read_and_write_stalls():
    sram = mt.NPUSRAMConfig()
    hw = mt.NPUMatMulHWConfig(sram=sram, bank_conflict_penalty=3)
    k = mt.compile_npu_matmul(32, 32, 32, hw=hw, block_k=32, swizzle=False,
                              num_stages=1, bank_aware=False, cost_model=True)
    read, write = sram.matrix(k.a_slot_offsets[0], k.b_slot_offsets[0], 32, 32, 32, 32, 32, None, None)
    assert (read, write) == (31, 1)
    x = np.ones((32, 32), "f")
    stats = k.run(x, x, np.empty_like(x), simulation=INTERVAL)
    assert stats.bank_conflict_stall_cycles == k.estimated_cost.bank_conflict_stall_cycles == 3 * read
    assert stats.bank_write_stall_cycles == k.estimated_cost.bank_write_stall_cycles == 3 * write
