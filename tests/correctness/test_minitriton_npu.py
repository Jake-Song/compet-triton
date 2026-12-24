"""Tests for MiniTriton NPU backend (TTIR -> SRAM Tiling -> Static VMEM -> DMA Double-Buffer VLIW -> Simulator)."""

from __future__ import annotations

import numpy as np
import pytest

import minitriton as mt
import minitriton.language as tl
from minitriton.npu import CompiledNPUKernel, NPUModule, NPURuntime, NPUTargetConfig


@mt.jit
def npu_add_kernel(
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
    "n_elements,block_size,tile_elems,expect_double_buf",
    [
        (4096, 1024, 256, True),   # 4 sub-tiles -> 3-stage ping-pong VLIW double-buffering
        (1003, 512, 128, True),    # odd tail size -> exact DMA bounds clamping
        (17, 64, 64, False),       # single sub-tile -> single-buffered schedule
        (98432, 1024, 256, True),  # large vector across 97 blocks
    ],
)
def test_npu_pipeline_and_simulator_correctness(
    n_elements: int,
    block_size: int,
    tile_elems: int,
    expect_double_buf: bool,
) -> None:
    rng = np.random.default_rng(123)
    x = rng.standard_normal(n_elements, dtype=np.float32)
    y = rng.standard_normal(n_elements, dtype=np.float32)
    out = np.empty_like(x)

    cfg = NPUTargetConfig(tile_elems=tile_elems, vmem_size_bytes=32 * 1024)
    grid = (_cdiv(n_elements, block_size),)
    compiled = npu_add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=block_size, target="npu", npu_config=cfg)
    assert isinstance(compiled, CompiledNPUKernel)

    # Verify all four NPU passes
    pass_names = [s.pass_name for s in compiled.npu_pass_trace]
    assert pass_names == [
        "ttir.lower_to_npuir",
        "npu.sram_tiling",
        "npu.static_sram_alloc",
        "npu.dma_double_buffer_vliw",
    ]
    assert compiled.double_buffered is expect_double_buf
    assert compiled.total_vmem_bytes <= cfg.vmem_size_bytes

    # Verify the scheduled module and its assembly listing
    assert "DMA.LD.ASYNC" in compiled.npuasm
    assert "VPU.VADD.F32" in compiled.npuasm
    assert "DMA.ST.ASYNC" in compiled.npuasm
    assert "SYNC.BARRIER" in compiled.npuasm
    assert isinstance(compiled.ir, NPUModule)
    assert compiled.ir.dump() == compiled.npuir == compiled.npu_pass_trace[-1].ir_text

    # Verify numerical accuracy
    np.testing.assert_allclose(out, x + y, atol=0.0, rtol=0.0)

    # Verify double-buffering genuinely hides latency (faster than unpipelined cycles)
    stats = compiled.last_sim_stats
    assert stats is not None
    assert stats.dma_bytes_read == n_elements * 4 * 2
    assert stats.dma_bytes_written == n_elements * 4
    if expect_double_buf:
        assert stats.vliw_cycles < stats.unpipelined_cycles
        assert stats.pipeline_speedup > 1.1


def test_runtime_executes_compiled_schedule_directly():
    x = np.arange(71, dtype=np.float32)
    y = np.ones_like(x)
    out = np.empty_like(x)
    args = [x, y, out, x.size]
    kernel = npu_add_kernel.compile(*args, BLOCK_SIZE=64)
    stats = NPURuntime().execute(kernel, (2, 1, 1), args, trace=True)
    np.testing.assert_array_equal(out, x + y)
    assert stats.blocks_executed == 2
    assert stats.dma_bytes_written == out.nbytes

    # Reuse the same schedule with different inputs through the public launch API.
    out.fill(0)
    replay = kernel.launch(2, [y, y, out, x.size], trace=True)
    np.testing.assert_array_equal(out, y + y)
    assert replay == stats
    assert replay.timeline == stats.timeline


def test_npu_vmem_overflow_raises_memory_error() -> None:
    x = np.zeros(1024, dtype=np.float32)
    y = np.zeros(1024, dtype=np.float32)
    out = np.zeros(1024, dtype=np.float32)

    # 3 tensors * 2 ping-pong slots * 256 elems * 4B = 6144B > 4096B -> must fail at static SRAM allocation!
    tiny_npu = NPUTargetConfig(vmem_size_bytes=4096, tile_elems=256)
    with pytest.raises(MemoryError, match="NPU VMEM overflow"):
        npu_add_kernel.compile(x, y, out, 1024, BLOCK_SIZE=1024, target="npu", npu_config=tiny_npu)


@pytest.mark.parametrize("target", ["cuda", "gpu"])
def test_unsupported_target_is_rejected(target):
    x = np.zeros(16, dtype=np.float32)
    with pytest.raises(ValueError, match="Unsupported target"):
        npu_add_kernel.compile(x, x, x, 16, BLOCK_SIZE=16, target=target)
