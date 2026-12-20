"""Real PyTorch and Triton frontends, common MLIR and CPU NPU simulator."""

import pytest
import torch

import minitriton as mt

pytest.importorskip("iree.compiler")
triton = pytest.importorskip("triton")
import triton.language as tl

from examples.npu_frontends import Projection, projection_kernel


def inputs(m=35, n=21, k=49):
    generator = torch.Generator().manual_seed(1234)
    return tuple(torch.randn(shape, generator=generator) for shape in [(m, k), (k, n), (n,)])


@pytest.mark.parametrize("shape", [(35, 21, 49), (5, 7, 8), (64, 32, 32)])
def test_same_linalg_and_npu_execution(shape):
    data = inputs(*shape)
    model = Projection()
    graph = mt.compile_torch(model, *data)
    kernel = mt.compile_triton(projection_kernel, *data)
    assert "torch.aten.matmul" in graph.pass_trace[1].ir_text
    assert "tt.dot" in kernel.pass_trace[0].ir_text
    assert graph.linalg == kernel.linalg
    assert graph.npuir == kernel.npuir
    assert any(s.pass_name == "linalg.to_npu" for s in graph.pass_trace)
    assert graph.kernel.npuasm == kernel.kernel.npuasm
    assert '"npu.vpu_bias"' in graph.npuir and '"npu.vpu_relu"' in graph.npuir
    for program in (graph, kernel):
        raw = next(s.ir_text for s in program.pass_trace if s.pass_name == "input.linalg")
        assert raw.count("linalg.generic") == 2
        assert program.linalg.count("linalg.generic") == 1
        asm = program.kernel.npuasm
        assert asm.index("MXU.MATMUL") < asm.index("VPU.VADD") < asm.index("VPU.VMAX") < asm.index("DMA.ST")
        assert asm.count("DMA.ST") == 1
        for args in (data, (-data[0], data[1], data[2] + 1)):
            torch.testing.assert_close(program(*args, trace=True), model(*args), atol=1e-4, rtol=1e-4)
        assert program.kernel.last_stats.epilogue_cycles > 0
        assert program.kernel.last_stats.timeline[-1].resource == "DMA_ST"
    assert graph.kernel.last_stats.timeline == kernel.kernel.last_stats.timeline
    assert graph.kernel.ir.num_stages == min(3, (shape[2] + 15) // 16)


def test_dynamo_backend():
    data = inputs()
    model = Projection()
    compiled = torch.compile(model, backend=mt.npu_backend, fullgraph=True, dynamic=False)
    torch.testing.assert_close(compiled(*data), model(*data), atol=1e-4, rtol=1e-4)


class Matmul(torch.nn.Module):
    def forward(self, a, b):
        return torch.matmul(a, b)


def test_exported_program_and_vmem_policy():
    a, b, _ = inputs()
    exported = torch.export.export(Matmul(), (a, b))
    hw = mt.NPUMatMulHWConfig(vmem_size_bytes=10 * 1024)
    program = mt.compile_torch(exported, a, b, hw=hw)
    assert program.kernel.ir.num_stages == 1
    assert program.kernel.total_vmem_bytes == 8192
    assert "VPU" not in program.kernel.npuasm
    torch.testing.assert_close(program(a, b), a @ b, atol=1e-4, rtol=1e-4)
    with pytest.raises(MemoryError, match="VMEM"):
        mt.compile_torch(exported, a, b, tile=(32, 32, 16), hw=hw, num_stages=2)
    with pytest.raises(ValueError, match="static shapes"):
        program(a[:4], b)


def test_matrix_bias_reuses_dead_slots_and_applies_once():
    class Add(torch.nn.Module):
        def forward(self, x, w, d):
            return x @ w + d

    a, b, _ = inputs()
    bias = torch.full((a.shape[0], b.shape[1]), -3.0)
    program = mt.compile_torch(Add(), a, b, bias, num_stages=1)
    assert program.kernel.total_vmem_bytes == 8192
    torch.testing.assert_close(program(a, b, bias), a @ b + bias, atol=1e-4, rtol=1e-4)


@triton.jit
def block_mm(
    a, b, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    i, j = tl.program_id(0) * BM, tl.program_id(1) * BN
    acc = tl.zeros((BM, BN), tl.float32)
    for t in range(0, K, BK):
        pa = tl.make_block_ptr(a, (M, K), (K, 1), (i, t), (BM, BK), (1, 0))
        pb = tl.make_block_ptr(b, (K, N), (N, 1), (t, j), (BK, BN), (1, 0))
        x = tl.load(pa, boundary_check=(0, 1), padding_option="zero")
        y = tl.load(pb, boundary_check=(0, 1), padding_option="zero")
        acc = tl.dot(x, y, acc, input_precision="ieee")
    pc = tl.make_block_ptr(c, (M, N), (N, 1), (i, j), (BM, BN), (1, 0))
    tl.store(pc, acc, boundary_check=(0, 1))


def test_explicit_kernel_tile_is_preserved():
    a, b, _ = inputs()
    program = mt.compile_triton(block_mm, a, b, tile=(16, 32, 32), swizzle=False)
    ir = program.kernel.ir
    assert (ir.block_m, ir.block_n, ir.block_k) == (16, 32, 32)
    assert ir.swizzle_a is None
    torch.testing.assert_close(program(a, b), a @ b, atol=1e-4, rtol=1e-4)


def test_reject_semantic_changes():
    class Subtract(torch.nn.Module):
        def forward(self, x, w, bias):
            return torch.relu(x @ w - bias)

    data = inputs()
    with pytest.raises(ValueError, match="Unsupported Linalg"):
        mt.compile_torch(Subtract(), *data)
    with pytest.raises(TypeError, match="FP32"):
        mt.compile_triton(projection_kernel, *(x.half() for x in data))
    with pytest.raises(ValueError, match="contiguous"):
        mt.compile_torch(Matmul(), data[0].T, data[1])
    with pytest.raises(ValueError, match="inference"):
        mt.compile_torch(Projection(), data[0].requires_grad_(), *data[1:])


def test_reject_unrecognized_ttir():
    from minitriton.frontend.triton import _match_gemm, _ttir

    shapes = tuple(tuple(x.shape) for x in inputs())
    tile = (32, 32, 16)
    text = _ttir(projection_kernel, shapes, tile)
    for original, changed in [
        ("padding = 1", "padding = 2"),
        ("arith.addf", "arith.subf"),
        ("tt.get_program_id x", "tt.get_program_id y"),
        ("boundaryCheck", "ignored"),
        ("tt.dot ", "tt.dot inputPrecision = tf32 "),
    ]:
        assert original in text
        with pytest.raises(ValueError):
            _match_gemm(text.replace(original, changed), shapes, tile)


@triton.jit
def vector_add(x, y, out, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    a = tl.load(x + offsets, mask=mask)
    b = tl.load(y + offsets, mask=mask, other=0.)
    tl.store(out + offsets, a + b, mask=mask)


@triton.jit
def vector_affine(x, w, b, out, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    a = tl.load(x + offsets, mask=mask)
    weight = tl.load(w + offsets, mask=mask)
    bias = tl.load(b + offsets, mask=mask)
    y = tl.maximum(a * weight + bias, 0., propagate_nan=tl.PropagateNan.ALL)
    tl.store(out + offsets, y, mask=mask)


@pytest.mark.parametrize("affine", [False, True])
def test_vector_paths(affine):
    class Vector(torch.nn.Module):
        def forward(self, x, w, b=None):
            return torch.relu(x * w + b) if b is not None else x + w

    n = 1003
    data = tuple(torch.randn(n) for _ in range(3 if affine else 2))
    model = Vector()
    graph = mt.compile_torch(model, *data, tile=(512,))
    kernel = mt.compile_triton(vector_affine if affine else vector_add, *data, tile=(512,))
    assert graph.linalg == kernel.linalg
    assert graph.npuir == kernel.npuir
    assert any(s.pass_name == "linalg.to_npu" for s in graph.pass_trace)
    assert graph.kernel.binary == kernel.kernel.binary
    for program in (graph, kernel):
        torch.testing.assert_close(program(*data, trace=True), model(*data), atol=1e-6, rtol=1e-6)
        stats = program.kernel.last_sim_stats
        assert stats.timeline[-1].resource == "DMA_ST"
        assert stats.dma_bytes_read == len(data) * n * 4
        assert stats.dma_bytes_written == n * 4
        if affine:
            assert "VPU.VFMA" in program.kernel.npuasm
    assert graph.kernel.last_sim_stats.timeline == kernel.kernel.last_sim_stats.timeline


def test_native_tile_selection_with_small_vmem():
    model = Projection()
    data = inputs(35, 21, 49)
    hw = mt.NPUMatMulHWConfig(vmem_size_bytes=4096)
    program = mt.compile_torch(model, *data, hw=hw)
    assert "npu.bm = 16 : i64" in program.npuir
    assert "memref<3x16x8xf32>" in program.npuir
    assert program.kernel.total_vmem_bytes == 4096
    torch.testing.assert_close(program(*data), model(*data), atol=1e-4, rtol=1e-4)
    with pytest.raises(MemoryError, match="VMEM"):
        mt.compile_triton(projection_kernel, *data, hw=hw)


def test_cost_model_respects_frontend_tiles():
    data = inputs(77, 53, 85)
    model = Projection()
    graph = mt.compile_torch(model, *data, cost_model=True)
    best = graph.kernel.estimated_cost
    assert (best.tile, best.num_stages, best.swizzle) == ((32, 64, 16), 2, True)
    assert best.total_cycles == 3696
    pinned = mt.compile_torch(model, *data, tile=(32, 32, 16), cost_model=True)
    triton_program = mt.compile_triton(projection_kernel, *data, cost_model=True)
    assert pinned.kernel.cost_candidates == triton_program.kernel.cost_candidates
    assert {c.tile for c in triton_program.kernel.cost_candidates} == {(32, 32, 16)}
    for program in (graph, pinned, triton_program):
        torch.testing.assert_close(program(*data), model(*data), atol=1e-4, rtol=1e-4)
        assert program.kernel.estimated_cost.total_cycles == program.kernel.last_stats.total_cycles


def test_autotune_preserves_triton_tile_and_common_multicore_execution():
    data = inputs(35, 21, 49)
    model = Projection()
    options = dict(tile=(32, 32, 16), hw=mt.NPUMatMulHWConfig(num_cores=3, shared_sram_bytes=16384),
                   num_stages=2, split_k=2, autotune=True, tail_policy="shrink")
    graph = mt.compile_torch(model, *data, **options)
    triton_program = mt.compile_triton(projection_kernel, *data, **options)
    assert graph.npuir == triton_program.npuir
    assert graph.kernel.autotune_results == triton_program.kernel.autotune_results
    for program in (graph, triton_program):
        assert len(program.kernel.autotune_results) == 2
        assert program.kernel.estimated_cost.tile == options["tile"]
        assert program.kernel.split_k == 2
        torch.testing.assert_close(program(*data), model(*data), atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="matrix kernels"):
        mt.compile_triton(vector_add, data[2], data[2], autotune=True)


def test_automatic_tile_fits_shared_panels_while_fixed_tile_is_rejected():
    data = inputs(35, 21, 49)
    hw = mt.NPUMatMulHWConfig(shared_sram_bytes=4 * 49 * (16 + 16))
    program = mt.compile_torch(Projection(), *data, hw=hw)
    ir = program.kernel.ir
    assert (ir.block_m, ir.block_n, ir.block_k) == (16, 16, 8)
    torch.testing.assert_close(program(*data), Projection()(*data), atol=1e-4, rtol=1e-4)
    assert program.kernel.last_stats.shared_sram_used_bytes == hw.shared_sram_bytes
    with pytest.raises(MemoryError, match="shared SRAM"):
        mt.compile_triton(projection_kernel, *data, hw=hw)


def test_vector_frontends_share_serial_memory_fallback():
    class Add(torch.nn.Module):
        def forward(self, x, y):
            return x + y

    data = torch.randn(1003), torch.randn(1003)
    hw = mt.NPUTargetConfig(tile_elems=128, vmem_size_bytes=1024, allow_spill=True)
    graph = mt.compile_torch(Add(), *data, hw=hw)
    kernel = mt.compile_triton(vector_add, *data, hw=hw)
    assert graph.kernel.memory_plan == kernel.kernel.memory_plan
    for program in (graph, kernel):
        assert program.kernel.memory_plan.serial and program.kernel.memory_plan.spill_bytes == 0
        assert program.kernel.total_vmem_bytes == hw.vmem_size_bytes
        torch.testing.assert_close(program(*data), data[0] + data[1])


def test_matrix_auto_promotion_on_both_frontends():
    data = inputs(32, 128, 64)
    options = dict(hw=mt.NPUMatMulHWConfig(shared_sram_bytes=8192, dma_bytes_per_cycle=16),
                   memory_policy="auto", num_stages=2)
    graph = mt.compile_torch(Projection(), *data, **options)
    kernel = mt.compile_triton(projection_kernel, *data, **options)
    assert graph.npuir == kernel.npuir
    for program in (graph, kernel):
        torch.testing.assert_close(program(*data), Projection()(*data), atol=1e-4, rtol=1e-4)
        assert program.kernel.grid.memory_policy == "shared_a"
        assert program.kernel.estimated_cost.hbm_bytes_read == program.kernel.last_stats.hbm_bytes_read


@pytest.mark.parametrize("opts", [{"input_reuse": "a"}, {"output_stages": 2}])
def test_frontend_automatic_depth_accounts_for_live_output_and_residency(opts):
    data = inputs()
    hw = mt.NPUMatMulHWConfig(vmem_size_bytes=16 * 1024)
    program = mt.compile_torch(Projection(), *data, hw=hw, **opts)
    assert program.kernel.ir.block_m == 32
    assert program.kernel.ir.num_stages == 1
    torch.testing.assert_close(program(*data), Projection()(*data), atol=1e-4, rtol=1e-4)
    with pytest.raises(MemoryError, match="VMEM"):
        mt.compile_torch(Projection(), *data, hw=hw, num_stages=2, tile=(32, 32, 16), **opts)
    small = mt.compile_torch(Projection(), *data, hw=mt.NPUMatMulHWConfig(vmem_size_bytes=8192), **opts)
    assert small.kernel.ir.block_m == 16
    torch.testing.assert_close(small(*data), Projection()(*data), atol=1e-4, rtol=1e-4)


def test_profile_tuned_multicore_programs_on_both_frontends(tmp_path):
    data = inputs(65, 63, 83)
    hw = mt.NPUMatMulHWConfig(num_cores=4, dma_channels=2, dma_queue_depth=2,
                              sram=mt.NPUSRAMConfig(), shared_sram_bytes=4 * 83 * 64,
                              fabric=mt.NPUFabricConfig(memory_node=3))
    opts = dict(hw=hw, tile=(32, 32, 16), num_stages=2, swizzle=True, split_k=2,
                memory_policy="auto", input_reuse="auto", output_stages=None,
                core_mapping="auto", tail_policy="shrink", autotune_top_k=5)
    graph = mt.compile_torch(Projection(), *data, **opts)
    kernel = mt.compile_triton(projection_kernel, *data, **opts)
    assert graph.npuir == kernel.npuir
    assert graph.kernel.autotune_results == kernel.kernel.autotune_results
    for program in (graph, kernel):
        torch.testing.assert_close(program(*data, trace=True), Projection()(*data), atol=1e-4, rtol=1e-4)
        stats, cost = program.kernel.last_stats, program.kernel.estimated_cost
        assert program.kernel.tuning_summary.evaluated_count == 5
        assert program.kernel.tuning_summary.winner_cycles == stats.total_cycles
        assert stats.vmem_used_bytes == cost.vmem_bytes
        assert stats.output_stages == cost.output_stages
        assert stats.noc_bytes == cost.noc_bytes
        assert stats.hbm_bytes_read == cost.hbm_bytes_read
        assert mt.write_npu_timeline(program, tmp_path / "program.html").is_file()
