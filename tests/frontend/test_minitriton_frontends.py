"""PyTorch lowering and shared MiniTriton NPU backend."""

import pytest
import torch

import minitriton as mt

from examples.npu_frontends import Add, Projection, add
from tests.simulation import INTERVAL


def inputs(m=35, n=21, k=49):
    generator = torch.Generator().manual_seed(1234)
    return tuple(torch.randn(shape, generator=generator) for shape in [(m, k), (k, n), (n,)])


@pytest.mark.parametrize("shape", [(35, 21, 49), (5, 7, 8), (64, 32, 32)])
def test_projection_linalg_and_npu_execution(shape):
    data = inputs(*shape)
    model = Projection()
    graph = mt.compile_torch(model, *data)
    assert "torch.aten.matmul" in graph.pass_trace[1].ir_text
    assert any(s.pass_name == "linalg.to_npu" for s in graph.pass_trace)
    assert '"npu.vpu_bias"' in graph.npuir and '"npu.vpu_relu"' in graph.npuir
    raw = next(s.ir_text for s in graph.pass_trace if s.pass_name == "input.linalg")
    assert raw.count("linalg.generic") == 2
    assert graph.linalg.count("linalg.generic") == 1
    asm = graph.kernel.npuasm
    assert asm.index("MXU.MATMUL") < asm.index("VPU.VADD") < asm.index("VPU.VMAX") < asm.index("DMA.ST")
    assert asm.count("DMA.ST") == 1
    for args in (data, (-data[0], data[1], data[2] + 1)):
        torch.testing.assert_close(graph(*args, trace=True), model(*args), atol=1e-4, rtol=1e-4)
    assert graph.kernel.last_stats.epilogue_cycles > 0
    assert graph.kernel.last_stats.timeline[-1].opcode == "npu.hbm_write"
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
    assert program.kernel.total_vmem_bytes == 8192 + 64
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
    assert program.kernel.total_vmem_bytes == 8192 + 64
    torch.testing.assert_close(program(a, b, bias), a @ b + bias, atol=1e-4, rtol=1e-4)


def test_explicit_kernel_tile_is_preserved():
    a, b, _ = inputs()
    program = mt.compile_torch(Matmul(), a, b, tile=(16, 32, 32), swizzle=False)
    ir = program.kernel.ir
    assert (ir.block_m, ir.block_n, ir.block_k) == (16, 32, 32)
    assert ir.swizzle_a is None
    torch.testing.assert_close(program(a, b), a @ b, atol=1e-4, rtol=1e-4)


def test_reject_semantic_changes():
    class Subtract(torch.nn.Module):
        def forward(self, x, w, bias):
            return torch.relu(x @ w - bias)

    data = inputs()
    # Subtraction must never be mistaken for the GEMM bias addition.
    model = Subtract()
    program = mt.compile_torch(model, *data)
    assert program.kernel.stages[0].kernel.epilogue == mt.MatMulEpilogue()
    assert "npu.vpu_sub" in program.kernel.stages[1].kernel.npuir
    torch.testing.assert_close(program(*data), model(*data), atol=1e-4, rtol=1e-4)
    with pytest.raises(TypeError, match="FP32"):
        mt.compile_torch(Projection(), *(x.double() for x in data))
    with pytest.raises(ValueError, match="contiguous"):
        mt.compile_torch(Matmul(), data[0].T, data[1])
    with pytest.raises(ValueError, match="inference"):
        mt.compile_torch(Projection(), data[0].requires_grad_(), *data[1:])


@mt.jit
def affine_relu(x, y, bias, out, n, BLOCK_SIZE: mt.constexpr):
    i = mt.program_id(0) * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    a = mt.load(x + i, mask=i < n)
    b = mt.load(y + i, mask=i < n)
    c = mt.load(bias + i, mask=i < n)
    mt.store(out + i, mt.maximum(a * b + c, 0.0), mask=i < n)


@pytest.mark.parametrize("n,block", [(98432, 1024), (1024, 512), (1003, 256), (17, 64), (4098, 512)])
def test_vector_add_default_target(n, block):
    x, y = torch.randn((2, n), generator=torch.Generator().manual_seed(42))
    out = torch.empty_like(x)
    grid = ((n + block - 1) // block,)
    compiled = add[grid](x, y, out, n, BLOCK_SIZE=block)

    assert "tt.func public @add" in compiled.raw_ttir
    for op in ("tt.get_program_id x", "tt.make_range", "tt.load", "arith.addf", "tt.store"):
        assert op in compiled.ttir
    assert isinstance(compiled, mt.CompiledNPUKernel)
    assert compiled is add.compile(x, y, out, n, BLOCK_SIZE=block, target="npu")
    assert compiled.last_sim_stats.dma_bytes_written == n * 4
    torch.testing.assert_close(out, x + y, atol=0, rtol=0)


@pytest.mark.parametrize("affine", [False, True])
def test_vector_paths(affine):
    class Vector(torch.nn.Module):
        def forward(self, x, w, b=None):
            return torch.relu(x * w + b) if b is not None else x + w

    n = 1003
    data = tuple(torch.randn(n) for _ in range(3 if affine else 2))
    model = Vector()
    graph = mt.compile_torch(model, *data, tile=(512,))
    assert any(s.pass_name == "linalg.to_npu" for s in graph.pass_trace)
    torch.testing.assert_close(graph(*data, trace=True), model(*data), atol=1e-6, rtol=1e-6)
    stats = graph.kernel.last_sim_stats
    assert stats.timeline[-1].opcode == "npu.hbm_write"
    assert stats.dma_bytes_read == len(data) * n * 4
    assert stats.dma_bytes_written == n * 4
    if affine:
        assert "VPU.VFMA" in graph.kernel.npuasm

    dsl = affine_relu if affine else add
    out = torch.empty_like(data[0])
    kernel = dsl.compile(*data, out, n, BLOCK_SIZE=512)
    dsl_stats = kernel.launch(2, [*data, out, n], trace=True)
    torch.testing.assert_close(out, model(*data), atol=1e-6, rtol=1e-6)
    assert graph.kernel.npu_pass_trace[1:] == kernel.npu_pass_trace[1:]
    assert graph.kernel.memory_plan == kernel.memory_plan
    assert stats == dsl_stats
    assert stats.timeline == dsl_stats.timeline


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
        mt.compile_torch(Projection(), *data, tile=(32, 32, 16), hw=hw)


def test_cost_model_respects_frontend_tiles():
    data = inputs(77, 53, 85)
    model = Projection()
    graph = mt.compile_torch(model, *data, cost_model=True)
    best = graph.kernel.estimated_cost
    assert (best.tile, best.num_stages, best.swizzle) == ((32, 64, 16), 2, True)
    assert best.total_cycles == min(c.total_cycles for c in graph.kernel.cost_candidates)
    pinned = mt.compile_torch(model, *data, tile=(32, 32, 16), cost_model=True)
    assert {c.tile for c in pinned.kernel.cost_candidates} == {(32, 32, 16)}
    for program in (graph, pinned):
        torch.testing.assert_close(program(*data, simulation=INTERVAL), model(*data), atol=1e-4, rtol=1e-4)
        assert program.kernel.estimated_cost.total_cycles == program.kernel.last_stats.total_cycles


def test_autotune_preserves_explicit_tile_with_multicore_execution():
    data = inputs(35, 21, 49)
    model = Projection()
    options = dict(tile=(32, 32, 16), hw=mt.NPUMatMulHWConfig(num_cores=3, shared_sram_bytes=16384),
                   num_stages=2, split_k=2, autotune=True, tail_policy="shrink")
    graph = mt.compile_torch(model, *data, **options)
    assert len(graph.kernel.autotune_results) == 2
    assert graph.kernel.estimated_cost.tile == options["tile"]
    assert graph.kernel.split_k == 2
    torch.testing.assert_close(graph(*data), model(*data), atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="matrix kernels"):
        mt.compile_torch(Add(), data[2], data[2], autotune=True)


def test_automatic_tile_fits_shared_panels_while_fixed_tile_is_rejected():
    data = inputs(35, 21, 49)
    hw = mt.NPUMatMulHWConfig(shared_sram_bytes=4 * 49 * (16 + 16))
    program = mt.compile_torch(Projection(), *data, hw=hw)
    ir = program.kernel.ir
    assert (ir.block_m, ir.block_n, ir.block_k) == (16, 16, 8)
    torch.testing.assert_close(program(*data), Projection()(*data), atol=1e-4, rtol=1e-4)
    assert program.kernel.last_stats.shared_sram_used_bytes == hw.shared_sram_bytes
    with pytest.raises(MemoryError, match="shared SRAM"):
        mt.compile_torch(Projection(), *data, tile=(32, 32, 16), hw=hw)


def test_vector_frontends_share_serial_memory_fallback():
    data = torch.randn(1003), torch.randn(1003)
    hw = mt.NPUTargetConfig(tile_elems=128, vmem_size_bytes=1024, allow_spill=True)
    graph = mt.compile_torch(Add(), *data, hw=hw)
    out = torch.empty_like(data[0])
    kernel = add[1](*data, out, 1003, BLOCK_SIZE=1024, npu_config=hw)
    assert graph.kernel.memory_plan == kernel.memory_plan
    torch.testing.assert_close(out, data[0] + data[1])
    assert graph.kernel.memory_plan.serial and graph.kernel.memory_plan.spill_bytes == 0
    assert graph.kernel.total_vmem_bytes == hw.vmem_size_bytes
    torch.testing.assert_close(graph(*data), data[0] + data[1])


def test_matrix_auto_promotion():
    data = inputs(32, 128, 64)
    options = dict(hw=mt.NPUMatMulHWConfig(shared_sram_bytes=8192, dma_bytes_per_cycle=16),
                   memory_policy="auto", num_stages=2)
    graph = mt.compile_torch(Projection(), *data, **options)
    torch.testing.assert_close(graph(*data), Projection()(*data), atol=1e-4, rtol=1e-4)
    assert graph.kernel.grid.memory_policy == "shared_a"
    assert graph.kernel.estimated_cost.hbm_bytes_read == graph.kernel.last_stats.hbm_bytes_read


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


def test_profile_tuned_multicore_program(tmp_path):
    data = inputs(65, 63, 83)
    hw = mt.NPUMatMulHWConfig(num_cores=4, dma_channels=2, dma_queue_depth=2,
                              sram=mt.NPUSRAMConfig(), shared_sram_bytes=4 * 83 * 64,
                              fabric=mt.NPUFabricConfig(memory_node=3))
    opts = dict(hw=hw, tile=(32, 32, 16), num_stages=2, swizzle=True, split_k=2,
                memory_policy="auto", input_reuse="auto", output_stages=None,
                core_mapping="auto", tail_policy="shrink", autotune_top_k=5)
    graph = mt.compile_torch(Projection(), *data, **opts)
    torch.testing.assert_close(graph(*data, trace=True), Projection()(*data), atol=1e-4, rtol=1e-4)
    stats, cost = graph.kernel.last_stats, graph.kernel.estimated_cost
    assert graph.kernel.tuning_summary.evaluated_count == 5
    assert graph.kernel.tuning_summary.winner_cycles == stats.total_cycles
    assert stats.vmem_used_bytes == cost.vmem_bytes
    assert stats.output_stages == cost.output_stages
    assert stats.noc_bytes == cost.noc_bytes
    assert stats.hbm_bytes_read == cost.hbm_bytes_read
    assert mt.write_npu_timeline(graph, tmp_path / "graph.html").is_file()


@mt.jit
def dsl_projection(x, w, bias, out):
    product = mt.dot(mt.load(x), mt.load(w))
    mt.store(out, mt.maximum(product + mt.load(bias), 0.0))


def test_projection_frontends_share_native_schedule():
    data = inputs()
    graph = mt.compile_torch(Projection(), *data)
    expected = graph(*data, trace=True)
    out = torch.empty_like(expected)
    kernel = dsl_projection.compile(*data, out)
    stats = kernel.launch((1,), [*data, out], trace=True)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    assert kernel.grid == graph.kernel.grid
    assert kernel.schedule == graph.kernel.schedule
    assert kernel.total_vmem_bytes == graph.kernel.total_vmem_bytes
    assert stats == graph.kernel.last_stats
    assert stats.timeline == graph.kernel.last_stats.timeline


def test_one_mlir_context_and_direct_module_handoff(monkeypatch):
    from minitriton._mlir import ir, native
    from minitriton.npu.mlir import lower_model
    from minitriton.ir.linalg import gemm_module, optimize

    def reject_text(*args):
        pytest.fail("The imported Linalg module must stay in memory")

    monkeypatch.setattr(native, "run_text", reject_text)
    assert native.llvm_version == "20.1.2"
    with ir.Context() as ctx:
        for op in ("torch.aten.matmul", "linalg.matmul", "npu.matmul"):
            assert ctx.is_registered_operation(op)
        module = gemm_module(((8, 16), (16, 4)), "none")
        optimize(module)
        before = str(module)
        assert lower_model(module)["stages"][0]["op"] == "npu.matmul"
        assert str(module) == before

    data = inputs()
    program = mt.compile_torch(Projection(), *data, autotune_top_k=2)
    torch.testing.assert_close(program(*data), Projection()(*data), atol=1e-4, rtol=1e-4)
