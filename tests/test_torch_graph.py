"""End-to-end tests of original exported graphs and native MLIR SSA lowering."""

import pytest
import torch

import minitriton as mt
from minitriton.npu.mlir import verify_npu_ir

pytest.importorskip("iree.compiler")


def inputs(*shapes):
    rng = torch.Generator().manual_seed(13)
    return tuple(torch.randn(s, generator=rng) for s in shapes)


def check(model, args, **options):
    exported = torch.export.export(model, args)
    before = str(exported.graph)
    program = mt.compile_torch(exported, *args, **options)
    assert program.exported.graph is exported.graph
    assert str(exported.graph) == before
    assert program.pass_trace[0].ir_text == before
    assert verify_npu_ir(program.npuir).strip() == program.npuir.strip()
    for sample in (args, (-args[0], *args[1:])):
        torch.testing.assert_close(program(*sample, trace=True), model(*sample), atol=1e-4, rtol=1e-4)
    stats = program.kernel.last_sim_stats
    assert mt.profile_npu(stats).total_cycles == stats.total_cycles > 0
    return program


def test_mlp_lowered_as_one_function_with_two_fused_products():
    class MLP(torch.nn.Module):
        def forward(self, x, w1, b1, w2, b2):
            return torch.relu(x @ w1 + b1) @ w2 + b2

    args = inputs((32, 48), (48, 32), (32,), (32, 16), (16,))
    program = check(MLP(), args, tile=(16, 16, 16))
    assert program.linalg.count("linalg.matmul") == 2
    assert program.npuir.count("func.func") == 1
    assert program.npuir.count('"npu.matmul"') == 2
    a, b = program.kernel.stages
    assert a.kernel.epilogue == mt.MatMulEpilogue("column", "relu")
    assert b.kernel.epilogue == mt.MatMulEpilogue("column", "none")
    assert b.inputs == (5, 3, 4)
    assert b.kernel.ir.block_m == 16


def test_branches_broadcast_and_silu():
    class Branches(torch.nn.Module):
        def forward(self, a, b, c, d, bias):
            return torch.nn.functional.silu((a @ b + c @ d) / 2.0 - bias)

    args = inputs((35, 49), (49, 21), (35, 31), (31, 21), (21,))
    program = check(Branches(), args, tile=(16, 16, 8))
    assert len(program.kernel.stages) == 3
    assert program.kernel.stages[-1].inputs == (5, 6, 4)
    stats = program.kernel.last_sim_stats
    assert stats.timeline[-1].end_cycle == stats.total_cycles
    assert stats.stages[-1].dma_bytes_read == 3 * 35 * 21 * 4


def test_shared_value_and_nested_outputs_preserved():
    class Shared(torch.nn.Module):
        def forward(self, x, w, v):
            h = torch.nn.functional.silu(x @ w)
            return {"y": h @ v, "hidden": (h, x)}

    args = inputs((16, 32), (32, 24), (24, 16))
    program = check(Shared(), args)
    assert len(program.kernel.stages) == 3
    assert program.kernel.outputs == (5, 4, 0)
    model = torch.compile(Shared(), backend=mt.npu_backend, fullgraph=True, dynamic=False)
    torch.testing.assert_close(model(*args), Shared()(*args), atol=1e-4, rtol=1e-4)


def test_raw_gemm_result_cannot_be_overwritten_by_fusion():
    class Shared(torch.nn.Module):
        def forward(self, a, w, bias):
            h = a @ w
            return h, torch.relu(h + bias)

    program = check(Shared(), inputs((9, 11), (11, 7), (7,)))
    assert program.kernel.stages[0].kernel.epilogue == mt.MatMulEpilogue()
    assert program.npuir.count('"npu.matmul"') == 1


def test_transpose_and_scaled_bias():
    class Linear(torch.nn.Module):
        def forward(self, x, w, b):
            return x @ w.T + b * 2.0

    program = check(Linear(), inputs((24, 32), (16, 32), (16,)))
    assert "linalg.transpose" in program.npuir
    assert "npu.vpu_mul" in program.kernel.stages[-1].kernel.npuir


def test_lifted_parameters_and_buffer():
    class Layers(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(torch.nn.Linear(7, 9), torch.nn.ReLU(), torch.nn.Linear(9, 4))
            self.register_buffer("scale", torch.rand(4))

        def forward(self, x):
            return self.net(x) * self.scale

    program = check(Layers(), inputs((13, 7)))
    assert "dense_resource" not in program.linalg


def test_row_reduction_and_broadcast():
    class RMS(torch.nn.Module):
        def forward(self, x):
            return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-5)

    program = check(RMS(), inputs((17, 35)))
    assert "npu.vpu_reduce_sum" in program.kernel.stages[0].kernel.npuir


def test_unsupported_reduction_is_not_silently_treated_as_a_row_sum():
    class Columns(torch.nn.Module):
        def forward(self, x):
            return x.sum(dim=0)

    with pytest.raises(ValueError, match="Unsupported Linalg reduction"):
        mt.compile_torch(Columns(), *inputs((4, 8)))
