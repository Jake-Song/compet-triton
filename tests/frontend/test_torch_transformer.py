"""Model-path regressions through Torch-MLIR, graph linking and MiniNPU replay."""

import pytest
import torch
import torch.nn.functional as F

import minitriton as mt
from mininpu import NPUSimulator, assemble


def tensors(*shapes):
    gen = torch.Generator().manual_seed(42)
    return tuple(torch.randn(s, generator=gen) for s in shapes)


def check_graph(model, args, *, dynamo=False, bits=False, **options):
    exported = torch.export.export(model, args)
    before = str(exported.graph)
    program = mt.compile_torch(exported, *args, **options)
    assert program.exported.graph is exported.graph and str(exported.graph) == before
    assert assemble(program.npuasm) == program.binary
    compiled = torch.compile(model, backend=mt.npu_backend, fullgraph=True, dynamic=False) if dynamo else None
    for sample in (args, (-args[0], *args[1:])):
        expected = model(*sample)
        actual = program(*sample, trace=True, check_bits=bits)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        if compiled:
            torch.testing.assert_close(compiled(*sample), expected, rtol=1e-4, atol=1e-4)
        bound = iter(sample)
        inputs = [next(bound) if v is None else v for v in program.bindings]
        sim = NPUSimulator().load_binary(program.binary).bind_inputs(*inputs)
        stats = sim.run()
        assert stats.total_cycles == program.kernel.last_sim_stats.total_cycles
        outputs = [torch.from_numpy(sim.read_output(k)) for k in program.kernel.outputs]
        torch.testing.assert_close(exported.call_spec.out_spec.unflatten(outputs), actual, atol=0, rtol=0)
    return program


@pytest.mark.parametrize("rows,cols", [(1, 13), (7, 1), (1, 1), (7, 13)])
def test_unit_axes_and_broadcast(rows, cols):
    class Broadcast(torch.nn.Module):
        def forward(self, x, y, b, scale, c):
            return (x + y) * scale + b + c

    args = tensors((rows, cols), (rows, cols), (1, cols), (rows, 1), (1, 1))
    check_graph(Broadcast(), args, bits=True, dynamo=True)


def test_single_token_projection_and_norm():
    class Token(torch.nn.Module):
        def forward(self, x, w, b):
            h = F.silu(F.linear(x, w, b)) + x
            return h * torch.rsqrt((h * h).mean(-1, keepdim=True) + 1e-5)

    check_graph(Token(), tensors((1, 13), (13, 13), (13,)), dynamo=True)


@pytest.mark.parametrize("shape", [(17,), (1, 1), (1, 13), (5, 17), (2, 257)])
def test_stable_last_axis_softmax(shape):
    class Normalize(torch.nn.Module):
        def forward(self, x):
            return x.softmax(-1), x.amax(-1), x.amin(-1, keepdim=True)

    x, = tensors(shape)
    x = x * 20 + 1000
    program = check_graph(Normalize(), (x,), dynamo=True)
    assert "VPU.VREDUCE_MAX.F32" in program.npuasm
    assert "VPU.VREDUCE_SUM.F32" in program.npuasm


def test_masked_softmax():
    class Attention(torch.nn.Module):
        def forward(self, q, k, v, mask):
            return torch.softmax(q @ k.T * 0.25 + mask, -1) @ v

    mask = torch.triu(torch.full((17, 17), -torch.inf), diagonal=1)
    check_graph(Attention(), (*tensors((17, 16), (17, 16), (17, 16)), mask), dynamo=True)
