"""Ordering on arbitrary axes and PyTorch's value/index output contract."""

import runpy

import pytest
import torch

import minitriton as mt
from tests.torch_graph import check_typed


@pytest.mark.parametrize("shape,axis,k,largest", [
    ((11,), -1, 1, True),
    ((3, 7), 0, 2, False),
    ((2, 3, 7), -2, 3, True),
    ((1, 2, 3, 5), 3, 2, False),
])
def test_order_values_indices_and_full_axis(tmp_path, shape, axis, k, largest):
    class Order(torch.nn.Module):
        def forward(self, x):
            return (torch.topk(x, k, dim=axis, largest=largest),
                    x.sort(axis, descending=largest), torch.argsort(x, dim=axis))

    x = torch.randperm(torch.Size(shape).numel(), generator=torch.Generator().manual_seed(37)).float().reshape(shape)
    direct, dsl = check_typed(tmp_path, Order(), (x,))
    assert "TOPK" in direct.npuasm and "ARGSORT" in direct.npuasm
    assert "mt.topk(" in dsl.dsl_source and "mt.argsort(" in dsl.dsl_source


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.int64])
def test_stable_ties_and_single_output(tmp_path, dtype):
    class Stable(torch.nn.Module):
        def forward(self, x):
            return (torch.sort(x, dim=-1, stable=True, descending=True),
                    x.argsort(dim=-1, stable=True), x.topk(2).values)

    x = torch.tensor([[3, 1, 1, 4, 3], [5, 4, -1, -1, 4]], dtype=dtype)
    if dtype == torch.int64:
        x += 2**54
    direct, _ = check_typed(tmp_path, Stable(), (x,))
    assert len(direct.kernel.stages) == 4


def test_unsorted_topk_keeps_indices_paired(tmp_path):
    class Smallest(torch.nn.Module):
        def forward(self, x):
            return x.topk(3, dim=0, largest=False, sorted=False)

    x = torch.tensor([[9., 1.], [1., 8.], [5., 4.], [-1., 7.], [3., 5.]])
    for emit in (False, True):
        program = mt.compile_torch(Smallest(), x, emit_dsl=emit)
        for sample in (x, torch.randn(x.shape, generator=torch.Generator().manual_seed(37))):
            values, ids = program(sample, check_bits=True)
            torch.testing.assert_close(values, sample.gather(0, ids))
            torch.testing.assert_close(values.sort(0).values, sample.sort(0).values[:3])
            torch.testing.assert_close(ids, Smallest()(sample).indices.sort(0).values)
        if emit:
            path = tmp_path / "unordered.py"
            path.write_text(program.dsl_source)
            torch.testing.assert_close(runpy.run_path(str(path))["run"](sample), (values, ids))


def test_dynamo_topk_indices_only(tmp_path):
    class Route(torch.nn.Module):
        def forward(self, x):
            return x.topk(2).indices

    backend = mt.DSLBackend(tmp_path)
    model = torch.compile(Route(), backend=backend, fullgraph=True, dynamic=False)
    x = torch.randn(4, 13)
    for value in (x, -x):
        torch.testing.assert_close(model(value), Route()(value))
    program, = backend.programs
    assert len(program.kernel.stages) == 1
    assert "mt.topk(" in backend.source
