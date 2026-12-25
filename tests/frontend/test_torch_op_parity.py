"""Run the public tensor operation matrix and check compositions separately."""

import pytest
import torch
import torch.nn.functional as F

import minitriton as mt
from examples.torch_op_parity import cases, compare, inventory
from tests.torch_graph import check_typed


PROBES = list(cases())


def test_dsl_public_inventory():
    inventory(PROBES)


@pytest.mark.parametrize("case", PROBES, ids=lambda case: case.name)
def test_frontend_parity(case):
    failures = compare(case)
    assert not failures, "\n".join(f"{path} {error}" for path, error in failures.items())


def test_arange_and_fill_output_boundaries(tmp_path):
    class Positions(torch.nn.Module):
        def forward(self, x):
            return (torch.arange(3, 29, 2) + x, torch.zeros_like(x), torch.full_like(x, -7),
                    torch.arange(13, dtype=torch.int32), torch.ones_like(x).reshape(1, 13))

    x = torch.arange(13, dtype=torch.int64) + 2**54
    direct, dsl = check_typed(tmp_path, Positions(), (x,), tile=(5,))
    assert "linalg.index" in direct.linalg
    assert "mt.arange(" in dsl.dsl_source and "mt.full(" in dsl.dsl_source


def test_broadcast_tensors_and_arange_on_outer_axis(tmp_path):
    class Positions(torch.nn.Module):
        def forward(self, x, y):
            a, b = torch.broadcast_tensors(x, y)
            return a + b, torch.arange(0, 5).reshape(5, 1) + b

    check_typed(tmp_path, Positions(), (torch.randn(5, 1), torch.randn(1, 7)))


@mt.jit
def route(x, ids, weights, selected, winner):
    scores = mt.silu(mt.load(x))
    values, indices = mt.topk(scores, 2)
    sparse = mt.scatter(mt.zeros((3, 5)), indices, mt.softmax(values), axis=1)
    rows = mt.index_select(sparse, 0, mt.load(ids))
    prefix = mt.cumsum(mt.gather(sparse, indices, axis=1), axis=1)
    a, b = mt.split(prefix, (1, 1), axis=1)
    mt.store(weights, rows)
    mt.store(selected, mt.cat((b, a), axis=1))
    mt.store(winner, mt.cast(mt.argmax(scores, axis=0), mt.int64))


def test_handwritten_router_matches_both_compiled_paths():
    def model(x, ids):
        scores = F.silu(x)
        values, indices = scores.topk(2)
        sparse = torch.zeros_like(x).scatter(1, indices, values.softmax(-1))
        rows = sparse.index_select(0, ids)
        prefix = sparse.gather(1, indices).cumsum(dim=1)
        a, b = prefix.split((1, 1), dim=1)
        return rows, torch.cat((b, a), dim=1), scores.argmax(0)

    inputs = torch.randn(3, 5, generator=torch.Generator().manual_seed(171))
    ids = torch.tensor([2, 1, 2, 0])
    compiled = [torch.compile(model, backend=b, fullgraph=True, dynamic=False)
                for b in (mt.npu_backend, mt.DSLBackend())]
    for x in (inputs, -inputs):
        expected = model(x, ids)
        outputs = tuple(torch.empty_like(t) for t in expected)
        route[1](x, ids, *outputs)
        torch.testing.assert_close(outputs, expected)
        for path in compiled:
            torch.testing.assert_close(path(x, ids), expected)
