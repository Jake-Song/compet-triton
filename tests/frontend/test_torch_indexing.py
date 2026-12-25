"""Typed and bounds-checked functional indexing through both Torch backends."""

import pytest
import torch

import minitriton as mt
from tests.torch_graph import check_typed


@pytest.mark.parametrize("shape,axis", [((7,), 0), ((7, 11), 0), ((2, 7, 5), 1), ((2, 1, 3, 7), -1)])
@pytest.mark.parametrize("index_type", [torch.int32, torch.int64])
def test_index_select_repeated_indices_and_bounds(tmp_path, shape, axis, index_type):
    class Lookup(torch.nn.Module):
        def forward(self, x, ids):
            return torch.index_select(x, axis, ids)

    ids = torch.tensor([6, 0, 3, 3], dtype=index_type)
    x = torch.arange(torch.Size(shape).numel()).reshape(shape).bfloat16()
    direct, dsl = check_typed(tmp_path, Lookup(), (x, ids))
    assert "mt.index_select(" in dsl.dsl_source
    if axis == 0:
        assert "DMA.GATHER" in direct.npuasm
        assert direct.kernel.last_sim_stats.hbm_bytes_read == ids.numel() * (x[0].numel() * 2 + ids.element_size())
    for program in (direct, dsl):
        for bad in (-1, 7):
            with pytest.raises(IndexError):
                program(x, torch.full_like(ids, bad))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.int64])
def test_gather_and_partial_scatter_leave_unselected_data_unchanged(tmp_path, dtype):
    class Update(torch.nn.Module):
        def forward(self, x, ids, source):
            y = torch.scatter(x, 1, ids, source)
            return y, y.gather(1, ids), x.gather(-2, ids), x.scatter(1, ids, -2), x

    # Smaller non-axis extents, with a larger source than the index tensor.
    ids = torch.tensor([[[2, 0], [0, 3]], [[1, 3], [0, 2]]])
    x = torch.arange(60, dtype=dtype).reshape(3, 4, 5)
    source = -torch.arange(24, dtype=dtype).reshape(2, 3, 4)
    before = x.clone()
    direct, dsl = check_typed(tmp_path, Update(), (x, ids, source))
    assert "mt.scatter(" in dsl.dsl_source and "mt.gather(" in dsl.dsl_source
    assert "SCATTER" in direct.npuasm
    torch.testing.assert_close(x, before)
    for program in (direct, dsl):
        with pytest.raises(IndexError):
            program(x, torch.full_like(ids, 4), source)


def test_bool_scatter_with_scalar(tmp_path):
    class Fill(torch.nn.Module):
        def forward(self, x, ids):
            return x.scatter(0, ids, True), x.scatter(0, ids, False)

    x = torch.tensor([[False, True, False], [True, False, True]])
    check_typed(tmp_path, Fill(), (x, torch.tensor([[1, 0, 1]])))


@torch.no_grad()
def test_dynamo_topk_router(tmp_path):
    class Router(torch.nn.Module):
        def forward(self, logits, experts):
            scores, ids = logits.topk(2)
            gates = torch.zeros_like(logits).scatter(1, ids, scores.softmax(-1))
            return gates.gather(1, ids), experts.index_select(0, ids.flatten())

    model = Router()
    gen = torch.Generator().manual_seed(37)
    logits, experts = torch.randn(4, 7, generator=gen), torch.randn(7, 13, generator=gen)
    for backend in (mt.npu_backend, mt.DSLBackend(tmp_path)):
        compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
        for x in (logits, -logits):
            torch.testing.assert_close(compiled(x, experts), model(x, experts))
    assert "mt.full(" in backend.source and "mt.index_select(" in backend.source
