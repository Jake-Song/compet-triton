"""Reductions over contiguous and noncontiguous domains."""

import pytest
import torch

from tests.torch_graph import check_typed


@pytest.mark.parametrize("axis", [0, 1, -2, -1])
def test_reduce_axis_and_return_both_results(tmp_path, axis):
    class Stats(torch.nn.Module):
        def forward(self, x):
            return (x.sum(axis), x.mean(axis, keepdim=True), x.prod(axis),
                    x.max(axis), x.min(axis, keepdim=True), x.argmax(axis), x.argmin(axis))

    # Repeated values also check first-index tie breaking.
    x = torch.arange(120).reshape(2, 3, 4, 5).remainder(7).float()
    direct, dsl = check_typed(tmp_path, Stats(), (x,), atol=1e-5, rtol=1e-5)
    assert "REDUCE_ARGMAX" in direct.npuasm and "REDUCE_PROD" in direct.npuasm
    assert "mt.argmin(" in dsl.dsl_source and "mt.cast(" in dsl.dsl_source


def test_global_and_disjoint_axes(tmp_path):
    class Domains(torch.nn.Module):
        def forward(self, x):
            return (x.sum(), x.mean(), x.argmax(), x.argmin(keepdim=True), x.prod(),
                    x.sum((0, -1)), x.amin((0, 2), keepdim=True), x.amax((0, 2)),
                    x.mean((-3, -1), keepdim=True), x.sum(0) + x.amax(0))

    x = torch.arange(30).reshape(2, 3, 5).float() / 30
    check_typed(tmp_path, Domains(), (x,), atol=1e-5, rtol=1e-5)


def test_integer_promotion_logical_reductions_and_indices(tmp_path):
    class Integer(torch.nn.Module):
        def forward(self, x):
            pos = x > 0
            return (x.prod(1), x.sum(0), x.argmax(1), x.amin(0),
                    pos.any((0, 2)), pos.all(1), pos.sum((0, 2), keepdim=True))

    x = torch.tensor([[[1, -1], [2, 0], [2, 4]], [[100000, 1], [200000, -2], [3, 5]]], dtype=torch.int32)
    check_typed(tmp_path, Integer(), (x,))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_narrow_statistics(tmp_path, dtype):
    class Stats(torch.nn.Module):
        def forward(self, x):
            return x.std(1, correction=0), x.var((0, 2)), x.logsumexp((0, -1)), x.max(1)

    x = torch.linspace(-4, 4, 60).reshape(3, 4, 5).to(dtype)
    check_typed(tmp_path, Stats(), (x,), bits=False, rtol=0.01, atol=0.01)


def test_arg_reduction_nan_and_int64_contract(tmp_path):
    from minitriton.npu.mlir import verify_npu_ir

    class Index(torch.nn.Module):
        def forward(self, x):
            return x.argmax(0), x.argmin(0)

    x = torch.tensor([[1., -2., 3.], [float("nan"), -2., 5.], [float("nan"), 6., 5.]])
    direct, _ = check_typed(tmp_path, Index(), (x,))
    verify_npu_ir(direct.npuir)
    with pytest.raises(ValueError, match="invalid reduction"):
        verify_npu_ir(direct.npuir.replace("3xi64", "3xi32"))
