"""Inclusive and reverse scans, promotion and running-extremum indices."""

import pytest
import torch

import minitriton as mt
from tests.torch_graph import check_typed


@pytest.mark.parametrize("shape,axis,dtype", [
    ((1,), 0, torch.float32),
    ((2, 7), -1, torch.float16),
    ((3, 5, 2), 0, torch.bfloat16),
    ((2, 3, 5, 2), -2, torch.int32),
    ((4, 3), 0, torch.bool),
])
def test_prefix_scan(tmp_path, shape, axis, dtype):
    class Prefix(torch.nn.Module):
        def forward(self, x):
            return (x.cumsum(axis), x.cumprod(axis), x.cummax(axis), x.cummin(axis),
                    x.cumsum(axis, dtype=torch.float32))

    x = (torch.arange(torch.Size(shape).numel()) % 5 - 2).reshape(shape).to(dtype)
    direct, dsl = check_typed(tmp_path, Prefix(), (x,))
    assert "SCAN" in direct.npuasm
    assert all(f"mt.{op}(" in dsl.dsl_source for op in ("cumsum", "cumprod", "scan"))


def test_running_indices_use_last_tie_and_last_nan(tmp_path):
    class Positions(torch.nn.Module):
        def forward(self, x):
            return x.cummax(-1).indices, x.cummin(-1).indices

    x = torch.tensor([[1., 1., -1., -1., 0.], [2., float("nan"), 3., float("nan"), 4.]])
    direct, _ = check_typed(tmp_path, Positions(), (x,))
    assert len(direct.kernel.stages) == 2


@pytest.mark.parametrize("dtype,bits", [(torch.int32, 32), (torch.int64, 64)])
def test_integer_accumulation_wraps_at_lane_width(tmp_path, dtype, bits):
    class Products(torch.nn.Module):
        def forward(self, x):
            return x.cumsum(0, dtype=dtype), x.cumprod(0, dtype=dtype), x.prod(0, dtype=dtype)

    x = torch.tensor([2 ** (bits - 1) - 1, 3, -5, 2 ** (bits - 1) - 3], dtype=dtype)
    check_typed(tmp_path, Products(), (x,))


def test_reverse_scan_elides_flips(tmp_path):
    class Reverse(torch.nn.Module):
        def forward(self, x):
            return (x.flip([1]).cumsum(-2).flip([1]), x.flip([-1]).cumprod(2).flip([2]),
                    x.flip([0]).cummin(0).values.flip([0]))

    x = torch.linspace(-2, 2, 30).reshape(2, 3, 5)
    direct, dsl = check_typed(tmp_path, Reverse(), (x,), rtol=1e-5, atol=1e-6)
    assert len(direct.kernel.stages) == 3
    assert dsl.dsl_source.count("reverse=True") == 3


def test_dynamo_scan_then_gather():
    class Prefix(torch.nn.Module):
        def forward(self, x):
            total = x.cumsum(-1)
            return total.gather(1, total.cummax(1).indices)

    x = torch.tensor([[1., 2., -1., 1., -3.], [-2., -1., 2., 2., -2.]])
    for backend in (mt.npu_backend, mt.DSLBackend()):
        model = torch.compile(Prefix(), backend=backend, fullgraph=True, dynamic=False)
        torch.testing.assert_close(model(x), Prefix()(x))
