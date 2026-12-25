"""Static concatenation, list outputs, strided slices and selection."""

import pytest
import torch

import minitriton as mt
from tests.torch_graph import check_typed


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_concat_stack_and_split(tmp_path, axis):
    class Arrange(torch.nn.Module):
        def forward(self, x, y):
            z = torch.cat((y, x, y), dim=axis)
            a, b, c = z.split([2, x.size(axis), 2], dim=axis)
            return z, torch.stack([a, c], dim=axis), b, z.chunk(3, dim=axis)

    x = torch.arange(60).reshape(3, 4, 5).to(torch.int32)
    y = -x.narrow(axis, 0, 2).float().contiguous()
    direct, dsl = check_typed(tmp_path, Arrange(), (x, y))
    assert "CAT" in direct.npuasm
    assert "mt.stack(" in dsl.dsl_source and "mt.cat(" in dsl.dsl_source


def test_split_tail_and_only_used_section(tmp_path):
    class Select(torch.nn.Module):
        def forward(self, x):
            return x.split(3, dim=-1)[-1]

    x = torch.arange(28).reshape(2, 2, 7) + 2**54
    direct, dsl = check_typed(tmp_path, Select(), (x,))
    assert len(direct.kernel.stages) == 1
    assert dsl.dsl_source.count("mt.load_tile(") == 1
    assert "(1, 1, 1)" in dsl.dsl_source


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.int64, torch.bool])
def test_slice_strides_flip_and_select(tmp_path, dtype):
    class Slice(torch.nn.Module):
        def forward(self, x):
            return (x[:, 1:-1:2, 2::3], x.flip((0, -1)), x[..., -1],
                    x.narrow(-2, -3, 2), x[-1, 1, 3], x[1, None, ...])

    x = (torch.arange(2 * 7 * 11) % 13).reshape(2, 7, 11).to(dtype)
    _, dsl = check_typed(tmp_path, Slice(), (x,))
    assert "[::3]" in dsl.dsl_source and "[::-1]" in dsl.dsl_source


def test_tiled_stride_and_reversed_tail(tmp_path):
    class Rows(torch.nn.Module):
        def forward(self, x):
            return x[1::3], x.flip([0]), torch.stack((x, x), 0)

    check_typed(tmp_path, Rows(), (torch.arange(37),), tile=(8,))


def test_lists_of_scalars_and_uneven_sections(tmp_path):
    class Sections(torch.nn.Module):
        def forward(self, x):
            first, last = x.unbind(0)
            return torch.stack((first, last), dim=-1), first.unbind(), torch.tensor_split(last, 3)

    check_typed(tmp_path, Sections(), (torch.arange(14).reshape(2, 7),))


def test_concat_constant_tiles_and_exclusive_scans(tmp_path):
    class Exclusive(torch.nn.Module):
        def forward(self, x):
            zero = torch.zeros_like(x[:, :1])
            one = torch.ones_like(x[:, :1])
            reverse = x.flip([-1]).cumprod(-1).flip([1])
            return (torch.cat((zero, x.cumsum(-1)[:, :-1]), 1),
                    torch.cat((reverse[:, 1:], one), -1),
                    torch.cat((zero, x.cumprod(-1)[:, :-1]), -1),
                    torch.stack((x, torch.full_like(x, -2.5))))

    x = torch.tensor([[1., -2., 4., 5., 3.], [-2., -1., 2., 3., -2.]])
    _, dsl = check_typed(tmp_path, Exclusive(), (x,))
    assert dsl.dsl_source.count("exclusive=True") == 2
    assert "mt.full(" in dsl.dsl_source and "mt.cat(" in dsl.dsl_source


def test_unchanged_shared_scan_and_narrow_constant(tmp_path):
    class Shared(torch.nn.Module):
        def forward(self, x):
            total = x.cumsum(-1)
            return (total, torch.cat((torch.zeros_like(x[:, :1]), total[:, :-1]), 1),
                    torch.cat((x, torch.full_like(x, 2.2)), dim=1))

    x = torch.arange(10).reshape(2, 5).half()
    _, dsl = check_typed(tmp_path, Shared(), (x,))
    assert "exclusive=True" not in dsl.dsl_source


def test_dynamo_split_qkv(tmp_path):
    class Heads(torch.nn.Module):
        def forward(self, x):
            q, k, v = torch.chunk(x, 3, dim=-1)
            return torch.cat([q, k, v], dim=1), torch.stack((k, v), dim=0)[..., 1:]

    x = torch.randn(2, 3, 15)
    for backend in (mt.npu_backend, mt.DSLBackend(tmp_path)):
        model = torch.compile(Heads(), backend=backend, dynamic=False, fullgraph=True)
        torch.testing.assert_close(model(x), Heads()(x))


def test_empty_slice_is_rejected():
    class Empty(torch.nn.Module):
        def forward(self, x):
            return x[1:1]

    with pytest.raises(ValueError, match="nonempty static slice"):
        mt.compile_torch(Empty(), torch.ones(4))
