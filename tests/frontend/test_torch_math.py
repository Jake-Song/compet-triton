"""Fused scalar maps, activations, finite masks and precision boundaries."""

import pytest
import torch
import torch.nn.functional as F

import minitriton as mt
from tests.torch_graph import check_typed


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-6), (torch.float16, 0.002), (torch.bfloat16, 0.01)])
def test_activations_and_finite_softplus(tmp_path, dtype, tol):
    class Activations(torch.nn.Module):
        def forward(self, x):
            return (F.gelu(x), F.gelu(x, approximate="tanh"), F.softplus(x),
                    F.softplus(x, beta=2.5, threshold=4.), F.mish(x), torch.erfc(x))

    x = torch.tensor([[-100., -12., -5., -1., 0.], [0.1, 1.5, 2., 30., 100.]], dtype=dtype)
    _, dsl = check_typed(tmp_path, Activations(), (x,), bits=False, atol=tol, rtol=tol)
    assert "mt.erfc(" in dsl.dsl_source and "mt.log1p(" in dsl.dsl_source


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fp_masks_signed_zero_and_rounded_scalar(tmp_path, dtype):
    class Masks(torch.nn.Module):
        def forward(self, x):
            return x.isfinite(), x.isnan(), x.isinf(), x.signbit(), x == 0.1, x < 0.1

    x = torch.tensor([[float("nan"), float("inf"), -float("inf"), -0.], [0., 0.1, -2., 3.]], dtype=dtype)
    _, dsl = check_typed(tmp_path, Masks(), (x,))
    assert "mt.isinf(" in dsl.dsl_source and "mt.bitcast(" in dsl.dsl_source


def test_reciprocal_zero_round_ties_and_clamp(tmp_path):
    class Round(torch.nn.Module):
        def forward(self, x):
            return (x.reciprocal(), x.round(), x.clamp(-2., 1.5), x.clip(max=0.5),
                    x.clamp_min(0.5), torch.where(x >= 0.5, x, -x))

    x = torch.tensor([[-3.5, -2.5, -1.5, -0.5, -0.], [3.5, 2.5, 1.5, 0.5, 0.]])
    _, dsl = check_typed(tmp_path, Round(), (x,))
    assert "mt.round(" in dsl.dsl_source and "mt.reciprocal(" in dsl.dsl_source


def test_fmod_and_floor_remainder_have_different_sign_rules(tmp_path):
    class Mod(torch.nn.Module):
        def forward(self, x, y):
            return torch.fmod(x, y), x.fmod(-1.25), x % y, x.remainder(1.25)

    x = torch.tensor([[-4., -2., 2.], [4., 6., -6.]])
    y = torch.tensor([1.5, -1.5, -3.])
    check_typed(tmp_path, Mod(), (x, y), bits=False)


def test_accurate_affine_layer_norm(tmp_path):
    class Model(torch.nn.Module):
        def forward(self, x, w, b):
            return F.layer_norm(x, (3, 5), w, b), F.log_softmax(x, dim=-1)

    x = (torch.arange(30) % 7 + 256).reshape(2, 3, 5).bfloat16()
    w = torch.linspace(0., 1.5, 15).reshape(3, 5).bfloat16()
    check_typed(tmp_path, Model(), (x, w, w.flip([1])), bits=False, atol=0.002, rtol=0.002)


def test_special_function_aliases_and_bit_reinterpretation(tmp_path):
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return (torch.special.erfc(x), torch.special.erf(x), torch.special.exp2(x),
                    torch.special.expm1(x), torch.special.log1p(x), x.log10(),
                    x.view(torch.int32), y.view(torch.float32))

    x = torch.linspace(0.1, 1., 10).reshape(2, 5)
    check_typed(tmp_path, Model(), (x, x.flip([-1]).view(torch.int32)), bits=False, atol=2e-6, rtol=2e-6)


def test_dynamo_math_regions_fuse(tmp_path):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.erfc((x + 1.5).reciprocal()).clamp(0.25, 0.75)

    x = torch.linspace(-1., 1., 30).reshape(2, 3, 5)
    backend = mt.DSLBackend(tmp_path)
    for target in (mt.npu_backend, backend):
        model = torch.compile(Model(), backend=target, fullgraph=True, dynamic=False)
        torch.testing.assert_close(model(x), Model()(x))
    program, = backend.programs
    assert len(program.kernel.stages) == 1
    assert "mt.erfc(" in backend.source and "mt.reciprocal(" in backend.source
