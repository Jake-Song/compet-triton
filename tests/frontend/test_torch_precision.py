"""Typed Torch graphs must preserve their ABI through ISA and saved DSL replay."""

import runpy

import pytest
import torch
import torch.nn.functional as F

import minitriton as mt
from mininpu import NPUSimulator, Program, assemble, assert_bit_exact
from minitriton.npu.mlir import lower_model, verify_npu_ir


@torch.no_grad()
def check_typed(tmp_path, model, args, *, bits=True, atol=0, rtol=0, **options):
    expected = model(*args)
    exported = torch.export.export(model, args)
    before = str(exported.graph)
    programs = []
    for emit in (False, True):
        program = mt.compile_torch(exported, *args, emit_dsl=emit, **options)
        programs.append(program)
        assert str(exported.graph) == before
        assert assemble(program.npuasm) == program.binary
        actual = program(*args, check_bits=bits)
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        user = iter(args)
        bound = tuple(next(user) if v is None else v for v in program.bindings)
        sim = NPUSimulator().load_binary(program.binary).bind_inputs(*bound)
        sim.run()
        outputs = [sim.read_torch_output(k) for k in program.kernel.outputs]
        torch.testing.assert_close(exported.call_spec.out_spec.unflatten(outputs), actual, atol=0, rtol=0)
        if bits:
            for key, ref in sim.reference().items():
                assert_bit_exact(sim.read_output(key), ref)
        if emit:
            path = tmp_path / "typed.py"
            path.write_text(program.dsl_source)
            module = runpy.run_path(str(path))
            assert module["INPUT_DTYPES"] == tuple(t.dtype for t in bound)
            saved = module["run"](*bound)
            for value, output in zip(saved, outputs, strict=True):
                assert value.dtype == output.dtype
                assert_bit_exact(value, output)
    return programs


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch", [(), (2,)])
def test_narrow_matrix_products(tmp_path, batch, dtype):
    class Product(torch.nn.Module):
        def forward(self, x, y):
            return x @ y

    gen = torch.Generator().manual_seed(29)
    args = tuple(torch.randn(*batch, *shape, generator=gen).to(dtype) for shape in [(5, 19), (19, 7)])
    direct, dsl = check_typed(tmp_path, Product(), args, tile=(4, 4, 8), atol=1e-3, rtol=1e-3)
    assert ("mt.bmm(" if batch else "mt.dot(") in dsl.dsl_source
    assert "MXU." in direct.npuasm


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_narrow_reductions_and_casts(tmp_path, dtype):
    class Reduce(torch.nn.Module):
        def forward(self, x):
            return x.mean(-1), x.amax(-1), x.float().sum(-1), (x - x.mean(-1)).float()

    # The mean fits in FP16, but rounding the undivided sum to FP16 overflows.
    x = torch.tensor([40000, 30000, 20000, 10000], dtype=dtype)
    direct, dsl = check_typed(tmp_path, Reduce(), (x,))
    assert "mt.cast(" in dsl.dsl_source
    assert direct(x)[0].shape == ()


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_integer_arithmetic_masks_and_reductions(tmp_path, dtype):
    class Select(torch.nn.Module):
        def forward(self, x, y):
            z = x + y * 2
            mask = (z >= x) & ~(y == 0)
            return torch.where(mask, z, x), mask, z.sum(-1), z.amax(-1), z.amin(-1), z.float()

    x = torch.arange(15, dtype=dtype).reshape(3, 5)
    x += 2**25 if dtype == torch.int32 else 2**54
    y = torch.tensor([2, -4, 0, 1, -3], dtype=dtype)
    check_typed(tmp_path, Select(), (x, y))


@pytest.mark.parametrize("index_type,dtype", [(torch.int32, torch.float16), (torch.int64, torch.bfloat16)])
def test_embedding_gathers_only_selected_rows(tmp_path, index_type, dtype):
    table = torch.nn.Embedding(4096, 7).to(dtype)
    ids = torch.tensor([[0, 4095, 257], [3, 3, 0]], dtype=index_type)
    direct, dsl = check_typed(tmp_path, table, (ids,))
    assert "mt.embedding(" in dsl.dsl_source
    raw = next(s.ir_text for s in direct.pass_trace if s.pass_name == "input.linalg")
    assert "cf.assert" in verify_npu_ir(raw)
    assert lower_model(raw)["stages"][0]["op"] == "npu.embedding"
    with pytest.raises(ValueError, match="Unsupported Linalg"):
        lower_model(raw.replace("arith.cmpi slt", "arith.cmpi sle"))
    for program in (direct, dsl):
        assert "npu.embedding" in program.npuir
        assert "DMA.GATHER" in program.npuasm
        assert program.kernel.last_sim_stats.hbm_bytes_read == ids.numel() * (ids.element_size() + 7 * 2)
        for invalid in (-1, 4096):
            with pytest.raises(IndexError, match="outside selected axis"):
                program(ids.clone().fill_(invalid))


def test_vector_ids_can_drive_a_tiled_projection(tmp_path):
    model = torch.nn.Sequential(torch.nn.Embedding(23, 7), torch.nn.Linear(7, 9, bias=False)).half()
    ids = torch.tensor([0, 19, 5, 5, 1])
    check_typed(tmp_path, model, (ids,), tile=(4, 4, 4), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("dtype,tol", [(torch.float16, 0.002), (torch.bfloat16, 0.02)])
def test_narrow_attention_with_bool_mask_and_norm(tmp_path, dtype, tol):
    class Masked(torch.nn.Module):
        def forward(self, q, k, v, mask):
            q = F.rms_norm(q, (5,))
            return q, q.softmax(-1), F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    gen = torch.Generator().manual_seed(15)
    q, k, v = (torch.randn(*shape, generator=gen).to(dtype)
               for shape in [(2, 3, 4, 5), (2, 3, 7, 5), (2, 3, 7, 9)])
    mask = torch.rand(4, 7, generator=gen) > 0.3
    mask[0] = False
    args = (q * 0.001, k, v, mask)
    direct, dsl = check_typed(tmp_path, Masked(), args, bits=False, atol=tol, rtol=tol)
    assert "mt.where(" in dsl.dsl_source
    assert not direct(*args)[-1][..., 0, :].count_nonzero()


@pytest.mark.parametrize("dtype,tol", [(torch.float16, 0.002), (torch.bfloat16, 0.02)])
@torch.no_grad()
def test_token_decoder_dynamo_reuses_weights_and_inputs(tmp_path, dtype, tol):
    from examples.torch_transformer import token_decoder

    torch.manual_seed(37)
    model = token_decoder().to(dtype).eval()
    backend = mt.DSLBackend(tmp_path)
    dsl = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    direct = torch.compile(model, backend=mt.npu_backend, fullgraph=True, dynamic=False)
    for tokens in (5, 1):
        for _ in range(2):
            ids = torch.randint(64, (2, tokens))
            expected = model(ids)
            torch.testing.assert_close(direct(ids), expected, rtol=tol, atol=tol)
            torch.testing.assert_close(dsl(ids), expected, rtol=tol, atol=tol)
            model[0].weight.mul_(0.75)
        assert "mt.embedding(" in backend.source
        assert "mt.cast(" in backend.source
        assert backend.source.count("mt.bmm(") == 2
    assert len(backend.paths) == len(backend.programs) == 2


def test_typed_view_and_abi_guards(tmp_path):
    class View(torch.nn.Module):
        def forward(self, x):
            return x.reshape(2, 2, 3), x.float()

    x = torch.arange(12, dtype=torch.bfloat16)
    direct, dsl = check_typed(tmp_path, View(), (x,))
    with pytest.raises(TypeError, match="dtypes"):
        mt.compile_torch(direct.exported, x.half())
    with pytest.raises(TypeError, match="dtypes"):
        dsl(x.float())
    with pytest.raises(TypeError, match="dtypes"):
        runpy.run_path(str(tmp_path / "typed.py"))["run"](x.float())
    with pytest.raises(TypeError, match="bfloat16"):
        NPUSimulator().load_binary(dsl.binary).bind_inputs(x.float()).run()
    for key, dtype, message in [("-1", "f16", "view"), ("1", "i32", "output")]:
        image = Program.decode(direct.binary)
        image.header["dtypes"][key] = dtype
        with pytest.raises(ValueError, match=message):
            image.verify()


def test_unproven_metadata_guard_fails_before_lowering():
    class Cast(torch.nn.Module):
        def forward(self, x):
            return x.half()

    x = torch.ones(3, 5)
    exported = torch.export.export(Cast(), (x,))
    # Inject a contradictory assertion to make sure it cannot be elided.
    guard = next(n for n in exported.graph.nodes if n.target == torch.ops.aten._assert_tensor_metadata.default)
    guard.kwargs = {**guard.kwargs, "dtype": torch.float16}
    with pytest.raises(ValueError, match="metadata assertion"):
        mt.compile_torch(exported, x)


@pytest.mark.parametrize("dtype", [torch.float64, torch.uint32, torch.int8])
def test_unsupported_dtype_conversion(dtype):
    class Unsupported(torch.nn.Module):
        def forward(self, x):
            return x.to(dtype)

    with pytest.raises((TypeError, ValueError), match="dtype"):
        mt.compile_torch(Unsupported(), torch.ones(3, 5))
