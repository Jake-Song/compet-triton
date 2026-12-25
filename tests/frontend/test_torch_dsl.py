"""Exercise generated source both as a linked ISA graph and as ordinary @mt.jit Python."""

import runpy

import pytest
import torch
import torch.nn.functional as F

import minitriton as mt


def inputs(*shapes):
    rng = torch.Generator().manual_seed(13)
    return tuple(torch.randn(s, generator=rng) for s in shapes)


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


class Projection(torch.nn.Module):
    def forward(self, x, w, bias):
        return torch.relu(x @ w + bias)


def test_generated_source_is_compiled_and_reusable(tmp_path):
    args = inputs((7, 13), (13, 9), (9,))
    exported = torch.export.export(Projection(), args)
    before = str(exported.graph)
    direct = mt.compile_torch(exported, *args)
    assert direct.dsl_source is None
    program = mt.compile_torch(exported, *args, tile=(8, 8, 8), emit_dsl=True)
    assert program.exported.graph is exported.graph and str(exported.graph) == before
    assert program.dsl_source.count("@mt.jit") == 1
    stage, = program.kernel.stages
    assert stage.kernel.python_source in program.dsl_source
    assert "tt.dot" in stage.kernel.raw_ttir
    assert stage.kernel.epilogue == mt.MatMulEpilogue("column", "relu")
    assert stage.kernel.ir.block_k == 8
    assert mt.assemble(program.npuasm) == program.binary
    path = tmp_path / "model.py"
    path.write_text(program.dsl_source)
    module = runpy.run_path(str(path))
    assert module["INPUT_NAMES"] == ("x", "w", "bias")
    for sample in (args, (-args[0], *args[1:])):
        expected = direct(*sample)
        close(program(*sample, check_bits=True), expected)
        close(module["run"](*sample), (expected,))
        sim = mt.NPUSimulator().load_binary(program.binary).bind_inputs(*sample)
        sim.run()
        close(torch.from_numpy(sim.read_output()), expected)
    with pytest.raises(ValueError, match="Expected input shapes"):
        module["run"](args[0][:1], *args[1:])


def test_dynamo_lazy_specializations_and_edited_file(tmp_path):
    backend = mt.DSLBackend(output_dir=tmp_path)
    with pytest.raises(RuntimeError, match="Run the compiled model"):
        _ = backend.source
    existing = tmp_path / "graph_0.py"
    existing.write_text("# user file")
    model = Projection()
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    for m in (7, 7, 1):
        args = inputs((m, 13), (13, 9), (9,))
        close(compiled(*args), model(*args))
    assert len(backend.programs) == len(backend.paths) == 2
    assert existing.read_text() == "# user file"
    assert backend.paths[-1].read_text() == backend.source
    # A saved graph is real, editable DSL. Removing ReLU changes its output
    # without changing the original Dynamo graph or its compiled binary.
    x, w, bias = inputs((7, 13), (13, 9), (9,))
    path = backend.paths[0]
    source = path.read_text()
    path.write_text(source.replace("mt.relu(acc)", "acc"))
    module = runpy.run_path(str(path))
    assert module["INPUT_SHAPES"] == backend.programs[0].shapes
    ordered = [next(t for t in (x, w, bias) if t.shape == s) for s in module["INPUT_SHAPES"]]
    assert torch.any(x @ w + bias < 0)
    close(module["run"](*ordered), (x @ w + bias,))
    close(compiled(x, w, bias), model(x, w, bias))


@pytest.mark.parametrize("rows", [1, 17])
def test_attention_binary_and_saved_launcher(tmp_path, rows):
    class Attention(torch.nn.Module):
        def forward(self, q, k, v, mask):
            p = torch.softmax(q @ k.T * 0.25 + mask, dim=-1)
            return {"result": p @ v + q, "attention": (p, q)}

    mask = torch.triu(torch.full((rows, 35), -torch.inf), diagonal=1)
    args = (*inputs((rows, 16), (35, 16), (35, 16)), mask)
    model = Attention()
    program = mt.compile_torch(model, *args, emit_dsl=True, hw=mt.NPUTargetConfig(tile_elems=8))
    path = tmp_path / "attention.py"
    path.write_text(program.dsl_source)
    module = runpy.run_path(str(path))
    for op in ("mt.trans(", "mt.max(", "mt.sum(", "mt.exp(", "mt.dot("):
        assert op in program.dsl_source
    for sample in (args, (-args[0], *args[1:])):
        expected = model(*sample)
        close(program(*sample, trace=True), expected)
        close(program.exported.call_spec.out_spec.unflatten(module["run"](*sample)), expected)
        stats = program.kernel.last_sim_stats
        assert mt.profile_npu(stats).total_cycles == stats.total_cycles > 0


def test_vector_tail_and_shared_reduction_views(tmp_path):
    class Vector(torch.nn.Module):
        def forward(self, x, y):
            h = F.silu(x * y)
            return h, h.amax(-1), h.softmax(-1)

    args = inputs((37,), (37,))
    program = mt.compile_torch(Vector(), *args, emit_dsl=True, tile=(16,))
    assert program.kernel.stages[0].blocks == (1, 3)
    expected = Vector()(*args)
    close(program(*args), expected)
    path = tmp_path / "vector.py"
    path.write_text(program.dsl_source)
    close(runpy.run_path(str(path))["run"](*args), expected)


def test_dynamo_lifted_parameters_and_buffers(tmp_path):
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(13, 9)
            self.register_buffer("scale", torch.full((9,), 1234.5))

        def forward(self, x):
            return F.silu(self.proj(x)) * self.scale

    model = Net().eval()
    backend = mt.DSLBackend(tmp_path)
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    x, = inputs((5, 13))
    with torch.no_grad():
        close(compiled(x), model(x))
        model.proj.weight.mul_(0.25)
        close(compiled(x), model(x))
        assert len(backend.programs) == 1
        assert "1234.5" not in backend.source
        module = runpy.run_path(str(backend.paths[0]))
        assert len(module["INPUT_NAMES"]) == 4
        ordered = []
        for name in module["INPUT_NAMES"]:
            key = name.lower()
            if "weight" in key:
                ordered.append(model.proj.weight)
            elif "bias" in key:
                ordered.append(model.proj.bias)
            elif "scale" in key:
                ordered.append(model.scale)
            else:
                ordered.append(x)
        close(module["run"](*ordered), (model(x),))


def test_unsupported_graph_does_not_create_source(tmp_path):
    class Unsupported(torch.nn.Module):
        def forward(self, x):
            return x.to(torch.float64)

    backend = mt.DSLBackend(tmp_path)
    with pytest.raises(ValueError, match="conversion dtype"):
        backend(Unsupported(), inputs((3, 8)))
    assert not backend.programs and not list(tmp_path.iterdir())


@pytest.mark.parametrize("emit_dsl", [False, True])
def test_explicit_dtype_cast_checks_metadata_in_mlir(emit_dsl):
    class Cast(torch.nn.Module):
        def forward(self, x):
            return x.to(torch.float16), x.to("cpu", dtype=torch.bfloat16), x.float()

    args = inputs((3, 5))
    exported = torch.export.export(Cast(), args)
    before = str(exported.graph)
    program = mt.compile_torch(exported, *args, emit_dsl=emit_dsl)
    trace = {s.pass_name: s.ir_text for s in program.pass_trace}
    assert "_assert_tensor_metadata" in trace["torch.mlir"]
    assert "_assert_tensor_metadata" not in trace["torch.prepare"]
    close(program(*args, check_bits=True), Cast()(*args))
    assert str(exported.graph) == before
