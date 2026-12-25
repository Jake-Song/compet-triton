"""Check typed exported graphs, the linked ISA and saved MiniTriton source."""

import runpy

import torch

import minitriton as mt
from mininpu import NPUSimulator, assemble, assert_bit_exact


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
