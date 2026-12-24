"""Import the exported FX graph directly. Keep lifted state as MLIR inputs."""

import torch
from minitriton._mlir import ir, passmanager
from minitriton._mlir.extras.fx_importer import FxImporter

from minitriton.passes.pass_manager import PassSnapshot


def import_torch(model, inputs, context: ir.Context):
    program = model if isinstance(model, torch.export.ExportedProgram) else torch.export.export(model, inputs)
    signature = program.graph_signature
    if len(signature.user_inputs) != len(inputs):
        raise ValueError("Exported program input count does not match the example inputs")
    if any(spec.kind.name != "USER_OUTPUT" for spec in signature.output_specs):
        raise ValueError("Only functional inference graphs with tensor outputs are supported")

    # The stateless graph already names each lifted parameter/buffer. Bind it
    # in placeholder order instead of embedding large dense resources in IR.
    bindings = []
    for spec in signature.input_specs:
        if spec.kind.name == "USER_INPUT":
            bindings.append(None)
        elif spec.kind.name in ("PARAMETER", "BUFFER", "CONSTANT_TENSOR"):
            value = (program.state_dict if spec.target in program.state_dict else program.constants)[spec.target]
            bindings.append(value.detach().contiguous())
        else:
            raise ValueError(f"Unsupported graph input {spec.kind.name}")

    importer = FxImporter(context=context)
    try:
        importer.import_stateless_graph(program.graph, func_name="main")
    except KeyError as exc:
        if exc.args and isinstance(exc.args[0], torch.dtype):
            raise TypeError(f"Unsupported Torch-MLIR dtype {exc.args[0]}") from exc
        raise
    module = importer.module
    trace = [PassSnapshot("torch.export", str(program.graph)), PassSnapshot("torch.mlir", str(module))]
    try:
        passmanager.PassManager.parse("builtin.module(npu-prepare-torch)").run(module.operation)
    except ir.MLIRError as exc:
        raise ValueError(str(exc)) from exc
    trace.append(PassSnapshot("torch.prepare", str(module)))
    pipeline = ("builtin.module(torch-function-to-torch-backend-pipeline,"
                "torch-backend-to-linalg-on-tensors-backend-pipeline)")
    passmanager.PassManager.parse(pipeline).run(module.operation)
    return module, trace, program, tuple(bindings)
