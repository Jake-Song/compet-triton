"""PyTorch graph capture and Torch-MLIR lowering via IREE's MLIR bindings."""

import torch
from iree.compiler import ir, passmanager
from iree.compiler.extras.fx_importer import FxImporter

from minitriton.passes.pass_manager import PassSnapshot


def import_torch(model, inputs, context: ir.Context):
    program = model if isinstance(model, torch.export.ExportedProgram) else torch.export.export(model, inputs)
    if len(program.graph_signature.user_inputs) != len(inputs):
        raise ValueError("Exported program input count does not match the example inputs")
    importer = FxImporter(context=context)
    importer.import_frozen_program(program, func_name="main")
    module = importer.module
    trace = [PassSnapshot("torch.export", str(program.graph)), PassSnapshot("torch.mlir", str(module))]
    pipeline = "builtin.module(torch-function-to-torch-backend-pipeline,torch-backend-to-linalg-on-tensors-backend-pipeline)"
    passmanager.PassManager.parse(pipeline).run(module.operation)
    return module, trace
