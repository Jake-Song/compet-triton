"""Lower structurally matched vector Linalg directly to the NPU dialect."""

from iree.compiler import ir

from minitriton.ir.linalg import optimize, vector_module
from minitriton.npu.compiler import emit_vector_kernel
from minitriton.npu.mlir.vector import lower_vector_ir
from minitriton.npu.passes import verify_vliw_hazards
from minitriton.passes.pass_manager import PassSnapshot


def lower_vector(module, trace, shapes, block_size, hw):
    affine = len(shapes) == 3
    pattern = vector_module(shapes[0][0], affine)
    optimize(pattern)
    if not module.operation.is_structurally_equivalent(pattern.operation, ir.OperationEquivalenceFlags.IGNORE_LOCATIONS):
        raise ValueError("Unsupported Linalg vector graph: expected x + y or relu(x * w + b)")
    names = ("x", "y", "bias", "out") if affine else ("x", "y", "out")
    pattern = "affine_relu" if affine else "add"
    mod, snapshots = lower_vector_ir(
        module, hw, block_size, pattern, list(names), "n", True, "linalg.to_npu", pattern=pattern,
    )
    verify_vliw_hazards(mod)
    kernel = emit_vector_kernel(mod, snapshots, [*names, "n"], {"BLOCK_SIZE": block_size})
    trace.extend(snapshots)
    trace.append(PassSnapshot("npu.vpu", kernel.npuasm))
    return kernel
