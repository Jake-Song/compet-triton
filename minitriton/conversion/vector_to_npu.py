"""Lower structurally matched vector Linalg directly to the NPU dialect."""

from iree.compiler import ir

from minitriton.ir.linalg import optimize, vector_module
from minitriton.npu.codegen import emit_npu_assembly_and_binary
from minitriton.npu.compiler import CompiledNPUKernel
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
    art = emit_npu_assembly_and_binary(mod)
    trace.extend(snapshots)
    trace.append(PassSnapshot("npu.vpu", art.npuasm))
    return CompiledNPUKernel(
        name=pattern, target=hw, runtime_param_names=[*names, "n"],
        constexprs={"BLOCK_SIZE": block_size}, python_source="", python_ast="",
        raw_ttir="", ttir="", ttir_pass_trace=[], npuir=mod.dump(), npu_pass_trace=snapshots,
        npuasm=art.npuasm, binary=art.binary, total_vmem_bytes=art.total_vmem_bytes,
        num_bundles=art.num_bundles, double_buffered=mod.double_buffered, memory_plan=mod.memory_plan,
    )
