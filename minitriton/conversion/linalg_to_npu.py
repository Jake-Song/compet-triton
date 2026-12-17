"""Whole-function instruction selection for the static NPU subset."""

from iree.compiler import ir

from minitriton.ir.linalg import gemm_module, optimize
from minitriton.npu.matmul_npu import MatMulEpilogue, MatMulPolicy, _compile_matmul
from minitriton.passes.pass_manager import PassSnapshot


def _match_epilogue(module, shapes):
    # Compare SSA edges, region bodies, maps, types and attributes. Matching
    # only op names would also accept a transposed operand or a different scalar op.
    bias = "none" if len(shapes) == 2 else ("column" if len(shapes[2]) == 1 else "matrix")
    for activation in ("none", "relu", "maxnum"):
        pattern = gemm_module(shapes, activation)
        optimize(pattern)
        if module.operation.is_structurally_equivalent(
            pattern.operation, ir.OperationEquivalenceFlags.IGNORE_LOCATIONS
        ):
            return MatMulEpilogue(bias, activation)
    raise ValueError("Unsupported Linalg graph: expected A @ B, optional bias add, then optional ReLU")


def lower_to_npu(module, trace, shapes, *, hw, tile, num_stages, swizzle, policy=MatMulPolicy()):
    module.operation.verify()
    trace.append(PassSnapshot("input.linalg", str(module)))
    optimize(module)
    trace.append(PassSnapshot("linalg.fuse_elementwise", str(module)))
    if len(shapes[0]) == 1:
        from minitriton.conversion.vector_to_npu import lower_vector
        return lower_vector(module, trace, shapes, tile[0], hw)
    epilogue = _match_epilogue(module, shapes)
    (m, k), (_, n), *_ = shapes
    kernel = _compile_matmul("matmul_kernel", m, n, k, tile, num_stages, swizzle, hw, epilogue, module,
                             policy=policy)
    trace.extend(kernel.pass_trace)
    trace.append(PassSnapshot("npu.mxu_vpu", kernel.npuasm))
    return kernel
