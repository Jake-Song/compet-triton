"""Select a specialized kernel where possible, otherwise lower the entire MLIR graph."""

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
    return None


def lower_to_npu(module, trace, shapes, *, hw, tile, num_stages, swizzle, policy=MatMulPolicy()):
    module.operation.verify()
    trace.append(PassSnapshot("input.linalg", str(module)))
    optimize(module)
    trace.append(PassSnapshot("linalg.fuse_elementwise", str(module)))
    block = module.body.operations[0].regions[0].blocks[0]
    if tuple(tuple(ir.RankedTensorType(a.type).shape) for a in block.arguments) != shapes:
        raise ValueError(f"Exported program does not match static shapes {shapes}")
    fast = len(shapes) in (2, 3)
    if fast and len(shapes[0]) == 1 and all(s == shapes[0] for s in shapes):
        from minitriton.conversion.vector_to_npu import lower_vector
        vector = lower_vector(module, trace, shapes, tile[0], hw)
        if vector is not None:
            return vector
    epilogue = None
    if fast and len(shapes[0]) == len(shapes[1]) == 2 and shapes[0][1] == shapes[1][0]:
        m, n = shapes[0][0], shapes[1][1]
        if len(shapes) == 2 or shapes[2] in ((n,), (m, n)):
            epilogue = _match_epilogue(module, shapes)
    if epilogue is None:
        from minitriton.conversion.linalg_graph import lower_graph
        return lower_graph(module, trace, shapes, hw=hw, tile=tile, num_stages=num_stages,
                           swizzle=swizzle, policy=policy)
    (m, k), (_, n), *_ = shapes
    kernel = _compile_matmul("matmul_kernel", m, n, k, tile, num_stages, swizzle, hw, epilogue, module,
                             policy=policy)
    trace.extend(kernel.pass_trace)
    trace.append(PassSnapshot("npu.mxu_vpu", kernel.npuasm))
    return kernel
