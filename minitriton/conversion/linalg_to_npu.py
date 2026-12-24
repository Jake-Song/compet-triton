"""Select a specialized kernel where possible, otherwise lower the entire MLIR graph."""

from minitriton._mlir import ir, native

from minitriton.ir.linalg import gemm_module, optimize
from minitriton.ir.types import F32
from minitriton.npu.matmul_npu import MatMulEpilogue, MatMulPolicy, _compile_matmul
from minitriton.passes.pass_manager import PassSnapshot


def _match_epilogue(module, shapes):
    # Compare SSA edges, region bodies, maps, types and attributes. Matching
    # only op names would also accept a transposed operand or a different scalar op.
    bias = "none" if len(shapes) == 2 else ("column" if len(shapes[2]) == 1 else "matrix")
    for activation in ("none", "relu", "maxnum"):
        pattern = gemm_module(shapes, activation)
        optimize(pattern)
        if native.equivalent(module, pattern):
            return MatMulEpilogue(bias, activation)
    return None


def lower_to_npu(module, trace, shapes, *, dtypes, hw, tile, num_stages, swizzle, policy=MatMulPolicy(), dsl_inputs=None):
    module.operation.verify()
    trace.append(PassSnapshot("input.linalg", str(module)))
    optimize(module)
    trace.append(PassSnapshot("linalg.fuse_elementwise", str(module)))
    block = module.body.operations[0].regions[0].blocks[0]
    if tuple(tuple(ir.RankedTensorType(a.type).shape) for a in block.arguments) != shapes:
        raise ValueError(f"Exported program does not match static shapes {shapes}")
    if tuple(str(ir.RankedTensorType(a.type).element_type) for a in block.arguments) != tuple(t.name for t in dtypes):
        raise TypeError("Exported program does not match input dtypes")
    # A 1D token input can feed an embedding and a projection. Classify
    # after lifting weights and resolving the contractions in the graph.
    vector = all(len(s) == 1 for s in shapes) and not any(
        op.operation.name in ("linalg.matmul", "npu.batch_matmul") for op in block.operations
    )
    if vector:
        if policy != MatMulPolicy() or num_stages is not None or swizzle is False:
            raise ValueError("Matrix scheduling options apply only to matrix kernels")
        tile = (1024,) if tile is None else tile
    if tile is not None and (not isinstance(tile, tuple) or len(tile) != (1 if vector else 3)
                             or any(type(d) is not int or d <= 0 for d in tile)):
        raise ValueError("Expected positive tile dimensions (BLOCK_SIZE,) or (BM, BN, BK)")
    fast = dsl_inputs is None and len(shapes) in (2, 3) and all(t == F32 for t in dtypes)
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
                           swizzle=swizzle, policy=policy, dsl_inputs=dsl_inputs)
    (m, k), (_, n), *_ = shapes
    kernel = _compile_matmul("matmul_kernel", m, n, k, tile, num_stages, swizzle, hw, epilogue, module,
                             policy=policy)
    trace.extend(kernel.pass_trace)
    trace.append(PassSnapshot("npu.mxu_vpu", kernel.npuasm))
    return kernel
