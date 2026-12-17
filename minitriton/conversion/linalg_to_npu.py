"""Whole-function instruction selection for the static NPU subset."""

from iree.compiler import ir

from minitriton.ir.linalg import gemm_module, optimize
from minitriton.npu.matmul_npu import MatMulEpilogue, compile_npu_matmul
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


def _schedule(hw, tile, stages, k):
    """Prefer three slots when useful. Only shrink compiler-selected tiles."""
    if hw.mxu_dim <= 0 or hw.vmem_size_bytes <= 0:
        raise ValueError("MXU width and VMEM capacity must be positive")
    if stages is not None and (type(stages) is not int or stages < 1):
        raise ValueError("num_stages must be a positive integer")
    size = hw.mxu_dim
    while True:
        bm, bn, bk = tile or (2 * size, 2 * size, size)
        free = hw.vmem_size_bytes - 4 * bm * bn
        capacity = free // (4 * (bm + bn) * bk)
        if capacity >= (stages or 1):
            return (bm, bn, bk), stages or min(capacity, 3, (k + bk - 1) // bk)
        if tile or size == 1:
            raise MemoryError("NPU VMEM overflow: input rings and accumulator cannot fit")
        size //= 2


def lower_to_npu(module, trace, shapes, *, hw, tile, num_stages, swizzle):
    module.operation.verify()
    trace.append(PassSnapshot("input.linalg", str(module)))
    optimize(module)
    trace.append(PassSnapshot("linalg.fuse_elementwise", str(module)))
    if len(shapes[0]) == 1:
        from minitriton.conversion.vector_to_npu import lower_vector
        return lower_vector(module, trace, shapes, tile[0], hw)
    epilogue = _match_epilogue(module, shapes)
    (m, k), (_, n), *_ = shapes
    (bm, bn, bk), stages = _schedule(hw, tile, num_stages, k)
    kernel = compile_npu_matmul(
        m, n, k, block_m=bm, block_n=bn, block_k=bk, num_stages=stages,
        hw=hw, swizzle=swizzle, epilogue=epilogue,
    )
    trace.extend(kernel.pass_trace)
    trace.append(PassSnapshot("npu.mxu_vpu", kernel.npuasm))
    return kernel
