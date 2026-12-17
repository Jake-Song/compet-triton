"""Select MiniTriton's masked VPU kernels for verified vector Linalg regions."""

from iree.compiler import ir

from minitriton import language as tl
from minitriton.frontend.ast_to_ttir import ParamSpec
from minitriton.ir.linalg import optimize, vector_module
from minitriton.ir.types import F32, I32, PointerType
from minitriton.npu.compiler import compile_npu_kernel
from minitriton.npu.ir import NPUTargetConfig
from minitriton.passes.pass_manager import PassSnapshot


def _add(x, y, out, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    a = tl.load(x + offsets, mask=mask)
    b = tl.load(y + offsets, mask=mask)
    tl.store(out + offsets, a + b, mask=mask)


def _affine_relu(x, y, bias, out, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    a = tl.load(x + offsets, mask=mask)
    b = tl.load(y + offsets, mask=mask)
    d = tl.load(bias + offsets, mask=mask)
    tl.store(out + offsets, tl.maximum(a * b + d, 0.0), mask=mask)


def lower_vector(module, trace, shapes, block_size, hw):
    affine = len(shapes) == 3
    pattern = vector_module(shapes[0][0], affine)
    optimize(pattern)
    if not module.operation.is_structurally_equivalent(pattern.operation, ir.OperationEquivalenceFlags.IGNORE_LOCATIONS):
        raise ValueError("Unsupported Linalg vector graph: expected x + y or relu(x * w + b)")
    names = ("x", "y", "bias", "out") if affine else ("x", "y", "out")
    params = [ParamSpec(name, PointerType(F32), None) for name in names] + [ParamSpec("n", I32, None)]
    kernel = compile_npu_kernel(
        _affine_relu if affine else _add, params, {"BLOCK_SIZE": block_size},
        npu_config=hw or NPUTargetConfig(),
    )
    trace.extend(kernel.ttir_pass_trace)
    trace.extend(kernel.npu_pass_trace)
    trace.append(PassSnapshot("npu.vpu", kernel.npuasm))
    return kernel
