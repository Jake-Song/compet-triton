"""Public inference entry points. Optional MLIR packages load only on compilation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from minitriton.npu.compiler import CompiledNPUKernel
from minitriton.npu.ir import NPUTargetConfig
from minitriton.npu.matmul_npu import CompiledNPUMatMul, MatMulPolicy, NPUMatMulHWConfig
from minitriton.passes.pass_manager import PassSnapshot

if TYPE_CHECKING:
    import torch


def _shapes(inputs):
    import torch

    if len(inputs) not in (2, 3):
        raise ValueError("Expected two tensors and an optional bias tensor")
    for x in inputs:
        if not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or x.device.type != "cpu":
            raise TypeError("NPU simulator inputs must be FP32 CPU tensors")
        if x.requires_grad and torch.is_grad_enabled():
            raise ValueError("NPU simulation supports inference only. Use torch.no_grad()")
        if not x.is_contiguous() or not x.numel():
            raise ValueError("Expected nonempty contiguous row-major inputs")
    shapes = tuple(tuple(x.shape) for x in inputs)
    a, b, *bias = shapes
    if len(a) == 1 and all(shape == a for shape in shapes):
        return shapes
    if len(a) != 2 or len(b) != 2 or a[1] != b[0]:
        raise ValueError("Expected A[M,K] and B[K,N]")
    if bias and bias[0] not in ((b[1],), (a[0], b[1])):
        raise ValueError("Bias shape must be [N] or [M,N]")
    return shapes


@dataclass
class NPUProgram:
    shapes: tuple[tuple[int, ...], ...]
    kernel: CompiledNPUMatMul | CompiledNPUKernel
    pass_trace: list[PassSnapshot]

    @property
    def linalg(self) -> str:
        return next(s.ir_text for s in self.pass_trace if s.pass_name == "linalg.fuse_elementwise")

    @property
    def npuir(self) -> str:
        return self.kernel.npuir

    @property
    def npuasm(self) -> str:
        return self.kernel.npuasm

    def __call__(self, *inputs: torch.Tensor, trace: bool = False) -> torch.Tensor:
        if _shapes(inputs) != self.shapes:
            raise ValueError(f"Program was compiled for static shapes {self.shapes}")
        a, b, *bias = inputs
        if isinstance(self.kernel, CompiledNPUKernel):
            out = a.new_empty(a.shape)
            block = self.kernel.constexprs["BLOCK_SIZE"]
            self.kernel.launch((a.numel() + block - 1) // block, [*inputs, out, a.numel()], trace=trace)
            return out
        out = a.new_empty((a.shape[0], b.shape[1]))
        self.kernel.run(a, b, out, bias=bias[0] if bias else None, trace=trace)
        return out


def _compile(frontend, source, inputs, tile, num_stages, swizzle, hw, policy):
    shapes = _shapes(inputs)
    vector = len(shapes[0]) == 1
    if vector:
        if policy != MatMulPolicy():
            raise ValueError("cost_model, autotune, split_k and other matrix scheduling policies apply only to matrix kernels")
        if num_stages is not None or swizzle is False:
            raise ValueError("num_stages and swizzle apply only to matrix kernels")
        tile = (1024,) if tile is None else tile
        hw = hw or NPUTargetConfig()
        if not isinstance(hw, NPUTargetConfig):
            raise TypeError("Expected NPUTargetConfig for vector inputs")
    else:
        if frontend == "triton" and tile is None:
            tile = (32, 32, 16)
        hw = hw or NPUMatMulHWConfig()
        if not isinstance(hw, NPUMatMulHWConfig):
            raise TypeError("Expected NPUMatMulHWConfig for matrix inputs")
    if tile is not None and (not isinstance(tile, tuple) or len(tile) != (1 if vector else 3)
                             or any(type(d) is not int or d <= 0 for d in tile)):
        raise ValueError("Expected positive tile dimensions (BLOCK_SIZE,) or (BM, BN, BK)")
    try:
        from iree.compiler import ir
        from minitriton.conversion.linalg_to_npu import lower_to_npu
    except ModuleNotFoundError as exc:
        raise ImportError("Install the MLIR frontends with uv sync --extra frontends") from exc

    with ir.Context() as context:
        if frontend == "torch":
            from minitriton.frontend.pytorch import import_torch
            module, trace = import_torch(source, inputs, context)
        else:
            from minitriton.frontend.triton import import_triton
            module, trace = import_triton(source, shapes, tile)
        kernel = lower_to_npu(module, trace, shapes, hw=hw,
                              tile=tile, num_stages=num_stages, swizzle=swizzle, policy=policy)
    return NPUProgram(shapes, kernel, trace)


def compile_torch(model, *inputs, tile=None, num_stages=None, swizzle=None, hw=None, cost_model=False,
                  autotune=False, split_k=None, tail_policy="pad", load_balance=True, memory_policy=None,
                  bank_aware=True, input_reuse="none", output_stages=1, core_mapping="linear",
                  autotune_top_k=None) -> NPUProgram:
    """Export a module or import an ExportedProgram for static FP32 inference."""
    policy = MatMulPolicy(
        cost_model=cost_model, autotune=autotune, split_k=split_k, tail_policy=tail_policy,
        load_balance=load_balance, memory_policy=memory_policy, bank_aware=bank_aware,
        input_reuse=input_reuse, output_stages=output_stages, core_mapping=core_mapping,
        autotune_top_k=autotune_top_k,
    )
    return _compile("torch", model, inputs, tile, num_stages, swizzle, hw, policy)


def npu_backend(graph_module, example_inputs):
    """Static inference backend for torch.compile(..., fullgraph=True, dynamic=False)."""
    program = compile_torch(graph_module, *example_inputs)

    def run(*args):
        # Dynamo unpacks the graph's flat tuple of results.
        return (program(*args),)

    return run


def compile_triton(kernel, *inputs, tile=None, num_stages=None, swizzle=None, hw=None, cost_model=False,
                   autotune=False, split_k=None, tail_policy="pad", load_balance=True, memory_policy=None,
                  bank_aware=True, input_reuse="none", output_stages=1, core_mapping="linear",
                  autotune_top_k=None) -> NPUProgram:
    """Import a masked vector kernel or a block-pointer GEMM from @triton.jit."""
    policy = MatMulPolicy(
        cost_model=cost_model, autotune=autotune, split_k=split_k, tail_policy=tail_policy,
        load_balance=load_balance, memory_policy=memory_policy, bank_aware=bank_aware,
        input_reuse=input_reuse, output_stages=output_stages, core_mapping=core_mapping,
        autotune_top_k=autotune_top_k,
    )
    return _compile("triton", kernel, inputs, tile, num_stages, swizzle, hw, policy)
