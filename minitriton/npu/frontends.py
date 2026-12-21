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
    from minitriton.conversion.linalg_graph import CompiledGraph


def _shapes(inputs):
    import torch

    if not inputs:
        raise ValueError("Expected tensor inputs")
    for x in inputs:
        if not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or x.device.type != "cpu":
            raise TypeError("NPU simulator inputs must be FP32 CPU tensors")
        if x.requires_grad and torch.is_grad_enabled():
            raise ValueError("NPU simulation supports inference only. Use torch.no_grad()")
        if not x.is_contiguous() or not x.numel():
            raise ValueError("Expected nonempty contiguous row-major inputs")
    shapes = tuple(tuple(x.shape) for x in inputs)
    if any(len(s) not in (1, 2) for s in shapes):
        raise ValueError("Expected static rank-1 or rank-2 inputs")
    return shapes


def _bind(bindings, inputs):
    user = iter(inputs)
    return tuple(next(user) if value is None else value for value in bindings)


@dataclass
class NPUProgram:
    shapes: tuple[tuple[int, ...], ...]
    kernel: CompiledNPUMatMul | CompiledNPUKernel | CompiledGraph
    pass_trace: list[PassSnapshot]
    exported: torch.export.ExportedProgram
    bindings: tuple[torch.Tensor | None, ...]

    @property
    def linalg(self) -> str:
        return next(s.ir_text for s in self.pass_trace if s.pass_name == "linalg.fuse_elementwise")

    @property
    def npuir(self) -> str:
        return self.kernel.npuir

    @property
    def binary(self):
        return self.kernel.binary

    @property
    def npuasm(self) -> str:
        return self.kernel.npuasm

    def __call__(self, *inputs: torch.Tensor, trace: bool = False):
        if _shapes(inputs) != self.shapes:
            raise ValueError(f"Program was compiled for static shapes {self.shapes}")
        from minitriton.conversion.linalg_graph import CompiledGraph

        inputs = _bind(self.bindings, inputs)
        spec = self.exported.call_spec.out_spec
        if isinstance(self.kernel, CompiledGraph):
            return spec.unflatten(self.kernel.run(inputs, trace=trace))
        a, b, *bias = inputs
        if isinstance(self.kernel, CompiledNPUKernel):
            out = a.new_empty(a.shape)
            from mininpu import Program
            block = Program.decode(self.binary).header["block"]
            self.kernel.launch((a.numel() + block - 1) // block, [*inputs, out, a.numel()], trace=trace)
            return spec.unflatten([out])
        out = a.new_empty((a.shape[0], b.shape[1]))
        self.kernel.run(a, b, out, bias=bias[0] if bias else None, trace=trace)
        return spec.unflatten([out])


def compile_torch(model, *inputs, tile=None, num_stages=None, swizzle=None, hw=None, cost_model=False,
                  autotune=False, split_k=None, tail_policy="pad", load_balance=True, memory_policy=None,
                  bank_aware=True, input_reuse="none", output_stages=1, core_mapping="linear",
                  noc_routing="xy", weight_packing=False, multicast=False, prefetch_distance=None,
                  autotune_top_k=None, hints=None) -> NPUProgram:
    """Export a module or import an ExportedProgram for static FP32 inference."""
    policy = MatMulPolicy(
        cost_model=cost_model, autotune=autotune, split_k=split_k, tail_policy=tail_policy,
        load_balance=load_balance, memory_policy=memory_policy, bank_aware=bank_aware,
        input_reuse=input_reuse, output_stages=output_stages, core_mapping=core_mapping,
        noc_routing=noc_routing, weight_packing=weight_packing, multicast=multicast,
        prefetch_distance=prefetch_distance, autotune_top_k=autotune_top_k, hints=hints,
    )
    shapes = _shapes(inputs)
    vector = all(len(s) == 1 for s in shapes)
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
        hw = hw or NPUMatMulHWConfig()
        if not isinstance(hw, NPUMatMulHWConfig):
            raise TypeError("Expected NPUMatMulHWConfig for matrix inputs")
    if tile is not None and (not isinstance(tile, tuple) or len(tile) != (1 if vector else 3)
                             or any(type(d) is not int or d <= 0 for d in tile)):
        raise ValueError("Expected positive tile dimensions (BLOCK_SIZE,) or (BM, BN, BK)")
    try:
        from iree.compiler import ir
        from minitriton.frontend.pytorch import import_torch
        from minitriton.conversion.linalg_to_npu import lower_to_npu
    except ModuleNotFoundError as exc:
        raise ImportError("Install the MLIR frontends with uv sync --extra frontends") from exc

    with ir.Context() as context:
        module, trace, exported, bindings = import_torch(model, inputs, context)
        abi = _shapes(_bind(bindings, inputs))
        kernel = lower_to_npu(module, trace, abi, hw=hw,
                              tile=tile, num_stages=num_stages, swizzle=swizzle, policy=policy)
    return NPUProgram(shapes, kernel, trace, exported, bindings)


def npu_backend(graph_module, example_inputs):
    """Static inference backend for torch.compile(..., fullgraph=True, dynamic=False)."""
    # Preserve Dynamo's flat result tuple, including shared/multiple outputs.
    return compile_torch(graph_module, *example_inputs)
