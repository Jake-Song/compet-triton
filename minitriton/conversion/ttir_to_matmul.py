"""Match a whole-matrix TTIR store and lower its SSA operands to npu.matmul."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from minitriton.ir.ops import Module, Value
from minitriton.ir.types import F32, PointerType, TensorType, dot_type
from minitriton.npu.matmul_npu import (
    CompiledNPUMatMul, MatMulEpilogue, MatMulPolicy, NPUMatMulHWConfig, NPUMatMulStats, _compile_matmul,
)
from minitriton.passes.pass_manager import PassSnapshot


def validate_matrix_buffer(arg: Any) -> None:
    if str(getattr(arg, "dtype", "")) not in ("float32", "torch.float32"):
        raise TypeError("dot requires FP32 inputs and output")
    contiguous = arg.is_contiguous() if hasattr(arg, "is_contiguous") else arg.flags.c_contiguous
    if not contiguous:
        raise ValueError("dot requires contiguous row-major buffers")


@dataclass(kw_only=True)
class CompiledDSLMatMul(CompiledNPUMatMul):
    """Bind a DSL function's parameter order to the matrix simulator's A, B, C, bias ABI."""

    runtime_param_names: list[str]
    operands: tuple[str, ...]
    constexprs: dict[str, Any]
    python_source: str
    python_ast: str
    raw_ttir: str
    ttir: str
    ttir_pass_trace: list[PassSnapshot]

    @property
    def name(self) -> str:
        return self.ir.name

    @property
    def target(self) -> NPUMatMulHWConfig:
        return self.hw

    @property
    def npu_pass_trace(self) -> list[PassSnapshot]:
        return self.pass_trace

    @property
    def last_sim_stats(self) -> NPUMatMulStats | None:
        return self.last_stats

    def launch(self, grid: int | tuple[int, ...], runtime_args: list[Any], sync: bool = True,
               *, trace: bool = False) -> NPUMatMulStats:
        if grid not in (1, (1,), (1, 1), (1, 1, 1)):
            raise ValueError("Whole-matrix dot requires grid (1,). The NPU schedules all output tiles.")
        args = dict(zip(self.runtime_param_names, runtime_args, strict=True))
        a, b, out, *bias = (args[name] for name in self.operands)
        for buffer in (a, b, out, *bias):
            validate_matrix_buffer(buffer)
        return self.run(a, b, out, bias=bias[0] if bias else None, trace=trace)


def lower_dot(module: Module, hw: NPUMatMulHWConfig, **artifacts) -> CompiledDSLMatMul:
    fn = module.function
    stores = [op for op in fn.body.ops if op.opcode == "tt.store"]
    if len(stores) != 1 or len(stores[0].operands) != 2:
        raise ValueError("dot requires a single unmasked output store")
    out, value = stores[0].operands
    params = {id(p): p.name.lstrip("%") for p in fn.params}

    def buffer_name(ptr: Value, ty: TensorType) -> str:
        if id(ptr) not in params or ptr.ty != TensorType(ty.shape, PointerType(F32)):
            raise ValueError(f"Expected a whole FP32 buffer of shape {ty.shape} without offsets")
        return params[id(ptr)]

    def load_name(tensor: Value, ty: TensorType) -> str:
        op = tensor.defining_op
        if not op or op.opcode != "tt.load" or len(op.operands) != 1 or tensor.ty != ty:
            raise ValueError(f"Expected an unmasked dot operand loaded from shape {ty.shape}")
        return buffer_name(op.operands[0], ty)

    # Walk backwards from the sole store. Only the completed accumulator may
    # receive the optional bias and ReLU, never individual K tiles.
    activation = bias_mode = "none"
    op = value.defining_op
    if op and op.opcode == "arith.maximumf":
        value, zero = op.operands
        const = zero.defining_op
        if not const or const.opcode != "arith.constant" or const.attrs["value"] != 0:
            raise ValueError("Only maximum(dot_result, 0) is supported after dot")
        activation = "relu"
        op = value.defining_op

    bias = None
    if op and op.opcode == "arith.addf":
        value, bias = op.operands
        if bias.defining_op and bias.defining_op.opcode == "tt.dot":
            value, bias = bias, value
        op = value.defining_op
    if not op or op.opcode != "tt.dot" or len(op.operands) != 2:
        raise ValueError("Expected dot with optional bias then ReLU")
    a, b = op.operands
    result = dot_type(a.ty, b.ty)
    if value.ty != result:
        raise ValueError("Invalid tt.dot result type")
    m, n = result.shape
    k = a.ty.shape[1]
    names = [load_name(a, a.ty), load_name(b, b.ty), buffer_name(out, result)]
    if bias is not None:
        if bias.defining_op and bias.defining_op.opcode == "tt.broadcast":
            bias_mode = "column"
            names.append(load_name(bias.defining_op.operands[0], TensorType((n,), F32)))
        else:
            bias_mode = "matrix"
            names.append(load_name(bias, result))

    kernel = _compile_matmul(
        fn.name, m, n, k, tile=None, num_stages=None, swizzle=None, cfg=hw,
        epilogue=MatMulEpilogue(bias_mode, activation), policy=MatMulPolicy(),
    )
    return CompiledDSLMatMul(**vars(kernel), operands=tuple(names), runtime_param_names=list(params.values()),
                             **artifacts)
