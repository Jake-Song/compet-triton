"""Compile and launch MiniTriton DSL kernels on the NPU simulator."""

from __future__ import annotations

import inspect
from typing import Any, Callable

from minitriton.frontend.ast_to_ttir import ParamSpec
from minitriton.ir.types import F32, F64, I32, I64, PointerType, ScalarType, TensorType
from minitriton.language import constexpr
from minitriton.npu.compiler import DSLKernel, DSLTarget, compile_npu_kernel
from minitriton.conversion.ttir_to_matmul import validate_matrix_buffer


def _divisibility_of(n: int) -> int | None:
    if n == 0:
        return 16
    for d in (16, 8, 4, 2):
        if n % d == 0:
            return d
    return None


def _infer_param_spec(name: str, arg: Any) -> ParamSpec:
    if hasattr(arg, "data_ptr") and hasattr(arg, "dtype"):
        dtype_name = str(arg.dtype).split(".")[-1]
        elem_ty: ScalarType = {"float32": F32, "float64": F64, "int32": I32, "int64": I64}[dtype_name]
        # Pointer divisibility in elements (e.g. 16-byte aligned f32 ptr -> divisible by 4 elements)
        ptr_addr = int(arg.data_ptr())
        elem_bytes = elem_ty.bytewidth
        div = _divisibility_of(ptr_addr // elem_bytes) if ptr_addr % elem_bytes == 0 else None
        return ParamSpec(name=name, ty=PointerType(elem_ty), divisibility=div)
    if hasattr(arg, "__array_interface__") and hasattr(arg, "dtype"):
        dtype_name = str(arg.dtype)
        elem_ty = {"float32": F32, "float64": F64, "int32": I32, "int64": I64}[dtype_name]
        ptr_addr = int(arg.__array_interface__["data"][0])
        elem_bytes = elem_ty.bytewidth
        div = _divisibility_of(ptr_addr // elem_bytes) if ptr_addr % elem_bytes == 0 else None
        return ParamSpec(name=name, ty=PointerType(elem_ty), divisibility=div)
    if isinstance(arg, int):
        return ParamSpec(name=name, ty=I32, divisibility=_divisibility_of(arg))
    if isinstance(arg, float):
        return ParamSpec(name=name, ty=F32, divisibility=None)
    raise TypeError(f"Unsupported runtime argument for '{name}': {type(arg)}")


def _is_constexpr_param(param: inspect.Parameter) -> bool:
    ann = param.annotation
    if ann is constexpr:
        return True
    if isinstance(ann, str) and "constexpr" in ann:
        return True
    return False


class JITFunction:
    """Cache NPU kernels by argument types, compile-time constants and hardware."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self.fn = fn
        self.sig = inspect.signature(fn)
        self._cache: dict[Any, DSLKernel] = {}

    def _bind(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[list[ParamSpec], list[Any], dict[str, Any], DSLTarget]:
        kw = dict(kwargs)
        target = str(kw.pop("target", "npu")).lower()
        if target != "npu":
            raise ValueError(f"Unsupported target: {target!r} (expected 'npu')")
        npu_config = kw.pop("npu_config", None)

        bound = self.sig.bind(*args, **kw)
        bound.apply_defaults()

        runtime_specs: list[ParamSpec] = []
        runtime_vals: list[Any] = []
        constexprs: dict[str, Any] = {}

        # Shape is part of the matrix TTIR signature and hence the JIT key.
        # Vector kernels retain scalar pointers and a runtime length.
        matrix = any(getattr(x, "ndim", 0) >= 2 for x in bound.arguments.values())
        for name, param in self.sig.parameters.items():
            val = bound.arguments[name]
            if _is_constexpr_param(param) or isinstance(val, constexpr):
                constexprs[name] = val.value if isinstance(val, constexpr) else val
            else:
                if matrix and hasattr(val, "shape"):
                    validate_matrix_buffer(val)
                    spec = ParamSpec(name, TensorType(tuple(val.shape), PointerType(F32)))
                else:
                    spec = _infer_param_spec(name, val)
                runtime_specs.append(spec)
                runtime_vals.append(val)

        return runtime_specs, runtime_vals, constexprs, npu_config

    def _get_or_compile(
        self,
        runtime_specs: list[ParamSpec],
        constexprs: dict[str, Any],
        npu_config: DSLTarget,
    ) -> DSLKernel:
        key = (tuple(runtime_specs), tuple(sorted(constexprs.items())), npu_config)
        if key not in self._cache:
            self._cache[key] = compile_npu_kernel(self.fn, runtime_specs, constexprs, npu_config=npu_config)
        return self._cache[key]

    def compile(self, *args: Any, **kwargs: Any) -> DSLKernel:
        runtime_specs, _, constexprs, npu_config = self._bind(args, kwargs)
        return self._get_or_compile(runtime_specs, constexprs, npu_config)

    def __getitem__(
        self, grid: tuple[int, ...] | int | Callable[[dict[str, Any]], tuple[int, ...]]
    ) -> Callable[..., DSLKernel]:
        def launcher(*args: Any, **kwargs: Any) -> DSLKernel:
            runtime_specs, runtime_vals, constexprs, npu_config = self._bind(args, kwargs)
            compiled = self._get_or_compile(runtime_specs, constexprs, npu_config)
            resolved_grid = grid(constexprs) if callable(grid) else grid
            compiled.launch(resolved_grid, runtime_vals)
            return compiled

        return launcher


def jit(fn: Callable[..., Any]) -> JITFunction:
    """Decorator marking a Python function as a MiniTriton NPU kernel."""
    return JITFunction(fn)
