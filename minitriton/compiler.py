"""Compile and launch MiniTriton DSL kernels on the NPU simulator."""

from __future__ import annotations

from dataclasses import replace
import inspect
from typing import Any, Callable, overload

from minitriton.frontend.ast_to_ttir import ParamSpec
from minitriton.ir.types import BUFFER_TYPES, F32, I1, I32, PointerType, ScalarType, TensorType
from minitriton.language import constexpr
from minitriton.npu.compiler import DSLKernel, DSLTarget, compile_npu_kernel
from minitriton.npu.ir import NPUTargetConfig
from minitriton.conversion.ttir_to_matmul import MatrixOptions


def _divisibility_of(n: int) -> int | None:
    if n == 0:
        return 16
    for d in (16, 8, 4, 2):
        if n % d == 0:
            return d
    return None


def _dtype(arg: Any) -> ScalarType:
    name = str(arg.dtype).removeprefix("torch.")
    if name not in BUFFER_TYPES:
        raise TypeError(f"Unsupported DSL buffer dtype {name}. Use FP32, FP16, BF16, int32, int64 or bool")
    return BUFFER_TYPES[name]


def _infer_param_spec(name: str, arg: Any) -> ParamSpec:
    if hasattr(arg, "data_ptr") and hasattr(arg, "dtype"):
        elem_ty = _dtype(arg)
        # Pointer divisibility in elements (e.g. 16-byte aligned f32 ptr -> divisible by 4 elements)
        ptr_addr = int(arg.data_ptr())
        elem_bytes = elem_ty.bytewidth
        div = _divisibility_of(ptr_addr // elem_bytes) if ptr_addr % elem_bytes == 0 else None
        return ParamSpec(name=name, ty=PointerType(elem_ty), divisibility=div)
    if hasattr(arg, "__array_interface__") and hasattr(arg, "dtype"):
        elem_ty = _dtype(arg)
        ptr_addr = int(arg.__array_interface__["data"][0])
        elem_bytes = elem_ty.bytewidth
        div = _divisibility_of(ptr_addr // elem_bytes) if ptr_addr % elem_bytes == 0 else None
        return ParamSpec(name=name, ty=PointerType(elem_ty), divisibility=div)
    if isinstance(arg, bool):
        return ParamSpec(name=name, ty=I1)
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


_VECTOR_OPTION_FIELDS = ("tile_elems", "allow_spill", "reorder_vpu")


class JITFunction:
    """Cache NPU kernels by argument types, compile-time constants and hardware."""

    def __init__(self, fn: Callable[..., Any], *, default_options: dict[str, Any] | None = None) -> None:
        self.fn = fn
        self.sig = inspect.signature(fn)
        self.default_options = dict(default_options or {})
        self._cache: dict[Any, DSLKernel] = {}

    def _bind(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[list[ParamSpec], list[Any], dict[str, Any], DSLTarget, MatrixOptions, bool]:
        kw = dict(self.default_options)
        if "policy" in kwargs and any(k in kw for k in ("policy",)):
            kw.pop("policy", None)
        # If decorator supplied a MatMulPolicy and call-site overrides individual policy fields, merge cleanly.
        if "policy" in kw and "policy" not in kwargs:
            from minitriton.npu.matmul_npu import MatMulPolicy
            overrides = {k: kwargs[k] for k in MatMulPolicy.__dataclass_fields__
                         if k in kwargs and k not in self.sig.parameters}
            if overrides:
                kw["policy"] = replace(kw["policy"], **overrides)
                kwargs = {k: v for k, v in kwargs.items() if k not in overrides}
        kw.update(kwargs)

        target = str(kw.pop("target", "npu")).lower()
        if target != "npu":
            raise ValueError(f"Unsupported target: {target!r} (expected 'npu')")
        reuse = kw.pop("reuse_intermediate_buffers", True)
        if type(reuse) is not bool:
            raise TypeError("reuse_intermediate_buffers must be boolean")

        vec_overrides = {k: kw.pop(k) for k in _VECTOR_OPTION_FIELDS if k not in self.sig.parameters and k in kw}
        options = MatrixOptions.from_kwargs(kw, self.sig.parameters)
        npu_config = kw.pop("npu_config", None)
        if vec_overrides:
            if npu_config is None:
                npu_config = NPUTargetConfig(**vec_overrides)
            elif isinstance(npu_config, NPUTargetConfig):
                npu_config = replace(npu_config, **vec_overrides)
            else:
                raise TypeError("Vector target options (tile_elems, allow_spill, reorder_vpu) require NPUTargetConfig")

        bound = self.sig.bind(*args, **kw)
        bound.apply_defaults()

        runtime_specs: list[ParamSpec] = []
        runtime_vals: list[Any] = []
        constexprs: dict[str, Any] = {}

        # Shape is part of the matrix TTIR signature and hence the JIT key.
        # Vector kernels retain scalar pointers and a runtime length.
        names = set(self.fn.__code__.co_names) | set(self.fn.__code__.co_freevars)
        tiled = "load_tile" in names or "store_tile" in names
        # Axis indexing needs a source extent even for a 1D buffer.
        static_shapes = (
            tiled or bool(names.intersection({"gather", "scatter", "index_select", "embedding"}))
            or any(getattr(x, "ndim", 0) >= 2 for x in bound.arguments.values())
            or not names.intersection({"program_id", "arange"})
        )
        for name, param in self.sig.parameters.items():
            val = bound.arguments[name]
            if _is_constexpr_param(param) or isinstance(val, constexpr):
                constexprs[name] = val.value if isinstance(val, constexpr) else val
            else:
                if static_shapes and hasattr(val, "shape"):
                    # The matrix scheduler binds physically contiguous panels.
                    # Other kernels accept strided host views through host staging.
                    contiguous = val.is_contiguous() if hasattr(val, "is_contiguous") else val.flags.c_contiguous
                    if not contiguous and not tiled and names.intersection({"dot", "bmm", "matmul"}):
                        raise ValueError("Matrix products require contiguous buffers")
                    if not val.shape or min(val.shape) <= 0:
                        raise ValueError("Expected a non-empty DSL buffer with positive dimensions")
                    spec = ParamSpec(name, TensorType(tuple(val.shape), PointerType(_dtype(val))))
                elif tiled and type(val) is int:
                    spec = ParamSpec(name, I32, static_value=val)
                else:
                    spec = _infer_param_spec(name, val)
                runtime_specs.append(spec)
                runtime_vals.append(val)

        return runtime_specs, runtime_vals, constexprs, npu_config, options, reuse

    def _get_or_compile(
        self,
        runtime_specs: list[ParamSpec],
        constexprs: dict[str, Any],
        npu_config: DSLTarget,
        options: MatrixOptions,
        reuse: bool = True,
    ) -> DSLKernel:
        key = (tuple(runtime_specs), tuple(sorted(constexprs.items())), npu_config, options, reuse)
        if key not in self._cache:
            self._cache[key] = compile_npu_kernel(
                self.fn, runtime_specs, constexprs, npu_config=npu_config, options=options,
                reuse_intermediate_buffers=reuse,
            )
        return self._cache[key]

    def compile(self, *args: Any, **kwargs: Any) -> DSLKernel:
        runtime_specs, _, constexprs, npu_config, options, reuse = self._bind(args, kwargs)
        return self._get_or_compile(runtime_specs, constexprs, npu_config, options, reuse)

    def __getitem__(
        self, grid: tuple[int, ...] | int | Callable[[dict[str, Any]], tuple[int, ...]]
    ) -> Callable[..., DSLKernel]:
        def launcher(*args: Any, **kwargs: Any) -> DSLKernel:
            kw = dict(kwargs)
            trace = kw.pop("trace", False) if "trace" not in self.sig.parameters else False
            check_bits = kw.pop("check_bits", False) if "check_bits" not in self.sig.parameters else False
            runtime_specs, runtime_vals, constexprs, npu_config, options, reuse = self._bind(args, kw)
            compiled = self._get_or_compile(runtime_specs, constexprs, npu_config, options, reuse)
            resolved_grid = grid(constexprs) if callable(grid) else grid
            compiled.launch(resolved_grid, runtime_vals, trace=trace, check_bits=check_bits)
            return compiled

        return launcher


@overload
def jit(fn: Callable[..., Any]) -> JITFunction: ...


@overload
def jit(**options: Any) -> Callable[[Callable[..., Any]], JITFunction]: ...


def jit(fn: Callable[..., Any] | None = None, **options: Any) -> JITFunction | Callable[[Callable[..., Any]], JITFunction]:
    """Decorator marking a Python function as a MiniTriton NPU kernel.

    Accepts optional default hardware/scheduling policy directives, e.g.:
        @mt.jit(cost_model=True, tail_policy="shrink", input_reuse="auto")
        @mt.jit(policy=mt.MatMulPolicy(...), hints=mt.MatMulHints(...))
    Call-site keyword arguments override decorator defaults.
    """
    if fn is not None:
        if options:
            raise TypeError("Pass policy options as keyword arguments to @mt.jit(...)")
        return JITFunction(fn)

    def decorator(func: Callable[..., Any]) -> JITFunction:
        return JITFunction(func, default_options=options)

    return decorator
