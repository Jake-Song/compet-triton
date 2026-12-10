"""Bridge to Triton's Python AST -> raw pre-optimization TTIR frontend."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from triton._C.libtriton import ir as triton_ir
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, make_backend
from triton.runtime.jit import JITFunction, create_function_from_signature

from ctriton.frontend.ttir_parser import parse_ttir
from ctriton.ir.ops import Module
from ctriton.ir.verifier import verify_module
from ctriton.passes.inliner import inline_module


@dataclass
class ExtractedTTIR:
    """Result of running Triton's frontend (AST -> raw TTIR) without Triton's backend."""

    raw_ttir: str
    module: Module
    kernel_name: str
    param_names: list[str]
    runtime_arg_indices: list[int]  # indices into original positional arg list kept in tt.func
    constexpr_values: dict[str, Any]
    extract_time_ms: float
    stage_timings_ms: dict[str, float] = field(default_factory=dict)


def _ensure_triton_cache_dir() -> None:
    if "TRITON_CACHE_DIR" not in os.environ:
        cache_dir = os.path.abspath(".ctriton_cache/triton")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = cache_dir


def prepare_triton_source(
    fn: JITFunction,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    target: GPUTarget,
) -> tuple[ASTSource, Any, Any]:
    """Bind and specialize the kernel's arguments using Triton's JIT frontend."""
    _ensure_triton_cache_dir()
    backend = make_backend(target)
    binder = create_function_from_signature(fn.signature, fn.params, backend)
    bound_args, specialization, opt_kwargs = binder(*args, **kwargs)
    options, signature, constexprs, attrs = fn._pack_args(
        backend, opt_kwargs, bound_args, specialization, None
    )
    src = ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    return src, options, backend


def extract_raw_ttir(
    fn: JITFunction,
    *args: Any,
    arch: int = 75,
    warp_size: int = 32,
    verify: bool = True,
    **kwargs: Any,
) -> ExtractedTTIR:
    """Invoke ONLY Triton's AST -> TTIR frontend (zero Triton optimization passes) and parse into CompetIR."""
    t0 = time.perf_counter()

    target = GPUTarget("cuda", arch, warp_size)
    src, options, backend = prepare_triton_source(fn, args, kwargs, target)
    context = triton_ir.context()
    triton_ir.load_dialects(context)
    backend.load_dialects(context)
    codegen_fns = backend.get_codegen_implementation(options)
    module_map = backend.get_module_map()

    t_ir = time.perf_counter()
    mlir_mod = src.make_ir(target, options, codegen_fns, module_map, context)
    raw_ttir = str(mlir_mod)
    t_parse = time.perf_counter()
    timings = {
        "specialization_and_setup": (t_ir - t0) * 1000.0,
        "raw_ttir": (t_parse - t_ir) * 1000.0,
    }
    extract_ms = (t_parse - t0) * 1000.0

    comp_mod = parse_ttir(raw_ttir)
    t_inline = time.perf_counter()
    timings["compet_ir_parse"] = (t_inline - t_parse) * 1000.0
    inline_module(comp_mod)
    t_verify = time.perf_counter()
    timings["inline"] = (t_verify - t_inline) * 1000.0
    if verify:
        verify_module(comp_mod)
        timings["verify"] = (time.perf_counter() - t_verify) * 1000.0

    # Map parsed tt.func parameters back to original Triton parameter indices
    fn_ir = comp_mod.kernel
    orig_names = [p.name for p in fn.params]
    kept_names = [p.name.lstrip("%") for p in fn_ir.params]
    runtime_indices: list[int] = []
    for kname in kept_names:
        if kname in orig_names:
            runtime_indices.append(orig_names.index(kname))
        else:
            # Fallback if MLIR renamed %argN
            if kname.startswith("arg") and kname[3:].isdigit():
                idx = int(kname[3:])
                runtime_indices.append(idx)
            else:
                raise ValueError(f"Could not match TTIR param '{kname}' to Triton params {orig_names}")

    constexpr_map = {
        orig_names[path[0]]: value for path, value in src.constants.items() if len(path) == 1
    }

    return ExtractedTTIR(
        raw_ttir=raw_ttir,
        module=comp_mod,
        kernel_name=fn_ir.name,
        param_names=kept_names,
        runtime_arg_indices=runtime_indices,
        constexpr_values=constexpr_map,
        extract_time_ms=extract_ms,
        stage_timings_ms=timings,
    )
