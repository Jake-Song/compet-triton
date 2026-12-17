"""Top-level layered compiler & `@jit` decorator mirroring `triton.compiler`.

Pipeline stages:
  Layer 0: Python kernel source & AST (`ast.parse`)
  Layer 1: AST -> Raw TTIR (`parse_python_to_raw_ttir`)
  Layer 2: TTIR optimization passes (`run_ttir_pipeline`)
  Layer 3: TTIR -> TTGIR conversion & GPU layout passes (`run_ttgir_pipeline`)
  Layer 4: TTGIR -> Thread-level LLVM/NVVM IR (`lower_ttgir_to_llir`)
  Layer 5: LLIR -> NVPTX (`emit_ptx`)
  Layer 6: PTX -> CUBIN (`assemble_ptx_to_cubin`)
  Layer 7: CUBIN -> SASS (`disassemble_cubin_to_sass`)
  Layer 8: CUDA Driver launch (`CudaRuntime`)
"""

from __future__ import annotations

import ctypes
import inspect
from dataclasses import dataclass
from typing import Any, Callable

from minitriton.backend.cubin_to_sass import disassemble_cubin_to_sass
from minitriton.backend.llir_to_ptx import emit_ptx
from minitriton.backend.ptx_to_cubin import PtxasStats, assemble_ptx_to_cubin
from minitriton.frontend.ast_to_ttir import ParamSpec, parse_python_to_raw_ttir
from minitriton.ir.types import F32, F64, I32, I64, IRType, PointerType, ScalarType
from minitriton.language import constexpr
from minitriton.npu.compiler import CompiledNPUKernel, compile_npu_kernel
from minitriton.npu.ir import NPUTargetConfig
from minitriton.passes.pass_manager import PassSnapshot
from minitriton.passes.ttgir import run_ttgir_pipeline
from minitriton.passes.ttgir_to_llir import lower_ttgir_to_llir
from minitriton.passes.ttir import run_ttir_pipeline
from minitriton.runtime.cuda_driver import CudaRuntime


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


@dataclass
class CompiledKernel:
    """Holds artifacts from every single compilation layer (AST -> SASS) and handles GPU launch."""

    name: str
    arch: str
    num_warps: int
    threads_per_warp: int
    runtime_param_names: list[str]
    constexprs: dict[str, Any]

    # Artifacts per layer
    python_source: str
    python_ast: str
    raw_ttir: str
    ttir: str
    ttir_pass_trace: list[PassSnapshot]
    ttgir: str
    ttgir_pass_trace: list[PassSnapshot]
    llir: str
    ptx: str
    cubin: bytes
    ptxas_stats: PtxasStats
    sass: str

    _cu_module: ctypes.c_void_p | None = None
    _cu_func: ctypes.c_void_p | None = None

    @property
    def num_threads(self) -> int:
        return self.num_warps * self.threads_per_warp

    def launch(self, grid: tuple[int, ...] | int, runtime_args: list[Any], sync: bool = True) -> None:
        rt = CudaRuntime.get()
        if self._cu_func is None:
            self._cu_module, self._cu_func = rt.load_cubin(self.cubin, self.name)

        if isinstance(grid, int):
            g = (grid, 1, 1)
        elif len(grid) == 1:
            g = (int(grid[0]), 1, 1)
        elif len(grid) == 2:
            g = (int(grid[0]), int(grid[1]), 1)
        else:
            g = (int(grid[0]), int(grid[1]), int(grid[2]))

        stream_ptr = 0
        try:
            import torch

            if torch.cuda.is_initialized():
                stream_ptr = int(torch.cuda.current_stream().cuda_stream)
        except Exception:
            pass

        rt.launch(self._cu_func, g, (self.num_threads, 1, 1), runtime_args, stream_ptr=stream_ptr)
        if sync:
            rt.synchronize()


def compile_ttir_module_to_gpu(
    ttir_mod: Any,
    *,
    arch: str = "sm_75",
    num_warps: int = 4,
    threads_per_warp: int = 32,
) -> CompiledKernel:
    """Compile an already-optimized TTIR Module (e.g., after Kernel Fusion) to GPU CUBIN/SASS."""
    capability = arch.replace("sm_", "")
    target_str = f"cuda:{capability}"
    ttir_str = ttir_mod.dump()

    ttgir_mod, ttgir_pm = run_ttgir_pipeline(
        ttir_mod,
        target=target_str,
        num_warps=num_warps,
        threads_per_warp=threads_per_warp,
    )
    llir_fn = lower_ttgir_to_llir(ttgir_mod)
    ptx_str = emit_ptx(llir_fn, arch=arch)
    cubin_art = assemble_ptx_to_cubin(ptx_str, arch=arch)
    sass_str = disassemble_cubin_to_sass(cubin_art.cubin)

    return CompiledKernel(
        name=ttir_mod.function.name,
        arch=arch,
        num_warps=num_warps,
        threads_per_warp=threads_per_warp,
        runtime_param_names=[p.name.lstrip("%") for p in ttir_mod.function.params],
        constexprs={},
        python_source="",
        python_ast="",
        raw_ttir=ttir_str,
        ttir=ttir_str,
        ttir_pass_trace=[],
        ttgir=ttgir_mod.dump(),
        ttgir_pass_trace=list(ttgir_pm.history),
        llir=llir_fn.dump(),
        ptx=ptx_str,
        cubin=cubin_art.cubin,
        ptxas_stats=cubin_art.stats,
        sass=sass_str,
    )


def compile_kernel(
    fn: Callable[..., Any],
    runtime_params: list[ParamSpec],
    constexprs: dict[str, Any],
    *,
    arch: str = "sm_75",
    num_warps: int = 4,
    threads_per_warp: int = 32,
) -> CompiledKernel:
    """Run the full Triton-like 7-layer compilation pipeline from Python AST to SASS."""
    capability = arch.replace("sm_", "")
    target_str = f"cuda:{capability}"

    # Layer 1: Python AST -> Raw TTIR
    fe = parse_python_to_raw_ttir(fn, runtime_params, constexprs)
    raw_ttir_str = fe.raw_ttir_module.dump()

    # Layer 2: TTIR optimization passes (`make_ttir`)
    ttir_mod, ttir_pm = run_ttir_pipeline(fe.raw_ttir_module)
    ttir_str = ttir_mod.dump()

    # Layer 3: TTIR -> TTGIR conversion & GPU layout passes (`make_ttgir`)
    ttgir_mod, ttgir_pm = run_ttgir_pipeline(
        ttir_mod,
        target=target_str,
        num_warps=num_warps,
        threads_per_warp=threads_per_warp,
    )
    ttgir_str = ttgir_mod.dump()

    # Layer 4: TTGIR -> Thread-level LLIR (`make_llir`)
    llir_fn = lower_ttgir_to_llir(ttgir_mod)
    llir_str = llir_fn.dump()

    # Layer 5: LLIR -> PTX (`make_ptx`)
    ptx_str = emit_ptx(llir_fn, arch=arch)

    # Layer 6: PTX -> CUBIN (`make_cubin`)
    cubin_art = assemble_ptx_to_cubin(ptx_str, arch=arch)

    # Layer 7: CUBIN -> SASS (`nvdisasm` / `cuobjdump`)
    sass_str = disassemble_cubin_to_sass(cubin_art.cubin)

    return CompiledKernel(
        name=fn.__name__,
        arch=arch,
        num_warps=num_warps,
        threads_per_warp=threads_per_warp,
        runtime_param_names=[p.name for p in runtime_params],
        constexprs=dict(constexprs),
        python_source=fe.python_source,
        python_ast=fe.ast_dump,
        raw_ttir=raw_ttir_str,
        ttir=ttir_str,
        ttir_pass_trace=list(ttir_pm.history),
        ttgir=ttgir_str,
        ttgir_pass_trace=list(ttgir_pm.history),
        llir=llir_str,
        ptx=ptx_str,
        cubin=cubin_art.cubin,
        ptxas_stats=cubin_art.stats,
        sass=sass_str,
    )


class JITFunction:
    """Mirrors `triton.runtime.JITFunction` with `kernel[grid](*args, **kwargs)` syntax.

    Supports both:
      - `target="cuda"` (default): GPU path (AST -> TTIR -> TTGIR -> LLIR -> PTX -> CUBIN -> SASS)
      - `target="npu"`           : NPU path (AST -> TTIR -> NPU-IR SRAM/DMA/VLIW -> NPUASM -> Simulator)
    """

    def __init__(self, fn: Callable[..., Any]) -> None:
        self.fn = fn
        self.sig = inspect.signature(fn)
        self._cache: dict[Any, CompiledKernel | CompiledNPUKernel] = {}

    def _bind(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[list[ParamSpec], list[Any], dict[str, Any], str, int, str, NPUTargetConfig | None]:
        kw = dict(kwargs)
        target = str(kw.pop("target", "cuda")).lower()
        num_warps = int(kw.pop("num_warps", 4))
        arch = str(kw.pop("arch", "sm_75"))
        npu_config: NPUTargetConfig | None = kw.pop("npu_config", None)

        bound = self.sig.bind(*args, **kw)
        bound.apply_defaults()

        runtime_specs: list[ParamSpec] = []
        runtime_vals: list[Any] = []
        constexprs: dict[str, Any] = {}

        for name, param in self.sig.parameters.items():
            val = bound.arguments[name]
            if _is_constexpr_param(param) or isinstance(val, constexpr):
                constexprs[name] = val.value if isinstance(val, constexpr) else val
            else:
                runtime_specs.append(_infer_param_spec(name, val))
                runtime_vals.append(val)

        return runtime_specs, runtime_vals, constexprs, target, num_warps, arch, npu_config

    def _get_or_compile(
        self,
        runtime_specs: list[ParamSpec],
        constexprs: dict[str, Any],
        target: str,
        num_warps: int,
        arch: str,
        npu_config: NPUTargetConfig | None,
    ) -> CompiledKernel | CompiledNPUKernel:
        if target == "npu":
            cfg = npu_config or NPUTargetConfig()
            key: Any = ("npu", tuple(runtime_specs), tuple(sorted(constexprs.items())), cfg)
            if key not in self._cache:
                self._cache[key] = compile_npu_kernel(
                    self.fn,
                    runtime_specs,
                    constexprs,
                    npu_config=cfg,
                )
            return self._cache[key]

        if target in ("cuda", "gpu"):
            key = ("cuda", tuple(runtime_specs), tuple(sorted(constexprs.items())), num_warps, arch)
            if key not in self._cache:
                self._cache[key] = compile_kernel(
                    self.fn,
                    runtime_specs,
                    constexprs,
                    arch=arch,
                    num_warps=num_warps,
                )
            return self._cache[key]

        raise ValueError(f"Unsupported target: {target!r} (expected 'cuda' or 'npu')")

    def compile(self, *args: Any, **kwargs: Any) -> CompiledKernel | CompiledNPUKernel:
        runtime_specs, _, constexprs, target, num_warps, arch, npu_config = self._bind(args, kwargs)
        return self._get_or_compile(runtime_specs, constexprs, target, num_warps, arch, npu_config)

    def __getitem__(
        self, grid: tuple[int, ...] | int | Callable[[dict[str, Any]], tuple[int, ...]]
    ) -> Callable[..., CompiledKernel | CompiledNPUKernel]:
        def launcher(*args: Any, **kwargs: Any) -> CompiledKernel | CompiledNPUKernel:
            runtime_specs, runtime_vals, constexprs, target, num_warps, arch, npu_config = self._bind(args, kwargs)
            compiled = self._get_or_compile(runtime_specs, constexprs, target, num_warps, arch, npu_config)
            resolved_grid = grid(constexprs) if callable(grid) else grid
            compiled.launch(resolved_grid, runtime_vals)
            return compiled

        return launcher


def jit(fn: Callable[..., Any]) -> JITFunction:
    """Decorator marking a Python function as a MiniTriton GPU kernel."""
    return JITFunction(fn)
