"""Launchers for Triton and directly emitted kernels."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
from triton.compiler import CompiledKernel as TritonCompiledKernel

from ctriton.codegen.ptxas import CompiledCubin, PtxasStats
from ctriton.runtime.cuda_driver import CudaDriver


@dataclass
class TritonKernel:
    """Adapt Triton's compiled kernel to the ctriton launch interface."""

    compiled: TritonCompiledKernel
    compile_time_ms: float

    @property
    def asm(self) -> dict[str, str | bytes]:
        return self.compiled.asm

    @property
    def ptx(self) -> str:
        return self.compiled.asm["ptx"]

    @property
    def ttir(self) -> str:
        return self.compiled.asm["ttir"]

    def launch(self, grid: tuple[int, ...], *args: Any, stream: int | None = None) -> None:
        grid = (*grid, 1, 1, 1)[:3]
        if all(grid):
            self.compiled[grid](*args, stream=stream)

    def __getitem__(self, grid: int | tuple[int, ...] | Callable[..., tuple[int, ...]]) -> Callable[..., None]:
        def runner(*args: Any, stream: int | None = None, **meta: Any) -> None:
            resolved = grid(meta) if callable(grid) else grid
            if isinstance(resolved, int):
                resolved = (resolved,)
            self.launch(tuple(resolved), *args, stream=stream)

        return runner


def _box_arg(val: Any, param_type: str) -> Any:
    """Convert a Python/PyTorch kernel argument to its ctypes representation matching PTX .param."""
    if isinstance(val, torch.Tensor):
        return ctypes.c_uint64(val.data_ptr())
    if param_type in ("u64", "b64", "ptr"):
        return ctypes.c_uint64(int(val))
    if param_type == "s64":
        return ctypes.c_int64(int(val))
    if param_type in ("s32", "i32"):
        return ctypes.c_int32(int(val))
    if param_type == "u32":
        return ctypes.c_uint32(int(val))
    if param_type in ("s16", "i16"):
        return ctypes.c_int16(int(val))
    if param_type in ("s8", "i8"):
        return ctypes.c_int8(int(val))
    if param_type == "f32":
        return ctypes.c_float(float(val))
    if param_type == "f64":
        return ctypes.c_double(float(val))
    if param_type == "f16":
        import numpy as np

        return ctypes.c_uint16(int(np.float16(val).view(np.uint16)))
    raise TypeError(f"Unsupported kernel arg type '{param_type}' for value {val!r}")


@dataclass
class CompiledKernel:
    """A compiled sm_75 kernel ready for Triton-compatible launch: kernel[grid](*args)."""

    compiled: CompiledCubin
    param_types: list[str]
    block_dim: tuple[int, int, int]
    shared_mem_bytes: int = 0
    compile_time_ms: float = 0.0
    ttir: str = ""
    constexpr_indices: set[int] = field(default_factory=set)
    _mod: ctypes.c_void_p | None = field(default=None, init=False, repr=False)
    _func: ctypes.c_void_p | None = field(default=None, init=False, repr=False)

    def _ensure_loaded(self) -> None:
        if self._func is None:
            drv = CudaDriver.get()
            self._mod, self._func = drv.load_cubin(
                self.compiled.cubin,
                self.compiled.kernel_name,
                dynamic_smem_bytes=self.shared_mem_bytes,
            )

    @property
    def stats(self) -> PtxasStats:
        return self.compiled.stats

    @property
    def ptx(self) -> str:
        return self.compiled.ptx

    def launch(
        self,
        grid: tuple[int, ...],
        *args: Any,
        stream: int | None = None,
    ) -> None:
        self._ensure_loaded()
        assert self._func is not None
        g = tuple(grid) + (1, 1, 1)
        grid3 = (int(g[0]), int(g[1]), int(g[2]))
        if grid3[0] == 0 or grid3[1] == 0 or grid3[2] == 0:
            return

        # Filter out constexpr arguments if passed positionally
        runtime_args = [a for i, a in enumerate(args) if i not in self.constexpr_indices]
        if len(runtime_args) != len(self.param_types):
            raise ValueError(
                f"Kernel '{self.compiled.kernel_name}' expects {len(self.param_types)} runtime args "
                f"({self.param_types}), got {len(runtime_args)}"
            )
        boxed = [_box_arg(val, pty) for val, pty in zip(runtime_args, self.param_types)]
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        CudaDriver.get().launch(
            self._func,
            grid3,
            self.block_dim,
            self.shared_mem_bytes,
            stream,
            boxed,
        )

    def __getitem__(self, grid: int | tuple[int, ...] | Callable[..., tuple[int, ...]]) -> Callable[..., None]:
        def _runner(*args: Any, **kwargs: Any) -> None:
            if callable(grid):
                resolved = grid(kwargs)
            elif isinstance(grid, int):
                resolved = (grid,)
            else:
                resolved = tuple(grid)
            self.launch(resolved, *args)

        return _runner
