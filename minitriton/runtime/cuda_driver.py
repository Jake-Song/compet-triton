"""Layer 8: Minimal CUDA Driver API (`libcuda.so.1`) wrapper for launching CUBINs."""

from __future__ import annotations

import ctypes
from typing import Any


class CudaDriverError(RuntimeError):
    pass


class CudaRuntime:
    """Loads CUBIN bytes into the active CUDA context and launches kernels."""

    _instance: CudaRuntime | None = None

    def __init__(self) -> None:
        self._lib = ctypes.CDLL("libcuda.so.1")
        self._setup_signatures()
        self._check(self._lib.cuInit(0), "cuInit")

    @classmethod
    def get(cls) -> CudaRuntime:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _setup_signatures(self) -> None:
        lib = self._lib
        lib.cuInit.argtypes = [ctypes.c_uint]
        lib.cuInit.restype = ctypes.c_int
        lib.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        lib.cuGetErrorString.restype = ctypes.c_int
        lib.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.cuCtxGetCurrent.restype = ctypes.c_int
        lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        lib.cuModuleLoadData.restype = ctypes.c_int
        lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        lib.cuModuleGetFunction.restype = ctypes.c_int
        lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cuLaunchKernel.restype = ctypes.c_int
        lib.cuCtxSynchronize.argtypes = []
        lib.cuCtxSynchronize.restype = ctypes.c_int

    def _check(self, err: int, fn_name: str) -> None:
        if err != 0:
            msg = ctypes.c_char_p()
            self._lib.cuGetErrorString(err, ctypes.byref(msg))
            err_s = msg.value.decode("utf-8", errors="replace") if msg.value else f"code {err}"
            raise CudaDriverError(f"{fn_name} failed: {err_s}")

    def ensure_context(self) -> None:
        ctx = ctypes.c_void_p()
        self._check(self._lib.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        if not ctx.value:
            import torch

            torch.cuda.init()
            _ = torch.empty(1, device="cuda")

    def load_cubin(self, cubin: bytes, kernel_name: str) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
        self.ensure_context()
        mod = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(cubin)
        self._check(self._lib.cuModuleLoadData(ctypes.byref(mod), buf), "cuModuleLoadData")
        func = ctypes.c_void_p()
        self._check(
            self._lib.cuModuleGetFunction(ctypes.byref(func), mod, kernel_name.encode("utf-8")),
            "cuModuleGetFunction",
        )
        return mod, func

    def launch(
        self,
        func: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        stream_ptr: int = 0,
    ) -> None:
        c_values: list[ctypes._SimpleCData] = []
        for a in args:
            if hasattr(a, "data_ptr"):
                c_values.append(ctypes.c_uint64(int(a.data_ptr())))
            elif isinstance(a, int):
                c_values.append(ctypes.c_int32(a))
            elif isinstance(a, float):
                c_values.append(ctypes.c_float(a))
            else:
                raise TypeError(f"Unsupported kernel argument type: {type(a)}")

        arg_ptrs = (ctypes.c_void_p * len(c_values))(*(ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in c_values))
        self._check(
            self._lib.cuLaunchKernel(
                func,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                0,
                ctypes.c_void_p(stream_ptr),
                arg_ptrs,
                None,
            ),
            "cuLaunchKernel",
        )

    def synchronize(self) -> None:
        self._check(self._lib.cuCtxSynchronize(), "cuCtxSynchronize")
