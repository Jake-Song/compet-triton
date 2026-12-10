"""Minimal zero-overhead CUDA Driver API wrapper via ctypes (libcuda.so.1)."""

from __future__ import annotations

import ctypes
from typing import Any

# CUDA Driver API constants
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9


class CudaDriverError(RuntimeError):
    pass


class CudaDriver:
    """Thin singleton wrapper over libcuda.so.1 for loading CUBINs and launching kernels."""

    _instance: CudaDriver | None = None

    def __init__(self) -> None:
        self._lib = ctypes.CDLL("libcuda.so.1")
        self._setup_signatures()
        self._check(self._lib.cuInit(0), "cuInit")

    @classmethod
    def get(cls) -> CudaDriver:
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

        lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
        lib.cuModuleUnload.restype = ctypes.c_int

        lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        lib.cuModuleGetFunction.restype = ctypes.c_int

        lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.cuFuncSetAttribute.restype = ctypes.c_int

        lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,  # f
            ctypes.c_uint,    # gridDimX
            ctypes.c_uint,    # gridDimY
            ctypes.c_uint,    # gridDimZ
            ctypes.c_uint,    # blockDimX
            ctypes.c_uint,    # blockDimY
            ctypes.c_uint,    # blockDimZ
            ctypes.c_uint,    # sharedMemBytes
            ctypes.c_void_p,  # hStream
            ctypes.POINTER(ctypes.c_void_p),  # kernelParams
            ctypes.POINTER(ctypes.c_void_p),  # extra
        ]
        lib.cuLaunchKernel.restype = ctypes.c_int

        lib.cuCtxSynchronize.argtypes = []
        lib.cuCtxSynchronize.restype = ctypes.c_int

    def _check(self, err: int, fn_name: str) -> None:
        if err != 0:
            msg_ptr = ctypes.c_char_p()
            self._lib.cuGetErrorString(err, ctypes.byref(msg_ptr))
            msg = msg_ptr.value.decode("utf-8", errors="replace") if msg_ptr.value else f"error {err}"
            raise CudaDriverError(f"{fn_name} failed: {msg} (code={err})")

    def ensure_context(self) -> None:
        """Ensure a CUDA context is active (PyTorch initializes one on first CUDA call)."""
        ctx = ctypes.c_void_p()
        self._check(self._lib.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        if not ctx.value:
            import torch

            torch.cuda.init()
            # Trigger lazy context creation on device 0
            _ = torch.empty(1, device="cuda")

    def load_cubin(self, cubin: bytes, kernel_name: str, dynamic_smem_bytes: int = 0) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
        """Load CUBIN bytes into the active CUDA context and return (CUmodule, CUfunction)."""
        self.ensure_context()
        mod = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(cubin)
        self._check(self._lib.cuModuleLoadData(ctypes.byref(mod), buf), "cuModuleLoadData")
        func = ctypes.c_void_p()
        self._check(
            self._lib.cuModuleGetFunction(ctypes.byref(func), mod, kernel_name.encode("utf-8")),
            "cuModuleGetFunction",
        )
        if dynamic_smem_bytes > 49152:
            self._check(
                self._lib.cuFuncSetAttribute(
                    func,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    dynamic_smem_bytes,
                ),
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            )
        return mod, func

    def unload_module(self, mod: ctypes.c_void_p) -> None:
        if mod and mod.value:
            self._lib.cuModuleUnload(mod)

    def launch(
        self,
        func: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        shared_mem_bytes: int,
        stream: int,
        packed_args: list[Any],
    ) -> None:
        """Launch a CUfunction with ctypes-boxed kernel arguments."""
        n = len(packed_args)
        param_ptrs = (ctypes.c_void_p * n)()
        for i, arg in enumerate(packed_args):
            param_ptrs[i] = ctypes.cast(ctypes.byref(arg), ctypes.c_void_p)
        self._check(
            self._lib.cuLaunchKernel(
                func,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem_bytes,
                ctypes.c_void_p(stream),
                param_ptrs,
                None,
            ),
            "cuLaunchKernel",
        )

    def synchronize(self) -> None:
        self._check(self._lib.cuCtxSynchronize(), "cuCtxSynchronize")
