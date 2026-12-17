"""Core IR types and GPU layout attributes mirroring Triton's MLIR type system.

In Triton:
- TTIR uses plain `tensor<1024xf32>` without layout encoding.
- TTGIR attaches a `#ttg.blocked<...>` layout encoding to the very same `TensorType`,
  turning `tensor<1024xf32>` into `tensor<1024xf32, #blocked>`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class IRType:
    """Base class for all MiniTriton IR types."""

    def mlir_str(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class ScalarType(IRType):
    name: Literal["i1", "i32", "i64", "f16", "f32", "f64", "void"]

    @property
    def bitwidth(self) -> int:
        return {
            "void": 0,
            "i1": 1,
            "f16": 16,
            "i32": 32,
            "f32": 32,
            "i64": 64,
            "f64": 64,
        }[self.name]

    @property
    def bytewidth(self) -> int:
        return max(1, self.bitwidth // 8)

    @property
    def is_float(self) -> bool:
        return self.name in ("f16", "f32", "f64")

    @property
    def is_int(self) -> bool:
        return self.name in ("i1", "i32", "i64")

    def mlir_str(self) -> str:
        return self.name


VOID = ScalarType("void")
I1 = ScalarType("i1")
I32 = ScalarType("i32")
I64 = ScalarType("i64")
F16 = ScalarType("f16")
F32 = ScalarType("f32")
F64 = ScalarType("f64")


@dataclass(frozen=True)
class PointerType(IRType):
    elem_type: ScalarType
    address_space: int = 1  # 1 = global memory in NVPTX/LLVM

    def mlir_str(self) -> str:
        return f"!tt.ptr<{self.elem_type.mlir_str()}>"


@dataclass(frozen=True)
class BlockedLayout:
    """Mirrors `#ttg.blocked<{sizePerThread, threadsPerWarp, warpsPerCTA, order}>`.

    Defines how a block-level tensor is partitioned across threads in a CTA:
      - `size_per_thread`: contiguous elements processed per thread per register vector
      - `threads_per_warp`: number of threads per warp along each dim (32 for NVIDIA)
      - `warps_per_cta`: number of warps in the CTA along each dim
      - `order`: minor-to-major dimension ordering
    """

    size_per_thread: tuple[int, ...]
    threads_per_warp: tuple[int, ...]
    warps_per_cta: tuple[int, ...]
    order: tuple[int, ...] = (0,)

    @property
    def num_threads_total(self) -> int:
        tpw = 1
        for x in self.threads_per_warp:
            tpw *= x
        wpc = 1
        for x in self.warps_per_cta:
            wpc *= x
        return tpw * wpc

    @property
    def elements_per_cta_tile(self) -> int:
        """Elements covered by one full CTA sweep of all threads * size_per_thread."""
        total = 1
        for s, t, w in zip(self.size_per_thread, self.threads_per_warp, self.warps_per_cta):
            total *= s * t * w
        return total

    def mlir_attr_str(self) -> str:
        spt = ", ".join(str(x) for x in self.size_per_thread)
        tpw = ", ".join(str(x) for x in self.threads_per_warp)
        wpc = ", ".join(str(x) for x in self.warps_per_cta)
        ord_s = ", ".join(str(x) for x in self.order)
        return (
            f"#ttg.blocked<{{sizePerThread = [{spt}], "
            f"threadsPerWarp = [{tpw}], "
            f"warpsPerCTA = [{wpc}], "
            f"order = [{ord_s}]}}>"
        )


@dataclass(frozen=True)
class TensorType(IRType):
    shape: tuple[int, ...]
    elem_type: ScalarType | PointerType
    layout: BlockedLayout | None = None

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def with_layout(self, layout: BlockedLayout | None) -> TensorType:
        return TensorType(shape=self.shape, elem_type=self.elem_type, layout=layout)

    def mlir_str(self, layout_aliases: dict[BlockedLayout, str] | None = None) -> str:
        dims = "x".join(str(d) for d in self.shape)
        base = f"{dims}x{self.elem_type.mlir_str()}"
        if self.layout is not None:
            if layout_aliases and self.layout in layout_aliases:
                return f"tensor<{base}, {layout_aliases[self.layout]}>"
            return f"tensor<{base}, {self.layout.mlir_attr_str()}>"
        return f"tensor<{base}>"
