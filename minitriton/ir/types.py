"""MiniTriton scalar, pointer and tensor types."""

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
    name: Literal["i1", "i32", "i64", "f16", "bf16", "f32", "f64", "void"]

    @property
    def bitwidth(self) -> int:
        return {
            "void": 0,
            "i1": 1,
            "f16": 16,
            "bf16": 16,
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
        return self.name in ("f16", "bf16", "f32", "f64")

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
BF16 = ScalarType("bf16")
F32 = ScalarType("f32")
F64 = ScalarType("f64")

BUFFER_TYPES = {"float32": F32, "float16": F16, "bfloat16": BF16, "int32": I32, "int64": I64, "bool": I1}


def element(ty: IRType) -> IRType:
    return ty.elem_type if isinstance(ty, TensorType) else ty


@dataclass(frozen=True)
class PointerType(IRType):
    elem_type: ScalarType
    address_space: int = 1

    def mlir_str(self) -> str:
        return f"!tt.ptr<{self.elem_type.mlir_str()}>"


@dataclass(frozen=True)
class TensorType(IRType):
    shape: tuple[int, ...]
    elem_type: ScalarType | PointerType

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def mlir_str(self) -> str:
        dims = "x".join(str(d) for d in self.shape)
        return f"tensor<{dims}x{self.elem_type.mlir_str()}>"


def dot_type(a: IRType, b: IRType) -> TensorType:
    if not isinstance(a, TensorType) or not isinstance(b, TensorType) or len(a.shape) != 2 or len(b.shape) != 2:
        raise ValueError("dot expects rank-2 matrices A[M,K] and B[K,N]")
    if a.elem_type != F32 or b.elem_type != F32:
        raise TypeError("dot requires FP32 matrices")
    if min(*a.shape, *b.shape) <= 0 or a.shape[1] != b.shape[0]:
        raise ValueError(f"dot requires positive dimensions and matching K, got {a.shape} and {b.shape}")
    return TensorType((a.shape[0], b.shape[1]), F32)
