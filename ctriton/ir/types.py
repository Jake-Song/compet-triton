"""CompetIR type system: scalars, pointers, and layout-annotated tensors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ctriton.ir.layouts import Layout


class IRType:
    """Base class for all CompetIR types."""

    @property
    def is_tensor(self) -> bool:
        return isinstance(self, TensorType)

    @property
    def is_pointer(self) -> bool:
        return isinstance(self, PointerType)

    @property
    def is_scalar(self) -> bool:
        return isinstance(self, ScalarType)


@dataclass(frozen=True)
class VoidType(IRType):
    def __str__(self) -> str:
        return "void"


@dataclass(frozen=True)
class ScalarType(IRType):
    name: str  # i1, i8, i16, i32, i64, f16, bf16, f32, f64
    bitwidth: int
    is_float: bool
    is_signed: bool = True

    @property
    def bytewidth(self) -> int:
        return max(1, self.bitwidth // 8)

    @property
    def is_int(self) -> bool:
        return not self.is_float

    @property
    def ptx_type(self) -> str:
        if self.name == "i1":
            return "pred"
        if self.name == "f16":
            return "f16"
        if self.name == "bf16":
            return "bf16"
        if self.name == "f32":
            return "f32"
        if self.name == "f64":
            return "f64"
        if self.name == "i8":
            return "s8" if self.is_signed else "u8"
        if self.name == "i16":
            return "s16" if self.is_signed else "u16"
        if self.name == "i32":
            return "s32" if self.is_signed else "u32"
        if self.name == "i64":
            return "s64" if self.is_signed else "u64"
        raise ValueError(f"Unknown scalar type: {self.name}")

    @property
    def ptx_reg_type(self) -> str:
        """PTX register storage class type."""
        if self.name == "i1":
            return "pred"
        if self.name == "f32":
            return "f32"
        if self.name == "f64":
            return "f64"
        if self.bitwidth <= 16:
            return "b16"
        if self.bitwidth == 32:
            return "b32"
        return "b64"

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class PointerType(IRType):
    elem_type: ScalarType
    address_space: int = 1  # 1 = global, 3 = shared

    @property
    def bytewidth(self) -> int:
        return 8 if self.address_space != 3 else 4

    @property
    def ptx_type(self) -> str:
        return "u64" if self.address_space != 3 else "u32"

    @property
    def ptx_reg_type(self) -> str:
        return "b64" if self.address_space != 3 else "b32"

    def __str__(self) -> str:
        if self.address_space == 1:
            return f"!tt.ptr<{self.elem_type}>"
        return f"!tt.ptr<{self.elem_type}, {self.address_space}>"


@dataclass(frozen=True)
class TensorType(IRType):
    shape: tuple[int, ...]
    elem_type: ScalarType | PointerType
    layout: Layout | None = None

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        prod = 1
        for d in self.shape:
            prod *= d
        return prod

    def with_layout(self, layout: Layout | None) -> TensorType:
        return TensorType(shape=self.shape, elem_type=self.elem_type, layout=layout)

    def with_elem_type(self, elem_type: ScalarType | PointerType) -> TensorType:
        return TensorType(shape=self.shape, elem_type=elem_type, layout=self.layout)

    def __str__(self) -> str:
        dims = "x".join(str(d) for d in self.shape)
        if self.layout is not None:
            return f"tensor<{dims}x{self.elem_type}, {self.layout}>"
        return f"tensor<{dims}x{self.elem_type}>"


# Canonical scalar singletons
VOID = VoidType()
I1 = ScalarType("i1", 1, is_float=False, is_signed=False)
I8 = ScalarType("i8", 8, is_float=False, is_signed=True)
I16 = ScalarType("i16", 16, is_float=False, is_signed=True)
I32 = ScalarType("i32", 32, is_float=False, is_signed=True)
I64 = ScalarType("i64", 64, is_float=False, is_signed=True)
F16 = ScalarType("f16", 16, is_float=True)
BF16 = ScalarType("bf16", 16, is_float=True)
F32 = ScalarType("f32", 32, is_float=True)
F64 = ScalarType("f64", 64, is_float=True)

_SCALAR_MAP: dict[str, ScalarType] = {
    "i1": I1,
    "i8": I8,
    "si8": I8,
    "ui8": ScalarType("i8", 8, is_float=False, is_signed=False),
    "i16": I16,
    "si16": I16,
    "ui16": ScalarType("i16", 16, is_float=False, is_signed=False),
    "i32": I32,
    "si32": I32,
    "ui32": ScalarType("i32", 32, is_float=False, is_signed=False),
    "i64": I64,
    "si64": I64,
    "ui64": ScalarType("i64", 64, is_float=False, is_signed=False),
    "index": I32,
    "f16": F16,
    "bf16": BF16,
    "f32": F32,
    "f64": F64,
}


def parse_scalar_type(name: str) -> ScalarType:
    if name not in _SCALAR_MAP:
        raise ValueError(f"Unsupported scalar type '{name}'")
    return _SCALAR_MAP[name]


def element_scalar_type(ty: IRType) -> ScalarType:
    if isinstance(ty, ScalarType):
        return ty
    if isinstance(ty, PointerType):
        return ty.elem_type
    if isinstance(ty, TensorType):
        return element_scalar_type(ty.elem_type)
    raise TypeError(f"Type {ty} has no scalar element type")
