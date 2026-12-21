"""Layer 0: MiniTriton DSL (`minitriton.language`), mirroring `triton.language`.

These symbols are recognized by the AST -> TTIR frontend (`ast_to_ttir.py`)
when compiling `@mt.jit` kernels. Calling them directly in normal Python
outside compilation raises an error, just like real Triton.
"""

from __future__ import annotations

from typing import Any


class constexpr:
    """Type annotation / wrapper marking a compile-time constant parameter."""

    def __init__(self, value: Any) -> None:
        self.value = value

    def __repr__(self) -> str:
        return f"constexpr({self.value!r})"


def _not_in_kernel(name: str) -> Any:
    raise RuntimeError(f"minitriton.language.{name} can only be called inside a @minitriton.jit kernel")


def program_id(axis: int = 0) -> Any:
    return _not_in_kernel("program_id")


def arange(start: int, end: int) -> Any:
    return _not_in_kernel("arange")


def load(pointer: Any, mask: Any = None, other: Any = None) -> Any:
    return _not_in_kernel("load")


def store(pointer: Any, value: Any, mask: Any = None) -> Any:
    return _not_in_kernel("store")


def maximum(a: Any, b: Any) -> Any:
    return _not_in_kernel("maximum")


def dot(a: Any, b: Any) -> Any:
    """Multiply static FP32 matrices [M, K] and [K, N] using the NPU's tile schedule."""
    return _not_in_kernel("dot")


def abs(x: Any) -> Any:
    return _not_in_kernel("abs")


def neg(x: Any) -> Any:
    return _not_in_kernel("neg")


def exp(x: Any) -> Any:
    return _not_in_kernel("exp")


def log(x: Any) -> Any:
    return _not_in_kernel("log")


def sqrt(x: Any) -> Any:
    return _not_in_kernel("sqrt")


def rsqrt(x: Any) -> Any:
    return _not_in_kernel("rsqrt")


def tanh(x: Any) -> Any:
    return _not_in_kernel("tanh")


def sigmoid(x: Any) -> Any:
    return _not_in_kernel("sigmoid")


def silu(x: Any) -> Any:
    return _not_in_kernel("silu")


def relu(x: Any) -> Any:
    return _not_in_kernel("relu")


def gelu(x: Any) -> Any:
    return _not_in_kernel("gelu")


def minimum(a: Any, b: Any) -> Any:
    return _not_in_kernel("minimum")


def pow(a: Any, b: Any) -> Any:
    return _not_in_kernel("pow")


def sum(x: Any, axis: int = -1, keepdims: bool = False) -> Any:
    return _not_in_kernel("sum")


def mean(x: Any, axis: int = -1, keepdims: bool = False) -> Any:
    return _not_in_kernel("mean")


def max(x: Any, axis: int = -1, keepdims: bool = False) -> Any:
    return _not_in_kernel("max")


def min(x: Any, axis: int = -1, keepdims: bool = False) -> Any:
    return _not_in_kernel("min")


def softmax(x: Any, axis: int = -1) -> Any:
    return _not_in_kernel("softmax")


def rmsnorm(x: Any, eps: float = 1e-5, axis: int = -1) -> Any:
    return _not_in_kernel("rmsnorm")


def layernorm(x: Any, eps: float = 1e-5, axis: int = -1) -> Any:
    return _not_in_kernel("layernorm")


def where(condition: Any, x: Any, y: Any) -> Any:
    return _not_in_kernel("where")


def clamp(x: Any, min_val: Any, max_val: Any) -> Any:
    return _not_in_kernel("clamp")


def fma(a: Any, b: Any, c: Any) -> Any:
    return _not_in_kernel("fma")


def trans(x: Any) -> Any:
    return _not_in_kernel("trans")


def transpose(x: Any) -> Any:
    return _not_in_kernel("transpose")


def zeros(shape: tuple[int, ...]) -> Any:
    return _not_in_kernel("zeros")


def full(shape: tuple[int, ...], value: float) -> Any:
    return _not_in_kernel("full")


def load_tile(pointer: Any, offsets: tuple[int, ...], shape: tuple[int, ...], other: float = 0.0) -> Any:
    return _not_in_kernel("load_tile")


def store_tile(pointer: Any, offsets: tuple[int, ...], value: Any) -> Any:
    return _not_in_kernel("store_tile")


__all__ = [
    "constexpr", "program_id", "arange", "load", "store", "maximum", "dot",
    "abs", "neg", "exp", "log", "sqrt", "rsqrt", "tanh", "sigmoid", "silu", "relu", "gelu",
    "minimum", "pow", "sum", "mean", "max", "min", "softmax", "rmsnorm", "layernorm",
    "where", "clamp", "fma", "trans", "transpose", "zeros", "full", "load_tile", "store_tile",
]
