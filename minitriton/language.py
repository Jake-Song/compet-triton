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


__all__ = ["constexpr", "program_id", "arange", "load", "store", "maximum", "dot"]
