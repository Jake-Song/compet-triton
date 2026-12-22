"""Layer 0: MiniTriton DSL (`minitriton.language`), mirroring `triton.language`.

These symbols are recognized by the AST -> TTIR frontend (`ast_to_ttir.py`)
when compiling `@mt.jit` kernels. Calling them directly in normal Python
outside compilation raises an error, just like real Triton.
"""

from __future__ import annotations

from typing import Any

from minitriton.ir.types import BF16 as bfloat16, F16 as float16, F32 as float32
from minitriton.ir.types import I1 as bool_, I32 as int32, I64 as int64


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


def load(pointer: Any, mask: Any = None, other: Any = None, *, boundary_check=(), padding_option="") -> Any:
    return _not_in_kernel("load")


def store(pointer: Any, value: Any, mask: Any = None, *, boundary_check=()) -> Any:
    return _not_in_kernel("store")


def maximum(a: Any, b: Any) -> Any:
    return _not_in_kernel("maximum")


def dot(a: Any, b: Any) -> Any:
    """Multiply matrices with broadcastable batch dimensions and FP32 accumulation."""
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


def softplus(x: Any, beta: float = 1.0, threshold: float = 20.0) -> Any:
    return _not_in_kernel("softplus")


def relu(x: Any) -> Any:
    return _not_in_kernel("relu")


def gelu(x: Any, approximate: str = "tanh") -> Any:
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


def rmsnorm(x: Any, eps: float = 1e-5, axis: int = -1, *, weight=None) -> Any:
    return _not_in_kernel("rmsnorm")


def layernorm(x: Any, eps: float = 1e-5, axis: int = -1, *, weight=None, bias=None) -> Any:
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


def zeros(shape: tuple[int, ...], dtype=float32) -> Any:
    return _not_in_kernel("zeros")


def full(shape: tuple[int, ...], value: float, dtype=float32) -> Any:
    return _not_in_kernel("full")


def load_tile(pointer: Any, offsets: tuple[int, ...], shape: tuple[int, ...], other: float = 0.0) -> Any:
    return _not_in_kernel("load_tile")


def store_tile(pointer: Any, offsets: tuple[int, ...], value: Any) -> Any:
    return _not_in_kernel("store_tile")


def gather(source, indices, axis=None, mask=None, other=0) -> Any:
    """Read flat or per-axis integer indices from a buffer or a loaded tensor."""
    return _not_in_kernel("gather")


def scatter(source, indices, values, axis=None, mask=None) -> Any:
    """Write indexed HBM elements, or return an updated copy of a local tensor."""
    return _not_in_kernel("scatter")


def embedding(source, indices) -> Any:
    return _not_in_kernel("embedding")


def index_select(source, axis, indices) -> Any:
    return _not_in_kernel("index_select")


def atomic_add(pointer, value, mask=None) -> Any:
    return _not_in_kernel("atomic_add")


def atomic_min(pointer, value, mask=None) -> Any:
    return _not_in_kernel("atomic_min")


def atomic_max(pointer, value, mask=None) -> Any:
    return _not_in_kernel("atomic_max")


def atomic_xchg(pointer, value, mask=None) -> Any:
    return _not_in_kernel("atomic_xchg")


def atomic_and(pointer, value, mask=None) -> Any:
    return _not_in_kernel("atomic_and")


def atomic_or(pointer, value, mask=None) -> Any:
    return _not_in_kernel("atomic_or")


def atomic_xor(pointer, value, mask=None) -> Any:
    return _not_in_kernel("atomic_xor")


def atomic_cas(pointer, compare, value, mask=None) -> Any:
    return _not_in_kernel("atomic_cas")


def reshape(x, shape) -> Any:
    return _not_in_kernel("reshape")


def view(x, shape) -> Any:
    return _not_in_kernel("view")


def permute(x, dims) -> Any:
    return _not_in_kernel("permute")


def expand_dims(x, axis) -> Any:
    return _not_in_kernel("expand_dims")


def unsqueeze(x, axis) -> Any:
    return _not_in_kernel("unsqueeze")


def squeeze(x, axis=None) -> Any:
    return _not_in_kernel("squeeze")


def flatten(x, start_dim=0, end_dim=-1) -> Any:
    return _not_in_kernel("flatten")


def broadcast_to(x, shape) -> Any:
    return _not_in_kernel("broadcast_to")


def broadcast(x, y) -> Any:
    return _not_in_kernel("broadcast")


def slice(x, starts, sizes, strides=None) -> Any:
    return _not_in_kernel("slice")


def cat(tensors, axis=0) -> Any:
    return _not_in_kernel("cat")


def stack(tensors, axis=0) -> Any:
    return _not_in_kernel("stack")


def join(x, y) -> Any:
    return _not_in_kernel("join")


def split(x, sections=None, axis=-1) -> Any:
    return _not_in_kernel("split")


def flip(x, axis=-1) -> Any:
    return _not_in_kernel("flip")


def repeat(x, repeats) -> Any:
    return _not_in_kernel("repeat")


def interleave(x, y) -> Any:
    return _not_in_kernel("interleave")


def argmax(x, axis=-1, keepdims=False) -> Any:
    return _not_in_kernel("argmax")


def argmin(x, axis=-1, keepdims=False) -> Any:
    return _not_in_kernel("argmin")


def prod(x, axis=-1, keepdims=False) -> Any:
    return _not_in_kernel("prod")


def any(x, axis=-1, keepdims=False) -> Any:
    return _not_in_kernel("any")


def all(x, axis=-1, keepdims=False) -> Any:
    return _not_in_kernel("all")


def std(x, axis=-1, keepdims=False, correction=0) -> Any:
    return _not_in_kernel("std")


def var(x, axis=-1, keepdims=False, correction=0) -> Any:
    return _not_in_kernel("var")


def logsumexp(x, axis=-1, keepdims=False) -> Any:
    return _not_in_kernel("logsumexp")


def log_softmax(x, axis=-1) -> Any:
    return _not_in_kernel("log_softmax")


def topk(x, k, axis=-1, largest=True, sorted=True, return_indices=True) -> Any:
    """Return the selected values and, by default, their stable int32 indices."""
    return _not_in_kernel("topk")


def sort(x, axis=-1, descending=False, return_indices=False) -> Any:
    return _not_in_kernel("sort")


def argsort(x, axis=-1, descending=False) -> Any:
    return _not_in_kernel("argsort")


def reduce(x, axis=-1, combine_fn="sum", keep_dims=False) -> Any:
    """Reduce a static axis with sum, prod, min or max and return a compact result."""
    return _not_in_kernel("reduce")


def associative_scan(x, axis=-1, combine_fn="sum", reverse=False, exclusive=False) -> Any:
    """Compute a prefix scan using one of the supported associative operations."""
    return _not_in_kernel("associative_scan")


def scan(x, axis=-1, op="sum", reverse=False, exclusive=False) -> Any:
    return _not_in_kernel("scan")


def cumsum(x, axis=-1, reverse=False, exclusive=False) -> Any:
    return _not_in_kernel("cumsum")


def cumprod(x, axis=-1, reverse=False, exclusive=False) -> Any:
    return _not_in_kernel("cumprod")


def cummax(x, axis=-1, reverse=False, exclusive=False) -> Any:
    return _not_in_kernel("cummax")


def cummin(x, axis=-1, reverse=False, exclusive=False) -> Any:
    return _not_in_kernel("cummin")


def cast(x, dtype) -> Any:
    return _not_in_kernel("cast")


def to(x, dtype) -> Any:
    return _not_in_kernel("to")


def bitcast(x, dtype) -> Any:
    return _not_in_kernel("bitcast")


def sin(x) -> Any:
    return _not_in_kernel("sin")


def cos(x) -> Any:
    return _not_in_kernel("cos")


def tan(x) -> Any:
    return _not_in_kernel("tan")


def asin(x) -> Any:
    return _not_in_kernel("asin")


def acos(x) -> Any:
    return _not_in_kernel("acos")


def atan(x) -> Any:
    return _not_in_kernel("atan")


def sinh(x) -> Any:
    return _not_in_kernel("sinh")


def cosh(x) -> Any:
    return _not_in_kernel("cosh")


def erf(x) -> Any:
    return _not_in_kernel("erf")


def erfc(x) -> Any:
    return _not_in_kernel("erfc")


def exp2(x) -> Any:
    return _not_in_kernel("exp2")


def log2(x) -> Any:
    return _not_in_kernel("log2")


def expm1(x) -> Any:
    return _not_in_kernel("expm1")


def log1p(x) -> Any:
    return _not_in_kernel("log1p")


def reciprocal(x) -> Any:
    return _not_in_kernel("reciprocal")


def floor(x) -> Any:
    return _not_in_kernel("floor")


def ceil(x) -> Any:
    return _not_in_kernel("ceil")


def round(x) -> Any:
    return _not_in_kernel("round")


def trunc(x) -> Any:
    return _not_in_kernel("trunc")


def sign(x) -> Any:
    return _not_in_kernel("sign")


def isinf(x) -> Any:
    return _not_in_kernel("isinf")


def isnan(x) -> Any:
    return _not_in_kernel("isnan")


def atan2(a, b) -> Any:
    return _not_in_kernel("atan2")


def fmod(a, b) -> Any:
    return _not_in_kernel("fmod")


def matmul(a, b) -> Any:
    return _not_in_kernel("matmul")


def bmm(a, b) -> Any:
    return _not_in_kernel("bmm")


def num_programs(axis=0) -> Any:
    return _not_in_kernel("num_programs")


def make_block_ptr(base, shape, strides, offsets, block_shape, order) -> Any:
    """Describe a block with element strides and axes in fastest-first order."""
    return _not_in_kernel("make_block_ptr")


def advance(pointer, offsets) -> Any:
    return _not_in_kernel("advance")


__all__ = [
    "abs", "acos", "advance", "all", "any", "arange", "argmax", "argmin", "argsort", "asin",
    "associative_scan", "atan", "atan2", "atomic_add", "atomic_and", "atomic_cas", "atomic_max",
    "atomic_min", "atomic_or", "atomic_xchg", "atomic_xor", "bfloat16", "bitcast", "bmm", "bool_",
    "broadcast", "broadcast_to", "cast", "cat", "ceil", "clamp", "constexpr", "cos", "cosh", "cummax",
    "cummin", "cumprod", "cumsum", "dot", "embedding", "erf", "erfc", "exp", "exp2", "expand_dims", "expm1",
    "flatten", "flip", "float16", "float32", "floor", "fma", "fmod", "full", "gather", "gelu",
    "index_select", "int32", "int64", "interleave", "isinf", "isnan", "join", "layernorm", "load",
    "load_tile", "log", "log1p", "log2", "log_softmax", "logsumexp", "make_block_ptr", "matmul", "max",
    "maximum", "mean", "min", "minimum", "neg", "num_programs", "permute", "pow", "prod", "program_id",
    "reciprocal", "reduce", "relu", "repeat", "reshape", "rmsnorm", "round", "rsqrt", "scan", "scatter",
    "sigmoid", "sign", "silu", "sin", "sinh", "slice", "softmax", "softplus", "sort", "split", "sqrt", "squeeze",
    "stack", "std", "store", "store_tile", "sum", "tan", "tanh", "to", "topk", "trans", "transpose",
    "trunc", "unsqueeze", "var", "view", "where", "zeros",
]
