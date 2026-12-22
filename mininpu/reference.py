"""Small, independent numerical references for MiniNPU conformance tests.

NumPy supplies storage and indexing. All FP32 arithmetic, including FMA, uses
integer significands in _ieee. No native extension or BLAS kernel is required.
"""

import numpy as np

from . import _ieee as fp


class BitMismatch(AssertionError):
    """First differing element, with both bit patterns (including signed zeros)."""

    def __init__(self, name, index, actual, expected, width):
        self.name, self.index = name, index
        self.actual, self.expected = actual, expected
        digits = width // 4
        super().__init__(
            f"{name}{index}: expected 0x{expected:0{digits}x}, got 0x{actual:0{digits}x} "
            f"(xor 0x{actual ^ expected:0{digits}x})"
        )


def _array(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu()
        if str(x.dtype) == "torch.bfloat16":
            x = x.float()
        x = x.numpy()
    return np.asarray(x)


def assert_bit_exact(actual, expected, *, name="output"):
    """Compare storage bits without tolerances, broadcasting or equal-NaN shortcuts.

    As in NPUSimulator.read_output, bfloat16 is represented as exact f32 lanes.
    """
    a, b = _array(actual), _array(expected)
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError(f"{name}: expected {b.dtype}{b.shape}, got {a.dtype}{a.shape}")
    if a.dtype.kind not in "biuf" or a.itemsize not in (1, 2, 4, 8):
        raise TypeError(f"Unsupported comparison dtype {a.dtype}")
    unsigned = np.dtype(f"u{a.itemsize}").newbyteorder(a.dtype.byteorder)
    left, right = a.view(unsigned), b.view(unsigned)
    different = left != right
    if np.any(different):
        index = tuple(map(int, np.unravel_index(np.argmax(different), a.shape)))
        raise BitMismatch(name, index, int(left[index]), int(right[index]), 8 * a.itemsize)


def _bits(values):
    return _array(values).astype(np.float32, copy=False).view(np.uint32)


def _map(func, *values):
    inputs = np.broadcast_arrays(*map(_bits, values))
    result = np.empty(inputs[0].shape, np.uint32)
    for index in np.ndindex(result.shape):
        result[index] = func(*(int(v[index]) for v in inputs))
    return result.view(np.float32)


def cast(values, dtype):
    """Convert f32 to 'f16', 'bf16' or 'f32'. BF16 uses widened f32 storage."""
    if dtype == "f32":
        return _bits(values).view(np.float32)
    if dtype not in ("f16", "bf16"):
        raise ValueError("Expected f16, bf16 or f32")
    src = _bits(values)
    result = np.empty(src.shape, np.uint16)
    for index in np.ndindex(src.shape):
        result[index] = fp.narrow(int(src[index]), dtype)
    if dtype == "bf16":
        return (result.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return result.view(np.float16)


def fma(a, b, c):
    """FP32 a*b+c, rounded once, with NumPy broadcasting."""
    return _map(fp.fma, a, b, c)


def _product(a, b, pe_mac):
    """One MXU instruction. K fragments inside a PE array share the same sum."""
    if pe_mac not in ("mul_add", "fma"):
        raise ValueError("pe_mac must be 'mul_add' or 'fma'")
    if a.ndim < 2 or b.ndim < 2 or a.shape[-1] != b.shape[-2]:
        raise ValueError("Expected (..., M, K) and (..., K, N)")
    batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    m, k = a.shape[-2:]
    n = b.shape[-1]
    left = np.broadcast_to(_bits(a), batch + (m, k))
    right = np.broadcast_to(_bits(b), batch + (k, n))
    result = np.empty(batch + (m, n), dtype=np.uint32)
    for group in np.ndindex(batch):
        # Convert once to unbounded Python integers, before any arithmetic.
        rows, columns = left[group].tolist(), right[group].T.tolist()
        for i, row in enumerate(rows):
            for j, col in enumerate(columns):
                partial = 0
                if pe_mac == "fma":
                    for x, y in zip(row, col):
                        partial = fp.fma(x, y, partial)
                else:
                    for x, y in zip(row, col):
                        partial = fp.add(partial, fp.mul(x, y))
                result[group + (i, j)] = partial
    return result.view(np.float32)


def matmul(a, b, *, block_k=None, split_k=1, pe_mac="mul_add", bias=None, activation="none", out_dtype="f32"):
    """Reference for a logical tiled GEMM or batched GEMM, independent of the ISA.

    Consecutive K tiles are balanced over split_k ranks. Each rank accumulates
    tile results before merging rank 1, 2, ... into rank 0, then applies bias
    and activation. Pass quantized inputs and the actual scheduled block_k.
    Omit block_k for a single MXU product without a separate tile accumulator.
    """
    left, right = _array(a), _array(b)
    if left.ndim < 2 or right.ndim < 2 or left.shape[-1] != right.shape[-2]:
        raise ValueError("Expected (..., M, K) and (..., K, N)")
    k = left.shape[-1]
    bk = k if block_k is None else block_k
    if type(bk) is not int or bk <= 0:
        raise ValueError("block_k must be a positive integer")
    tiles = (k + bk - 1) // bk
    if type(split_k) is not int or not 1 <= split_k <= tiles:
        raise ValueError("split_k must be between 1 and the number of K tiles")
    base, extra = divmod(tiles, split_k)
    start, total = 0, None
    for rank in range(split_k):
        acc = np.float32(0)
        for _ in range(base + (rank < extra)):
            part = slice(start, start + bk)
            tile = _product(left[..., part], right[..., part, :], pe_mac)
            # A bare product can underflow to -0. Adding a +0 tile accumulator
            # is a separate instruction that would change it to +0.
            acc = tile if block_k is None else _map(fp.add, acc, tile)
            start += bk
        total = acc if total is None else _map(fp.add, total, acc)
    if bias is not None:
        total = _map(fp.add, total, np.broadcast_to(_array(bias), total.shape))
    if activation in ("relu", "maxnum"):
        total = _map(lambda x: fp.maximum(x, 0, activation == "maxnum"), total)
    elif activation != "none":
        raise ValueError("Expected activation 'none', 'relu' or 'maxnum'")
    return cast(total, out_dtype)
