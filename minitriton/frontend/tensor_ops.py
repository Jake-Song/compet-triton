"""Shape-checked MiniTriton tensor and indexed memory operations."""

from __future__ import annotations

from minitriton.frontend.reductions import COLLECTIVES, collective
from minitriton.frontend.shape_ops import SHAPE, axis_of, broadcast_shape, shape_op, tensor
from minitriton.ir.ops import Value
from minitriton.ir.types import BUFFER_TYPES, F32, I1, I32, I64, PointerType, TensorType, element

INDEX = {"gather", "scatter", "index_select", "embedding"}
ATOMIC = {"atomic_" + op for op in ("add", "min", "max", "xchg", "cas", "and", "or", "xor")}
EXTENSIONS = INDEX | ATOMIC | SHAPE | COLLECTIVES | {"cast", "to", "bitcast"}


def dtype_of(dtype):
    if isinstance(dtype, str):
        dtype = BUFFER_TYPES.get(dtype, dtype)
    if dtype not in BUFFER_TYPES.values():
        raise TypeError(f"Unsupported MiniTriton dtype {dtype}")
    return dtype


def cast(v, x, dtype, *, bitcast=False):
    x = v._materialize(x)
    src = element(x.ty)
    dtype = dtype_of(dtype)
    if isinstance(src, PointerType):
        raise TypeError("Cannot cast a buffer pointer")
    if src == dtype:
        return x
    if bitcast and {dtype, src} != {I32, F32}:
        raise TypeError("bitcast requires float32 and int32")
    ty = TensorType(x.ty.shape, dtype) if isinstance(x.ty, TensorType) else dtype
    return v.fn.add_op("tt.bitcast" if bitcast else "tt.cast", [x], ty, name_hint="cast").result


def promote(visitor, a, b, *, floating=False):
    """Choose a common arithmetic type independently of operand order."""
    left, right = element(a.ty), element(b.ty)
    if isinstance(left, PointerType) or isinstance(right, PointerType):
        raise TypeError("Expected numeric operands")
    if left == right and (not floating or left.is_float):
        return a, b
    if floating or left.is_float or right.is_float:
        dtype = F32
    else:
        dtype = I64 if I64 in (left, right) else I32
    return cast(visitor, a, dtype), cast(visitor, b, dtype)


def _compatible(v, shape):
    if isinstance(v.ty, TensorType) and broadcast_shape(v.ty.shape, shape) != shape:
        raise ValueError(f"Cannot broadcast {v.ty.shape} to {shape}")


def _mask(visitor, mask, shape):
    if type(mask) is bool:
        mask = visitor._materialize(mask)
    if not isinstance(mask, Value) or element(mask.ty) != I1:
        raise TypeError("Expected a boolean mask")
    _compatible(mask, shape)
    return mask


def memory_access(visitor, name, args):
    ptr = args["pointer"]
    if not isinstance(ptr, Value) or not visitor._is_ptr_like(ptr.ty):
        raise TypeError(f"{name} requires a buffer pointer")
    ty = visitor._deref_type(ptr.ty)
    shape = getattr(ty, "shape", ())
    operands = [ptr]

    def operand(value):
        v = visitor._materialize(value, ty)
        if visitor._is_ptr_like(v.ty):
            raise TypeError(f"{name} expects a numeric value")
        if shape and not isinstance(v.ty, TensorType):
            return visitor._splat(v, shape)
        return v

    if name == "store":
        value = operand(args["value"])
        if ptr.defining_op and shape:
            _compatible(value, shape)
        operands.append(value)
    if args["mask"] is not None:
        operands.append(_mask(visitor, args["mask"], shape))
        if args.get("other") is not None:
            other = operand(args["other"])
            _compatible(other, shape)
            operands.append(other)
    elif args.get("other") is not None:
        raise ValueError("load other requires a mask")
    return visitor.fn.add_op("tt." + name, operands, ty if name == "load" else None, name_hint=name).result


def _indexed(visitor, name, args):
    store = name == "scatter"
    select = name in ("index_select", "embedding")
    base, idx = args["source"], args["indices"]
    if not isinstance(base, Value):
        raise TypeError("Expected a tensor or buffer")
    idx_ty = tensor(idx)
    if element(idx_ty) not in (I32, I64):
        raise TypeError(f"{name} requires integer indices")
    src_ty = element(base.ty)
    pointer = isinstance(src_ty, PointerType)
    dtype = src_ty.elem_type if pointer else src_ty
    if pointer and base.defining_op:
        raise ValueError("Use an unmodified buffer for indexed access")
    src_shape = getattr(base.ty, "shape", ())
    if name == "embedding" and len(src_shape) != 2:
        raise ValueError("embedding expects a [vocabulary, features] table")
    axis = 0 if name == "embedding" else args.get("axis")
    attrs = dict(indexed=True)
    shape = idx_ty.shape
    if axis is not None:
        axis = axis_of(axis, len(src_shape))
        attrs.update(axis=axis, base_shape=src_shape, select=select)
        if select:
            shape = src_shape[:axis] + shape + src_shape[axis + 1:]
        elif len(src_shape) != len(shape) or any(
            d != axis and n > src_shape[d] for d, n in enumerate(shape)
        ):
            raise ValueError("Index shape must fit all non-indexed axes")
    operands = [base, idx]
    if store:
        values = visitor._materialize(args["values"], dtype)
        _compatible(values, shape)
        operands.append(values)
    if args.get("mask") is not None:
        if not pointer:
            raise ValueError("Masked gather/scatter requires an HBM buffer")
        operands.append(_mask(visitor, args["mask"], shape))
        attrs["masked"] = True
        if not store:
            other = visitor._materialize(args["other"], dtype)
            _compatible(other, shape)
            operands.append(other)
    if pointer:
        code = "tt.index_store" if store else "tt.index_load"
        attrs["shape"] = shape
        ty = None if store else TensorType(shape, dtype)
    else:
        code = "tt.scatter" if store else "tt.gather"
        attrs["base_shape"] = src_shape
        attrs["index_shape"] = shape
        ty = base.ty if store else TensorType(shape, dtype)
    return visitor.fn.add_op(code, operands, ty, attrs, name).result


def _atomic(visitor, name, args):
    ptr = args["pointer"]
    if not isinstance(ptr, Value) or not visitor._is_ptr_like(ptr.ty):
        raise TypeError("Atomic operations require a buffer pointer")
    ty = visitor._deref_type(ptr.ty)
    kind = name.removeprefix("atomic_")
    if element(ty) not in (I32, I64, F32) or (kind in ("and", "or", "xor") and element(ty) == F32):
        raise TypeError(f"Unsupported dtype for {name}")
    operands = [ptr]
    shape = getattr(ty, "shape", ())
    for key in (("compare", "value") if kind == "cas" else ("value",)):
        value = visitor._materialize(args[key], element(ty))
        _compatible(value, shape)
        operands.append(value)
    if args["mask"] is not None:
        operands.append(_mask(visitor, args["mask"], shape))
    return visitor.fn.add_op("tt.atomic", operands, ty, {"operation": kind}, name).result


def extension(visitor, name, args):
    if name in ("cast", "to", "bitcast"):
        return cast(visitor, args["x"], args["dtype"], bitcast=name == "bitcast")
    if name in COLLECTIVES:
        return collective(visitor, name, args)
    if name in SHAPE:
        return shape_op(visitor, name, args)
    if name in INDEX:
        return _indexed(visitor, name, args)
    if name in ATOMIC:
        return _atomic(visitor, name, args)
    raise NotImplementedError(f"Unsupported DSL call: {name}")
