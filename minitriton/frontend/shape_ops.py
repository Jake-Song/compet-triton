"""Static shape inference and affine tensor indexing for MiniTriton."""

from math import prod

from minitriton.ir.ops import Value
from minitriton.ir.types import PointerType, TensorType, element


def axis_of(axis, rank):
    if type(axis) is not int or not -rank <= axis < rank:
        raise ValueError(f"Axis {axis!r} is outside a rank-{rank} tensor")
    return axis % rank


def tensor(value):
    if not isinstance(value, Value) or not isinstance(value.ty, TensorType) or isinstance(element(value.ty), PointerType):
        raise TypeError("Expected a loaded tensor")
    return value.ty


def broadcast_shape(*shapes):
    result = []
    for i in range(1, max(map(len, shapes)) + 1):
        dims = {shape[-i] for shape in shapes if i <= len(shape)} - {1}
        if len(dims) > 1:
            raise ValueError(f"Incompatible tensor shapes {shapes}")
        result.append(next(iter(dims), 1))
    return tuple(reversed(result))


SHAPE = {
    "reshape", "view", "flatten", "permute", "expand_dims", "unsqueeze", "squeeze",
    "broadcast", "broadcast_to", "slice", "flip", "repeat", "cat", "stack", "join", "split", "interleave",
}


def _dims(dims):
    if type(dims) is int:
        dims = (dims,)
    if not isinstance(dims, tuple) or not dims or any(type(d) is not int for d in dims):
        raise ValueError("Expected a static integer shape")
    return dims


def _strides(shape):
    return tuple(prod(shape[i+1:]) for i in range(len(shape)))


def _emit(v, opcode, x, shape, **attrs):
    if any(d <= 0 for d in shape):
        raise ValueError("Empty tensor dimensions are not supported")
    ty = TensorType(shape or (1,), tensor(x).elem_type)
    if not shape and "strides" in attrs:
        attrs["strides"] = (0,)
    return v.fn.add_op(opcode, [x], ty, attrs).result


def reshape(v, x, shape):
    count = tensor(x).numel
    shape = _dims(shape)
    if shape.count(-1) > 1 or any(i == 0 or i < -1 for i in shape):
        raise ValueError(f"Invalid reshape dimensions {shape}")
    if -1 in shape:
        shape = tuple(count // -prod(shape) if i == -1 else i for i in shape)
    if prod(shape) != count:
        raise ValueError(f"Reshape must preserve the element count ({count})")
    return _emit(v, "tt.reshape", x, shape)


def broadcast_to(v, x, shape):
    src = tensor(x).shape
    shape = _dims(shape)
    if src == shape:
        return x
    if broadcast_shape(src, shape) != shape:
        raise ValueError(f"Cannot broadcast {src} to {shape}")
    return _emit(v, "tt.broadcast", x, shape)


def subscript(v, x, key):
    """Lower Python basic indexing to a VMEM offset and per-dimension strides."""
    shape = tensor(x).shape
    key = key if isinstance(key, tuple) else (key,)
    missing = len(shape) - sum(k is not None and k is not Ellipsis for k in key)
    if missing < 0 or sum(k is Ellipsis for k in key) > 1:
        raise ValueError("Too many tensor indices or ellipses")
    fill = (slice(None),) * missing
    if any(k is Ellipsis for k in key):
        key = tuple(t for k in key for t in (fill if k is Ellipsis else (k,)))
    else:
        key += fill
    dims = iter(zip(shape, _strides(shape)))
    out, strides, start = [], [], 0
    for k in key:
        if k is None:
            out.append(1)
            strides.append(0)
            continue
        n, stride = next(dims)
        if type(k) is int:
            if not -n <= k < n:
                raise IndexError(f"Index {k} outside axis of length {n}")
            start += (k % n) * stride
        elif isinstance(k, slice):
            if any(t is not None and type(t) is not int for t in (k.start, k.stop, k.step)):
                raise ValueError("Slice bounds must be static integers")
            lo, hi, step = k.indices(n)
            start += lo * stride
            out.append(len(range(lo, hi, step)))
            strides.append(step * stride)
        else:
            raise TypeError("Use gather for data-dependent indexing")
    return _emit(v, "tt.slice", x, tuple(out), start=start, strides=tuple(strides))


def _cat(v, xs, axis, stack):
    if not isinstance(xs, tuple) or not xs:
        raise TypeError("Expected a non-empty tuple of tensors")
    first = tensor(xs[0])
    axis = axis_of(axis, len(first.shape) + stack)
    if stack:
        if any(tensor(x) != first for x in xs):
            raise ValueError("Stack inputs must have identical shapes and types")
        shape = first.shape[:axis] + (1,) + first.shape[axis:]
        xs = tuple(reshape(v, x, shape) for x in xs)
    result = xs[0]
    for x in xs[1:]:
        a, b = tensor(result), tensor(x)
        if (a.elem_type != b.elem_type or a.shape[:axis] != b.shape[:axis]
                or a.shape[axis+1:] != b.shape[axis+1:] or len(a.shape) != len(b.shape)):
            raise ValueError("Incompatible concatenation shapes or types")
        shape = a.shape[:axis] + (a.shape[axis] + b.shape[axis],) + a.shape[axis+1:]
        ty = TensorType(shape, a.elem_type)
        result = v.fn.add_op("tt.cat", [result, x], ty, {"axis": axis}).result
    return result


def shape_op(v, name, args):
    if name in ("cat", "stack"):
        return _cat(v, args["tensors"], args["axis"], name == "stack")
    x = args["x"]
    shape = tensor(x).shape
    rank = len(shape)
    if name in ("reshape", "view"):
        return reshape(v, x, args["shape"])
    if name == "flatten":
        i, j = (axis_of(args[k], rank) for k in ("start_dim", "end_dim"))
        if i > j:
            raise ValueError("Invalid flatten axes")
        return reshape(v, x, shape[:i] + (prod(shape[i:j+1]),) + shape[j+1:])
    if name in ("unsqueeze", "expand_dims"):
        i = axis_of(args["axis"], rank+1)
        return reshape(v, x, shape[:i] + (1,) + shape[i:])
    if name == "squeeze":
        axis = None if args["axis"] is None else axis_of(args["axis"], rank)
        if axis is not None and shape[axis] != 1:
            raise ValueError("Cannot squeeze a non-singleton dimension")
        out = tuple(d for i, d in enumerate(shape) if d != 1 or axis not in (None, i))
        return reshape(v, x, out or (1,))
    if name == "permute":
        order = tuple(axis_of(i, rank) for i in _dims(args["dims"]))
        if sorted(order) != list(range(rank)):
            raise ValueError("Permutation must include each axis once")
        strides = _strides(shape)
        return _emit(v, "tt.permute", x, tuple(shape[i] for i in order), strides=tuple(strides[i] for i in order))
    if name == "broadcast_to":
        return broadcast_to(v, x, args["shape"])
    if name == "broadcast":
        return v._broadcast_pair(x, args["y"])
    if name == "repeat":
        repeats = _dims(args["repeats"])
        if any(n <= 0 for n in repeats):
            raise ValueError("Repeat counts must be positive")
        width = max(rank, len(repeats))
        shape = (1,) * (width-rank) + shape
        repeats = (1,) * (width-len(repeats)) + repeats
        dims = tuple(n*r for n, r in zip(shape, repeats))
        return _emit(v, "tt.repeat", x, dims, strides=_strides(shape), period=shape)
    if name == "flip":
        axes = {axis_of(i, rank) for i in _dims(args["axis"])}
        return subscript(v, x, tuple(slice(None, None, -1 if i in axes else 1) for i in range(rank)))
    if name == "slice":
        starts, sizes = _dims(args["starts"]), _dims(args["sizes"])
        steps = (1,) * rank if args["strides"] is None else _dims(args["strides"])
        if not (len(starts) == len(sizes) == len(steps) == rank):
            raise ValueError("Slice dimensions must match input rank")
        for n, lo, size, step in zip(shape, starts, sizes, steps):
            if step == 0 or not (0 <= lo < n and 0 <= lo+(size-1)*step < n):
                raise ValueError("Slice exceeds input bounds")
        strides = _strides(shape)
        return _emit(v, "tt.slice", x, sizes, start=sum(i*s for i, s in zip(starts, strides)),
                     strides=tuple(i*s for i, s in zip(steps, strides)))
    if name in ("join", "interleave"):
        joined = _cat(v, (x, args["y"]), -1, True)
        return joined if name == "join" else reshape(v, joined, shape[:-1] + (2*shape[-1],))
    if name == "split":
        axis = axis_of(args["axis"], rank)
        sizes = args["sections"]
        if sizes is None:
            if shape[axis] != 2:
                raise ValueError("split without sections expects a dimension of size two")
            return tuple(subscript(v, x, (slice(None),)*axis + (i,)) for i in range(2))
        if type(sizes) is int:
            if sizes <= 0:
                raise ValueError("Expected positive split size")
            sizes = tuple(min(sizes, shape[axis]-i) for i in range(0, shape[axis], sizes))
        sizes = _dims(sizes)
        if sum(sizes) != shape[axis] or min(sizes) < 1:
            raise ValueError("Invalid split sections")
        outputs = []
        start = 0
        for n in sizes:
            outputs.append(subscript(v, x, (slice(None),)*axis + (slice(start, start+n),)))
            start += n
        return tuple(outputs)
    raise NotImplementedError(name)
