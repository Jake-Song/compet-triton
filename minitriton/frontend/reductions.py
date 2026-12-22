"""TTIR selection for reductions, ordering and prefix scans."""

from minitriton.frontend.shape_ops import axis_of, reshape, tensor
from minitriton.ir.types import BF16, F16, F32, I1, I32, TensorType

REDUCE = {"sum", "mean", "min", "max", "argmin", "argmax", "prod", "any", "all", "std", "var", "logsumexp"}
SCAN = {"scan", "cumsum", "cumprod", "cummax", "cummin"}
ORDER = {"topk", "sort", "argsort"}
COLLECTIVES = REDUCE | SCAN | ORDER | {"log_softmax", "reduce", "associative_scan"}
COMBINERS = {"sum": "sum", "prod": "prod", "min": "min", "max": "max", "minimum": "min", "maximum": "max"}


def collective(visitor, name, args):
    compact = name == "reduce"
    if name in ("reduce", "associative_scan"):
        combine = args["combine_fn"]
        if not isinstance(combine, str) or combine not in COMBINERS:
            raise ValueError("combine_fn must be sum, prod, min or max")
        op = COMBINERS[combine]
        if compact:
            name, args["keepdims"] = op, args["keep_dims"]
        else:
            name, args["op"] = "scan", op
    for flag in ("keepdims", "reverse", "exclusive", "largest", "sorted", "descending", "return_indices"):
        if flag in args and type(args[flag]) is not bool:
            raise TypeError(f"{flag} must be a compile-time boolean")
    x = args["x"]
    ty = tensor(x)
    axis = args["axis"]
    whole = axis is None and name in REDUCE
    rank = len(ty.shape)
    if whole:
        x = reshape(visitor, x, (ty.numel,))
        axis = 0
    ty = tensor(x)
    axis = axis_of(axis, len(ty.shape))
    prefix, width, suffix = ty.shape[:axis], ty.shape[axis], ty.shape[axis + 1:]

    def emit(code, shape, dtype, **attrs):
        return visitor.fn.add_op("tt." + code, [x], TensorType(shape or (1,), dtype),
                                 {"axis": axis, **attrs}, code).result

    if name in ORDER:
        count = args.get("k", width)
        if type(count) is not int or not 1 <= count <= width:
            raise ValueError("topk requires a static k between 1 and the selected axis length")
        attrs = dict(descending=args.get("largest", args.get("descending", False)), sorted=args.get("sorted", True))
        shape = prefix + (count,) + suffix
        if name == "argsort":
            return emit("argsort", shape, I32, **attrs)
        values = emit("topk" if name == "topk" else "sort", shape, ty.elem_type, **attrs)
        if not args["return_indices"]:
            return values
        return values, emit("argsort", shape, I32, **attrs)

    if name in SCAN:
        operation = args.get("op", name[3:])
        if operation not in ("sum", "prod", "max", "min"):
            raise ValueError("scan op must be sum, prod, max or min")
        return emit("scan", ty.shape, ty.elem_type, operation=operation, reverse=args["reverse"],
                    exclusive=args["exclusive"])

    if name == "log_softmax":
        return visitor._elementwise(name, x, axis)
    if not compact and not whole and name in ("sum", "mean", "max", "min") and ty.elem_type == F32:
        return visitor._elementwise(name, x, axis, keepdims=args["keepdims"])
    shape = prefix + ((1,) if args["keepdims"] else ()) + suffix
    if whole and args["keepdims"]:
        shape = (1,) * rank
    dtype = ty.elem_type
    if name in ("argmin", "argmax"):
        dtype = I32
    elif name in ("any", "all"):
        dtype = I1
    elif name in ("mean", "std", "var", "logsumexp") or (
        name in ("sum", "prod") and ty.elem_type in (F16, BF16)
    ):
        dtype = F32
    elif name in ("sum", "prod") and ty.elem_type == I1:
        dtype = I32
    correction = args.get("correction", 0)
    if type(correction) is not int or not 0 <= correction < width:
        raise ValueError("Expected 0 <= correction < reduction width")
    return emit("reduce_" + name, shape, dtype, correction=correction, compact=True)
