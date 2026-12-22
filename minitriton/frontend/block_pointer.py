"""Block descriptors remain symbolic until a load or store consumes them."""

from dataclasses import dataclass, replace

from minitriton.conversion.addressing import pointer_parts
from minitriton.frontend.shape_ops import tensor
from minitriton.frontend.tensor_ops import cast
from minitriton.ir.ops import Value
from minitriton.ir.types import I32, I64, TensorType, element


def _coords(values, rank):
    if not isinstance(values, tuple) or len(values) != rank:
        raise ValueError("Block pointer coordinate rank mismatch")
    for x in values:
        if type(x) is int:
            if not -(2**31) <= x < 2**31:
                raise ValueError("Block pointer coordinate exceeds int32")
        elif not isinstance(x, Value) or x.ty not in (I32, I64):
            raise TypeError("Expected scalar integer block pointer coordinates")
    return values


def _add(v, a, b):
    if type(a) is int and type(b) is int:
        return a+b
    return v.fn.add_op("arith.addi", [v._materialize(a), v._materialize(b)], I32).result


@dataclass(frozen=True)
class BlockPointer:
    base: Value
    shape: tuple
    strides: tuple
    offsets: tuple
    block_shape: tuple[int, ...]
    order: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.block_shape, tuple) or not self.block_shape:
            raise ValueError("Expected a nonempty block shape")
        rank = len(self.block_shape)
        for values in (self.shape, self.strides, self.offsets):
            _coords(values, rank)
        if any(type(n) is not int or n < 1 for n in self.block_shape):
            raise ValueError("Expected positive static block dimensions")
        if any(type(n) is int and n < 1 for n in self.shape):
            raise ValueError("Expected positive logical dimensions")
        if not isinstance(self.order, tuple) or sorted(self.order) != list(range(rank)):
            raise ValueError("Block pointer order must be an axis permutation")

    def advance(self, v, offsets):
        offsets = _coords(offsets, len(self.shape))
        return replace(self, offsets=tuple(_add(v, a, b) for a, b in zip(self.offsets, offsets)))

    def access(self, v, name, args):
        if args["mask"] is not None or args.get("other") is not None:
            raise ValueError("Block pointers use boundary_check and padding_option")
        axes = args["boundary_check"]
        if not isinstance(axes, tuple) or any(type(i) is not int or i not in range(len(self.shape)) for i in axes):
            raise ValueError("Invalid block pointer boundary_check axes")
        source, base_offsets = pointer_parts(self.base)
        base = 0
        for offset in _coords(tuple(base_offsets), len(base_offsets)):
            base = _add(v, base, offset)
        coords = (base,) + self.shape + self.strides + self.offsets
        operands = [source, *(v._materialize(i) for i in coords)]
        attrs = dict(shape=self.block_shape, order=self.order, boundary=axes)
        dtype = element(source.ty).elem_type
        if name == "load":
            pad = args["padding_option"]
            if pad not in ("", "zero", "nan") or (pad == "nan" and not dtype.is_float):
                raise ValueError("Invalid block pointer padding_option")
            attrs["nan"] = pad == "nan"
            return v.fn.add_op("tt.block_load", operands, TensorType(self.block_shape, dtype), attrs).result
        if tensor(args["value"]).shape != self.block_shape:
            raise ValueError("Block pointer store shape mismatch")
        operands.append(cast(v, args["value"], dtype))
        v.fn.add_op("tt.block_store", operands, attrs=attrs)
        return None
