"""Tile standalone batched and reduced-precision products before VMEM allocation."""

from math import prod

from minitriton.ir.ops import Function, Module, Value
from minitriton.ir.types import F32, I32, TensorType, element


def _unmasked_buffer(value):
    op = value.defining_op
    if op and op.opcode == "tt.cast" and element(value.ty) == F32:
        op = op.operands[0].defining_op
    if op and op.opcode == "tt.load" and len(op.operands) == 1 and not op.operands[0].defining_op:
        return op.operands[0]
    return None


def _tile_size(m, n, k, capacity):
    # A narrow load can coexist with its expanded FP32 copy. Reserve room for
    # the loop accumulator, product and updated accumulator at a K boundary.
    shape = [min(m, 32), min(n, 32), min(k, 32)]
    while max(shape) > 1:
        bm, bn, bk = shape
        if 4 * (2 * bk * (bm+bn) + 3 * bm * bn) + 7*64 <= capacity:
            break
        i = shape.index(max(shape))
        shape[i] = (shape[i]+1)//2
    return tuple(shape)


def tile_product(module, hw, tile=None):
    """Recognize only a complete unmasked contraction with no other effects.

    Arbitrary epilogues and hand-written tiles retain their original SSA.
    Small products use one MXU.BATCH without an implicit grid.
    """
    source = module.function
    stores = [op for op in source.body.ops if op.opcode == "tt.store"]
    if len(stores) != 1 or len(stores[0].operands) != 2:
        return None
    if any(op.opcode not in {"tt.store", "tt.load", "tt.cast", "tt.dot", "tt.bmm", "tt.return"}
           for op in source.body.ops):
        return None
    out, result = stores[0].operands
    root = result.defining_op
    if not root or root.opcode not in ("tt.bmm", "tt.dot") or out.defining_op:
        return None
    a, b = (_unmasked_buffer(value) for value in root.operands)
    if a is None or b is None or not isinstance(out.ty, TensorType) or out.ty.shape != result.ty.shape:
        return None
    batch = result.ty.shape[:-2]
    m, n = result.ty.shape[-2:]
    k = a.ty.shape[-1]
    full_bytes = sum(4 * op.result.ty.numel + 63 for op in source.body.ops if op.result)
    if tile is None and full_bytes <= hw.hardware.core.vmem.size_bytes and hw.hardware.num_cores == 1:
        return None
    bm, bn, bk = tile or _tile_size(m, n, k, hw.hardware.core.vmem.size_bytes)
    grid = ((m+bm-1)//bm, (n+bn-1)//bn, prod(batch))
    fn = Function(source.name, params=source.params)

    def emit(code, *operands, ty=I32, **attrs):
        return fn.add_op(code, list(operands), ty, attrs, "batch").result

    def const(x):
        return emit("arith.constant", value=x)

    row, col, p = (emit("tt.get_program_id", axis=axis) for axis in "xyz")
    row = emit("arith.muli", row, const(bm))
    col = emit("arith.muli", col, const(bn))
    coords = []
    zero = const(0)
    for i, width in enumerate(batch):
        quotient = emit("arith.divsi", p, const(prod(batch[i+1:])))
        coords.append(emit("arith.remsi", quotient, const(width)))

    def load(buffer, offsets, sizes):
        leading = buffer.ty.shape[:-2]
        start = len(batch) - len(leading)
        outer = [coord if dim != 1 else zero for coord, dim in zip(coords[start:], leading)]
        shape = (1,)*len(leading) + sizes
        dtype = element(buffer.ty).elem_type
        x = emit("tt.load_tile", buffer, *outer, *offsets, ty=TensorType(shape, dtype))
        return x if dtype == F32 else emit("tt.cast", x, ty=TensorType(shape, F32))

    shape = (1,)*len(batch) + (bm, bn)
    ty = TensorType(shape, F32)
    acc = emit("tt.zeros", ty=ty)
    # Keep K as a single SCF loop so code size is independent of K.
    iv = Value(fn.next_ssa_name("k"), I32)
    carry = Value(fn.next_ssa_name("partial"), ty)
    label = fn.next_ssa_name("product")
    fn.add_op("tt.for", [acc], attrs=dict(start=0, end=k, step=bk, iv=iv.name, args=[carry.name],
                                          types=[ty.mlir_str()], label=label))
    left = load(a, (row, iv), (bm, bk))
    right = load(b, (iv, col), (bk, bn))
    partial = emit(root.opcode, left, right, ty=ty)
    fn.add_op("tt.yield", [emit("arith.addf", carry, partial, ty=ty)])
    value = Value(label+"#0", ty)
    dtype = element(out.ty).elem_type
    if dtype != F32:
        value = emit("tt.cast", value, ty=TensorType(shape, dtype))
    fn.add_op("tt.store_tile", [out, *coords, row, col, value])
    fn.add_op("tt.return")
    return Module(fn), grid
