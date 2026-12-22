"""Normalize whole-tensor and pointer operations to the tile instruction selector.

Pointer values stay out of VMEM. Each access retains its own binding, index,
mask and fill expression. Scalar launch parameters become register reads.
"""

from __future__ import annotations

from minitriton.conversion.addressing import pointer_parts
from minitriton.ir.elementwise import VPU_OPS
from minitriton.ir.ops import Module, Value
from minitriton.ir.types import F32, I32, I64, PointerType, TensorType, element

MEMORY_OPS = {"tt.load", "tt.store", "tt.atomic"}
INDEXED_OPS = {"tt.index_load", "tt.index_store", "tt.index_atomic"}
BLOCK_OPS = {"tt.block_load", "tt.block_store"}


def needs_tensor_program(module: Module) -> bool:
    """Preserve specialized matrix and row pipelines when their ABI applies."""
    fn = module.function
    ops = fn.body.ops
    buffers = [p.ty for p in fn.params if isinstance(element(p.ty), PointerType)]
    if any(op.opcode in ("tt.cast", "tt.bitcast", "tt.bmm", "tt.num_programs") for op in ops):
        return True
    if any(op.opcode.startswith("tt.reduce_") and op.attrs for op in ops):
        return True
    if any(op.opcode in ("arith.andi", "arith.ori", "arith.xori") or
           (op.opcode == "arith.select" and op.operands[0].defining_op
            and op.operands[0].defining_op.opcode == "arith.cmpi") for op in ops):
        return True
    if any(element(t).elem_type != F32 for t in buffers):
        return True
    if any(op.opcode in INDEXED_OPS | BLOCK_OPS or op.opcode == "tt.atomic" for op in ops):
        return True
    if any(op.opcode in ("tt.load_tile", "tt.store_tile") for op in ops):
        return False  # handled separately, including GEMM recognition
    if any(op.opcode == "tt.dot" for op in ops):
        # Materialize reindexed operands before issuing an MXU tile product.
        # Direct matrix operands keep their independent panel scheduler.
        return any(op.opcode in {"tt.trans", "tt.permute", "tt.slice", "tt.reshape"} for op in ops)
    if any(op.opcode.startswith("tt.") and op.opcode not in (
        "tt.load", "tt.store", "tt.splat", "tt.addptr", "tt.get_program_id",
        "tt.make_range", "tt.broadcast", "tt.return",
    ) and op.opcode not in VPU_OPS for op in ops):
        return True
    if not any(op.opcode == "tt.load" for op in ops) or sum(op.opcode == "tt.store" for op in ops) != 1:
        return True
    if any(op.opcode == "tt.splat" and element(op.result.ty) == F32
           and not op.operands[0].defining_op for op in ops):
        return True
    if any(isinstance(t, TensorType) for t in buffers):
        if any(op.opcode == "arith.cmpi" for op in ops):
            return True
        shapes = {op.result.ty.shape for op in ops if op.opcode == "tt.load"
                  and isinstance(op.result.ty, TensorType) and len(op.result.ty.shape) > 1}
        if len(shapes) != 1 or len(next(iter(shapes))) != 2:
            return True
        if any(op.opcode == "tt.broadcast" and (op.operands[0].ty.shape != op.result.ty.shape[1:]
            or op.result.ty.shape not in shapes) for op in ops):
            return True
        if any(op.opcode == "tt.addptr" or (op.opcode == "tt.load" and len(op.operands) > 1)
               or (op.opcode == "tt.store" and len(op.operands) > 2) for op in ops):
            return True
    elif any(op.opcode == "tt.broadcast" for op in ops):
        return True
    return False


def _index(fn, offsets: list[Value], shape):
    if not offsets:
        return None
    result = offsets[0]
    for rhs in offsets[1:]:
        ty = I64 if I64 in (element(result.ty), element(rhs.ty)) else I32
        if isinstance(result.ty, TensorType) or isinstance(rhs.ty, TensorType):
            ty = TensorType(shape, ty)
        result = fn.add_op("arith.addi", [result, rhs], result_ty=ty, name_hint="offset").result
    return result


def _memory(fn, op):
    ptr = op.operands[0]
    base, offsets = pointer_parts(ptr)
    load = op.opcode == "tt.load"
    atomic = op.opcode == "tt.atomic"
    shape = ptr.ty.shape if isinstance(ptr.ty, TensorType) else ()
    index = _index(fn, offsets, shape)
    args = [base]
    attrs = dict(op.attrs, shape=shape or (1,))
    if not shape and not load and not atomic:
        attrs["scalar"] = True
    if index is not None:
        if element(index.ty) not in (I32, I64):
            raise TypeError("Expected an integer memory index")
        attrs["indexed"] = True
        args.append(index)
    if not load:
        value = op.operands[1]
        if not atomic and not offsets and shape and isinstance(value.ty, TensorType):
            # A whole-tensor store can materialize one result per reduction.
            if value.ty.shape != shape:
                if value.ty.numel == ptr.ty.numel and tuple(n for n in value.ty.shape if n != 1) == tuple(
                    n for n in shape if n != 1
                ):
                    value = fn.add_op("tt.reshape", [value], TensorType(shape, element(value.ty))).result
                elif value.ty.shape[:-1] in (shape, shape[:-1]) and _repeated_reduction(value):
                    expected = value.ty.shape[:-1]
                    if shape not in (expected, expected + (1,)):
                        raise ValueError("Invalid reduction output shape")
                    value = fn.add_op("tt.first", [value], TensorType(shape, element(value.ty))).result
                else:
                    raise ValueError(f"Invalid output shape {shape} for tensor {value.ty.shape}")
        elif not shape and isinstance(value.ty, TensorType) and value.ty.numel > 1:
            if not _repeated_reduction(value):
                raise ValueError("Scalar store requires a block reduction")
            value = fn.add_op("tt.first", [value], TensorType((1,), element(value.ty))).result
        args.append(value)
    start = 1 if load else 2
    if atomic and op.attrs["operation"] == "cas":
        args.append(op.operands[2])
        start += 1
    if len(op.operands) > start:
        attrs["masked"] = True
        args.extend(op.operands[start:])
    op.opcode = "tt.index_atomic" if atomic else "tt.index_load" if load else "tt.index_store"
    op.operands, op.attrs = args, attrs
    fn.body.append(op)


def _repeated_reduction(value):
    op = value.defining_op
    if op is None:
        return False
    if op.opcode.startswith("tt.reduce_"):
        return op.operands[0].ty.shape == value.ty.shape and "axis" not in op.attrs
    if op.opcode in ("arith.constant", "tt.splat", "tt.full", "tt.zeros"):
        return True
    return op.opcode in VPU_OPS and all(_repeated_reduction(v) for v in op.operands)


def tile_store_value(fn, value, rank):
    """Restore a compact reduction's singleton axis for a higher-rank DMA."""
    ty = value.ty
    if not isinstance(ty, TensorType):
        raise TypeError("Expected a tensor for store_tile")
    if len(ty.shape) == rank:
        return value
    op = value.defining_op
    if op and op.opcode.startswith("tt.reduce_"):
        src = op.operands[0].ty.shape
        axis = op.attrs.get("axis", len(src)-1)
        if len(src) == rank and len(ty.shape)+1 == rank:
            shape = ty.shape[:axis] + (1,) + ty.shape[axis:]
            return fn.add_op("tt.reshape", [value], TensorType(shape, ty.elem_type)).result
        if len(src) == rank+1 and _repeated_reduction(value):
            return fn.add_op("tt.first", [value], TensorType(src[:-1], ty.elem_type)).result
    raise ValueError("Stored tile rank must match the output buffer")


def normalize_memory(module: Module) -> None:
    fn = module.function
    original = fn.body.ops
    fn.body.ops = []
    for param in fn.params:
        if not isinstance(element(param.ty), PointerType) and "tt.specialized" not in param.attrs:
            # MLIR sees a local definition, the bytecode reads the bound argument.
            fn.add_op("tt.parameter", result_ty=param.ty, attrs={"param": param.name[1:]}).result.name = param.name
    for op in original:
        if op.result and isinstance(element(op.result.ty), PointerType):
            if op.opcode not in ("tt.splat", "tt.addptr"):
                raise ValueError(f"Unsupported pointer operation {op.opcode}")
            continue
        if op.opcode in MEMORY_OPS:
            _memory(fn, op)
        else:
            fn.body.append(op)
