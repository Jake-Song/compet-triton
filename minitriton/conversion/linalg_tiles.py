"""Static Linalg iteration domains lowered to explicit per-program TTIR tiles.

The direct backend can select these instructions without parsing Python. The
DSL backend prints the same tile coordinates and compiles the resulting source.
"""

from math import prod

import numpy as np

from minitriton.frontend.shape_ops import shape_op
from minitriton.ir.elementwise import VPU_OPS
from minitriton.ir.ops import Function, Module, Value
from minitriton.ir.types import BUFFER_TYPES, F32, I1, I32, PointerType, TensorType


LANES = {t.name: t for t in BUFFER_TYPES.values()}
_CASTS = {"arith.truncf", "arith.extf", "arith.sitofp", "arith.uitofp", "arith.fptosi", "arith.index_cast",
          "arith.extsi", "arith.extui", "arith.trunci"}
_INTEGERS = {"arith.addi", "arith.subi", "arith.muli", "arith.andi", "arith.ori", "arith.xori"}
_FLOAT_CMP = {"oeq": "eq", "une": "ne", "olt": "lt", "ole": "le", "ogt": "gt", "oge": "ge"}


class Tiles:
    def __init__(self, name, inputs, output):
        names = [f"x{i}" for i in range(len(inputs))] + ["out"]
        params = [Value("%" + p, TensorType(t.shape, PointerType(t.elem_type)))
                  for p, t in zip(names, [*inputs, output], strict=True)]
        self.fn = Function(name, params=params)
        self.inputs, self.out = params[:-1], params[-1]
        self.indices = {}

    def emit(self, code, *args, ty=I32, **attrs):
        return self.fn.add_op(code, args, ty, attrs, "v").result

    def cast(self, value, dtype):
        if value.ty.elem_type == dtype:
            return value
        return self.emit("tt.cast", value, ty=TensorType(value.ty.shape, dtype))

    def index(self, n):
        if n not in self.indices:
            self.indices[n] = self.emit("arith.constant", value=n)
        return self.indices[n]

    def coordinates(self, dims):
        """Decode a flat grid ID in row-major order, including unit axes."""
        left = self.emit("tt.get_program_id", axis="x") if prod(dims) > 1 else self.index(0)
        result = []
        for i, size in enumerate(dims):
            stride = prod(dims[i + 1:])
            coord = left
            if size == 1:
                coord = self.index(0)
            else:
                if stride != 1:
                    coord = self.emit("arith.divsi", coord, self.index(stride))
                if prod(dims[:i]) != 1:
                    coord = self.emit("arith.remsi", coord, self.index(size))
            result.append(coord)
        return result

    def store(self, origin, value, grid):
        self.fn.add_op("tt.store_tile", [self.out, *origin, value])
        self.fn.add_op("tt.return")
        return Module(self.fn), grid

    def product(self):
        """Keep the whole contraction visible to the shared MXU tile planner."""
        values = [self.emit("tt.load", x, ty=TensorType(x.ty.shape, x.ty.elem_type.elem_type)) for x in self.inputs]
        a, b = [self.cast(v, F32) for v in values]
        op = "tt.dot" if len(self.out.ty.shape) == 2 else "tt.bmm"
        result = self.emit(op, a, b, ty=TensorType(self.out.ty.shape, F32))
        self.fn.add_op("tt.store", [self.out, result])
        self.fn.add_op("tt.return")
        return Module(self.fn)

    def lower(self, node, hw, limit):
        if node["op"] == "linalg.transpose":
            return self.transpose(node["permutation"], hw.hardware.core.vmem.size_bytes)
        if node["op"] == "npu.attention_softmax":
            return self.attention(node["causal"])
        if node["op"] == "npu.embedding":
            return self.embedding()
        if node["op"] == "npu.tensor_reduce":
            return self.reduce(node)
        if node["op"] == "npu.order":
            return self.order(node)
        if node["op"] == "npu.prefix_scan":
            return self.scan(node)
        if node["op"] == "npu.concat":
            return self.concat(node, limit)
        if node["op"] == "npu.tensor_slice":
            return self.slice(node, limit)
        if node["op"] == "npu.indexed":
            return self.indexed(node)
        if node["op"] == "linalg.fill":
            dims = self.out.ty.shape
            shape = (1,) * (len(dims) - 1) + (min(dims[-1], limit),)
            coords, grid = self.blocks(shape)
            ty = TensorType(shape, self.out.ty.elem_type.elem_type)
            return self.store(coords, self.emit("tt.full", ty=ty, value=node["value"]), grid)
        if node["op"] == "linalg.generic":
            return self.vector(node, limit)
        raise ValueError(f"Unsupported MLIR stage {node['op']}")

    def lines(self, axes):
        """Read a single reduction domain, including strided and disjoint axes."""
        x = self.inputs[0]
        dims = x.ty.shape
        outer = tuple(1 if i in axes else n for i, n in enumerate(dims))
        tile = tuple(n if i in axes else 1 for i, n in enumerate(dims))
        coords = self.coordinates(outer)
        value = self.emit("tt.load_tile", x, *coords, ty=TensorType(tile, x.ty.elem_type.elem_type))
        flat = TensorType((prod(tile),), value.ty.elem_type)
        if value.ty != flat:
            value = self.emit("tt.reshape", value, ty=flat)
        return value, coords, (prod(outer),)

    def store_line(self, coords, value, grid, axis=None):
        if not coords:
            coords = [self.index(0)]
        value = self.cast(value, self.out.ty.elem_type.elem_type)
        shape = tuple(value.ty.numel if i == axis else 1 for i in range(len(self.out.ty.shape)))
        tile = TensorType(shape, value.ty.elem_type)
        if value.ty != tile:
            value = self.emit("tt.reshape", value, ty=tile)
        return self.store(coords, value, grid)

    def reduce(self, node):
        kind, axes = node["kind"], node["axes"]
        value, coords, grid = self.lines(axes)
        dtype = self.out.ty.elem_type.elem_type
        if kind in ("argmax", "argmin"):
            dtype = I32
        elif kind not in ("any", "all"):
            dtype = F32 if dtype.is_float else dtype
            value = self.cast(value, dtype)
        attrs = {}
        if kind in ("var", "std"):
            if node["correction"] >= value.ty.numel:
                raise ValueError("Expected the correction to be smaller than the reduction domain")
            attrs["correction"] = node["correction"]
        result = self.emit("tt.reduce_" + kind, value, ty=TensorType((1,), dtype), **attrs)
        if len(self.out.ty.shape) != len(coords):
            coords = [c for i, c in enumerate(coords) if i not in axes]
        return self.store_line(coords, result, grid)

    def positions(self, width):
        lanes = 1 << (width - 1).bit_length()
        ids = self.emit("tt.make_range", ty=TensorType((lanes,), I32), start=0, end=lanes)
        if lanes == width:
            return ids
        return self.emit("tt.slice", ids, ty=TensorType((width,), I32), start=0, strides=(1,))

    def scan(self, node):
        axis, kind = node["axis"], node["kind"]
        value, coords, grid = self.lines((axis,))
        if kind in ("sum", "prod"):
            value = self.cast(value, self.out.ty.elem_type.elem_type)
        if value.ty.elem_type.is_float:
            value = self.cast(value, F32)
        result = self.emit("tt.scan", value, ty=value.ty, axis=0, operation=kind,
                           reverse=node["reverse"], exclusive=node["exclusive"])
        if node["indices"]:
            # Each tie, including another NaN, updates the winning position.
            # A second prefix maximum propagates that position until the next hit.
            mask = TensorType(value.ty.shape, I1)
            if value.ty.elem_type.is_float:
                equal = self.emit("arith.cmpf_eq", value, result, ty=mask)
                nan = self.emit("math.isnan", value, ty=mask)
                hit = self.emit("arith.ori", equal, nan, ty=mask)
            else:
                hit = self.emit("arith.cmpi", value, result, ty=mask, predicate="eq")
            ids = self.positions(value.ty.numel)
            zero = self.emit("tt.full", ty=ids.ty, value=0)
            hits = self.emit("arith.select", hit, ids, zero, ty=ids.ty)
            result = self.emit("tt.scan", hits, ty=ids.ty, axis=0, operation="max",
                               reverse=False, exclusive=False)
        return self.store_line(coords, result, grid, axis)

    def blocks(self, tile):
        counts = [(n + t - 1) // t for n, t in zip(self.out.ty.shape, tile, strict=True)]
        coords = [self.emit("arith.muli", c, self.index(t)) if n > 1 and t > 1 else c
                  for c, t, n in zip(self.coordinates(counts), tile, counts, strict=True)]
        return coords, (prod(counts),)

    def concat(self, node, limit):
        axis, stack = node["axis"], node["stack"]
        shape = self.out.ty.shape
        tile = [1] * len(shape)
        tile[-1] = min(shape[-1], limit)
        tile[axis] = shape[axis]
        coords, grid = self.blocks(tile)
        origin = coords.copy()
        if stack:
            origin.pop(axis)
            tile.pop(axis)
        values = []
        inputs = iter(self.inputs)
        for part in node["parts"]:
            if "fill" in part:
                if not stack:
                    tile[axis] = part["width"]
                ty = TensorType(tuple(tile) or (1,), LANES[part["dtype"]])
                v = self.emit("tt.full", ty=ty, value=part["fill"])
            else:
                x = next(inputs)
                if not stack:
                    tile[axis] = x.ty.shape[axis]
                ty = TensorType(tuple(tile) or (1,), x.ty.elem_type.elem_type)
                v = self.emit("tt.load_tile", x, *(origin or [self.index(0)]), ty=ty)
            values.append(self.cast(v, self.out.ty.elem_type.elem_type))
        # Rank-zero inputs have already been normalized to one lane.
        kind = "stack" if stack and tile else "cat"
        result = shape_op(self, kind, {"tensors": tuple(values), "axis": axis})
        return self.store(coords, result, grid)

    def slice(self, node, limit):
        x, = self.inputs
        shape = self.out.ty.shape
        steps = node["steps"]
        last = max((i for i, step in enumerate(steps) if step), default=-1)
        stride = steps[last] if last >= 0 else 1
        block = min(shape[-1], max(1, limit // abs(stride)))
        # Start each reversed DMA at the lowest address in its block.
        # Equal blocks avoid a negative origin on the final transfer.
        if stride < 0:
            while shape[-1] % block:
                block -= 1
        coords, grid = self.blocks([1] * (len(shape) - 1) + [block])
        kept = iter(coords)
        origin, tile = [], []
        for i, (start, step) in enumerate(zip(node["starts"], steps, strict=True)):
            span = 1 + (block - 1) * abs(step) if i == last else 1
            tile.append(span)
            if not step:
                origin.append(self.index(start))
                continue
            pos = next(kept)
            if step < 0:
                pos = self.emit("arith.subi", self.index(start - span + 1), pos)
            else:
                if step != 1:
                    pos = self.emit("arith.muli", pos, self.index(step))
                if start:
                    pos = self.emit("arith.addi", pos, self.index(start))
            origin.append(pos)
        dtype = x.ty.elem_type.elem_type
        value = self.emit("tt.load_tile", x, *origin, ty=TensorType(tuple(tile), dtype))
        width = prod(tile)
        if len(tile) > 1:
            value = self.emit("tt.reshape", value, ty=TensorType((width,), dtype))
        if stride != 1 and block > 1:
            value = self.emit("tt.slice", value, ty=TensorType((block,), dtype),
                              start=width - 1 if stride < 0 else 0, strides=(stride,))
        return self.store_line(coords, value, grid, len(shape) - 1)

    def indexed(self, node):
        if "initial" in node:
            ids, *updates = self.inputs
            base = None
            dims = self.out.ty.shape
        else:
            base, ids, *updates = self.inputs
            dims = base.ty.shape
        indices = ids.ty.shape
        axis = node["axis"]
        select, scatter = node["kind"] == "index_select", node["kind"] == "scatter"
        if select and axis == 0:
            return self.embedding()

        # Own the entire indexed axis. When an update covers just a prefix
        # of another axis, also copy that axis's untouched suffix locally.
        domain = self.out.ty.shape
        group = tuple(i == axis or (scatter and n != indices[i]) for i, n in enumerate(dims))
        outer = tuple(1 if full else n for n, full in zip(domain, group, strict=True))
        origin = self.coordinates(outer)

        def tile(shape):
            return tuple(n if full else 1 for n, full in zip(shape, group, strict=True))

        def load(x, shape):
            coords = [self.index(0)] if select and x is ids else origin
            return self.emit("tt.load_tile", x, *coords, ty=TensorType(shape, x.ty.elem_type.elem_type))

        if base is None:
            ty = TensorType(tile(dims), self.out.ty.elem_type.elem_type)
            source = self.emit("tt.full", ty=ty, value=node["initial"])
        else:
            source = load(base, tile(dims))
        index = load(ids, indices if select else tile(indices))
        shape = tile(domain) if select else index.ty.shape
        operands = [source, index]
        if scatter:
            if updates:
                update = load(updates[0], shape)
            else:
                update = self.emit("tt.full", ty=TensorType(shape, source.ty.elem_type), value=node["fill"])
            operands.append(update)
        result = self.emit("tt.scatter" if scatter else "tt.gather", *operands,
                           ty=TensorType(tile(domain), source.ty.elem_type), indexed=True, select=select,
                           axis=axis, base_shape=source.ty.shape, index_shape=shape)
        return self.store(origin, result, (prod(outer),))

    def embedding(self):
        # One selected row per program, independent of vocabulary size.
        table, ids = self.inputs
        origin = self.coordinates(ids.ty.shape)
        id_ty = TensorType((1,) * len(origin), ids.ty.elem_type.elem_type)
        index = self.emit("tt.load_tile", ids, *origin, ty=id_ty)
        shape = (*id_ty.shape, *table.ty.shape[1:])
        row = self.emit("tt.index_load", table, index, ty=TensorType(shape, table.ty.elem_type.elem_type),
                        indexed=True, select=True, axis=0, base_shape=table.ty.shape, shape=shape)
        origin.extend([self.index(0)] * (len(table.ty.shape) - 1))
        return self.store(origin, row, (ids.ty.numel,))

    def attention(self, causal):
        batch, rows, width = self.out.ty.shape
        head, row = self.coordinates((batch, rows))
        origin = (head, row, self.index(0))
        tile = TensorType((1, 1, width), F32)
        ty = TensorType((width,), F32)
        scalar = TensorType((1,), F32)

        def load(x):
            dtype = x.ty.elem_type.elem_type
            raw = self.emit("tt.load_tile", x, *origin, ty=TensorType(tile.shape, dtype))
            return self.emit("tt.reshape", raw, ty=TensorType(ty.shape, dtype))

        scores = load(self.inputs[0])
        lowest = self.emit("arith.constant", ty=ty, value=float(np.finfo(np.float32).min))
        keep = None
        if causal:
            col = self.positions(width)
            query = self.emit("tt.splat", row, ty=col.ty)
            keep = self.emit("arith.cmpi", col, query, ty=TensorType((width,), I1), predicate="sle")
        elif len(self.inputs) == 2:
            mask = load(self.inputs[1])
            if mask.ty.elem_type == I1:
                keep = mask
            else:
                scores = self.emit("arith.addf", scores, mask, ty=ty)
        if keep is not None:
            scores = self.emit("arith.select", keep, scores, lowest, ty=ty)

        # Clamp only the all-negative-infinity maximum. In a nonempty
        # finite row one exp term is exactly 1, so the sum is at least 1.
        peak = self.emit("tt.reduce_max", scores, ty=scalar)
        peak = self.emit("arith.maximumf", self.emit("tt.broadcast", peak, ty=ty), lowest, ty=ty)
        weights = self.emit("math.exp", self.emit("arith.subf", scores, peak, ty=ty), ty=ty)
        if keep is not None:
            zero = self.emit("arith.constant", ty=ty, value=0.0)
            weights = self.emit("arith.select", keep, weights, zero, ty=ty)
        total = self.emit("tt.reduce_sum", weights, ty=scalar)
        one = self.emit("arith.constant", ty=scalar, value=1.0)
        denom = self.emit("arith.maximumf", total, one, ty=scalar)
        result = self.emit("arith.divf", weights, self.emit("tt.broadcast", denom, ty=ty), ty=ty)
        return self.store(origin, self.emit("tt.reshape", result, ty=tile), (batch * rows,))

    def transpose(self, order, capacity):
        # Two live tiles, each aligned to a 64-byte VMEM slot. Limit the
        # footprint while favoring contiguous reads of the innermost axis.
        x, = self.inputs
        dtype = x.ty.elem_type.elem_type
        space = min(1024, capacity // 128 * (64 // max(4, dtype.bytewidth)))
        if not space:
            raise MemoryError("VMEM overflow in transpose")
        shape = x.ty.shape
        tile = [1] * len(shape)
        for i in reversed(range(len(shape))):
            tile[i] = min(shape[i], 32, space)
            space //= tile[i]
        counts = [(n + t - 1) // t for n, t in zip(shape, tile, strict=True)]
        origin = [self.emit("arith.muli", c, self.index(t)) if count > 1 and t > 1 else c
                  for c, t, count in zip(self.coordinates(counts), tile, counts, strict=True)]
        a = self.emit("tt.load_tile", x, *origin, ty=TensorType(tuple(tile), dtype))
        ty = TensorType(tuple(tile[i] for i in order), dtype)
        if order == [1, 0]:
            value = self.emit("tt.trans", a, ty=ty)
        else:
            strides = tuple(prod(tile[i + 1:]) for i in order)
            value = self.emit("tt.permute", a, ty=ty, strides=strides)
        return self.store([origin[i] for i in order], value, (prod(counts),))

    def scalar(self, inst, values, block):
        """Lower scalar SSA on a row of lanes, preserving explicit casts."""
        op = inst["op"]
        dtype = LANES[inst["dtype"]]
        ty = TensorType((block,), dtype)
        args = []
        for arg in inst["args"]:
            if isinstance(arg, int):
                value = values[arg]
            else:
                # Torch scalar literals can enter the region as f64 before
                # a truncation. Materialize the immediate in its VPU type.
                constant = arg["constant"]
                if arg["dtype"] == "f64":
                    if op != "arith.truncf":
                        raise ValueError("Expected a narrowing cast of the FP64 literal")
                    constant = float(np.float32(constant))
                    source = F32
                else:
                    source = LANES[arg["dtype"]]
                    if source == I1:
                        constant = bool(constant)
                value = self.emit("arith.constant", ty=TensorType((block,), source), value=constant)
            args.append(value)
        if op in _CASTS:
            return self.cast(args[0], dtype)
        if op == "arith.bitcast":
            return self.emit("tt.bitcast", args[0], ty=ty)
        if op in _INTEGERS or op == "arith.select":
            return self.emit(op, *args, ty=ty)
        if op == "arith.cmpi":
            predicate = inst["predicate"]
            if predicate not in {"eq", "ne", "slt", "sle", "sgt", "sge"}:
                raise ValueError(f"Unsupported integer predicate {predicate}")
            return self.emit(op, *args, ty=ty, predicate=predicate)
        if op == "arith.cmpf":
            predicate = inst["predicate"]
            if predicate == "one":
                # Ordered not-equal excludes NaNs. This is used in the
                # sign correction for Torch's floor-based remainder.
                lhs, rhs = (self.cast(v, F32) for v in args)
                less = self.emit("arith.cmpf_lt", lhs, rhs, ty=ty)
                more = self.emit("arith.cmpf_gt", lhs, rhs, ty=ty)
                return self.emit("arith.ori", less, more, ty=ty)
            if predicate not in _FLOAT_CMP:
                raise ValueError(f"Unsupported floating predicate {predicate}")
            op = "arith.cmpf_" + _FLOAT_CMP[predicate]
        if op not in VPU_OPS:
            raise ValueError(f"Unsupported Linalg scalar operation {op}")
        # The floating VPU computes FP32. Preserve narrow results at the
        # corresponding MLIR boundary, including inside fused regions.
        work = TensorType((block,), F32) if dtype.is_float else ty
        result = self.emit(op, *(self.cast(v, F32) for v in args), ty=work)
        return self.cast(result, dtype)

    def vector(self, node, limit):
        width = node["width"]
        block = width if node["reduce"] else min(width, limit)
        grid = (node["rows"], (width + block - 1) // block)
        outer = self.coordinates(node["domain"][:-1])
        col = self.emit("arith.muli", self.emit("tt.get_program_id", axis="y"), self.index(block))
        coords = [*outer, col]
        zero = self.index(0)
        values = []
        for x in self.inputs:
            shape = x.ty.shape
            dtype = x.ty.elem_type.elem_type
            origin = [c if n != 1 else zero for c, n in zip(coords[-len(shape):], shape, strict=True)]
            count = 1 if shape[-1] == 1 else block
            tile = (1,) * (len(shape) - 1) + (count,)
            v = self.emit("tt.load_tile", x, *origin, ty=TensorType(tile, dtype))
            if len(tile) > 1:
                v = self.emit("tt.reshape", v, ty=TensorType((count,), dtype))
            if count != block:
                v = self.emit("tt.broadcast", v, ty=TensorType((block,), dtype))
            values.append(v)

        for inst in node["body"]:
            if inst["op"] == "linalg.index":
                # The loop index can be fused into a consumer of arange.
                # Only the innermost axis varies between lanes of a tile.
                axis = inst["axis"]
                ty = TensorType((block,), I32)
                base = self.emit("tt.splat", coords[axis], ty=ty)
                lanes = self.positions(block) if axis == len(outer) else self.emit("tt.full", ty=ty, value=0)
                values.append(self.emit("arith.addi", base, lanes, ty=ty))
            else:
                values.append(self.scalar(inst, values, block))

        result = values[node["yield"]]
        rank = len(self.out.ty.shape)
        if node["reduce"]:
            acc = F32 if result.ty.elem_type.is_float else result.ty.elem_type
            result = self.emit("tt.reduce_" + node["reduction"], self.cast(result, acc), ty=TensorType((1,), acc))
            coords = [*outer, zero][:rank]
        dtype = self.out.ty.elem_type.elem_type
        result = self.cast(result, dtype)
        if rank > 1:
            result = self.emit("tt.reshape", result, ty=TensorType((1,) * (rank - 1) + result.ty.shape, dtype))
        return self.store(coords, result, grid)

    def order(self, node):
        axis = node["axis"]
        value, coords, grid = self.lines((axis,))
        width = self.out.ty.shape[axis]
        dtype = I32 if node["indices"] else value.ty.elem_type
        op = "tt.argsort" if node["indices"] else "tt.topk" if node["topk"] else "tt.sort"
        ordered = self.emit(op, value, ty=TensorType((width,), dtype), axis=0,
                            descending=node["descending"], sorted=node["sorted"])
        return self.store_line(coords, ordered, grid, axis)
