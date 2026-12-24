"""Static Linalg iteration domains lowered to explicit per-program TTIR tiles.

The direct backend can select these instructions without parsing Python. The
DSL backend prints the same tile coordinates and compiles the resulting source.
"""

from math import prod

import numpy as np

from minitriton.ir.elementwise import VPU_OPS
from minitriton.ir.ops import Function, Module, Value
from minitriton.ir.types import F32, I1, I32, PointerType, TensorType


class Tiles:
    def __init__(self, name, inputs, output):
        shapes = [*inputs, output]
        names = [f"x{i}" for i in range(len(inputs))] + ["out"]
        params = [Value("%" + p, TensorType(s, PointerType(F32))) for p, s in zip(names, shapes, strict=True)]
        self.fn = Function(name, params=params)
        self.inputs, self.out = params[:-1], params[-1]
        self.indices = {}

    def emit(self, code, *args, ty=I32, **attrs):
        return self.fn.add_op(code, args, ty, attrs, "v").result

    def index(self, n):
        if n not in self.indices:
            self.indices[n] = self.emit("arith.constant", value=n)
        return self.indices[n]

    def coordinates(self, dims):
        """Decode a flat grid ID in row-major order, including unit axes."""
        left = self.emit("tt.get_program_id", axis="x")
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
        a, b = [self.emit("tt.load", x, ty=TensorType(x.ty.shape, F32)) for x in self.inputs]
        result = self.emit("tt.bmm", a, b, ty=TensorType(self.out.ty.shape, F32))
        self.fn.add_op("tt.store", [self.out, result])
        self.fn.add_op("tt.return")
        return Module(self.fn)

    def lower(self, node, hw, limit):
        if node["op"] == "linalg.transpose":
            return self.transpose(node["permutation"], hw.hardware.core.vmem.size_bytes)
        if node["op"] == "npu.attention_softmax":
            return self.attention(node["causal"])
        if node["op"] == "linalg.generic":
            return self.vector(node, limit)
        raise ValueError(f"Unsupported MLIR stage {node['op']}")

    def attention(self, causal):
        batch, rows, width = self.out.ty.shape
        head, row = self.coordinates((batch, rows))
        origin = (head, row, self.index(0))
        tile = TensorType((1, 1, width), F32)
        ty = TensorType((width,), F32)
        scalar = TensorType((1,), F32)

        def load(x):
            return self.emit("tt.reshape", self.emit("tt.load_tile", x, *origin, ty=tile), ty=ty)

        scores = load(self.inputs[0])
        lowest = self.emit("arith.constant", ty=ty, value=float(np.finfo(np.float32).min))
        if causal:
            lanes = 1 << (width - 1).bit_length()
            col = self.emit("tt.make_range", ty=TensorType((lanes,), I32), start=0, end=lanes)
            if lanes != width:
                col = self.emit("tt.slice", col, ty=TensorType((width,), I32), start=0, strides=(1,))
            query = self.emit("tt.splat", row, ty=col.ty)
            keep = self.emit("arith.cmpi", col, query, ty=TensorType((width,), I1), predicate="sle")
            scores = self.emit("arith.select", keep, scores, lowest, ty=ty)
        elif len(self.inputs) == 2:
            scores = self.emit("arith.addf", scores, load(self.inputs[1]), ty=ty)

        # Clamp only the all-negative-infinity maximum. In a nonempty
        # finite row one exp term is exactly 1, so the sum is at least 1.
        peak = self.emit("tt.reduce_max", scores, ty=scalar)
        peak = self.emit("arith.maximumf", self.emit("tt.broadcast", peak, ty=ty), lowest, ty=ty)
        weights = self.emit("math.exp", self.emit("arith.subf", scores, peak, ty=ty), ty=ty)
        if causal:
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
        space = min(1024, capacity // 128 * 16)
        if not space:
            raise MemoryError("VMEM overflow in transpose")
        x, = self.inputs
        shape = x.ty.shape
        tile = [1] * len(shape)
        for i in reversed(range(len(shape))):
            tile[i] = min(shape[i], 32, space)
            space //= tile[i]
        counts = [(n + t - 1) // t for n, t in zip(shape, tile, strict=True)]
        origin = [self.emit("arith.muli", c, self.index(t)) if count > 1 and t > 1 else c
                  for c, t, count in zip(self.coordinates(counts), tile, counts, strict=True)]
        a = self.emit("tt.load_tile", x, *origin, ty=TensorType(tuple(tile), F32))
        ty = TensorType(tuple(tile[i] for i in order), F32)
        if order == [1, 0]:
            value = self.emit("tt.trans", a, ty=ty)
        else:
            strides = tuple(prod(tile[i + 1:]) for i in order)
            value = self.emit("tt.permute", a, ty=ty, strides=strides)
        return self.store([origin[i] for i in order], value, (prod(counts),))

    def vector(self, node, limit):
        width = node["width"]
        block = width if node["reduce"] else min(width, limit)
        grid = (node["rows"], (width + block - 1) // block)
        outer = self.coordinates(node["domain"][:-1])
        col = self.emit("arith.muli", self.emit("tt.get_program_id", axis="y"), self.index(block))
        coords = [*outer, col]
        zero = self.index(0)
        ty = TensorType((block,), F32)
        values = []
        for x in self.inputs:
            shape = x.ty.shape
            origin = [c if n != 1 else zero for c, n in zip(coords[-len(shape):], shape, strict=True)]
            count = 1 if shape[-1] == 1 else block
            tile = (1,) * (len(shape) - 1) + (count,)
            v = self.emit("tt.load_tile", x, *origin, ty=TensorType(tile, F32))
            if len(tile) > 1:
                v = self.emit("tt.reshape", v, ty=TensorType((count,), F32))
            if count != block:
                v = self.emit("tt.broadcast", v, ty=ty)
            values.append(v)

        for inst in node["body"]:
            args = [values[a] if isinstance(a, int) else float(a["constant"]) for a in inst["args"]]
            op = inst["op"]
            if op == "arith.truncf" and isinstance(args[0], float):
                values.append(float(np.float32(args[0])))
                continue
            if op not in VPU_OPS:
                raise ValueError(f"Unsupported Linalg scalar operation {op}")
            args = [self.emit("arith.constant", ty=ty, value=v) if isinstance(v, float) else v for v in args]
            values.append(self.emit(op, *args, ty=ty))

        result = values[node["yield"]]
        rank = len(self.out.ty.shape)
        if node["reduce"]:
            result = self.emit("tt.reduce_" + node["reduction"], result, ty=TensorType((1,), F32))
            coords = [*outer, zero][:rank]
        if rank > 1:
            result = self.emit("tt.reshape", result, ty=TensorType((1,) * (rank - 1) + result.ty.shape, F32))
        return self.store(coords, result, grid)
