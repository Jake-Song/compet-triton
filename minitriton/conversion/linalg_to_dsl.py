"""Emit runnable MiniTriton kernels from the verified, fused Linalg graph.

The Python launcher is for inspecting and rerunning the exported file. The
backend feeds each kernel's source to the AST frontend and links its ISA, so
compilation never imports or executes the generated file.
"""

from __future__ import annotations

from math import isfinite, isqrt

import numpy as np

from minitriton.conversion.linalg_graph import CompiledGraph, Stage, _link
from minitriton.conversion.ttir_to_matmul import CompiledDSLMatMul, MatrixOptions
from minitriton.frontend.ast_to_ttir import ParamSpec
from minitriton.ir.elementwise import UNARY
from minitriton.ir.types import F32, PointerType, TensorType
from minitriton.npu.compiler import compile_npu_kernel
from minitriton.passes.pass_manager import PassSnapshot


_INFIX = {"arith.addf": "+", "arith.subf": "-", "arith.mulf": "*", "arith.divf": "/"}
_FUNCTIONS = {
    **{op: name for name, op in UNARY.items()},
    "arith.maximumf": "maximum", "arith.minimumf": "minimum", "math.powf": "pow",
    "math.atan2": "atan2", "arith.remf": "fmod", "arith.fma": "fma",
}


def _expression(op, args):
    if op in _INFIX:
        return f"{args[0]} {_INFIX[op]} {args[1]}"
    if op not in _FUNCTIONS:
        raise ValueError(f"Unsupported Linalg operation for DSL emission: {op}")
    return f"mt.{_FUNCTIONS[op]}({', '.join(args)})"


def _matmul(node):
    body = ["acc = mt.dot(a, b)"]
    params = ["a", "b"]
    if len(node["inputs"]) == 3:
        params.append("bias")
        body.append("acc = acc + mt.load(bias)")
    if node["activation"] == "relu":
        body.append("acc = mt.relu(acc)")
    body.append("mt.store(out, acc)")
    return params, body, (1,)


def _transpose(shape, hw):
    side = min(32, isqrt(hw.hardware.core.vmem.size_bytes // 8))
    if not side:
        raise MemoryError("VMEM overflow in transpose")
    body = [
        f"row = mt.program_id(0) * {side}",
        f"col = mt.program_id(1) * {side}",
        f"block = mt.load_tile(x, (row, col), ({side}, {side}))",
        "mt.store_tile(out, (col, row), mt.trans(block))",
    ]
    return ["x"], body, tuple((n + side - 1) // side for n in shape)


def _vector(node, inputs, width_limit):
    # Each program owns a row segment. Reductions need the complete row.
    width = node["width"]
    block = width if node["reduce"] else min(width, width_limit)
    grid = (node["rows"], (width + block - 1) // block)
    body = ["row = mt.program_id(0)"] if node["reduce"] or len(node["shape"]) == 2 else []
    body.append(f"col = mt.program_id(1) * {block}")
    params, values = [], []
    for i, (kind, shape) in enumerate(zip(node["loads"], inputs, strict=True)):
        row = "0" if kind in ("repeat", "scalar") else "row"
        col, n = ("0", 1) if kind in ("row", "scalar") else ("col", block)
        # Keepdim max introduces a view [rows, 1, width] before the reduction.
        if len(shape) == 1:
            origin, tile = f"({col},)", (n,)
        elif len(shape) == 2:
            origin, tile = f"({row}, {col})", (1, n)
        elif len(shape) == 3 and shape[1] == 1:
            origin, tile = f"({row}, 0, {col})", (1, 1, n)
        else:
            raise ValueError(f"Unsupported DSL vector input shape {shape}")
        params.append(f"x{i}")
        values.append(f"v{i}")
        body.append(f"v{i} = mt.load_tile(x{i}, {origin}, {tile})")
        if len(tile) == 3:
            body.append(f"v{i} = mt.reshape(v{i}, (1, {n}))")

    for inst in node["body"]:
        args = [values[a] if isinstance(a, int) else float(a["constant"]) for a in inst["args"]]
        if inst["op"] == "arith.truncf" and isinstance(args[0], float):
            values.append(float(np.float32(args[0])))
            continue
        if any(isinstance(a, float) and not isfinite(a) for a in args):
            raise ValueError("Non-finite constants in generated DSL expressions are unsupported")
        expr = _expression(inst["op"], list(map(str, args)))
        value = f"v{len(values)}"
        body.append(f"{value} = {expr}")
        values.append(value)

    result = values[node["yield"]]
    if node["reduce"]:
        body.append(f"reduced = mt.{node['reduction']}({result}, axis=-1, keepdims=True)")
        result = "reduced"
        if len(node["shape"]) < 2:
            result = "mt.reshape(reduced, (1,))"
        origin = "(row, 0)" if len(node["shape"]) == 2 else "(row,)"
    else:
        origin = "(row, col)" if len(node["shape"]) == 2 else "(col,)"
    body.append(f"mt.store_tile(out, {origin}, {result})")
    return params, body, grid


def _launcher(shapes, labels, stages, outputs, views):
    def value(key):
        if key < 0:
            view = views[-key - 1]
            return f'{value(view["source"])}.reshape({tuple(view["shape"])})'
        if key < len(shapes):
            return f"inputs[{key}]"
        return f"buf{key - len(shapes)}"

    lines = [
        f"INPUT_NAMES = {labels!r}",
        f"INPUT_SHAPES = {tuple(shapes)}",
        "",
        "",
        "def run(*inputs, npu_config=None, policy=None):",
        '    """Pass flat CPU FP32 graph inputs, including lifted parameters. Returns a flat tuple."""',
        "    if any(t.dtype != torch.float32 or t.device.type != 'cpu' or not t.is_contiguous() for t in inputs):",
        '        raise TypeError("Expected contiguous CPU FP32 tensors")',
        "    if tuple(tuple(t.shape) for t in inputs) != INPUT_SHAPES:",
        '        raise ValueError(f"Expected input shapes {INPUT_SHAPES}")',
    ]
    for i, stage in enumerate(stages):
        args = [value(k) for k in stage.inputs] + [f"buf{i}", "npu_config=npu_config"]
        if isinstance(stage.kernel, CompiledDSLMatMul):
            args.append("policy=policy")
        lines.append(f"    buf{i} = torch.empty({stage.shape}, dtype=torch.float32, device='cpu')")
        lines.append(f"    {stage.kernel.name}[{stage.blocks}]({', '.join(args)})")
    lines.append("    return (" + ", ".join(value(k) for k in outputs) + ",)")
    return "\n".join(lines) + "\n"


def compile_dsl_graph(plan, trace, shapes, labels, hw, tile, num_stages, swizzle, policy):
    stages = []
    views = list(plan["views"])
    outputs = list(plan["outputs"])
    sizes = dict(enumerate(shapes))
    sizes.update({-i: tuple(v["shape"]) for i, v in enumerate(views, 1)})
    sections = ["import torch\nimport minitriton as mt"]
    for i, node in enumerate(plan["stages"]):
        ids = tuple(node["inputs"])
        inputs = [sizes[k] for k in ids]
        shape = tuple(node["shape"])
        # A scalar reduction uses a one-element DSL buffer and a rank-zero
        # result view. Other consumers already use explicit keepdim views.
        key = len(shapes) + i
        if not shape:
            shape = (1,)
            views.append(dict(source=key, shape=()))
            outputs = [-len(views) if k == key else k for k in outputs]
        sizes[key] = shape
        options = MatrixOptions()
        decorator = "@mt.jit"
        if node["op"] == "npu.matmul":
            name = f"matmul_{i}"
            params, body, grid = _matmul(node)
            options = MatrixOptions(tile, num_stages, swizzle, policy)
            attrs = [f"{k}={v!r}" for k, v in (("tile", tile), ("num_stages", num_stages),
                                               ("swizzle", swizzle)) if v is not None]
            if attrs:
                decorator += "(" + ", ".join(attrs) + ")"
        elif node["op"] == "linalg.transpose":
            name = f"transpose_{i}"
            params, body, grid = _transpose(inputs[0], hw)
        elif node["op"] == "linalg.generic":
            name = f"{node.get('reduction', 'pointwise')}_{i}"
            limit = tile[0] if tile and len(tile) == 1 else hw.policy.tile_elems
            params, body, grid = _vector(node, inputs, limit)
        else:
            raise ValueError(f"Unsupported DSL graph stage {node['op']}")
        params.append("out")
        source = f"{decorator}\ndef {name}({', '.join(params)}):\n    " + "\n    ".join(body)
        sections.append(source)
        specs = [ParamSpec(p, TensorType(s, PointerType(F32)))
                 for p, s in zip(params, [*inputs, shape], strict=True)]
        kernel = compile_npu_kernel(source, specs, {}, npu_config=hw, options=options)
        stages.append(Stage(kernel, ids, shape, grid))
    sections.append(_launcher(shapes, labels, stages, outputs, views))
    trace.append(PassSnapshot("linalg.emit_dsl", "\n\n\n".join(sections)))
    for stage in stages:
        trace.extend(stage.kernel.ttir_pass_trace)
        trace.extend(stage.kernel.npu_pass_trace)
    return CompiledGraph(plan["ir"], tuple(stages), tuple(outputs), _link(stages, shapes, outputs, views))
