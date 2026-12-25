"""Emit runnable MiniTriton kernels from the verified, fused Linalg graph.

The Python launcher is for inspecting and rerunning the exported file. The
backend feeds each kernel's source to the AST frontend and links its ISA, so
compilation never imports or executes the generated file.
"""

from __future__ import annotations

from math import isfinite

from minitriton.conversion.linalg_graph import CompiledGraph, Stage, _buffers, _link
from minitriton.conversion.linalg_tiles import Tiles
from minitriton.conversion.ttir_to_matmul import CompiledDSLMatMul, MatrixOptions
from minitriton.frontend.ast_to_ttir import ParamSpec
from minitriton.ir.elementwise import UNARY
from minitriton.ir.types import BUFFER_TYPES, I1, PointerType, TensorType
from minitriton.npu.compiler import compile_npu_kernel
from minitriton.passes.pass_manager import PassSnapshot


_INFIX = {
    "arith.addi": "+", "arith.subi": "-", "arith.muli": "*", "arith.divsi": "//", "arith.remsi": "%",
    "arith.andi": "&", "arith.ori": "|", "arith.xori": "^",
    "arith.addf": "+", "arith.subf": "-", "arith.mulf": "*", "arith.divf": "/",
}
_COMPARE = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
_TORCH_TYPES = {v: k for k, v in BUFFER_TYPES.items()}
_FUNCTIONS = {
    "tt.trans": "trans", "arith.select": "where",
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


def _matmul(node, inputs):
    # mt.bmm requires equal rank-3 batches. mt.dot also supports broadcast
    # batch dimensions and the rank-4 head layout.
    a, b = (x.shape for x in inputs[:2])
    op = "bmm" if len(a) == len(b) == 3 and a[0] == b[0] else "dot"
    body = [f"acc = mt.{op}(a, b)"]
    params = ["a", "b"]
    if len(node["inputs"]) == 3:
        params.append("bias")
        body.append("acc = acc + mt.load(bias)")
    if node.get("activation") == "relu":
        body.append("acc = mt.relu(acc)")
    body.append("mt.store(out, acc)")
    return params, body, (1,)


def _tile_body(module, node):
    """Print the explicit tile operations selected for this Linalg stage."""
    def offsets(args):
        return "(" + ", ".join(args) + (",)" if len(args) == 1 else ")")

    params = [p.name[1:] for p in module.function.params]
    names = {p.name: p.name[1:] for p in module.function.params}
    body = []
    for op in module.function.body.ops:
        args = [names[v.name] for v in op.operands]
        code = op.opcode
        if code == "tt.return":
            break
        if node["op"] == "npu.concat" and code in ("tt.reshape", "tt.cat"):
            # The DSL's variadic cat/stack expands into the same singleton
            # reshapes and pairwise concatenations in shape_op.
            names[op.result.name] = ", ".join(args)
            continue
        if code == "tt.store_tile":
            if node["op"] == "npu.concat":
                kind = "stack" if node["stack"] and len(node["shape"]) > 1 else "cat"
                body.append(f"joined = mt.{kind}(({args[-1]},), axis={node['axis']})")
                args[-1] = "joined"
            body.append(f"mt.store_tile(out, {offsets(args[1:-1])}, {args[-1]})")
            continue
        if code == "arith.constant":
            value = op.attrs["value"]
            if not isfinite(value):
                raise ValueError("Non-finite constants in generated DSL expressions are unsupported")
            names[op.result.name] = str(value)
            continue
        if code == "tt.get_program_id":
            expr = f"mt.program_id({'xyz'.index(op.attrs['axis'])})"
        elif code == "tt.make_range":
            expr = f"mt.arange({op.attrs['start']}, {op.attrs['end']})"
        elif code == "tt.slice":
            stride, = op.attrs["strides"]
            if stride == 1:
                expr = f"{args[0]}[:{op.result.ty.shape[0]}]"
            else:
                expr = f"{args[0]}[::{stride}]"
        elif code == "tt.splat":
            names[op.result.name] = args[0]
            continue
        elif code == "arith.cmpi" or code.startswith("arith.cmpf_"):
            pred = op.attrs["predicate"].removeprefix("s") if code == "arith.cmpi" else code.removeprefix("arith.cmpf_")
            expr = f"{args[0]} {_COMPARE[pred]} {args[1]}"
        elif code in ("tt.cast", "tt.bitcast", "tt.full"):
            dtype = op.result.ty.elem_type
            ty = "mt." + ("bool_" if dtype == I1 else _TORCH_TYPES[dtype])
            if code != "tt.full":
                expr = f"mt.{code[3:]}({args[0]}, {ty})"
            else:
                expr = f"mt.full({op.result.ty.shape}, {op.attrs['value']!r}, dtype={ty})"
        elif code in ("tt.index_load", "tt.gather") and node.get("kind") == "index_select":
            expr = f"mt.index_select({args[0]}, {op.attrs['axis']}, {args[1]})"
        elif code in ("tt.gather", "tt.scatter"):
            expr = f"mt.{code[3:]}({', '.join(args)}, axis={op.attrs['axis']})"
        elif code == "tt.index_load":
            expr = f"mt.embedding({args[0]}, {args[1]})"
        elif code == "tt.load_tile":
            expr = f"mt.load_tile({args[0]}, {offsets(args[1:])}, {op.result.ty.shape})"
        elif code == "tt.permute":
            expr = f"mt.permute({args[0]}, {tuple(node['permutation'])})"
        elif code in ("tt.reshape", "tt.broadcast"):
            fn = "reshape" if code == "tt.reshape" else "broadcast_to"
            expr = f"mt.{fn}({args[0]}, {op.result.ty.shape})"
        elif code == "tt.scan":
            kind = op.attrs["operation"]
            options = f"axis={op.attrs['axis']}, reverse={op.attrs['reverse']}"
            if op.attrs["exclusive"]:
                options += ", exclusive=True"
            if kind in ("sum", "prod"):
                expr = f"mt.cum{kind}({args[0]}, {options})"
            else:
                expr = f"mt.scan({args[0]}, op={kind!r}, {options})"
        elif code in ("tt.sort", "tt.argsort", "tt.topk"):
            descending = op.attrs["descending"]
            if node["topk"]:
                expr = (f"mt.topk({args[0]}, {op.result.ty.numel}, largest={descending}, "
                        f"sorted={op.attrs['sorted']}, return_indices={node['indices']})")
            else:
                expr = f"mt.{code[3:]}({args[0]}, descending={descending})"
        elif code.startswith("tt.reduce_"):
            correction = f", correction={op.attrs['correction']}" if "correction" in op.attrs else ""
            expr = f"mt.{code.removeprefix('tt.reduce_')}({args[0]}, axis=-1, keepdims=True{correction})"
        else:
            expr = _expression(code, args)
        name = op.result.name[1:]
        target = f"_, {name}" if code == "tt.argsort" and node["topk"] else name
        body.append(f"{target} = {expr}")
        names[op.result.name] = name
    return params[:-1], body


def _launcher(shapes, labels, stages, outputs, views, buffers):
    def value(key):
        if key < 0:
            view = views[-key - 1]
            return f'{value(view["source"])}.reshape({tuple(view["shape"])})'
        if key < len(shapes):
            return f"inputs[{key}]"
        return f"buf{key - len(shapes)}"

    dtypes = ", ".join(f"torch.{_TORCH_TYPES[buffers[i].elem_type]}" for i in range(len(shapes)))
    lines = [
        f"INPUT_NAMES = {labels!r}",
        f"INPUT_SHAPES = {tuple(shapes)}",
        f"INPUT_DTYPES = ({dtypes},)",
        "",
        "",
        "def run(*inputs, npu_config=None, policy=None):",
        '    """Pass flat CPU graph inputs, including lifted parameters. Returns a flat tuple."""',
        "    if tuple(tuple(t.shape) for t in inputs) != INPUT_SHAPES:",
        '        raise ValueError(f"Expected input shapes {INPUT_SHAPES}")',
        "    if tuple(t.dtype for t in inputs) != INPUT_DTYPES:",
        '        raise TypeError(f"Expected input dtypes {INPUT_DTYPES}")',
        "    if any(t.device.type != 'cpu' or not t.is_contiguous() for t in inputs):",
        '        raise TypeError("Expected contiguous CPU tensors")',
    ]
    for i, stage in enumerate(stages):
        args = [value(k) for k in stage.inputs] + [f"buf{i}", "npu_config=npu_config"]
        if isinstance(stage.kernel, CompiledDSLMatMul):
            args.append("policy=policy")
        dtype = _TORCH_TYPES[buffers[len(shapes) + i].elem_type]
        lines.append(f"    buf{i} = torch.empty({stage.shape}, dtype=torch.{dtype}, device='cpu')")
        lines.append(f"    {stage.kernel.name}[{stage.blocks}]({', '.join(args)})")
    lines.append("    return (" + ", ".join(value(k) for k in outputs) + ",)")
    return "\n".join(lines) + "\n"


def compile_dsl_graph(plan, trace, shapes, labels, hw, tile, num_stages, swizzle, policy):
    stages = []
    buffers, views, outputs = _buffers(plan, shapes)
    sections = ["import torch\nimport minitriton as mt"]
    for i, node in enumerate(plan["stages"]):
        ids = tuple(node["inputs"])
        inputs = [buffers[k] for k in ids]
        output = buffers[len(shapes) + i]
        options = MatrixOptions()
        decorator = "@mt.jit"
        if node["op"] in ("npu.matmul", "npu.batch_matmul", "linalg.matmul"):
            name = f"{node['op'].split('.')[-1]}_{i}"
            params, body, grid = _matmul(node, inputs)
            options = MatrixOptions(tile, num_stages, swizzle, policy)
            attrs = [f"{k}={v!r}" for k, v in (("tile", tile), ("num_stages", num_stages),
                                               ("swizzle", swizzle)) if v is not None]
            if attrs:
                decorator += "(" + ", ".join(attrs) + ")"
        else:
            kind = node.get("reduction", "pointwise") if node["op"] == "linalg.generic" else node["op"].split(".")[-1]
            name = f"{kind}_{i}"
            limit = tile[0] if tile and len(tile) == 1 else hw.policy.tile_elems
            module, grid = Tiles(name, inputs, output).lower(node, hw, limit)
            params, body = _tile_body(module, node)
        params.append("out")
        source = f"{decorator}\ndef {name}({', '.join(params)}):\n    " + "\n    ".join(body)
        sections.append(source)
        specs = [ParamSpec(p, TensorType(t.shape, PointerType(t.elem_type)))
                 for p, t in zip(params, [*inputs, output], strict=True)]
        kernel = compile_npu_kernel(source, specs, {}, npu_config=hw, options=options)
        stages.append(Stage(kernel, ids, output.shape, grid))
    sections.append(_launcher(shapes, labels, stages, outputs, views, buffers))
    trace.append(PassSnapshot("linalg.emit_dsl", "\n\n\n".join(sections)))
    for stage in stages:
        trace.extend(stage.kernel.ttir_pass_trace)
        trace.extend(stage.kernel.npu_pass_trace)
    return CompiledGraph(plan["ir"], tuple(stages), tuple(outputs), _link(stages, shapes, outputs, views, buffers))
