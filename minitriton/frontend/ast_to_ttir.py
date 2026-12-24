"""Layer 1: Python AST -> Raw TTIR compiler (analogous to `triton/compiler/code_generator.py`).

Uses Python's standard `ast` module directly (zero Triton dependency):
1. Parses the Python kernel function source into a Python AST (`ast.Module`).
2. Walks statements and expressions via `ASTToTTIRVisitor(ast.NodeVisitor)`.
3. Emits SSA-form TTIR (`tt.*` and `arith.*` dialects) into a `Module`.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable

from minitriton import language as tl
from minitriton.conversion.tensor import tile_store_value
from minitriton.frontend.block_pointer import BlockPointer
from minitriton.frontend.reductions import COMBINERS
from minitriton.frontend.shape_ops import SHAPE, axis_of, broadcast_shape, broadcast_to, subscript, tensor
from minitriton.frontend.tensor_ops import EXTENSIONS, cast, dtype_of, extension, memory_access, promote
from minitriton.ir.elementwise import CMPF, UNARY
from minitriton.ir.ops import Function, Module, Value
from minitriton.ir.types import (
    BF16,
    BUFFER_TYPES,
    F16,
    F32,
    I1,
    I32,
    I64,
    IRType,
    PointerType,
    ScalarType,
    TensorType,
    dot_type,
    element,
)


@dataclass(frozen=True)
class ParamSpec:
    name: str
    ty: IRType
    divisibility: int | None = None
    static_value: int | None = None


@dataclass
class ASTFrontendOutput:
    python_source: str
    python_ast: ast.Module
    ast_dump: str
    raw_ttir_module: Module


_CMP_MAP: dict[type[ast.cmpop], str] = {
    ast.Lt: "slt",
    ast.LtE: "sle",
    ast.Gt: "sgt",
    ast.GtE: "sge",
    ast.Eq: "eq",
    ast.NotEq: "ne",
}

_CMPF_MAP: dict[type[ast.cmpop], str] = {
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
    ast.Eq: "eq",
    ast.NotEq: "ne",
}

_INT_BINOP_MAP: dict[type[ast.operator], str] = {
    ast.BitAnd: "arith.andi",
    ast.BitOr: "arith.ori",
    ast.BitXor: "arith.xori",
    ast.Add: "arith.addi",
    ast.Sub: "arith.subi",
    ast.Mult: "arith.muli",
    ast.FloorDiv: "arith.divsi",
    ast.Mod: "arith.remsi",
}

_FLOAT_BINOP_MAP: dict[type[ast.operator], str] = {
    ast.Add: "arith.addf",
    ast.Sub: "arith.subf",
    ast.Mult: "arith.mulf",
    ast.Div: "arith.divf",
    ast.Pow: "math.powf",
}


class ASTToTTIRVisitor(ast.NodeVisitor):
    """Visits a kernel's Python AST and builds SSA TTIR operations."""

    def __init__(
        self,
        fn_name: str,
        runtime_params: list[ParamSpec],
        constexprs: dict[str, Any],
    ) -> None:
        self.fn = Function(name=fn_name)
        self.constexprs = dict(constexprs)
        self.env: dict[str, Value | int | float] = {}

        for spec in runtime_params:
            attrs = {"tt.divisibility": spec.divisibility} if spec.divisibility else {}
            param_val = Value(name=f"%{spec.name}", ty=spec.ty, attrs=attrs)
            self.fn.params.append(param_val)
            self.env[spec.name] = param_val
            if spec.static_value is not None:
                self.env[spec.name] = spec.static_value
                param_val.attrs["tt.specialized"] = spec.static_value

        for k, v in self.constexprs.items():
            self.env[k] = v

    def build_module(self, func_node: ast.FunctionDef) -> Module:
        calls = [n.func.attr for n in ast.walk(func_node)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        # The verified GEMM recognizer expects a flat K sequence. General
        # tiles retain loops and scalar branches through native SCF lowering.
        self.structured = "load_tile" in calls and not (
            calls.count("dot") == 1 and calls.count("zeros") == 1
            and calls.count("store_tile") == 1 and not {"trans", "transpose", "full"} & set(calls))
        for stmt in func_node.body:
            self.visit(stmt)
        if not self.fn.body.ops or self.fn.body.ops[-1].opcode != "tt.return":
            self.fn.add_op("tt.return")
        return Module(function=self.fn)

    # --- Statements ---

    def _carried(self, node):
        assigned = {v.id for stmt in node.body + node.orelse for v in ast.walk(stmt)
                    if isinstance(v, ast.Name) and isinstance(v.ctx, ast.Store)}
        return [key for key, v in self.env.items() if key in assigned and isinstance(v, Value)]

    def _region(self, node, kind, operands, attrs):
        # Keep region boundaries in TTIR. Flat TTIR optimizations must not
        # move constants or expressions across these dominance boundaries.
        outer = self.env.copy()
        keys = self._carried(node)
        attrs["types"] = [outer[k].ty.mlir_str() for k in keys]
        attrs["label"] = self.fn.next_ssa_name("region")
        if kind == "for":
            operands = [outer[k] for k in keys]
        op = self.fn.add_op("tt." + kind, operands, attrs=attrs)
        if kind == "for":
            args = [self.fn.next_ssa_name("iter") for k in keys]
            iv = self.fn.next_ssa_name("iv")
            op.attrs.update(args=args, iv=iv)
            self.env[node.target.id] = Value(iv, I32)
            for key, arg in zip(keys, args):
                self.env[key] = Value(arg, outer[key].ty)
        for branch in ([node.body, node.orelse] if kind == "if" else [node.body]):
            for stmt in branch:
                self.visit(stmt)
            values = [self.env[k] for k in keys]
            if any(not isinstance(v, Value) or v.ty != outer[k].ty for k, v in zip(keys, values)):
                raise ValueError("Tile region changes a carried value's type")
            if kind == "for":
                # scf.yield is a simultaneous assignment. Preserve a carried
                # source before a preceding move can overwrite its iter slot.
                for j, value in enumerate(values):
                    if value.name in args[:j]:
                        values[j] = self.fn.add_op("tt.copy", [value], result_ty=value.ty).result
            self.fn.add_op("tt.yield", values)
            self.env = outer.copy()
        for idx, key in enumerate(keys):
            self.env[key] = Value(f"{op.attrs['label']}#{idx}", outer[key].ty)

    def visit_If(self, node: ast.If) -> None:
        cond = self.visit(node.test)
        if self.structured and isinstance(cond, Value) and cond.ty == I1:
            return self._region(node, "if", [cond], {})
        if not isinstance(cond, (bool, int)):
            raise NotImplementedError("Only compile-time static if conditions are supported")
        branch = node.body if cond else node.orelse
        for stmt in branch:
            self.visit(stmt)

    def visit_BoolOp(self, node: ast.BoolOp):
        vals = [self.visit(v) for v in node.values]
        return self._logical(vals, isinstance(node.op, ast.And))

    def _logical(self, vals, conjunction):
        if all(isinstance(v, (bool, int)) for v in vals):
            return all(vals) if conjunction else any(vals)
        if not all(isinstance(v, Value) and element(v.ty) == I1 for v in vals):
            raise TypeError("Boolean expressions require predicates")
        value = vals[0]
        for other in vals[1:]:
            value, other = self._broadcast_pair(value, other)
            value = self.fn.add_op("arith.andi" if conjunction else "arith.ori", [value, other], value.ty).result
        return value

    def visit_For(self, node: ast.For) -> None:
        if (not isinstance(node.target, ast.Name) or node.orelse or not isinstance(node.iter, ast.Call)
                or not isinstance(node.iter.func, ast.Name) or node.iter.func.id != "range"
                or node.iter.keywords):
            raise NotImplementedError("Only static for loops over range are supported")
        bounds = [self.visit(v) for v in node.iter.args]
        if not all(type(b) is int for b in bounds):
            raise ValueError("range bounds must be static integers")
        seq = range(*bounds)
        if self.structured and seq and seq.step > 0:
            return self._region(node, "for", [], dict(start=seq.start, end=seq.stop, step=seq.step))
        for i in seq:
            self.env[node.target.id] = i
            for stmt in node.body:
                self.visit(stmt)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if not isinstance(node.target, ast.Name):
            raise NotImplementedError("Expected a named accumulator")
        self.env[node.target.id] = self.visit_BinOp(ast.BinOp(node.target, node.op, node.value))

    def visit_Tuple(self, node: ast.Tuple) -> tuple:
        return tuple(self.visit(item) for item in node.elts)

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            raise NotImplementedError("Expected one assignment target")
        target = node.targets[0]
        val = self.visit(node.value)
        if isinstance(target, ast.Name):
            self.env[target.id] = val
        elif isinstance(target, (ast.Tuple, ast.List)) and all(isinstance(t, ast.Name) for t in target.elts):
            if not isinstance(val, tuple) or len(val) != len(target.elts):
                raise ValueError("Mismatched tuple assignment")
            for t, part in zip(target.elts, val):
                self.env[t.id] = part
        else:
            raise NotImplementedError("Expected names on the left of an assignment")

    def visit_List(self, node):
        return tuple(self.visit(x) for x in node.elts)

    def visit_Slice(self, node):
        return slice(*(self.visit(v) if v is not None else None for v in (node.lower, node.upper, node.step)))

    def visit_Subscript(self, node):
        x, key = self.visit(node.value), self.visit(node.slice)
        if isinstance(x, tuple):
            return x[key]
        return subscript(self, x, key)

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id not in self.env:
            if node.attr in (*BUFFER_TYPES, "bool_"):
                return BUFFER_TYPES["bool" if node.attr == "bool_" else node.attr]
            if node.attr in COMBINERS:
                return COMBINERS[node.attr]
        x = self.visit(node.value)
        if node.attr == "T":
            ty = tensor(x)
            if len(ty.shape) != 2:
                raise ValueError(".T expects a matrix")
            return self.fn.add_op("tt.trans", [x], TensorType(ty.shape[::-1], ty.elem_type)).result
        if node.attr == "shape":
            return x.ty.shape
        if node.attr == "dtype":
            ty = element(x.ty)
            return ty.elem_type if isinstance(ty, PointerType) else ty
        raise NotImplementedError(f"Unsupported tensor attribute {node.attr}")

    def visit_Expr(self, node: ast.Expr) -> None:
        self.visit(node.value)

    def visit_Return(self, node: ast.Return) -> None:
        if node.value is not None:
            raise NotImplementedError("Kernels cannot return values")
        self.fn.add_op("tt.return")

    # --- Expressions ---

    def visit_Name(self, node: ast.Name) -> Value | int | float:
        if node.id not in self.env:
            raise NameError(f"Unknown variable in kernel: {node.id}")
        return self.env[node.id]

    def visit_Constant(self, node: ast.Constant) -> int | float | bool:
        if isinstance(node.value, str):
            return node.value
        if node.value is None or node.value is Ellipsis:
            return node.value
        if isinstance(node.value, (bool, int, float)):
            return node.value
        raise NotImplementedError(f"Unsupported constant: {node.value!r}")

    def visit_UnaryOp(self, node: ast.UnaryOp):
        x = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            if isinstance(x, Value) and element(x.ty) in (I32, I64):
                zero, x = self._broadcast_pair(self._materialize(0), x)
                return self.fn.add_op("arith.subi", [zero, x], x.ty).result
            return -x if isinstance(x, (float, int)) else self._elementwise("neg", x)
        if isinstance(node.op, ast.Not) and isinstance(x, Value) and element(x.ty) == I1:
            return self._compare(x, False, ast.Eq)
        if isinstance(node.op, ast.Invert) and isinstance(x, Value) and element(x.ty) in (I1, I32, I64):
            flip = self._materialize(1 if element(x.ty) == I1 else -1)
            x, flip = self._broadcast_pair(x, flip)
            return self.fn.add_op("arith.xori", [x, flip], x.ty).result
        if isinstance(node.op, ast.UAdd):
            return +x if isinstance(x, (float, int)) else x
        if isinstance(node.op, ast.Not) and isinstance(x, (bool, int)):
            return not x
        raise NotImplementedError(f"Unsupported unary operator: {type(node.op).__name__}")

    def _elementwise(
        self, name: str, x: Value, axis: int = -1, eps: float = 1e-5, keepdims: bool = False,
        *, beta: float = 1.0, threshold: float = 20.0,
    ) -> Value:
        if isinstance(x, Value) and element(x.ty) in (F16, BF16):
            x = cast(self, x, F32)
        if not isinstance(x, Value) or not isinstance(x.ty, TensorType) or x.ty.elem_type != F32:
            raise TypeError(f"{name} expects a loaded FP32 tensor")
        ty = x.ty
        axis = axis_of(axis, len(ty.shape))

        def emit(opcode, *args, result_ty=ty):
            operands = [v if isinstance(v, Value) else self._splat(self._materialize(v, F32), ty.shape)
                        for v in args]
            attrs = {"axis": axis} if opcode.startswith("tt.reduce_") and axis != len(ty.shape)-1 else {}
            return self.fn.add_op(opcode, operands, result_ty=result_ty, attrs=attrs).result

        if name in UNARY:
            result = TensorType(ty.shape, I1) if name in ("isinf", "isnan") else ty
            return emit(UNARY[name], x, result_ty=result)
        if name == "softplus":
            if not all(type(c) in (int, float) and isfinite(c) for c in (beta, threshold)) or beta <= 0:
                raise ValueError("softplus requires finite constants and positive beta")
            # log(1 + exp(t)) = max(t, 0) + log1p(exp(-abs(t))).
            t = emit("arith.mulf", x, float(beta))
            correction = emit("math.log1p", emit("math.exp", emit("arith.negf", emit("math.absf", t))))
            raw = emit("arith.addf", emit("arith.maximumf", t, 0.0), correction)
            linear = emit(CMPF["gt"], t, float(threshold), result_ty=TensorType(ty.shape, I1))
            return emit("arith.select", linear, x, emit("arith.divf", raw, float(beta)))
        if name == "gelu_exact":
            scaled = emit("arith.mulf", x, 0.7071067811865476)
            return emit("arith.mulf", emit("arith.mulf", x, 0.5), emit("arith.addf", 1.0, emit("math.erf", scaled)))
        if name == "relu":
            return emit("arith.maximumf", x, 0.0)
        if name == "silu":
            return emit("arith.mulf", x, emit("tt.sigmoid", x))
        if name == "gelu":
            # Tanh approximation, expressed only in existing VPU primitives.
            cube = emit("arith.mulf", emit("arith.mulf", x, x), x)
            z = emit("arith.addf", x, emit("arith.mulf", 0.044715, cube))
            z = emit("math.tanh", emit("arith.mulf", 0.7978845608, z))
            return emit("arith.mulf", emit("arith.mulf", 0.5, x), emit("arith.addf", 1.0, z))
        if name in ("softmax", "log_softmax"):
            shifted = emit("arith.subf", x, emit("tt.reduce_max", x))
            weight = emit("math.exp", shifted)
            total = emit("tt.reduce_sum", weight)
            if name == "log_softmax":
                return emit("arith.subf", shifted, emit("math.log", total))
            return emit("arith.divf", weight, total)
        if name == "rmsnorm":
            sq_mean = emit("tt.reduce_mean", emit("arith.mulf", x, x))
            return emit("arith.mulf", x, emit("math.rsqrt", emit("arith.addf", sq_mean, float(eps))))
        if name == "layernorm":
            centered = emit("arith.subf", x, emit("tt.reduce_mean", x))
            var = emit("tt.reduce_mean", emit("arith.mulf", centered, centered))
            return emit("arith.mulf", centered, emit("math.rsqrt", emit("arith.addf", var, float(eps))))
        # Existing last-axis reductions repeat the result for in-row expressions.
        # Other axes can return compact outputs directly through the tile ISA.
        out = ty.shape[:axis] + ((1,) if keepdims else ()) + ty.shape[axis+1:]
        res_ty = TensorType(out or (1,), F32) if keepdims or axis != len(ty.shape)-1 else ty
        return emit(f"tt.reduce_{name}", x, result_ty=res_ty)

    def visit_BinOp(self, node: ast.BinOp) -> Value | int | float:
        lhs = self.visit(node.left)
        rhs = self.visit(node.right)

        if isinstance(node.op, ast.MatMult):
            return self._dot(lhs, rhs)

        # Pure compile-time constant folding
        if isinstance(lhs, (int, float)) and isinstance(rhs, (int, float)):
            if isinstance(node.op, ast.Add):
                return lhs + rhs
            if isinstance(node.op, ast.Sub):
                return lhs - rhs
            if isinstance(node.op, ast.Mult):
                return lhs * rhs
            if isinstance(node.op, ast.Div):
                return lhs / rhs
            if isinstance(node.op, ast.FloorDiv):
                return lhs // rhs
            if isinstance(node.op, ast.Mod):
                return lhs % rhs
            if isinstance(node.op, ast.Pow):
                return lhs ** rhs

        lhs_v = self._materialize(lhs, hint_ty=rhs.ty if isinstance(rhs, Value) else None)
        rhs_v = self._materialize(rhs, hint_ty=lhs_v.ty)

        # Pointer arithmetic: ptr + offset  ->  tt.addptr
        if isinstance(node.op, ast.Add) and self._is_ptr_like(lhs_v.ty):
            return self._emit_addptr(lhs_v, rhs_v)
        if isinstance(node.op, ast.Add) and self._is_ptr_like(rhs_v.ty):
            return self._emit_addptr(rhs_v, lhs_v)

        lhs_v, rhs_v = self._broadcast_pair(lhs_v, rhs_v)
        lhs_v, rhs_v = promote(self, lhs_v, rhs_v, floating=isinstance(node.op, (ast.Div, ast.Pow)))
        elem_ty = element(lhs_v.ty)

        if elem_ty.is_float and isinstance(node.op, (ast.FloorDiv, ast.Mod)):
            # Floor division and remainder share the quotient rounded toward
            # minus infinity. fmod separately exposes truncating remainder.
            quotient = self.fn.add_op("arith.divf", [lhs_v, rhs_v], lhs_v.ty).result
            floor = self.fn.add_op("math.floor", [quotient], lhs_v.ty).result
            if isinstance(node.op, ast.FloorDiv):
                return floor
            multiple = self.fn.add_op("arith.mulf", [floor, rhs_v], lhs_v.ty).result
            return self.fn.add_op("arith.subf", [lhs_v, multiple], lhs_v.ty).result
        op_table = _FLOAT_BINOP_MAP if elem_ty.is_float else _INT_BINOP_MAP
        op_cls = type(node.op)
        if op_cls not in op_table:
            raise NotImplementedError(f"Unsupported binary op {op_cls.__name__} for {elem_ty.mlir_str()}")

        op = self.fn.add_op(op_table[op_cls], [lhs_v, rhs_v], result_ty=lhs_v.ty)
        assert op.result is not None
        return op.result

    def visit_Compare(self, node: ast.Compare) -> Value | bool:
        lhs = self.visit(node.left)
        comparisons = []
        for predicate, right in zip(node.ops, node.comparators, strict=True):
            rhs = self.visit(right)
            comparisons.append(self._compare(lhs, rhs, type(predicate)))
            lhs = rhs
        return comparisons[0] if len(comparisons) == 1 else self._logical(comparisons, True)

    def _compare(self, lhs, rhs, cmp_cls):
        if cmp_cls not in _CMP_MAP:
            raise NotImplementedError(f"Unsupported comparison: {cmp_cls.__name__}")

        if isinstance(lhs, (int, float)) and isinstance(rhs, (int, float)):
            return {
                ast.Lt: lhs < rhs,
                ast.LtE: lhs <= rhs,
                ast.Gt: lhs > rhs,
                ast.GtE: lhs >= rhs,
                ast.Eq: lhs == rhs,
                ast.NotEq: lhs != rhs,
            }[cmp_cls]

        lhs_v = self._materialize(lhs, hint_ty=rhs.ty if isinstance(rhs, Value) else None)
        rhs_v = self._materialize(rhs, hint_ty=lhs_v.ty)
        lhs_v, rhs_v = promote(self, *self._broadcast_pair(lhs_v, rhs_v))

        elem_ty = element(lhs_v.ty)
        if isinstance(elem_ty, ScalarType) and elem_ty.is_float:
            op = self.fn.add_op(
                CMPF[_CMPF_MAP[cmp_cls]],
                [lhs_v, rhs_v],
                result_ty=TensorType(lhs_v.ty.shape, I1) if isinstance(lhs_v.ty, TensorType) else I1,
                name_hint="cmp",
            )
            assert op.result is not None
            return op.result

        res_ty: IRType = TensorType(lhs_v.ty.shape, I1) if isinstance(lhs_v.ty, TensorType) else I1
        op = self.fn.add_op(
            "arith.cmpi",
            [lhs_v, rhs_v],
            result_ty=res_ty,
            attrs={"predicate": _CMP_MAP[cmp_cls]},
            name_hint="mask",
        )
        assert op.result is not None
        return op.result

    def visit_Call(self, node: ast.Call) -> Value | None:
        callee = self._resolve_callee_name(node.func)
        pos_args = [self.visit(a) for a in node.args]
        kw_args = {kw.arg: self.visit(kw.value) for kw in node.keywords if kw.arg is not None}

        if any(kw.arg is None for kw in node.keywords):
            raise TypeError("Dynamic keyword expansion is unsupported")
        if isinstance(node.func, ast.Attribute) and callee in SHAPE | {"to"} and (
                not isinstance(node.func.value, ast.Name) or node.func.value.id in self.env):
            pos_args.insert(0, self.visit(node.func.value))
            if callee in ("reshape", "view", "permute") and len(pos_args) > 2:
                pos_args = [pos_args[0], tuple(pos_args[1:])]
            if callee == "to":
                callee = "cast"
        # Bind once against the public signature, including keyword-only parameters.
        if callee not in tl.__all__ or not inspect.isfunction(getattr(tl, callee)):
            raise NotImplementedError(f"Unsupported DSL call: {callee}")
        bound = inspect.signature(getattr(tl, callee)).bind(*pos_args, **kw_args)
        bound.apply_defaults()
        args = bound.arguments

        if callee in ("make_block_ptr", "advance"):
            if callee == "advance":
                if not isinstance(args["pointer"], BlockPointer):
                    raise TypeError("advance expects a block pointer")
                return args["pointer"].advance(self, args["offsets"])
            if not isinstance(args["base"], Value) or not self._is_ptr_like(args["base"].ty):
                raise TypeError("make_block_ptr requires a buffer")
            return BlockPointer(**args)
        if callee in ("load", "store"):
            if isinstance(args["pointer"], BlockPointer):
                return args["pointer"].access(self, callee, args)
            if args["boundary_check"] or args.get("padding_option"):
                raise ValueError("boundary_check requires a block pointer")
            return memory_access(self, callee, args)
        if callee in EXTENSIONS:
            return extension(self, callee, args)

        if callee in ("zeros", "full"):
            shape = args["shape"]
            if not isinstance(shape, tuple) or not shape or any(type(d) is not int or d <= 0 for d in shape):
                raise ValueError("Expected a positive static tile shape")
            ty = TensorType(shape, dtype_of(args["dtype"]))
            if callee == "zeros":
                return self.fn.add_op("tt.zeros", result_ty=ty, name_hint="acc").result
            value = args["value"]
            if not isinstance(value, (int, float)):
                raise TypeError("full value must be a numeric constant")
            return self.fn.add_op("tt.full", result_ty=ty, attrs={"value": value}, name_hint="full").result

        if callee in ("load_tile", "store_tile"):
            other = args.get("other", 0.0)
            if not isinstance(other, (int, float)):
                raise TypeError("load_tile other must be a numeric constant")
            if "shape" in args:
                shape = args["shape"]
                if (not isinstance(shape, tuple) or not shape
                        or any(type(d) is not int or d <= 0 for d in shape)):
                    raise ValueError("Expected a positive static tile shape")
            ptr, offsets = args["pointer"], args["offsets"]
            if (not isinstance(ptr, Value) or not isinstance(ptr.ty, TensorType)
                    or not isinstance(ptr.ty.elem_type, PointerType) or not isinstance(offsets, tuple)
                    or len(offsets) != len(ptr.ty.shape)):
                raise ValueError("Tile offsets must match the buffer rank")
            indices = [self._materialize(i) for i in offsets]
            if any(v.ty != I32 for v in indices):
                raise TypeError("Expected integer tile offsets")
            if callee == "load_tile":
                if len(shape) != len(indices):
                    raise ValueError("Tile shape must match the buffer rank")
                ty = TensorType(shape, ptr.ty.elem_type.elem_type)
                attrs = {"other": other} if other != 0.0 else {}
                return self.fn.add_op("tt.load_tile", [ptr, *indices], result_ty=ty, attrs=attrs, name_hint="tile").result
            value = tile_store_value(self.fn, args["value"], len(indices))
            value = cast(self, value, ptr.ty.elem_type.elem_type)
            self.fn.add_op("tt.store_tile", [ptr, *indices, value])
            return None

        if callee in ("trans", "transpose"):
            x = args["x"]
            if not isinstance(x, Value):
                raise TypeError(f"{callee} expects a 2D tensor")
            x = self._matrix_operand(x)
            if not isinstance(x.ty, TensorType) or len(x.ty.shape) != 2:
                raise TypeError(f"{callee} expects a 2D tensor")
            m, n = x.ty.shape
            return self.fn.add_op("tt.trans", [x], result_ty=TensorType((n, m), x.ty.elem_type), name_hint="trans").result

        if callee == "where":
            cond, lhs, rhs = args["condition"], args["x"], args["y"]
            if not isinstance(cond, Value) or not isinstance(cond.ty, TensorType) or element(cond.ty) != I1:
                raise TypeError("where condition must be a boolean tensor")
            hint = rhs.ty if isinstance(rhs, Value) else TensorType(cond.ty.shape, F32)
            lhs_v = self._materialize(lhs, hint_ty=hint)
            rhs_v = self._materialize(rhs, hint_ty=lhs_v.ty)
            lhs_v, rhs_v = self._broadcast_pair(lhs_v, rhs_v)
            if not isinstance(lhs_v.ty, TensorType):
                lhs_v = self._splat(lhs_v, cond.ty.shape)
                rhs_v = self._splat(rhs_v, cond.ty.shape)
            elif cond.ty.shape != lhs_v.ty.shape:
                cond, lhs_v = self._broadcast_pair(cond, lhs_v)
                lhs_v, rhs_v = self._broadcast_pair(lhs_v, rhs_v)
            lhs_v, rhs_v = promote(self, lhs_v, rhs_v)
            return self.fn.add_op("arith.select", [cond, lhs_v, rhs_v], result_ty=lhs_v.ty, name_hint="sel").result

        if callee == "clamp":
            x, lo, hi = args["x"], args["min_val"], args["max_val"]
            x_v = self._materialize(x)
            lo_v = self._materialize(lo, hint_ty=x_v.ty)
            x_v, lo_v = self._broadcast_pair(x_v, lo_v)
            clamped_lo = self.fn.add_op("arith.maximumf", [x_v, lo_v], result_ty=x_v.ty, name_hint="max").result
            hi_v = self._materialize(hi, hint_ty=clamped_lo.ty)
            clamped_lo, hi_v = self._broadcast_pair(clamped_lo, hi_v)
            return self.fn.add_op("arith.minimumf", [clamped_lo, hi_v], result_ty=clamped_lo.ty, name_hint="min").result

        if callee == "fma":
            a, b, c = args["a"], args["b"], args["c"]
            hint = next((v.ty for v in (a, b, c) if isinstance(v, Value)), F32)
            a_v = self._materialize(a, hint_ty=hint)
            b_v = self._materialize(b, hint_ty=a_v.ty)
            a_v, b_v = self._broadcast_pair(a_v, b_v)
            c_v = self._materialize(c, hint_ty=a_v.ty)
            a_v, c_v = self._broadcast_pair(a_v, c_v)
            b_v, c_v = self._broadcast_pair(b_v, c_v)
            return self.fn.add_op("arith.fma", [a_v, b_v, c_v], result_ty=a_v.ty, name_hint="fma").result

        if callee in ("rmsnorm", "layernorm"):
            value = self._elementwise(callee, args["x"], axis=args["axis"], eps=args["eps"])
            for key, opcode in (("weight", "arith.mulf"), ("bias", "arith.addf")):
                if args.get(key) is not None:
                    factor = self._matrix_operand(args[key])
                    if tensor(factor).elem_type in (F16, BF16):
                        factor = cast(self, factor, F32)
                    data, factor = self._broadcast_pair(value, factor)
                    if data.ty != value.ty or factor.ty.elem_type != F32:
                        raise ValueError(f"Incompatible {callee} {key}")
                    value = self.fn.add_op(opcode, [data, factor], value.ty).result
            return value

        if callee == "softplus":
            return self._elementwise(callee, **args)

        if callee in UNARY or callee in ("silu", "relu", "gelu", "softmax"):
            if callee == "gelu":
                if args["approximate"] not in ("none", "tanh"):
                    raise ValueError('Expected approximate="none" or "tanh"')
                if args["approximate"] == "none":
                    callee = "gelu_exact"
            return self._elementwise(callee, args["x"], args.get("axis", -1))

        if callee in ("dot", "matmul", "bmm"):
            return self._dot(args["a"], args["b"], strict_batch=callee == "bmm")

        if callee in ("program_id", "num_programs"):
            axis = args["axis"]
            if type(axis) is not int or axis not in (0, 1, 2):
                raise ValueError(f"{callee} axis must be 0, 1, or 2, got {axis!r}")
            opcode = "tt.get_program_id" if callee == "program_id" else "tt.num_programs"
            return self.fn.add_op(opcode, result_ty=I32, attrs={"axis": "xyz"[axis]}, name_hint="pid").result

        if callee == "arange":
            start, end = args["start"], args["end"]
            if type(start) is not int or type(end) is not int:
                raise ValueError("arange(start, end) requires compile-time integer bounds")
            size = end - start
            if size <= 0 or (size & (size - 1)) != 0:
                raise ValueError(f"arange length must be a power of 2, got {size}")
            op = self.fn.add_op(
                "tt.make_range",
                [],
                result_ty=TensorType((size,), I32),
                attrs={"start": start, "end": end},
                name_hint="range",
            )
            assert op.result is not None
            return op.result

        if callee in ("maximum", "minimum", "pow", "atan2", "fmod"):
            lhs, rhs = args["a"], args["b"]
            lhs_v = self._materialize(lhs, hint_ty=rhs.ty if isinstance(rhs, Value) else None)
            rhs_v = self._materialize(rhs, hint_ty=lhs_v.ty)
            lhs_v, rhs_v = promote(self, *self._broadcast_pair(lhs_v, rhs_v),
                                    floating=callee not in ("maximum", "minimum"))
            opcode = {"maximum": "arith.maximumf", "minimum": "arith.minimumf", "pow": "math.powf",
                      "atan2": "math.atan2", "fmod": "arith.remf"}[callee]
            op = self.fn.add_op(opcode, [lhs_v, rhs_v], result_ty=lhs_v.ty, name_hint=callee[:3])
            assert op.result is not None
            return op.result

        raise NotImplementedError(f"Unsupported DSL call: {callee}")

    def generic_visit(self, node: ast.AST) -> Any:
        raise NotImplementedError(f"Unsupported Python AST node: {type(node).__name__}")

    # --- Helpers ---

    def _dot(self, lhs, rhs, strict_batch=False):
        if not isinstance(lhs, Value) or not isinstance(rhs, Value):
            raise TypeError("dot expects two matrices")
        lhs, rhs = self._matrix_operand(lhs), self._matrix_operand(rhs)
        if any(v.defining_op and v.defining_op.opcode == "tt.load" and
               v.defining_op.operands[0].defining_op and not isinstance(v.ty, TensorType)
               for v in (lhs, rhs)):
            raise ValueError("Expected whole matrix operands without offsets")
        a, b = tensor(lhs), tensor(rhs)
        if a.elem_type == b.elem_type and a.elem_type in (F16, BF16):
            lhs, rhs = cast(self, lhs, F32), cast(self, rhs, F32)
        elif a.elem_type != F32 or b.elem_type != F32:
            raise TypeError("dot expects two FP32, FP16 or BF16 matrices of matching dtype")
        if strict_batch and (len(a.shape) != 3 or len(b.shape) != 3 or a.shape[0] != b.shape[0]):
            raise ValueError("bmm expects [B,M,K] and [B,K,N] with equal batch sizes")
        if len(a.shape) <= 2 and len(b.shape) <= 2:
            ty = dot_type(lhs.ty, rhs.ty)
            return self.fn.add_op("tt.dot", [lhs, rhs], result_ty=ty, name_hint="dot").result
        if min(len(a.shape), len(b.shape)) < 2 or a.shape[-1] != b.shape[-2]:
            raise ValueError("Batched matmul requires matrix operands with matching K")
        batch = broadcast_shape(a.shape[:-2], b.shape[:-2])
        ty = TensorType(batch + (a.shape[-2], b.shape[-1]), F32)
        return self.fn.add_op("tt.bmm", [lhs, rhs], result_ty=ty, name_hint="bmm").result

    def _matrix_operand(self, value: Value) -> Value:
        # Whole matrix arguments are shorthand for explicit unmasked loads.
        if isinstance(value.ty, TensorType) and isinstance(value.ty.elem_type, PointerType):
            load = self.fn.add_op("tt.load", [value], result_ty=self._deref_type(value.ty), name_hint="load")
            assert load.result is not None
            return load.result
        return value

    @staticmethod
    def _resolve_callee_name(func_node: ast.expr) -> str:
        if isinstance(func_node, ast.Attribute):
            return func_node.attr
        if isinstance(func_node, ast.Name):
            return func_node.id
        raise NotImplementedError(f"Unsupported call target: {ast.dump(func_node)}")

    @staticmethod
    def _is_ptr_like(ty: IRType) -> bool:
        if isinstance(ty, PointerType):
            return True
        if isinstance(ty, TensorType) and isinstance(ty.elem_type, PointerType):
            return True
        return False

    @staticmethod
    def _deref_type(ptr_ty: IRType) -> IRType:
        if isinstance(ptr_ty, PointerType):
            return ptr_ty.elem_type
        if isinstance(ptr_ty, TensorType) and isinstance(ptr_ty.elem_type, PointerType):
            return TensorType(ptr_ty.shape, ptr_ty.elem_type.elem_type)
        raise TypeError(f"Cannot dereference non-pointer type: {ptr_ty.mlir_str()}")

    def _materialize(self, val: Value | int | float, hint_ty: IRType | None = None) -> Value:
        if isinstance(val, Value):
            return val
        if not isinstance(val, (bool, int, float)):
            raise TypeError("Expected a numeric value")
        hint = element(hint_ty) if hint_ty is not None else None
        if isinstance(val, bool):
            scalar_ty = I1
        elif isinstance(val, float):
            scalar_ty = F32
        elif isinstance(hint, ScalarType) and hint.is_float:
            scalar_ty = hint
        elif hint == I64 or not -(2**31) <= val < 2**31:
            if not -(2**63) <= val < 2**63:
                raise ValueError("Integer constant outside int64 range")
            scalar_ty = I64
        else:
            scalar_ty = I32
        op = self.fn.add_op(
            "arith.constant",
            [],
            result_ty=scalar_ty,
            attrs={"value": val},
            name_hint="cst",
        )
        assert op.result is not None
        return op.result

    def _splat(self, scalar: Value, shape: tuple[int, ...]) -> Value:
        assert isinstance(scalar.ty, (ScalarType, PointerType))
        op = self.fn.add_op(
            "tt.splat",
            [scalar],
            result_ty=TensorType(shape, scalar.ty),
            name_hint="splat",
        )
        assert op.result is not None
        return op.result

    def _broadcast_pair(self, lhs: Value, rhs: Value) -> tuple[Value, Value]:
        if isinstance(lhs.ty, TensorType) and not isinstance(rhs.ty, TensorType):
            rhs = self._splat(rhs, lhs.ty.shape)
        elif isinstance(rhs.ty, TensorType) and not isinstance(lhs.ty, TensorType):
            lhs = self._splat(lhs, rhs.ty.shape)
        elif isinstance(lhs.ty, TensorType) and isinstance(rhs.ty, TensorType) and lhs.ty.shape != rhs.ty.shape:
            shape = broadcast_shape(lhs.ty.shape, rhs.ty.shape)
            lhs = broadcast_to(self, lhs, shape)
            rhs = broadcast_to(self, rhs, shape)
        return lhs, rhs

    def _emit_addptr(self, ptr: Value, offset: Value) -> Value:
        if (offset.ty.elem_type if isinstance(offset.ty, TensorType) else offset.ty) not in (I32, I64):
            raise TypeError("Pointer offsets must be integer indices")
        ty = ptr.ty
        if isinstance(offset.ty, TensorType) and isinstance(ptr.ty, PointerType):
            ptr = self._splat(ptr, offset.ty.shape)
            ty = ptr.ty
        elif isinstance(ptr.ty, TensorType) and isinstance(offset.ty, TensorType):
            shape = broadcast_shape(ptr.ty.shape, offset.ty.shape) if ptr.defining_op else offset.ty.shape
            ty = TensorType(shape, ptr.ty.elem_type)
        elif isinstance(ptr.ty, TensorType) and not isinstance(offset.ty, TensorType):
            if not ptr.defining_op:
                ty = ptr.ty.elem_type
            else:
                offset = self._splat(offset, ptr.ty.shape)
        op = self.fn.add_op("tt.addptr", [ptr, offset], result_ty=ty, name_hint="ptr")
        assert op.result is not None
        return op.result


def parse_python_to_raw_ttir(
    fn: Callable[..., Any] | str,
    runtime_params: list[ParamSpec],
    constexprs: dict[str, Any],
) -> ASTFrontendOutput:
    """Parse a JIT function or generated source without executing Python code."""
    raw_src = textwrap.dedent(fn if isinstance(fn, str) else inspect.getsource(fn))
    tree = ast.parse(raw_src)
    func_defs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(func_defs) != 1:
        raise ValueError(f"Expected a single function definition, found {len(func_defs)}")

    name = func_defs[0].name if isinstance(fn, str) else fn.__name__
    visitor = ASTToTTIRVisitor(name, runtime_params, constexprs)
    module = visitor.build_module(func_defs[0])
    return ASTFrontendOutput(
        python_source=raw_src,
        python_ast=tree,
        ast_dump=ast.dump(tree, indent=2),
        raw_ttir_module=module,
    )
