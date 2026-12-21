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
from typing import Any, Callable

from minitriton.ir.elementwise import CMPF, REDUCTIONS, UNARY
from minitriton.ir.ops import Function, Module, Value
from minitriton.ir.types import (
    F32,
    I1,
    I32,
    IRType,
    PointerType,
    ScalarType,
    TensorType,
    dot_type,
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
        if not all(isinstance(v, (bool, int)) for v in vals):
            raise NotImplementedError("Boolean operators require compile-time scalar conditions")
        return all(vals) if isinstance(node.op, ast.And) else any(vals)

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
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            raise NotImplementedError("Only simple single-target assignments are supported")
        target_name = node.targets[0].id
        val = self.visit(node.value)
        self.env[target_name] = val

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
        if isinstance(node.value, (bool, int, float)):
            return node.value
        raise NotImplementedError(f"Unsupported constant: {node.value!r}")

    def visit_UnaryOp(self, node: ast.UnaryOp):
        x = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return -x if isinstance(x, (float, int)) else self._elementwise("neg", x)
        if isinstance(node.op, ast.UAdd):
            return +x if isinstance(x, (float, int)) else x
        if isinstance(node.op, ast.Not) and isinstance(x, (bool, int)):
            return not x
        raise NotImplementedError(f"Unsupported unary operator: {type(node.op).__name__}")

    def _elementwise(self, name: str, x: Value, axis: int = -1, eps: float = 1e-5, keepdims: bool = False) -> Value:
        if not isinstance(x, Value) or not isinstance(x.ty, TensorType) or x.ty.elem_type != F32:
            raise TypeError(f"{name} expects a loaded FP32 tensor")
        ty = x.ty

        def emit(opcode, *args, result_ty=ty):
            operands = [v if isinstance(v, Value) else self._splat(self._materialize(v, F32), ty.shape)
                        for v in args]
            return self.fn.add_op(opcode, operands, result_ty=result_ty).result

        if name in UNARY:
            return emit(UNARY[name], x)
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
        if type(axis) is not int or axis not in (-1, len(ty.shape) - 1):
            raise ValueError("Only last-axis reductions are supported")
        if name == "softmax":
            weight = emit("math.exp", emit("arith.subf", x, emit("tt.reduce_max", x)))
            return emit("arith.divf", weight, emit("tt.reduce_sum", weight))
        if name == "rmsnorm":
            sq_mean = emit("tt.reduce_mean", emit("arith.mulf", x, x))
            return emit("arith.mulf", x, emit("math.rsqrt", emit("arith.addf", sq_mean, float(eps))))
        if name == "layernorm":
            centered = emit("arith.subf", x, emit("tt.reduce_mean", x))
            var = emit("tt.reduce_mean", emit("arith.mulf", centered, centered))
            return emit("arith.mulf", centered, emit("math.rsqrt", emit("arith.addf", var, float(eps))))
        res_ty = TensorType((*ty.shape[:-1], 1), F32) if keepdims else ty
        return emit(f"tt.reduce_{name}", x, result_ty=res_ty)

    def visit_BinOp(self, node: ast.BinOp) -> Value | int | float:
        lhs = self.visit(node.left)
        rhs = self.visit(node.right)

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
        elem_ty = lhs_v.ty.elem_type if isinstance(lhs_v.ty, TensorType) else lhs_v.ty
        assert isinstance(elem_ty, ScalarType)

        op_table = _FLOAT_BINOP_MAP if elem_ty.is_float else _INT_BINOP_MAP
        op_cls = type(node.op)
        if op_cls not in op_table:
            raise NotImplementedError(f"Unsupported binary op {op_cls.__name__} for {elem_ty.mlir_str()}")

        op = self.fn.add_op(op_table[op_cls], [lhs_v, rhs_v], result_ty=lhs_v.ty)
        assert op.result is not None
        return op.result

    def visit_Compare(self, node: ast.Compare) -> Value | bool:
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise NotImplementedError("Chained comparisons are not supported")
        lhs = self.visit(node.left)
        rhs = self.visit(node.comparators[0])
        cmp_cls = type(node.ops[0])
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
        lhs_v, rhs_v = self._broadcast_pair(lhs_v, rhs_v)

        elem_ty = lhs_v.ty.elem_type if isinstance(lhs_v.ty, TensorType) else lhs_v.ty
        if isinstance(elem_ty, ScalarType) and elem_ty.is_float:
            op = self.fn.add_op(
                CMPF[_CMPF_MAP[cmp_cls]],
                [lhs_v, rhs_v],
                result_ty=lhs_v.ty,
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

        if callee in ("zeros", "full", "load_tile", "store_tile"):
            if callee == "full":
                if len(pos_args) + len(kw_args) != 2:
                    raise TypeError("full expects (shape, value)")
                shape = pos_args[0] if len(pos_args) >= 1 else kw_args["shape"]
                fill_val = pos_args[1] if len(pos_args) >= 2 else kw_args["value"]
                if (not isinstance(shape, tuple) or len(shape) not in (1, 2)
                        or any(type(d) is not int or d <= 0 for d in shape)):
                    raise ValueError("Expected a positive static tile shape")
                if not isinstance(fill_val, (int, float)):
                    raise TypeError("full value must be a numeric constant")
                ty = TensorType(shape, F32)
                return self.fn.add_op("tt.full", result_ty=ty, attrs={"value": float(fill_val)}, name_hint="full").result
            if callee == "load_tile":
                other = kw_args.pop("other", 0.0)
                if len(pos_args) == 4:
                    other = pos_args[3]
                    pos_args = pos_args[:3]
                if not isinstance(other, (int, float)):
                    raise TypeError("load_tile other must be a numeric constant")
            else:
                other = 0.0
            fields = {"zeros": ("shape",), "load_tile": ("pointer", "offsets", "shape"),
                      "store_tile": ("pointer", "offsets", "value")}[callee]
            if (len(pos_args) + len(kw_args) != len(fields) or
                    set(kw_args) != set(fields[len(pos_args):])):
                raise TypeError(f"{callee} expects {fields}")
            args = dict(zip(fields, pos_args)) | kw_args
            if "shape" in args:
                shape = args["shape"]
                if (not isinstance(shape, tuple) or len(shape) not in (1, 2)
                        or any(type(d) is not int or d <= 0 for d in shape)):
                    raise ValueError("Expected a positive static tile shape")
                ty = TensorType(shape, F32)
                if callee == "zeros":
                    return self.fn.add_op("tt.zeros", result_ty=ty, name_hint="acc").result
            ptr, offsets = args["pointer"], args["offsets"]
            if (not isinstance(ptr, Value) or not isinstance(ptr.ty, TensorType)
                    or ptr.ty.elem_type != PointerType(F32) or not isinstance(offsets, tuple)
                    or len(offsets) != len(ptr.ty.shape)):
                raise ValueError("Tile offsets must match the FP32 buffer rank")
            indices = [self._materialize(i) for i in offsets]
            if any(v.ty != I32 for v in indices):
                raise TypeError("Expected integer tile offsets")
            if callee == "load_tile":
                if len(ty.shape) != len(indices):
                    raise ValueError("Tile shape must match the buffer rank")
                attrs = {"other": float(other)} if other != 0.0 else {}
                return self.fn.add_op("tt.load_tile", [ptr, *indices], result_ty=ty, attrs=attrs, name_hint="tile").result
            self.fn.add_op("tt.store_tile", [ptr, *indices, args["value"]])
            return None

        if callee in ("trans", "transpose"):
            if len(pos_args) + len(kw_args) != 1:
                raise TypeError(f"{callee} expects a single 2D matrix operand")
            x = pos_args[0] if pos_args else kw_args["x"]
            if not isinstance(x, Value):
                raise TypeError(f"{callee} expects a 2D tensor")
            x = self._matrix_operand(x)
            if not isinstance(x.ty, TensorType) or len(x.ty.shape) != 2 or x.ty.elem_type != F32:
                raise TypeError(f"{callee} expects a 2D FP32 tensor")
            m, n = x.ty.shape
            return self.fn.add_op("tt.trans", [x], result_ty=TensorType((n, m), F32), name_hint="trans").result

        if callee == "where":
            if len(pos_args) + len(kw_args) != 3:
                raise TypeError("where expects (condition, x, y)")
            cond = pos_args[0] if len(pos_args) >= 1 else kw_args["condition"]
            lhs = pos_args[1] if len(pos_args) >= 2 else kw_args["x"]
            rhs = pos_args[2] if len(pos_args) >= 3 else kw_args["y"]
            if not isinstance(cond, Value) or not isinstance(cond.ty, TensorType):
                raise TypeError("where condition must be a tensor")
            hint = TensorType(cond.ty.shape, F32)
            lhs_v = self._materialize(lhs, hint_ty=hint)
            rhs_v = self._materialize(rhs, hint_ty=lhs_v.ty)
            lhs_v, rhs_v = self._broadcast_pair(lhs_v, rhs_v)
            if not isinstance(lhs_v.ty, TensorType):
                lhs_v = self._splat(lhs_v, cond.ty.shape)
                rhs_v = self._splat(rhs_v, cond.ty.shape)
            elif cond.ty.shape != lhs_v.ty.shape:
                cond, lhs_v = self._broadcast_pair(cond, lhs_v)
                lhs_v, rhs_v = self._broadcast_pair(lhs_v, rhs_v)
            return self.fn.add_op("arith.select", [cond, lhs_v, rhs_v], result_ty=lhs_v.ty, name_hint="sel").result

        if callee == "clamp":
            if len(pos_args) + len(kw_args) != 3:
                raise TypeError("clamp expects (x, min_val, max_val)")
            x = pos_args[0] if len(pos_args) >= 1 else kw_args["x"]
            lo = pos_args[1] if len(pos_args) >= 2 else kw_args["min_val"]
            hi = pos_args[2] if len(pos_args) >= 3 else kw_args["max_val"]
            x_v = self._materialize(x)
            lo_v = self._materialize(lo, hint_ty=x_v.ty)
            x_v, lo_v = self._broadcast_pair(x_v, lo_v)
            clamped_lo = self.fn.add_op("arith.maximumf", [x_v, lo_v], result_ty=x_v.ty, name_hint="max").result
            hi_v = self._materialize(hi, hint_ty=clamped_lo.ty)
            clamped_lo, hi_v = self._broadcast_pair(clamped_lo, hi_v)
            return self.fn.add_op("arith.minimumf", [clamped_lo, hi_v], result_ty=clamped_lo.ty, name_hint="min").result

        if callee == "fma":
            if len(pos_args) + len(kw_args) != 3:
                raise TypeError("fma expects (a, b, c)")
            a = pos_args[0] if len(pos_args) >= 1 else kw_args["a"]
            b = pos_args[1] if len(pos_args) >= 2 else kw_args["b"]
            c = pos_args[2] if len(pos_args) >= 3 else kw_args["c"]
            hint = next((v.ty for v in (a, b, c) if isinstance(v, Value)), F32)
            a_v = self._materialize(a, hint_ty=hint)
            b_v = self._materialize(b, hint_ty=a_v.ty)
            a_v, b_v = self._broadcast_pair(a_v, b_v)
            c_v = self._materialize(c, hint_ty=a_v.ty)
            a_v, c_v = self._broadcast_pair(a_v, c_v)
            b_v, c_v = self._broadcast_pair(b_v, c_v)
            return self.fn.add_op("arith.fma", [a_v, b_v, c_v], result_ty=a_v.ty, name_hint="fma").result

        if callee in ("rmsnorm", "layernorm"):
            if len(pos_args) > 3 or set(kw_args) - {"x", "eps", "axis"}:
                raise TypeError(f"Invalid {callee} operands")
            x = pos_args[0] if len(pos_args) >= 1 else kw_args["x"]
            eps = pos_args[1] if len(pos_args) >= 2 else kw_args.get("eps", 1e-5)
            axis = pos_args[2] if len(pos_args) >= 3 else kw_args.get("axis", -1)
            return self._elementwise(callee, x, axis=axis, eps=eps)

        if callee in UNARY or callee in ("silu", "relu", "gelu", "softmax", *REDUCTIONS):
            is_reduce = callee in REDUCTIONS
            reduction = is_reduce or callee == "softmax"
            allowed = {"x", "axis", "keepdims"} if is_reduce else ({"x", "axis"} if reduction else {"x"})
            max_pos = 3 if is_reduce else (2 if reduction else 1)
            if (len(pos_args) > max_pos or set(kw_args) - allowed or
                    (pos_args and "x" in kw_args) or (len(pos_args) >= 2 and "axis" in kw_args) or
                    (len(pos_args) >= 3 and "keepdims" in kw_args)):
                raise TypeError(f"Invalid {callee} operands")
            x = pos_args[0] if pos_args else kw_args.get("x")
            axis = pos_args[1] if len(pos_args) >= 2 else kw_args.get("axis", -1)
            keepdims = bool(pos_args[2] if len(pos_args) >= 3 else kw_args.get("keepdims", False))
            return self._elementwise(callee, x, axis, keepdims=keepdims)

        if callee == "dot":
            if len(pos_args) + len(kw_args) != 2 or any(kw.arg is None for kw in node.keywords):
                raise TypeError("dot expects exactly two operands (a, b)")
            a = pos_args[0] if pos_args else kw_args.get("a")
            b = pos_args[1] if len(pos_args) == 2 else kw_args.get("b")
            if not isinstance(a, Value) or not isinstance(b, Value):
                raise TypeError("dot expects two matrix operands (a, b)")
            lhs, rhs = self._matrix_operand(a), self._matrix_operand(b)
            ty = dot_type(lhs.ty, rhs.ty)
            return self.fn.add_op("tt.dot", [lhs, rhs], result_ty=ty, name_hint="dot").result

        if callee == "program_id":
            axis_val = pos_args[0] if pos_args else kw_args.get("axis", 0)
            if not isinstance(axis_val, int) or axis_val not in (0, 1, 2):
                raise ValueError(f"program_id axis must be 0, 1, or 2, got {axis_val!r}")
            axis_name = ("x", "y", "z")[axis_val]
            op = self.fn.add_op(
                "tt.get_program_id",
                [],
                result_ty=I32,
                attrs={"axis": axis_name},
                name_hint="pid",
            )
            assert op.result is not None
            return op.result

        if callee == "arange":
            start = pos_args[0] if len(pos_args) >= 1 else kw_args["start"]
            end = pos_args[1] if len(pos_args) >= 2 else kw_args["end"]
            if not isinstance(start, int) or not isinstance(end, int):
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

        if callee == "load":
            ptr = pos_args[0] if len(pos_args) >= 1 else kw_args["pointer"]
            mask = pos_args[1] if len(pos_args) >= 2 else kw_args.get("mask")
            other = pos_args[2] if len(pos_args) >= 3 else kw_args.get("other")
            assert isinstance(ptr, Value)
            res_ty = self._deref_type(ptr.ty)
            operands = [ptr]
            if mask is not None:
                assert isinstance(mask, Value)
                operands.append(mask)
                if other is not None:
                    other_v = self._materialize(other, hint_ty=res_ty)
                    if isinstance(res_ty, TensorType) and not isinstance(other_v.ty, TensorType):
                        other_v = self._splat(other_v, res_ty.shape)
                    operands.append(other_v)
            op = self.fn.add_op("tt.load", operands, result_ty=res_ty, name_hint="load")
            assert op.result is not None
            return op.result

        if callee == "store":
            ptr = pos_args[0] if len(pos_args) >= 1 else kw_args["pointer"]
            val = pos_args[1] if len(pos_args) >= 2 else kw_args["value"]
            mask = pos_args[2] if len(pos_args) >= 3 else kw_args.get("mask")
            assert isinstance(ptr, Value)
            expected_ty = self._deref_type(ptr.ty)
            val_v = self._materialize(val, hint_ty=expected_ty)
            if isinstance(expected_ty, TensorType) and not isinstance(val_v.ty, TensorType):
                val_v = self._splat(val_v, expected_ty.shape)
            operands = [ptr, val_v]
            if mask is not None:
                assert isinstance(mask, Value)
                operands.append(mask)
            self.fn.add_op("tt.store", operands, result_ty=None)
            return None

        if callee in ("maximum", "minimum", "pow"):
            if len(pos_args) + len(kw_args) != 2:
                raise TypeError(f"{callee} expects two operands")
            lhs = pos_args[0] if len(pos_args) >= 1 else kw_args["a"]
            rhs = pos_args[1] if len(pos_args) >= 2 else kw_args["b"]
            lhs_v = self._materialize(lhs, hint_ty=rhs.ty if isinstance(rhs, Value) else None)
            rhs_v = self._materialize(rhs, hint_ty=lhs_v.ty)
            lhs_v, rhs_v = self._broadcast_pair(lhs_v, rhs_v)
            opcode = {"maximum": "arith.maximumf", "minimum": "arith.minimumf", "pow": "math.powf"}[callee]
            op = self.fn.add_op(opcode, [lhs_v, rhs_v], result_ty=lhs_v.ty, name_hint=callee[:3])
            assert op.result is not None
            return op.result

        raise NotImplementedError(f"Unsupported DSL call: {callee}")

    def generic_visit(self, node: ast.AST) -> Any:
        raise NotImplementedError(f"Unsupported Python AST node: {type(node).__name__}")

    # --- Helpers ---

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
        scalar_ty: ScalarType
        if isinstance(val, float):
            scalar_ty = F32
        elif isinstance(hint_ty, ScalarType) and hint_ty.is_float:
            scalar_ty = hint_ty
        elif isinstance(hint_ty, TensorType) and isinstance(hint_ty.elem_type, ScalarType) and hint_ty.elem_type.is_float:
            scalar_ty = hint_ty.elem_type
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
            if len(lhs.ty.shape) == 2 and rhs.ty.shape == lhs.ty.shape[1:]:
                broadcast = self.fn.add_op("tt.broadcast", [rhs], result_ty=TensorType(lhs.ty.shape, rhs.ty.elem_type))
                assert broadcast.result is not None
                rhs = broadcast.result
            elif len(rhs.ty.shape) == 2 and lhs.ty.shape == rhs.ty.shape[1:]:
                rhs, lhs = self._broadcast_pair(rhs, lhs)
            elif len(lhs.ty.shape) == 2 and len(rhs.ty.shape) == 2:
                out_shape = (max(lhs.ty.shape[0], rhs.ty.shape[0]), max(lhs.ty.shape[1], rhs.ty.shape[1]))
                for d in (0, 1):
                    if lhs.ty.shape[d] not in (1, out_shape[d]) or rhs.ty.shape[d] not in (1, out_shape[d]):
                        raise ValueError(f"Incompatible tensor shapes {lhs.ty.shape} and {rhs.ty.shape}")
                if lhs.ty.shape != out_shape:
                    lhs = self.fn.add_op("tt.broadcast", [lhs], result_ty=TensorType(out_shape, lhs.ty.elem_type)).result
                if rhs.ty.shape != out_shape:
                    rhs = self.fn.add_op("tt.broadcast", [rhs], result_ty=TensorType(out_shape, rhs.ty.elem_type)).result
            else:
                raise ValueError(f"Incompatible tensor shapes {lhs.ty.shape} and {rhs.ty.shape}")
        return lhs, rhs

    def _emit_addptr(self, ptr: Value, offset: Value) -> Value:
        if isinstance(offset.ty, TensorType) and isinstance(ptr.ty, PointerType):
            ptr = self._splat(ptr, offset.ty.shape)
        elif isinstance(ptr.ty, TensorType) and not isinstance(offset.ty, TensorType):
            offset = self._splat(offset, ptr.ty.shape)
        op = self.fn.add_op("tt.addptr", [ptr, offset], result_ty=ptr.ty, name_hint="ptr")
        assert op.result is not None
        return op.result


def parse_python_to_raw_ttir(
    fn: Callable[..., Any],
    runtime_params: list[ParamSpec],
    constexprs: dict[str, Any],
) -> ASTFrontendOutput:
    """Layer 1 entry point: Python function -> Python AST -> Raw TTIR Module."""
    raw_src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(raw_src)
    func_defs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(func_defs) != 1:
        raise ValueError(f"Expected a single function definition, found {len(func_defs)}")

    visitor = ASTToTTIRVisitor(fn.__name__, runtime_params, constexprs)
    module = visitor.build_module(func_defs[0])
    return ASTFrontendOutput(
        python_source=raw_src,
        python_ast=tree,
        ast_dump=ast.dump(tree, indent=2),
        raw_ttir_module=module,
    )
