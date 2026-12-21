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

_INT_BINOP_MAP: dict[type[ast.operator], str] = {
    ast.Add: "arith.addi",
    ast.Sub: "arith.subi",
    ast.Mult: "arith.muli",
}

_FLOAT_BINOP_MAP: dict[type[ast.operator], str] = {
    ast.Add: "arith.addf",
    ast.Sub: "arith.subf",
    ast.Mult: "arith.mulf",
    ast.Div: "arith.divf",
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

        for k, v in self.constexprs.items():
            self.env[k] = v

    def build_module(self, func_node: ast.FunctionDef) -> Module:
        for stmt in func_node.body:
            self.visit(stmt)
        if not self.fn.body.ops or self.fn.body.ops[-1].opcode != "tt.return":
            self.fn.add_op("tt.return")
        return Module(function=self.fn)

    # --- Statements ---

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

    def visit_Constant(self, node: ast.Constant) -> int | float:
        if isinstance(node.value, (int, float)):
            return node.value
        raise NotImplementedError(f"Unsupported constant: {node.value!r}")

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

    def visit_Compare(self, node: ast.Compare) -> Value:
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise NotImplementedError("Chained comparisons are not supported")
        lhs = self.visit(node.left)
        rhs = self.visit(node.comparators[0])
        lhs_v = self._materialize(lhs, hint_ty=rhs.ty if isinstance(rhs, Value) else None)
        rhs_v = self._materialize(rhs, hint_ty=lhs_v.ty)
        lhs_v, rhs_v = self._broadcast_pair(lhs_v, rhs_v)

        cmp_cls = type(node.ops[0])
        if cmp_cls not in _CMP_MAP:
            raise NotImplementedError(f"Unsupported comparison: {cmp_cls.__name__}")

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

        if callee == "maximum":
            lhs = pos_args[0] if len(pos_args) >= 1 else kw_args["a"]
            rhs = pos_args[1] if len(pos_args) >= 2 else kw_args["b"]
            lhs_v = self._materialize(lhs, hint_ty=rhs.ty if isinstance(rhs, Value) else None)
            rhs_v = self._materialize(rhs, hint_ty=lhs_v.ty)
            lhs_v, rhs_v = self._broadcast_pair(lhs_v, rhs_v)
            op = self.fn.add_op("arith.maximumf", [lhs_v, rhs_v], result_ty=lhs_v.ty, name_hint="max")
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
                broadcast = self.fn.add_op("tt.broadcast", [rhs], result_ty=lhs.ty)
                assert broadcast.result is not None
                rhs = broadcast.result
            elif len(rhs.ty.shape) == 2 and lhs.ty.shape == rhs.ty.shape[1:]:
                rhs, lhs = self._broadcast_pair(rhs, lhs)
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
