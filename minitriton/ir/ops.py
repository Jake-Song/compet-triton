"""MiniTriton SSA operations and TTIR printer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from minitriton.ir.types import IRType, TensorType


@dataclass
class Value:
    """An SSA value produced by either a Function parameter or an Op."""

    name: str
    ty: IRType
    defining_op: Op | None = None
    attrs: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"Value({self.name}: {self.ty.mlir_str()})"


@dataclass
class Op:
    """An MLIR-style SSA operation belonging to a dialect (e.g., `tt.load`, `arith.addf`)."""

    opcode: str
    operands: list[Value] = field(default_factory=list)
    result: Value | None = None
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def dialect(self) -> str:
        return self.opcode.split(".", 1)[0] if "." in self.opcode else ""

    def format_mlir(self) -> str:
        prefix = f"{self.result.name} = " if self.result is not None else ""
        op = self.opcode

        if op == "arith.constant":
            val = self.attrs["value"]
            ty = self.result.ty  # type: ignore[union-attr]
            if isinstance(ty, TensorType):
                lit = _fmt_scalar_lit(val, ty.elem_type.mlir_str())
                return f"{prefix}arith.constant dense<{lit}> : {ty.mlir_str()}"
            lit = _fmt_scalar_lit(val, ty.mlir_str())
            return f"{prefix}arith.constant {lit} : {ty.mlir_str()}"

        if op == "tt.get_program_id":
            axis = self.attrs.get("axis", "x")
            return f"{prefix}tt.get_program_id {axis} : {self.result.ty.mlir_str()}"  # type: ignore[union-attr]

        if op == "tt.make_range":
            start = self.attrs["start"]
            end = self.attrs["end"]
            return (
                f"{prefix}tt.make_range {{end = {end} : i32, start = {start} : i32}} "
                f": {self.result.ty.mlir_str()}"  # type: ignore[union-attr]
            )

        if op == "tt.splat":
            src = self.operands[0]
            return f"{prefix}tt.splat {src.name} : {src.ty.mlir_str()} -> {self.result.ty.mlir_str()}"  # type: ignore[union-attr]

        if op == "tt.addptr":
            ptr, off = self.operands
            return f"{prefix}tt.addptr {ptr.name}, {off.name} : {ptr.ty.mlir_str()}, {off.ty.mlir_str()}"

        if op in ("tt.dot", "tt.broadcast"):
            assert self.result is not None
            names = ", ".join(v.name for v in self.operands)
            types = ", ".join(v.ty.mlir_str() for v in self.operands)
            return f"{prefix}{op} {names} : {types} -> {self.result.ty.mlir_str()}"

        if op == "tt.load":
            ptr = self.operands[0]
            parts = [ptr.name]
            if len(self.operands) >= 2:
                parts.append(self.operands[1].name)  # mask
            if len(self.operands) >= 3:
                parts.append(self.operands[2].name)  # other
            return f"{prefix}tt.load {', '.join(parts)} : {ptr.ty.mlir_str()}"

        if op == "tt.store":
            ptr, val = self.operands[0], self.operands[1]
            parts = [ptr.name, val.name]
            if len(self.operands) >= 3:
                parts.append(self.operands[2].name)  # mask
            return f"tt.store {', '.join(parts)} : {ptr.ty.mlir_str()}"

        if op == "arith.cmpi":
            pred = self.attrs["predicate"]
            lhs, rhs = self.operands
            return f"{prefix}arith.cmpi {pred}, {lhs.name}, {rhs.name} : {lhs.ty.mlir_str()}"

        if op in (
            "arith.addi",
            "arith.subi",
            "arith.muli",
            "arith.shli",
            "arith.addf",
            "arith.subf",
            "arith.mulf",
            "arith.divf",
            "arith.maximumf",
        ):
            lhs, rhs = self.operands
            return f"{prefix}{op} {lhs.name}, {rhs.name} : {lhs.ty.mlir_str()}"

        if op == "arith.fma":
            a, b, c = self.operands
            return f"{prefix}arith.fma {a.name}, {b.name}, {c.name} : {a.ty.mlir_str()}"

        if op == "tt.return":
            return "tt.return"

        # Generic fallback
        ops_s = ", ".join(v.name for v in self.operands)
        attr_s = f" {self.attrs}" if self.attrs else ""
        ty_s = f" : {self.result.ty.mlir_str()}" if self.result is not None else ""
        return f"{prefix}{op} {ops_s}{attr_s}{ty_s}".rstrip()


def _fmt_scalar_lit(val: Any, ty_name: str) -> str:
    if ty_name in ("f16", "bf16", "f32", "f64"):
        return f"{float(val):.6e}"
    if ty_name == "i1":
        return "true" if val else "false"
    return str(int(val))


@dataclass
class Block:
    """Single basic block holding a sequence of SSA ops."""

    ops: list[Op] = field(default_factory=list)

    def append(self, op: Op) -> Op:
        self.ops.append(op)
        return op


@dataclass
class Function:
    """A MiniTriton kernel function (`tt.func public @name(...)`)."""

    name: str
    params: list[Value] = field(default_factory=list)
    body: Block = field(default_factory=Block)
    attrs: dict[str, Any] = field(default_factory=dict)
    _ssa_counter: int = 0

    def next_ssa_name(self, hint: str = "") -> str:
        idx = self._ssa_counter
        self._ssa_counter += 1
        if hint:
            return f"%{hint}_{idx}"
        return f"%{idx}"

    def add_op(
        self,
        opcode: str,
        operands: list[Value] | None = None,
        result_ty: IRType | None = None,
        attrs: dict[str, Any] | None = None,
        name_hint: str = "",
    ) -> Op:
        op = Op(opcode=opcode, operands=list(operands or []), attrs=dict(attrs or {}))
        if result_ty is not None:
            val = Value(name=self.next_ssa_name(name_hint), ty=result_ty, defining_op=op)
            op.result = val
        self.body.append(op)
        return op

    def format_mlir(self) -> str:
        param_strs = []
        for p in self.params:
            attr_parts = []
            for k, v in p.attrs.items():
                attr_parts.append(f"{k} = {v} : i32")
            attr_s = f" {{{', '.join(attr_parts)}}}" if attr_parts else ""
            param_strs.append(f"{p.name}: {p.ty.mlir_str()}{attr_s}")
        header = f"  tt.func public @{self.name}({', '.join(param_strs)}) {{"
        lines = [header]
        for op in self.body.ops:
            lines.append(f"    {op.format_mlir()}")
        lines.append("  }")
        return "\n".join(lines)


@dataclass
class Module:
    """Top-level MLIR module containing the kernel Function and module attributes."""

    function: Function
    attrs: dict[str, Any] = field(default_factory=dict)

    def dump(self) -> str:
        if self.attrs:
            attr_parts = []
            for k, v in self.attrs.items():
                if isinstance(v, str):
                    attr_parts.append(f'{k} = "{v}"')
                else:
                    attr_parts.append(f'"{k}" = {v} : i32')
            mod_header = f"module attributes {{{', '.join(attr_parts)}}} {{"
        else:
            mod_header = "module {"

        lines = [mod_header, self.function.format_mlir(), "}"]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.dump()
