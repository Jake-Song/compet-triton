"""Multi-dialect SSA IR (TTIR & TTGIR) modeled after Triton's MLIR representation.

Notice how TTIR and TTGIR share the exact same Module/Function/Block/Op structure:
- In TTIR: ops belong to `tt.*` and `arith.*` dialects, and `TensorType.layout` is None.
- In TTGIR: the same `tt.*` / `arith.*` ops gain `#ttg.blocked<...>` layout attributes
  on their `TensorType`, and GPU-specific ops (such as `ttg.convert_layout`) may be
  inserted alongside them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from minitriton.ir.types import BlockedLayout, IRType, TensorType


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

    def format_mlir(self, layout_aliases: dict[BlockedLayout, str]) -> str:
        def fmt_ty(ty: IRType) -> str:
            if isinstance(ty, TensorType):
                return ty.mlir_str(layout_aliases)
            return ty.mlir_str()

        prefix = f"{self.result.name} = " if self.result is not None else ""
        op = self.opcode

        if op == "arith.constant":
            val = self.attrs["value"]
            ty = self.result.ty  # type: ignore[union-attr]
            if isinstance(ty, TensorType):
                lit = _fmt_scalar_lit(val, ty.elem_type.mlir_str())
                return f"{prefix}arith.constant dense<{lit}> : {fmt_ty(ty)}"
            lit = _fmt_scalar_lit(val, ty.mlir_str())
            return f"{prefix}arith.constant {lit} : {fmt_ty(ty)}"

        if op == "tt.get_program_id":
            axis = self.attrs.get("axis", "x")
            return f"{prefix}tt.get_program_id {axis} : {fmt_ty(self.result.ty)}"  # type: ignore[union-attr]

        if op == "tt.make_range":
            start = self.attrs["start"]
            end = self.attrs["end"]
            return (
                f"{prefix}tt.make_range {{end = {end} : i32, start = {start} : i32}} "
                f": {fmt_ty(self.result.ty)}"  # type: ignore[union-attr]
            )

        if op == "tt.splat":
            src = self.operands[0]
            return f"{prefix}tt.splat {src.name} : {fmt_ty(src.ty)} -> {fmt_ty(self.result.ty)}"  # type: ignore[union-attr]

        if op == "tt.addptr":
            ptr, off = self.operands
            return f"{prefix}tt.addptr {ptr.name}, {off.name} : {fmt_ty(ptr.ty)}, {fmt_ty(off.ty)}"

        if op == "tt.load":
            ptr = self.operands[0]
            parts = [ptr.name]
            if len(self.operands) >= 2:
                parts.append(self.operands[1].name)  # mask
            if len(self.operands) >= 3:
                parts.append(self.operands[2].name)  # other
            return f"{prefix}tt.load {', '.join(parts)} : {fmt_ty(ptr.ty)}"

        if op == "tt.store":
            ptr, val = self.operands[0], self.operands[1]
            parts = [ptr.name, val.name]
            if len(self.operands) >= 3:
                parts.append(self.operands[2].name)  # mask
            return f"tt.store {', '.join(parts)} : {fmt_ty(ptr.ty)}"

        if op == "ttg.convert_layout":
            src = self.operands[0]
            return (
                f"{prefix}ttg.convert_layout {src.name} "
                f": {fmt_ty(src.ty)} -> {fmt_ty(self.result.ty)}"  # type: ignore[union-attr]
            )

        if op == "arith.cmpi":
            pred = self.attrs["predicate"]
            lhs, rhs = self.operands
            return f"{prefix}arith.cmpi {pred}, {lhs.name}, {rhs.name} : {fmt_ty(lhs.ty)}"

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
            return f"{prefix}{op} {lhs.name}, {rhs.name} : {fmt_ty(lhs.ty)}"

        if op == "arith.fma":
            a, b, c = self.operands
            return f"{prefix}arith.fma {a.name}, {b.name}, {c.name} : {fmt_ty(a.ty)}"

        if op == "tt.return":
            return "tt.return"

        # Generic fallback
        ops_s = ", ".join(v.name for v in self.operands)
        attr_s = f" {self.attrs}" if self.attrs else ""
        ty_s = f" : {fmt_ty(self.result.ty)}" if self.result is not None else ""
        return f"{prefix}{op} {ops_s}{attr_s}{ty_s}".rstrip()


def _fmt_scalar_lit(val: Any, ty_name: str) -> str:
    if ty_name in ("f16", "f32", "f64"):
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
    """A Triton kernel function (`tt.func public @name(...)`)."""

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

    def collect_layouts(self) -> list[BlockedLayout]:
        layouts: list[BlockedLayout] = []
        seen: set[BlockedLayout] = set()

        def visit_ty(ty: IRType) -> None:
            if isinstance(ty, TensorType) and ty.layout is not None and ty.layout not in seen:
                seen.add(ty.layout)
                layouts.append(ty.layout)

        for p in self.params:
            visit_ty(p.ty)
        for op in self.body.ops:
            for v in op.operands:
                visit_ty(v.ty)
            if op.result is not None:
                visit_ty(op.result.ty)
        return layouts

    def format_mlir(self, layout_aliases: dict[BlockedLayout, str]) -> str:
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
            lines.append(f"    {op.format_mlir(layout_aliases)}")
        lines.append("  }")
        return "\n".join(lines)


@dataclass
class Module:
    """Top-level MLIR module containing the kernel Function and module attributes."""

    function: Function
    attrs: dict[str, Any] = field(default_factory=dict)

    def dump(self) -> str:
        layouts = self.function.collect_layouts()
        aliases: dict[BlockedLayout, str] = {}
        header_lines: list[str] = []
        for idx, lay in enumerate(layouts):
            alias = "#blocked" if idx == 0 else f"#blocked{idx}"
            aliases[lay] = alias
            header_lines.append(f"{alias} = {lay.mlir_attr_str()}")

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

        lines = [*header_lines, mod_header, self.function.format_mlir(aliases), "}"]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.dump()
