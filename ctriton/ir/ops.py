"""CompetIR SSA graph data structures: Value, Op, Block, Region, Function, Module."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

from ctriton.ir.types import IRType


class Value:
    """An SSA value produced either by an Op or as a Block argument."""

    __slots__ = ("name", "type", "defining_op", "block_arg_owner", "block_arg_index", "uses", "meta")

    def __init__(
        self,
        name: str,
        type: IRType,
        defining_op: Op | None = None,
        block_arg_owner: Block | None = None,
        block_arg_index: int = -1,
    ) -> None:
        self.name = name
        self.type = type
        self.defining_op = defining_op
        self.block_arg_owner = block_arg_owner
        self.block_arg_index = block_arg_index
        self.uses: list[Op] = []
        self.meta: dict[str, Any] = {}

    def replace_all_uses_with(self, new_val: Value) -> None:
        if new_val is self:
            return
        for user in list(self.uses):
            user.replace_operand(self, new_val)

    def __repr__(self) -> str:
        return f"Value({self.name}: {self.type})"


class Op:
    """An SSA operation with operands, results, attributes, and optional nested regions."""

    def __init__(
        self,
        opcode: str,
        operands: list[Value] | None = None,
        result_types: list[IRType] | None = None,
        result_names: list[str] | None = None,
        attrs: dict[str, Any] | None = None,
        regions: list[Region] | None = None,
    ) -> None:
        self.opcode: str = opcode
        self.operands: list[Value] = []
        self.results: list[Value] = []
        self.attrs: dict[str, Any] = dict(attrs) if attrs else {}
        self.regions: list[Region] = list(regions) if regions else []
        self.parent_block: Block | None = None

        for opnd in (operands or []):
            self.add_operand(opnd)

        rtypes = result_types or []
        rnames = result_names or [f"%v{i}" for i in range(len(rtypes))]
        for rname, rty in zip(rnames, rtypes):
            self.results.append(Value(name=rname, type=rty, defining_op=self))

        for reg in self.regions:
            reg.parent_op = self

    @property
    def result(self) -> Value:
        assert len(self.results) == 1, f"Expected 1 result for {self.opcode}, got {len(self.results)}"
        return self.results[0]

    def add_operand(self, val: Value) -> None:
        self.operands.append(val)
        if self not in val.uses:
            val.uses.append(self)

    def replace_operand(self, old: Value, new: Value) -> None:
        changed = False
        for i, opnd in enumerate(self.operands):
            if opnd is old:
                self.operands[i] = new
                changed = True
        if changed:
            if self in old.uses and old not in self.operands:
                old.uses.remove(self)
            if self not in new.uses:
                new.uses.append(self)

    def erase(self) -> None:
        for res in self.results:
            if res.uses:
                raise RuntimeError(f"Cannot erase op {self.opcode} ({res.name}): still has {len(res.uses)} uses")
        for opnd in self.operands:
            if self in opnd.uses:
                opnd.uses.remove(self)
        self.operands.clear()
        if self.parent_block is not None:
            self.parent_block.ops.remove(self)
            self.parent_block = None

    def dump(self, indent: int = 0) -> str:
        pad = "  " * indent
        res_part = ""
        if self.results:
            res_part = ", ".join(r.name for r in self.results) + " = "
        opnd_part = ", ".join(o.name for o in self.operands)
        attr_part = ""
        if self.attrs:
            items = ", ".join(f"{k}={v!r}" for k, v in self.attrs.items())
            attr_part = f" {{{items}}}"
        ty_part = ""
        if self.results:
            ty_part = " : " + ", ".join(str(r.type) for r in self.results)
        line = f"{pad}{res_part}{self.opcode}({opnd_part}){attr_part}{ty_part}"
        if not self.regions:
            return line
        parts = [line + " {"]
        for idx, reg in enumerate(self.regions):
            if idx > 0:
                parts.append(f"{pad}}} else {{")
            parts.append(reg.dump(indent + 1))
        parts.append(f"{pad}}}")
        return "\n".join(parts)

    def __repr__(self) -> str:
        return self.dump(0).splitlines()[0]


class Block:
    """A basic block holding block arguments and a sequential list of Ops."""

    def __init__(self, args: list[Value] | None = None) -> None:
        self.args: list[Value] = []
        self.ops: list[Op] = []
        self.parent_region: Region | None = None
        for idx, arg in enumerate(args or []):
            arg.block_arg_owner = self
            arg.block_arg_index = idx
            self.args.append(arg)

    def add_arg(self, name: str, ty: IRType) -> Value:
        v = Value(name=name, type=ty, block_arg_owner=self, block_arg_index=len(self.args))
        self.args.append(v)
        return v

    def append(self, op: Op) -> Op:
        op.parent_block = self
        self.ops.append(op)
        return op

    def insert_before(self, anchor: Op, op: Op) -> Op:
        idx = self.ops.index(anchor)
        op.parent_block = self
        self.ops.insert(idx, op)
        return op

    def insert_after(self, anchor: Op, op: Op) -> Op:
        idx = self.ops.index(anchor) + 1
        op.parent_block = self
        self.ops.insert(idx, op)
        return op

    def walk_ops(self) -> Iterator[Op]:
        for op in list(self.ops):
            yield op
            for reg in op.regions:
                yield from reg.walk_ops()

    def dump(self, indent: int = 0) -> str:
        pad = "  " * indent
        lines: list[str] = []
        if self.args:
            arg_str = ", ".join(f"{a.name}: {a.type}" for a in self.args)
            lines.append(f"{pad}^bb({arg_str}):")
        for op in self.ops:
            lines.append(op.dump(indent))
        return "\n".join(lines)


class Region:
    """A region containing blocks (structured control flow uses single-block regions)."""

    def __init__(self, blocks: list[Block] | None = None) -> None:
        self.blocks: list[Block] = []
        self.parent_op: Op | None = None
        for b in (blocks or []):
            self.add_block(b)

    def add_block(self, block: Block) -> Block:
        block.parent_region = self
        self.blocks.append(block)
        return block

    @property
    def entry(self) -> Block:
        return self.blocks[0]

    def walk_ops(self) -> Iterator[Op]:
        for b in self.blocks:
            yield from b.walk_ops()

    def dump(self, indent: int = 0) -> str:
        return "\n".join(b.dump(indent) for b in self.blocks)


@dataclass
class Function:
    """A GPU kernel function parsed from tt.func."""

    name: str
    params: list[Value] = field(default_factory=list)
    param_attrs: list[dict[str, Any]] = field(default_factory=list)
    body: Block = field(default_factory=Block)
    attrs: dict[str, Any] = field(default_factory=dict)
    _ssa_counter: int = field(default=0, repr=False)

    def fresh_name(self, prefix: str = "%t") -> str:
        self._ssa_counter += 1
        return f"{prefix}{self._ssa_counter}"

    def walk_ops(self) -> Iterator[Op]:
        yield from self.body.walk_ops()

    def dump(self) -> str:
        p_strs = []
        for p, pa in zip(self.params, self.param_attrs):
            extra = f" {pa}" if pa else ""
            p_strs.append(f"{p.name}: {p.type}{extra}")
        header = f"func @{self.name}({', '.join(p_strs)}) {self.attrs} {{"
        return header + "\n" + self.body.dump(1) + "\n}"


@dataclass
class Module:
    """Top-level CompetIR module."""

    functions: list[Function] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def kernel(self) -> Function:
        assert len(self.functions) >= 1, "Module contains no functions"
        return self.functions[0]

    def dump(self) -> str:
        return "\n\n".join(f.dump() for f in self.functions)
