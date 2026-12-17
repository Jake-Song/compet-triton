"""Thread-level LLVM/NVVM IR (`LLIR`) representation.

This is Layer 4 of Triton's pipeline (`make_llir` in Triton):
Block-level tensors (`tensor<1024xf32, #blocked>`) disappear completely.
Everything is lowered to per-thread scalar or short-vector (e.g., `<4 x float>`)
LLVM/NVVM operations operating on explicit hardware registers (`tid.x`, `ctaid.x`)
and global memory pointers (`ptr addrspace(1)`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLValue:
    name: str
    ty: str  # e.g., "i1", "i32", "i64", "float", "<4 x float>", "ptr addrspace(1)"


@dataclass
class LLInst:
    opcode: str
    operands: list[LLValue] = field(default_factory=list)
    result: LLValue | None = None
    attrs: dict[str, Any] = field(default_factory=dict)

    def format_llvm(self) -> str:
        prefix = f"{self.result.name} = " if self.result is not None else ""
        op = self.opcode

        if op == "nvvm.ctaid.x":
            return f"{prefix}call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()"
        if op == "nvvm.tid.x":
            return f"{prefix}call i32 @llvm.nvvm.read.ptx.sreg.tid.x()"
        if op == "const":
            ty = self.result.ty  # type: ignore[union-attr]
            val = self.attrs["value"]
            return f"{prefix}add {ty} 0, {val}" if ty.startswith("i") else f"{prefix}fadd {ty} 0.0, {val}"
        if op in ("add", "sub", "mul", "shl", "and", "or"):
            a, b = self.operands
            return f"{prefix}{op} {a.ty} {a.name}, {b.name}"
        if op in ("fadd", "fsub", "fmul", "fdiv", "fmax"):
            a, b = self.operands
            return f"{prefix}{op} {a.ty} {a.name}, {b.name}"
        if op == "fma":
            a, b, c = self.operands
            return f"{prefix}call {a.ty} @llvm.fma.f32({a.ty} {a.name}, {b.ty} {b.name}, {c.ty} {c.name})"
        if op == "icmp":
            pred = self.attrs["predicate"]
            a, b = self.operands
            return f"{prefix}icmp {pred} {a.ty} {a.name}, {b.name}"
        if op == "sext":
            src = self.operands[0]
            return f"{prefix}sext {src.ty} {src.name} to {self.result.ty}"  # type: ignore[union-attr]
        if op == "gep":
            base, idx = self.operands
            elem_ty = self.attrs["elem_ty"]
            return f"{prefix}getelementptr inbounds {elem_ty}, ptr addrspace(1) {base.name}, i64 {idx.name}"
        if op == "masked_load":
            ptr = self.operands[0]
            pred_s = f", i1 {self.operands[1].name}" if len(self.operands) >= 2 else ""
            default = self.attrs.get("default", 0.0)
            align = self.attrs.get("align", 4)
            vec = self.attrs.get("vec_width", 1)
            ty = self.result.ty  # type: ignore[union-attr]
            return (
                f"{prefix}call {ty} @minitriton.pred.load.v{vec}("
                f"ptr addrspace(1) {ptr.name}{pred_s}, float {default}, i32 {align})"
            )
        if op == "masked_store":
            ptr, val = self.operands[0], self.operands[1]
            pred_s = f", i1 {self.operands[2].name}" if len(self.operands) >= 3 else ""
            align = self.attrs.get("align", 4)
            vec = self.attrs.get("vec_width", 1)
            return (
                f"call void @minitriton.pred.store.v{vec}("
                f"ptr addrspace(1) {ptr.name}, {val.ty} {val.name}{pred_s}, i32 {align})"
            )
        if op == "extractelement":
            vec_v = self.operands[0]
            lane = self.attrs["lane"]
            return f"{prefix}extractelement {vec_v.ty} {vec_v.name}, i32 {lane}"
        if op == "insertelement":
            vec_v, elem_v = self.operands[0], self.operands[1]
            lane = self.attrs["lane"]
            return f"{prefix}insertelement {vec_v.ty} {vec_v.name}, {elem_v.ty} {elem_v.name}, i32 {lane}"
        if op == "undef":
            return f"{prefix}undef ; {self.result.ty}"  # type: ignore[union-attr]
        if op == "ret":
            return "ret void"

        ops = ", ".join(f"{o.ty} {o.name}" for o in self.operands)
        return f"{prefix}{op} {ops}"


@dataclass
class LLFunction:
    name: str
    params: list[LLValue] = field(default_factory=list)
    insts: list[LLInst] = field(default_factory=list)
    num_threads: int = 128
    _counter: int = 0

    def next_name(self, hint: str = "t") -> str:
        idx = self._counter
        self._counter += 1
        return f"%{hint}{idx}"

    def emit(
        self,
        opcode: str,
        operands: list[LLValue] | None = None,
        result_ty: str | None = None,
        attrs: dict[str, Any] | None = None,
        hint: str = "t",
    ) -> LLValue | None:
        res = LLValue(self.next_name(hint), result_ty) if result_ty is not None else None
        self.insts.append(LLInst(opcode=opcode, operands=list(operands or []), result=res, attrs=dict(attrs or {})))
        return res

    def dump(self) -> str:
        params_s = ", ".join(f"{p.ty} {p.name}" for p in self.params)
        lines = [
            '; ModuleID = "minitriton_llir"',
            'target triple = "nvptx64-nvidia-cuda"',
            "",
            f"define ptx_kernel void @{self.name}({params_s}) !reqntid !{{{self.num_threads}, 1, 1}} {{",
            "entry:",
        ]
        for inst in self.insts:
            lines.append(f"  {inst.format_llvm()}")
        lines.append("}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.dump()
