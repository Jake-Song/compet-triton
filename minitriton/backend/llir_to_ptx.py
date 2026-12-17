"""Layer 5: LLIR -> NVPTX (`.ptx`) code generator.

In real Triton, LLVM's NVPTX backend translates LLVM IR into PTX assembly.
Here we implement a clean, transparent LLIR -> PTX emitter so every instruction
mapping (registers, parameters, predicated `ld.global.v4.f32`, `add.f32`,
`st.global.v4.f32`) is directly readable and inspectable.
"""

from __future__ import annotations

import struct

from minitriton.ir.llir import LLFunction, LLValue


def _float_to_ptx_hex(val: float) -> str:
    bits = struct.pack(">f", float(val)).hex()
    return f"0f{bits}"


class _PTXRegAlloc:
    """Simple SSA virtual register allocator matching NVPTX register classes."""

    def __init__(self) -> None:
        self.counts = {"p": 0, "r": 0, "rd": 0, "f": 0}
        self.scalar_map: dict[str, str] = {}
        self.vec_map: dict[str, list[str]] = {}

    def alloc(self, cls: str) -> str:
        idx = self.counts[cls]
        self.counts[cls] += 1
        return f"%{cls}{idx}"

    def reg_for_scalar(self, v: LLValue) -> str:
        if v.name in self.scalar_map:
            return self.scalar_map[v.name]
        cls = {
            "i1": "p",
            "i32": "r",
            "i64": "rd",
            "ptr addrspace(1)": "rd",
            "float": "f",
        }[v.ty]
        reg = self.alloc(cls)
        self.scalar_map[v.name] = reg
        return reg

    def regs_for_vec(self, v: LLValue, width: int) -> list[str]:
        if v.name not in self.vec_map:
            self.vec_map[v.name] = [self.alloc("f") for _ in range(width)]
        return self.vec_map[v.name]


def _param_ptx_type(ll_ty: str) -> str:
    return {
        "ptr addrspace(1)": ".u64",
        "i64": ".u64",
        "i32": ".u32",
        "float": ".f32",
    }[ll_ty]


def emit_ptx(
    llfn: LLFunction,
    *,
    arch: str = "sm_75",
    ptx_version: str = "8.0",
) -> str:
    """Layer 5 entry point: lower LLIR Function to runnable NVPTX assembly."""
    ra = _PTXRegAlloc()
    body: list[str] = []

    # 1. Load kernel parameters from `.param` space into virtual registers
    param_decls: list[str] = []
    for idx, p in enumerate(llfn.params):
        pname = f"{llfn.name}_param_{idx}"
        ptx_ty = _param_ptx_type(p.ty)
        param_decls.append(f"\t.param {ptx_ty} {pname}")
        reg = ra.reg_for_scalar(p)
        body.append(f"\tld.param{ptx_ty} {reg}, [{pname}];")

    # 2. Translate each LLIR instruction to PTX
    for inst in llfn.insts:
        opc = inst.opcode

        if opc == "nvvm.ctaid.x":
            assert inst.result is not None
            dst = ra.reg_for_scalar(inst.result)
            body.append(f"\tmov.u32 {dst}, %ctaid.x;")

        elif opc == "nvvm.tid.x":
            assert inst.result is not None
            dst = ra.reg_for_scalar(inst.result)
            body.append(f"\tmov.u32 {dst}, %tid.x;")

        elif opc == "const":
            assert inst.result is not None
            dst = ra.reg_for_scalar(inst.result)
            val = inst.attrs["value"]
            if inst.result.ty == "float":
                body.append(f"\tmov.f32 {dst}, {_float_to_ptx_hex(float(val))};")
            elif inst.result.ty == "i64":
                body.append(f"\tmov.b64 {dst}, {int(val)};")
            else:
                body.append(f"\tmov.b32 {dst}, {int(val)};")

        elif opc in ("add", "sub", "mul", "shl"):
            assert inst.result is not None
            a = ra.reg_for_scalar(inst.operands[0])
            b = ra.reg_for_scalar(inst.operands[1])
            dst = ra.reg_for_scalar(inst.result)
            ptx_op = {"add": "add.s32", "sub": "sub.s32", "mul": "mul.lo.s32", "shl": "shl.b32"}[opc]
            body.append(f"\t{ptx_op} {dst}, {a}, {b};")

        elif opc == "and":
            assert inst.result is not None
            a = ra.reg_for_scalar(inst.operands[0])
            b = ra.reg_for_scalar(inst.operands[1])
            dst = ra.reg_for_scalar(inst.result)
            if inst.result.ty == "i1":
                body.append(f"\tand.pred {dst}, {a}, {b};")
            else:
                body.append(f"\tand.b32 {dst}, {a}, {b};")

        elif opc in ("fadd", "fsub", "fmul", "fdiv", "fmax"):
            assert inst.result is not None
            a = ra.reg_for_scalar(inst.operands[0])
            b = ra.reg_for_scalar(inst.operands[1])
            dst = ra.reg_for_scalar(inst.result)
            ptx_op = {
                "fadd": "add.f32",
                "fsub": "sub.f32",
                "fmul": "mul.f32",
                "fdiv": "div.rn.f32",
                "fmax": "max.f32",
            }[opc]
            body.append(f"\t{ptx_op} {dst}, {a}, {b};")

        elif opc == "fma":
            assert inst.result is not None
            a = ra.reg_for_scalar(inst.operands[0])
            b = ra.reg_for_scalar(inst.operands[1])
            c = ra.reg_for_scalar(inst.operands[2])
            dst = ra.reg_for_scalar(inst.result)
            body.append(f"\tfma.rn.f32 {dst}, {a}, {b}, {c};")

        elif opc == "icmp":
            assert inst.result is not None
            a = ra.reg_for_scalar(inst.operands[0])
            b = ra.reg_for_scalar(inst.operands[1])
            dst = ra.reg_for_scalar(inst.result)
            pred_map = {"slt": "lt", "sle": "le", "sgt": "gt", "sge": "ge", "eq": "eq", "ne": "ne"}
            p = pred_map[inst.attrs["predicate"]]
            body.append(f"\tsetp.{p}.s32 {dst}, {a}, {b};")

        elif opc == "sext":
            assert inst.result is not None
            src = ra.reg_for_scalar(inst.operands[0])
            dst = ra.reg_for_scalar(inst.result)
            body.append(f"\tcvt.s64.s32 {dst}, {src};")

        elif opc == "gep":
            assert inst.result is not None
            base = ra.reg_for_scalar(inst.operands[0])
            idx64 = ra.reg_for_scalar(inst.operands[1])
            dst = ra.reg_for_scalar(inst.result)
            elem_ty = inst.attrs["elem_ty"]
            shift = {"float": 2, "i32": 2, "half": 1, "double": 3, "i64": 3}[elem_ty]
            tmp = ra.alloc("rd")
            body.append(f"\tshl.b64 {tmp}, {idx64}, {shift};")
            body.append(f"\tadd.s64 {dst}, {base}, {tmp};")

        elif opc == "masked_load":
            assert inst.result is not None
            ptr = ra.reg_for_scalar(inst.operands[0])
            guard = f"@{ra.reg_for_scalar(inst.operands[1])} " if len(inst.operands) >= 2 else ""
            vec = int(inst.attrs.get("vec_width", 1))
            default_hex = _float_to_ptx_hex(float(inst.attrs.get("default", 0.0)))
            if vec == 1:
                dst = ra.reg_for_scalar(inst.result)
                if guard:
                    body.append(f"\tmov.f32 {dst}, {default_hex};")
                body.append(f"\t{guard}ld.global.f32 {dst}, [{ptr}];")
            else:
                dsts = ra.regs_for_vec(inst.result, vec)
                if guard:
                    for r in dsts:
                        body.append(f"\tmov.f32 {r}, {default_hex};")
                tup = ", ".join(dsts)
                body.append(f"\t{guard}ld.global.v{vec}.f32 {{{tup}}}, [{ptr}];")

        elif opc == "extractelement":
            assert inst.result is not None
            vec_regs = ra.vec_map[inst.operands[0].name]
            lane = int(inst.attrs["lane"])
            ra.scalar_map[inst.result.name] = vec_regs[lane]

        elif opc == "undef":
            assert inst.result is not None
            # Vector placeholder; lanes get filled by subsequent insertelement ops
            width = int(inst.result.ty.split("x")[0].lstrip("<").strip())
            ra.vec_map[inst.result.name] = [""] * width

        elif opc == "insertelement":
            assert inst.result is not None
            prev = list(ra.vec_map[inst.operands[0].name])
            elem_reg = ra.reg_for_scalar(inst.operands[1])
            lane = int(inst.attrs["lane"])
            prev[lane] = elem_reg
            ra.vec_map[inst.result.name] = prev

        elif opc == "masked_store":
            ptr = ra.reg_for_scalar(inst.operands[0])
            guard = f"@{ra.reg_for_scalar(inst.operands[2])} " if len(inst.operands) >= 3 else ""
            vec = int(inst.attrs.get("vec_width", 1))
            if vec == 1:
                val = ra.reg_for_scalar(inst.operands[1])
                body.append(f"\t{guard}st.global.f32 [{ptr}], {val};")
            else:
                vals = ra.vec_map[inst.operands[1].name]
                tup = ", ".join(vals)
                body.append(f"\t{guard}st.global.v{vec}.f32 [{ptr}], {{{tup}}};")

        elif opc == "ret":
            body.append("\tret;")

        else:
            raise NotImplementedError(f"Unsupported LLIR op in PTX emission: {opc}")

    # 3. Assemble final PTX text
    reg_decls: list[str] = []
    if ra.counts["p"] > 0:
        reg_decls.append(f"\t.reg .pred %p<{ra.counts['p']}>;")
    if ra.counts["r"] > 0:
        reg_decls.append(f"\t.reg .b32 %r<{ra.counts['r']}>;")
    if ra.counts["rd"] > 0:
        reg_decls.append(f"\t.reg .b64 %rd<{ra.counts['rd']}>;")
    if ra.counts["f"] > 0:
        reg_decls.append(f"\t.reg .f32 %f<{ra.counts['f']}>;")

    lines = [
        "// Generated by MiniTriton LLIR -> NVPTX backend",
        f".version {ptx_version}",
        f".target {arch}",
        ".address_size 64",
        "",
        f".visible .entry {llfn.name}(",
        ",\n".join(param_decls),
        ")",
        f".reqntid {llfn.num_threads}",
        "{",
        *reg_decls,
        "",
        *body,
        "}",
    ]
    return "\n".join(lines) + "\n"
