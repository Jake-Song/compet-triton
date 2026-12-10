"""Recursive-descent MLIR/TTIR parser converting Triton's raw TTIR text into CompetIR."""

from __future__ import annotations

import math
import re
import struct
from typing import Any

from ctriton.ir.ops import Block, Function, Module, Op, Region, Value
from ctriton.ir.types import (
    F16,
    F32,
    F64,
    I1,
    I32,
    I64,
    IRType,
    PointerType,
    ScalarType,
    TensorType,
    VOID,
    parse_scalar_type,
)


def strip_mlir_locs(text: str) -> str:
    """Remove #loc alias definitions and trailing loc(...) annotations while preserving strings."""
    # First remove lines starting with #loc (alias defs)
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#loc"):
            continue
        lines.append(line)
    src = "\n".join(lines)

    # Remove all `loc(...)` with balanced parentheses
    out: list[str] = []
    i = 0
    n = len(src)
    in_str = False
    while i < n:
        ch = src[i]
        if ch == '"' and (i == 0 or src[i - 1] != "\\"):
            in_str = not in_str
            out.append(ch)
            i += 1
            continue
        if not in_str and src.startswith("loc(", i) and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] in "_.")):
            # Walk balanced parens
            depth = 0
            j = i + 3
            s_in = False
            while j < n:
                c = src[j]
                if c == '"' and src[j - 1] != "\\":
                    s_in = not s_in
                elif not s_in:
                    if c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                        if depth == 0:
                            j += 1
                            break
                j += 1
            # Trim single preceding space if any
            if out and out[-1] == " ":
                out.pop()
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def parse_type(type_str: str) -> IRType:
    """Parse an MLIR/TTIR type string into CompetIR IRType."""
    s = type_str.strip()
    if not s or s == "()" or s == "none":
        return VOID
    if s.startswith("!tt.ptr<") and s.endswith(">"):
        inner = s[len("!tt.ptr<") : -1].strip()
        if "," in inner:
            elem_s, space_s = [p.strip() for p in inner.split(",", 1)]
            return PointerType(parse_scalar_type(elem_s), address_space=int(space_s))
        return PointerType(parse_scalar_type(inner), address_space=1)
    if s.startswith("tensor<") and s.endswith(">"):
        inner = s[len("tensor<") : -1].strip()
        # Strip any trailing layout encoding `, #...` if present
        # Split top-level comma outside < >
        inner = _split_top_level(inner, ",")[0].strip()
        # Parse dims x elem_type. Note elem_type can be `!tt.ptr<f32>` or `f32` or `i32`
        # Split on 'x' only for leading integer dimensions
        dims: list[int] = []
        rest = inner
        while True:
            m = re.match(r"^(\d+)x(.*)$", rest)
            if m:
                dims.append(int(m.group(1)))
                rest = m.group(2)
            else:
                break
        elem_ty = parse_type(rest)
        assert isinstance(elem_ty, (ScalarType, PointerType)), f"Bad tensor elem type: {rest}"
        return TensorType(shape=tuple(dims), elem_type=elem_ty)
    return parse_scalar_type(s)


def _split_top_level(s: str, sep: str = ",") -> list[str]:
    """Split string by sep at nesting depth 0 for (), [], {}, <>."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_str = False
    i = 0
    while i < len(s):
        c = s[i]
        if c == '"' and (i == 0 or s[i - 1] != "\\"):
            in_str = not in_str
            buf.append(c)
        elif not in_str:
            if c in "([{<":
                depth += 1
                buf.append(c)
            elif c in ")]}>":
                depth -= 1
                buf.append(c)
            elif depth == 0 and s.startswith(sep, i):
                parts.append("".join(buf).strip())
                buf = []
                i += len(sep)
                continue
            else:
                buf.append(c)
        else:
            buf.append(c)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_float_literal(tok: str, scalar_ty: ScalarType) -> float:
    tok = tok.strip()
    if tok.startswith("0x") or tok.startswith("0X"):
        raw = int(tok, 16)
        if scalar_ty.bitwidth == 32 or len(tok) <= 10:
            return struct.unpack("<f", struct.pack("<I", raw & 0xFFFFFFFF))[0]
        if scalar_ty.bitwidth == 16:
            return struct.unpack("<e", struct.pack("<H", raw & 0xFFFF))[0]
        return struct.unpack("<d", struct.pack("<Q", raw & 0xFFFFFFFFFFFFFFFF))[0]
    return float(tok)


def _parse_constant_value(raw_val: str, res_ty: IRType) -> Any:
    s = raw_val.strip()
    if s.startswith("dense<") and s.endswith(">"):
        inner = s[len("dense<") : -1].strip()
        elem_ty = res_ty.elem_type if isinstance(res_ty, TensorType) else res_ty
        assert isinstance(elem_ty, ScalarType)
        return _parse_scalar_const(inner, elem_ty)
    assert isinstance(res_ty, ScalarType)
    return _parse_scalar_const(s, res_ty)


def _parse_scalar_const(s: str, ty: ScalarType) -> Any:
    s = s.strip()
    if ty == I1:
        if s == "true":
            return True
        if s == "false":
            return False
        return bool(int(s, 0))
    if ty.is_float:
        return _parse_float_literal(s, ty)
    return int(s, 0)


def _parse_attr_dict(attr_str: str) -> dict[str, Any]:
    """Parse MLIR `{k = v, k2 = v2}` dictionary."""
    s = attr_str.strip()
    if s.startswith("<{") and s.endswith("}>"):
        s = s[2:-2].strip()
    elif s.startswith("{") and s.endswith("}"):
        s = s[1:-1].strip()
    if not s:
        return {}
    out: dict[str, Any] = {}
    for item in _split_top_level(s, ","):
        if "=" not in item:
            out[item.strip()] = True
            continue
        k, v = item.split("=", 1)
        k = k.strip().strip('"')
        v = v.strip()
        # Strip trailing `: i32` type suffix on integer/bool/float attrs
        m_int = re.match(r"^(-?\d+)\s*:\s*i\d+$", v)
        if m_int:
            out[k] = int(m_int.group(1))
            continue
        m_arr = re.match(r"^array<i\d+:\s*([^>]*)>$", v)
        if m_arr:
            out[k] = [int(x.strip()) for x in m_arr.group(1).split(",") if x.strip()]
            continue
        if v == "true":
            out[k] = True
        elif v == "false":
            out[k] = False
        elif v.startswith('"') and v.endswith('"'):
            out[k] = v[1:-1]
        else:
            out[k] = v
    return out


_SSA_PAT = r"%[A-Za-z0-9_$.#-]+"


class TTIRParser:
    """Line/block-structured parser for Triton TTIR modules."""

    def __init__(self, ttir_text: str) -> None:
        self.clean_text = strip_mlir_locs(ttir_text)
        self.lines = [l.strip() for l in self.clean_text.splitlines() if l.strip() and not l.strip().startswith("//")]
        self.pos = 0

    def parse(self) -> Module:
        mod = Module()
        while self.pos < len(self.lines):
            line = self.lines[self.pos]
            if line.startswith("module"):
                self.pos += 1
                continue
            if line == "}":
                self.pos += 1
                continue
            if line.startswith("tt.func"):
                fn = self._parse_func()
                mod.functions.append(fn)
                continue
            self.pos += 1
        return mod

    def _parse_func(self) -> Function:
        header = self.lines[self.pos]
        self.pos += 1
        # Format: tt.func [public|private] @name|@"quoted"(params) [-> ret_ty] [attributes {...}] {
        m = re.match(
            r'^tt\.func\s+(?:(public|private)\s+)?@(?:"([^"]+)"|([A-Za-z0-9_$.]+))\((.*?)\)(.*)$',
            header,
        )
        if not m:
            raise ValueError(f"Failed to parse tt.func header: {header}")
        vis = m.group(1) or "public"
        name = m.group(2) if m.group(2) is not None else m.group(3)
        params_raw = m.group(4).strip()
        tail = m.group(5).strip()

        fn = Function(name=name)
        fn.attrs["visibility"] = vis
        # Extract function attributes if present
        m_attr = re.search(r"attributes\s*(\{[^}]*\})", tail)
        if m_attr:
            fn.attrs.update(_parse_attr_dict(m_attr.group(1)))

        env: dict[str, Value] = {}
        if params_raw:
            for p_item in _split_top_level(params_raw, ","):
                # %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}
                pm = re.match(r"^(%[A-Za-z0-9_$.]+)\s*:\s*([^{]+)(?:\s*(\{.*\}))?$", p_item.strip())
                if not pm:
                    raise ValueError(f"Failed to parse function param: {p_item}")
                pname = pm.group(1)
                pty = parse_type(pm.group(2).strip())
                pattrs = _parse_attr_dict(pm.group(3)) if pm.group(3) else {}
                val = Value(name=pname, type=pty)
                if "tt.divisibility" in pattrs:
                    val.meta["divisibility"] = pattrs["tt.divisibility"]
                if "tt.equal_to" in pattrs:
                    val.meta["equal_to"] = pattrs["tt.equal_to"]
                fn.params.append(val)
                fn.param_attrs.append(pattrs)
                env[pname] = val

        self._parse_block_ops(fn.body, env)
        return fn

    def _parse_block_ops(self, block: Block, outer_env: dict[str, Value]) -> None:
        env = dict(outer_env)
        while self.pos < len(self.lines):
            line = self.lines[self.pos]
            if line == "}" or line.startswith("})"):
                self.pos += 1
                return
            if line.startswith("} else {"):
                return
            # Check for block header ^bb0(%arg: ty, ...):
            if line.startswith("^"):
                self._parse_bb_header(line, block, env)
                self.pos += 1
                continue

            self.pos += 1
            op = self._parse_op(line, env)
            if op is not None:
                block.append(op)
                for res in op.results:
                    env[res.name] = res

    def _parse_bb_header(self, line: str, block: Block, env: dict[str, Value]) -> None:
        m = re.match(r"^\^[A-Za-z0-9_]+\((.*)\)\s*:$", line)
        if not m:
            return
        for item in _split_top_level(m.group(1), ","):
            am = re.match(r"^(%[A-Za-z0-9_$.]+)\s*:\s*(.+)$", item.strip())
            if am:
                v = block.add_arg(am.group(1), parse_type(am.group(2)))
                env[v.name] = v

    def _resolve(self, name: str, env: dict[str, Value]) -> Value:
        name = name.strip()
        if name not in env:
            raise KeyError(f"Undefined SSA value '{name}' in TTIR. Known: {list(env.keys())[-15:]}")
        return env[name]

    def _split_lhs_rhs(self, line: str) -> tuple[list[str], str]:
        """Split `%0 = ...` or `%0:2 = ...` or `%a, %b = ...` from RHS."""
        m = re.match(r"^((?:%[A-Za-z0-9_$.#-]+(?::\d+)?(?:\s*,\s*)?)+)\s*=\s*(.+)$", line)
        if not m:
            return [], line
        lhs_raw = m.group(1).strip()
        rhs = m.group(2).strip()
        names: list[str] = []
        for part in lhs_raw.split(","):
            part = part.strip()
            if ":" in part:
                base, cnt = part.split(":", 1)
                for i in range(int(cnt)):
                    names.append(f"{base}#{i}")
            else:
                names.append(part)
        return names, rhs

    def _parse_op(self, line: str, env: dict[str, Value]) -> Op | None:
        res_names, rhs = self._split_lhs_rhs(line)

        # 1. Terminators & simple void ops
        if rhs == "tt.return":
            return Op("tt.return")
        if rhs.startswith("tt.return "):
            m = re.match(r"^tt\.return\s+([^:]+)\s*:\s*(.+)$", rhs)
            assert m, f"Bad tt.return: {line}"
            opnds = [self._resolve(x, env) for x in m.group(1).split(",")]
            return Op("tt.return", operands=opnds)
        if rhs.startswith("tt.call "):
            # tt.call @callee(%a, %b) : (t1, t2) -> ret_ty
            m = re.match(
                r'^tt\.call\s+@(?:"([^"]+)"|([A-Za-z0-9_$.]+))\(([^)]*)\)\s*:\s*\([^)]*\)\s*->\s*(.+)$',
                rhs,
            )
            assert m, f"Bad tt.call: {line}"
            callee = m.group(1) if m.group(1) is not None else m.group(2)
            args_raw = m.group(3).strip()
            opnds = [self._resolve(x, env) for x in args_raw.split(",") if x.strip()]
            ret_str = m.group(4).strip()
            if ret_str == "()":
                rtypes: list[IRType] = []
            elif ret_str.startswith("(") and ret_str.endswith(")"):
                rtypes = [parse_type(t) for t in _split_top_level(ret_str[1:-1], ",")]
            else:
                rtypes = [parse_type(ret_str)]
            return Op(
                "tt.call",
                operands=opnds,
                result_types=rtypes,
                result_names=res_names,
                attrs={"callee": callee},
            )
        if rhs.startswith("tt.reduce.return"):
            m = re.match(r"^tt\.reduce\.return\s+(%[A-Za-z0-9_$.#-]+)\s*:\s*(.+)$", rhs)
            assert m, f"Bad tt.reduce.return: {line}"
            return Op("tt.reduce.return", operands=[self._resolve(m.group(1), env)])
        if rhs.startswith("scf.yield"):
            if rhs == "scf.yield":
                return Op("scf.yield")
            m = re.match(r"^scf\.yield\s+([^:]+)\s*:\s*(.+)$", rhs)
            assert m, f"Bad scf.yield: {line}"
            opnds = [self._resolve(x, env) for x in m.group(1).split(",")]
            return Op("scf.yield", operands=opnds)

        # 2. Structured control flow: scf.for
        if rhs.startswith("scf.for"):
            return self._parse_scf_for(res_names, rhs, env)

        # 3. Structured control flow: scf.if
        if rhs.startswith("scf.if"):
            return self._parse_scf_if(res_names, rhs, env)

        # 4. Generic `"tt.reduce"(%x) <{axis = 0 : i32}> ({ ... }) : (tensor<...>) -> ...`
        if rhs.startswith('"tt.reduce"'):
            return self._parse_tt_reduce(res_names, rhs, env)

        # 5. arith.constant
        if rhs.startswith("arith.constant"):
            # arith.constant [dense<...>|val] : type
            m = re.match(r"^arith\.constant\s+(.+?)\s*:\s*([^:]+)$", rhs)
            assert m, f"Bad arith.constant: {line}"
            res_ty = parse_type(m.group(2))
            val = _parse_constant_value(m.group(1), res_ty)
            return Op("arith.constant", result_types=[res_ty], result_names=res_names, attrs={"value": val})

        # 6. tt.get_program_id / tt.get_num_programs
        if rhs.startswith("tt.get_program_id") or rhs.startswith("tt.get_num_programs"):
            m = re.match(r"^(tt\.get_(?:program_id|num_programs))\s+([xyz])\s*:\s*(.+)$", rhs)
            assert m, f"Bad program_id op: {line}"
            axis_map = {"x": 0, "y": 1, "z": 2}
            return Op(
                m.group(1),
                result_types=[parse_type(m.group(3))],
                result_names=res_names,
                attrs={"axis": axis_map[m.group(2)]},
            )

        # 7. tt.make_range
        if rhs.startswith("tt.make_range"):
            m = re.match(r"^tt\.make_range\s*(\{[^}]*\})\s*:\s*(.+)$", rhs)
            assert m, f"Bad tt.make_range: {line}"
            return Op(
                "tt.make_range",
                result_types=[parse_type(m.group(2))],
                result_names=res_names,
                attrs=_parse_attr_dict(m.group(1)),
            )

        # 8. tt.splat / tt.broadcast / tt.expand_dims / tt.reshape / tt.trans / tt.bitcast
        if any(rhs.startswith(p) for p in ("tt.splat ", "tt.broadcast ", "tt.expand_dims ", "tt.reshape ", "tt.trans ", "tt.bitcast ")):
            return self._parse_arrow_unary(res_names, rhs, env)

        # 9. tt.addptr %ptr, %off : tensor<...>, tensor<...>
        if rhs.startswith("tt.addptr"):
            m = re.match(r"^tt\.addptr\s+(%[A-Za-z0-9_$.#-]+)\s*,\s*(%[A-Za-z0-9_$.#-]+)\s*:\s*(.+)$", rhs)
            assert m, f"Bad tt.addptr: {line}"
            types = _split_top_level(m.group(3), ",")
            ptr_ty = parse_type(types[0])
            return Op(
                "tt.addptr",
                operands=[self._resolve(m.group(1), env), self._resolve(m.group(2), env)],
                result_types=[ptr_ty],
                result_names=res_names,
            )

        # 10. tt.load %ptr [, %mask [, %other]] [cacheModifier=...] [evictionPolicy=...] : ptr_type
        if rhs.startswith("tt.load"):
            return self._parse_tt_load(res_names, rhs, env)

        # 11. tt.store %ptr, %val [, %mask] [cacheModifier=...] [evictionPolicy=...] : ptr_type
        if rhs.startswith("tt.store"):
            return self._parse_tt_store(rhs, env)

        # 12. tt.dot %a, %b, %c [, inputPrecision = ...] : A * B -> C
        if rhs.startswith("tt.dot"):
            return self._parse_tt_dot(res_names, rhs, env)

        # 13. arith.cmpi / arith.cmpf
        if rhs.startswith("arith.cmpi") or rhs.startswith("arith.cmpf"):
            m = re.match(r"^(arith\.cmp[if])\s+([a-z]+)\s*,\s*(%[A-Za-z0-9_$.#-]+)\s*,\s*(%[A-Za-z0-9_$.#-]+)\s*:\s*(.+)$", rhs)
            assert m, f"Bad cmp op: {line}"
            in_ty = parse_type(m.group(5))
            res_ty: IRType = TensorType(in_ty.shape, I1) if isinstance(in_ty, TensorType) else I1
            return Op(
                m.group(1),
                operands=[self._resolve(m.group(3), env), self._resolve(m.group(4), env)],
                result_types=[res_ty],
                result_names=res_names,
                attrs={"pred": m.group(2)},
            )

        # 14. arith.select %cond, %true, %false : [cond_ty,] val_ty
        if rhs.startswith("arith.select"):
            m = re.match(
                r"^arith\.select\s+(%[A-Za-z0-9_$.#-]+)\s*,\s*(%[A-Za-z0-9_$.#-]+)\s*,\s*(%[A-Za-z0-9_$.#-]+)\s*:\s*(.+)$",
                rhs,
            )
            assert m, f"Bad arith.select: {line}"
            types = _split_top_level(m.group(4), ",")
            val_ty = parse_type(types[-1])
            return Op(
                "arith.select",
                operands=[
                    self._resolve(m.group(1), env),
                    self._resolve(m.group(2), env),
                    self._resolve(m.group(3), env),
                ],
                result_types=[val_ty],
                result_names=res_names,
            )

        # 15. Cast ops: arith.extf, truncf, extsi, extui, trunci, sitofp, uitofp, fptosi, fptoui, bitcast
        if any(
            rhs.startswith(f"arith.{c} ")
            for c in ("extf", "truncf", "extsi", "extui", "trunci", "sitofp", "uitofp", "fptosi", "fptoui", "bitcast")
        ):
            m = re.match(r"^(arith\.[a-z]+)\s+(%[A-Za-z0-9_$.#-]+)\s*:\s*(.+?)\s+to\s+(.+)$", rhs)
            assert m, f"Bad cast op: {line}"
            return Op(
                m.group(1),
                operands=[self._resolve(m.group(2), env)],
                result_types=[parse_type(m.group(4))],
                result_names=res_names,
            )

        # 15.5 Zero-operand ops like `ub.poison : i32`
        m0 = re.match(r"^([a-zA-Z0-9_.$]+)\s*:\s*(.+)$", rhs)
        if m0:
            res_ty = parse_type(m0.group(2))
            return Op(m0.group(1), operands=[], result_types=[res_ty] if res_names else [], result_names=res_names)

        # 16. General arith.* / math.* / tt.* elementwise ops (1, 2, or 3 operands)
        m = re.match(r"^([a-zA-Z0-9_.$]+)\s+(.+?)\s*:\s*(.+)$", rhs)
        if m:
            opcode = m.group(1)
            body = m.group(2).strip()
            ty_str = m.group(3).strip()
            attrs: dict[str, Any] = {}
            m_br = re.search(r"(\{[^}]*\})", body)
            if m_br:
                attrs.update(_parse_attr_dict(m_br.group(1)))
                body = (body[: m_br.start()] + body[m_br.end() :]).strip()
            body = re.sub(r"\b(?:fastmath|overflow)<[^>]+>", "", body).strip()
            opnd_names = re.findall(_SSA_PAT, body)
            opnds = [self._resolve(n, env) for n in opnd_names]
            # Handle arrow type `src -> dst` if present
            if "->" in ty_str:
                res_ty = parse_type(ty_str.split("->", 1)[1])
            else:
                res_ty = parse_type(_split_top_level(ty_str, ",")[-1])
            return Op(
                opcode,
                operands=opnds,
                result_types=[res_ty] if res_names else [],
                result_names=res_names,
                attrs=attrs,
            )

        raise ValueError(f"Unrecognized TTIR operation: {line}")

    def _parse_arrow_unary(self, res_names: list[str], rhs: str, env: dict[str, Value]) -> Op:
        m = re.match(r"^([a-zA-Z0-9_.]+)\s+(%[A-Za-z0-9_$.#-]+)(.*?)\s*:\s*(.+?)\s*->\s*(.+)$", rhs)
        assert m, f"Bad arrow unary op: {rhs}"
        opcode = m.group(1)
        opnd = self._resolve(m.group(2), env)
        mid = m.group(3).strip()
        res_ty = parse_type(m.group(5))
        attrs: dict[str, Any] = {}
        m_br = re.search(r"(\{[^}]*\})", mid)
        if m_br:
            attrs.update(_parse_attr_dict(m_br.group(1)))
        if "allow_reorder" in mid:
            attrs["allow_reorder"] = True
        return Op(opcode, operands=[opnd], result_types=[res_ty], result_names=res_names, attrs=attrs)

    def _parse_tt_load(self, res_names: list[str], rhs: str, env: dict[str, Value]) -> Op:
        # tt.load %ptr [, %mask [, %other]] [cacheModifier = ca] [evictionPolicy = ...] {attrs} : ptr_type
        m = re.match(r"^tt\.load\s+(.+?)\s*:\s*(.+)$", rhs)
        assert m, f"Bad tt.load: {rhs}"
        body = m.group(1).strip()
        ptr_ty = parse_type(m.group(2).strip())

        attrs: dict[str, Any] = {}
        m_cm = re.search(r"cacheModifier\s*=\s*([a-z]+)", body)
        if m_cm:
            attrs["cache"] = m_cm.group(1)
        m_ep = re.search(r"evictionPolicy\s*=\s*([a-z_]+)", body)
        if m_ep:
            attrs["eviction"] = m_ep.group(1)
        m_br = re.search(r"(\{[^}]*\})", body)
        if m_br:
            attrs.update(_parse_attr_dict(m_br.group(1)))
            body = body[: m_br.start()].strip()

        opnd_names = re.findall(_SSA_PAT, body)
        opnds = [self._resolve(n, env) for n in opnd_names]

        # Derive loaded value type from pointer type
        if isinstance(ptr_ty, TensorType):
            assert isinstance(ptr_ty.elem_type, PointerType)
            res_ty: IRType = TensorType(ptr_ty.shape, ptr_ty.elem_type.elem_type)
        elif isinstance(ptr_ty, PointerType):
            res_ty = ptr_ty.elem_type
        else:
            raise TypeError(f"tt.load expected pointer type, got {ptr_ty}")

        return Op("tt.load", operands=opnds, result_types=[res_ty], result_names=res_names, attrs=attrs)

    def _parse_tt_store(self, rhs: str, env: dict[str, Value]) -> Op:
        m = re.match(r"^tt\.store\s+(.+?)\s*:\s*(.+)$", rhs)
        assert m, f"Bad tt.store: {rhs}"
        body = m.group(1).strip()
        attrs: dict[str, Any] = {}
        m_cm = re.search(r"cacheModifier\s*=\s*([a-z]+)", body)
        if m_cm:
            attrs["cache"] = m_cm.group(1)
        m_ep = re.search(r"evictionPolicy\s*=\s*([a-z_]+)", body)
        if m_ep:
            attrs["eviction"] = m_ep.group(1)
        m_br = re.search(r"(\{[^}]*\})", body)
        if m_br:
            attrs.update(_parse_attr_dict(m_br.group(1)))
            body = body[: m_br.start()].strip()

        opnd_names = re.findall(_SSA_PAT, body)
        opnds = [self._resolve(n, env) for n in opnd_names]
        return Op("tt.store", operands=opnds, result_types=[], result_names=[], attrs=attrs)

    def _parse_tt_dot(self, res_names: list[str], rhs: str, env: dict[str, Value]) -> Op:
        # tt.dot %a, %b, %c, inputPrecision = tf32 : tensor<MxKxf16> * tensor<KxNxf16> -> tensor<MxNxf32>
        m = re.match(r"^tt\.dot\s+(.+?)\s*:\s*(.+?)\s*\*\s*(.+?)\s*->\s*(.+)$", rhs)
        assert m, f"Bad tt.dot: {rhs}"
        body = m.group(1)
        res_ty = parse_type(m.group(4))
        attrs: dict[str, Any] = {}
        m_prec = re.search(r"inputPrecision\s*=\s*([a-z0-9]+)", body)
        if m_prec:
            attrs["inputPrecision"] = m_prec.group(1)
        m_mna = re.search(r"maxNumImpreciseAcc\s*=\s*(\d+)", body)
        if m_mna:
            attrs["maxNumImpreciseAcc"] = int(m_mna.group(1))
        opnd_names = re.findall(_SSA_PAT, body)
        opnds = [self._resolve(n, env) for n in opnd_names]
        return Op("tt.dot", operands=opnds, result_types=[res_ty], result_names=res_names, attrs=attrs)

    def _parse_tt_reduce(self, res_names: list[str], rhs: str, env: dict[str, Value]) -> Op:
        # "tt.reduce"(%x) <{axis = 0 : i32}> ({
        #   ^bb0(%arg5: f32, %arg6: f32):
        #     %r = arith.maxnumf %arg5, %arg6 : f32
        #     tt.reduce.return %r : f32
        # }) : (tensor<1024xf32>) -> f32
        m = re.match(r'^"tt\.reduce"\(([^)]+)\)\s*(?:<(\{[^}]*\})>|(\{[^}]*\}))\s*\(\{$', rhs)
        assert m, f"Bad tt.reduce header: {rhs}"
        opnd_names = re.findall(_SSA_PAT, m.group(1))
        opnds = [self._resolve(n, env) for n in opnd_names]
        attrs = _parse_attr_dict(m.group(2) or m.group(3) or "{}")

        body_block = Block()
        region = Region([body_block])
        # Parse body until `}) : ...`
        # Note _parse_block_ops consumes the closing `})` line, so peek it first
        local_env = dict(env)
        closing_line = ""
        while self.pos < len(self.lines):
            line = self.lines[self.pos]
            if line.startswith("})"):
                closing_line = line
                self.pos += 1
                break
            if line.startswith("^"):
                self._parse_bb_header(line, body_block, local_env)
                self.pos += 1
                continue
            self.pos += 1
            sub_op = self._parse_op(line, local_env)
            if sub_op is not None:
                body_block.append(sub_op)
                for r in sub_op.results:
                    local_env[r.name] = r

        # Parse result type from `}) : (tensor<...>) -> ret_type`
        cm = re.search(r"->\s*(.+)$", closing_line)
        assert cm, f"Bad tt.reduce closing line: {closing_line}"
        ret_str = cm.group(1).strip()
        if ret_str.startswith("(") and ret_str.endswith(")"):
            res_types = [parse_type(t) for t in _split_top_level(ret_str[1:-1], ",")]
        else:
            res_types = [parse_type(ret_str)]

        # Identify combiner kind (max / add / min) for downstream passes
        combiner = _classify_reduce_combiner(body_block)
        attrs["combiner"] = combiner
        return Op(
            "tt.reduce",
            operands=opnds,
            result_types=res_types,
            result_names=res_names,
            attrs=attrs,
            regions=[region],
        )

    def _parse_scf_for(self, res_names: list[str], rhs: str, env: dict[str, Value]) -> Op:
        # scf.for %iv = %lb to %ub step %step [iter_args(%a = %init, ...) -> (ty1, ...)] [: i32] {
        m = re.match(
            r"^scf\.for\s+(%[A-Za-z0-9_$.#-]+)\s*=\s*(%[A-Za-z0-9_$.#-]+)\s+to\s+(%[A-Za-z0-9_$.#-]+)\s+step\s+(%[A-Za-z0-9_$.#-]+)(.*?)\{$",
            rhs,
        )
        assert m, f"Bad scf.for header: {rhs}"
        iv_name = m.group(1)
        lb = self._resolve(m.group(2), env)
        ub = self._resolve(m.group(3), env)
        step = self._resolve(m.group(4), env)
        rest = m.group(5).strip()

        iter_arg_names: list[str] = []
        iter_inits: list[Value] = []
        res_types: list[IRType] = []

        # Parse iter_args(...) -> (...)
        m_ia = re.search(r"iter_args\(([^)]+)\)\s*->\s*\(([^)]+)\)", rest)
        if m_ia:
            for pair in _split_top_level(m_ia.group(1), ","):
                lhs_a, rhs_a = [p.strip() for p in pair.split("=", 1)]
                iter_arg_names.append(lhs_a)
                iter_inits.append(self._resolve(rhs_a, env))
            res_types = [parse_type(t) for t in _split_top_level(m_ia.group(2), ",")]

        # Optional trailing `: i32` or `: i64` for IV type
        iv_ty: IRType = lb.type
        m_ivty = re.search(r":\s*(i\d+|index)\s*$", rest)
        if m_ivty:
            iv_ty = parse_type(m_ivty.group(1))

        body = Block()
        body_env = dict(env)
        iv_val = body.add_arg(iv_name, iv_ty)
        body_env[iv_name] = iv_val
        for aname, aty in zip(iter_arg_names, res_types):
            aval = body.add_arg(aname, aty)
            body_env[aname] = aval

        self._parse_block_ops(body, body_env)
        region = Region([body])
        return Op(
            "scf.for",
            operands=[lb, ub, step, *iter_inits],
            result_types=res_types,
            result_names=res_names,
            regions=[region],
        )

    def _parse_scf_if(self, res_names: list[str], rhs: str, env: dict[str, Value]) -> Op:
        # scf.if %cond [-> (ty1, ...)] {
        m = re.match(r"^scf\.if\s+(%[A-Za-z0-9_$.#-]+)(?:\s*->\s*\(([^)]+)\))?\s*\{$", rhs)
        assert m, f"Bad scf.if header: {rhs}"
        cond = self._resolve(m.group(1), env)
        res_types = [parse_type(t) for t in _split_top_level(m.group(2), ",")] if m.group(2) else []

        then_block = Block()
        self._parse_block_ops(then_block, env)
        regions = [Region([then_block])]

        if self.pos < len(self.lines) and self.lines[self.pos].startswith("} else {"):
            self.pos += 1
            else_block = Block()
            self._parse_block_ops(else_block, env)
            regions.append(Region([else_block]))

        return Op(
            "scf.if",
            operands=[cond],
            result_types=res_types,
            result_names=res_names,
            regions=regions,
        )


def _classify_reduce_combiner(block: Block) -> str:
    """Identify standard reduction combiners (add, max, min) from tt.reduce body."""
    for op in block.ops:
        if op.opcode in ("arith.addf", "arith.addi"):
            return "add"
        if op.opcode in ("arith.maxnumf", "arith.maximumf", "arith.maxsi", "arith.maxui"):
            return "max"
        if op.opcode in ("arith.minnumf", "arith.minimumf", "arith.minsi", "arith.minui"):
            return "min"
    return "custom"


def parse_ttir(ttir_text: str) -> Module:
    """Parse raw Triton TTIR string into a CompetIR Module."""
    return TTIRParser(ttir_text).parse()
