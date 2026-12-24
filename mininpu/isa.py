"""MiniNPU v1. Little-endian 256-bit words with indexed static descriptors."""

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

from .hardware import ControlUnitConfig, RegisterFileConfig

HEADER = struct.Struct("<8sII")
WORD = struct.Struct("<HH7I")
MAGIC = b"MNPUv1\0\0"
# Append only. Zero is reserved to catch uninitialized instruction memory.
OPS = """INVALID HALT NOP GET_PID MOV ADD SUB MUL DIV REM SHL CMP LOOP ENDLOOP BR
WAIT WAIT_OUTPUT SYNC.BARRIER FENCE SEND RECV REDUCE.ADD.F32
DMA.LD.ASYNC DMA.ST.ASYNC DMA.SPILL DMA.RELOAD DMA.LD.2D DMA.ST.2D
DMA.LD.2D.ASYNC DMA.ST.2D.ASYNC DMA.STAGE DMA.MULTICAST
MXU.ZERO MXU.MATMUL MXU.MMA TRANSPOSE VFILL VRANGE VBROADCAST COPY""".split()
VECTOR = """ADD SUB MUL DIV MAX MIN POW FMA CMPLT CMPLE CMPGT CMPGE CMPEQ CMPNE
SELECT ABS NEG EXP LOG SQRT RSQRT TANH SIGMOID REDUCE_SUM REDUCE_MEAN REDUCE_MAX
REDUCE_MIN MAXNUM""".split()
OPS += [f"VPU.V{x}.F32" for x in VECTOR]
OPS += """DMA.GATHER DMA.SCATTER RESHAPE FIRST GATHER SCATTER MXU.BATCH
ATOMIC.ADD ATOMIC.MAX ATOMIC.MIN ATOMIC.XCHG ATOMIC.CAS ATOMIC.AND ATOMIC.OR ATOMIC.XOR""".split()
OPS += "AND OR XOR REINDEX CAT".split()
OPS += "CAST BITCAST".split()
OPS += "GET_GRID DMA.LD.BLOCK DMA.ST.BLOCK".split()
OPS += """REDUCE_ARGMAX REDUCE_ARGMIN REDUCE_PROD REDUCE_ANY REDUCE_ALL
REDUCE_STD REDUCE_VAR REDUCE_LOGSUMEXP SCAN SORT ARGSORT TOPK""".split()
MATH = """SIN COS TAN ASIN ACOS ATAN SINH COSH ERF ERFC EXP2 LOG2 EXPM1 LOG1P
RECIPROCAL FLOOR CEIL ROUND TRUNC SIGN ISINF ISNAN ATAN2 FMOD""".split()
OPS += [f"VPU.V{x}.F32" for x in MATH]
CODES = {name: i for i, name in enumerate(OPS) if i}
LANE_TYPES = frozenset({"i1", "i32", "i64", "f16", "bf16", "f32"})


def _verify_graph_types(header):
    """Check each linked DMA boundary, including zero-copy view aliases."""
    entries = header["entries"]
    views = header.get("views", ())
    count = len(header["args"])
    types = header.get("dtypes", {})
    keys = range(-len(views), count + len(entries))
    if types and (set(types) != {str(k) for k in keys} or any(t not in LANE_TYPES for t in types.values())):
        raise ValueError("Invalid linked buffer types")

    def dtype(key):
        if key not in keys:
            raise ValueError("Unknown linked buffer")
        return types.get(str(key), "f32")

    for i, view in enumerate(views, 1):
        if view["source"] <= -i or dtype(-i) != dtype(view["source"]):
            raise ValueError("Invalid linked view source or dtype")
    for i, entry in enumerate(entries, count):
        program = entry["program"]
        lanes = program.get("dtypes", {})
        out, = program["outputs"]
        if dtype(i) != lanes.get(out, "f32"):
            raise ValueError("Mismatched linked output dtype")
        for name, key in entry["inputs"].items():
            if dtype(key) != lanes.get(name, "f32"):
                raise ValueError("Mismatched linked input dtype")


def _verify_tile_operands(i, pc, dtypes):
    d = i.desc
    if d.get("dtype", "f32") not in LANE_TYPES:
        raise ValueError(f"Invalid lane type at PC {pc}")
    atomic = i.op.startswith("ATOMIC.")
    indexed = atomic or i.op in ("DMA.GATHER", "DMA.SCATTER")
    if indexed or i.op in ("DMA.LD.BLOCK", "DMA.ST.BLOCK"):
        binding = d.get("binding")
        if binding not in dtypes or dtypes[binding] != d.get("dtype"):
            raise ValueError(f"Invalid typed HBM binding at PC {pc}")
    types = d.get("input_types", ())
    if any(t not in LANE_TYPES for t in types):
        raise ValueError(f"Invalid operand type at PC {pc}")
    if "inputs" in d:
        shapes = d["inputs"]
        registers = d.get("registers", {})
        # Original FP32 v1 images carry shapes and arity without a type table.
        if len(shapes) != d.get("arity", len(shapes)) or (
            (dtypes or indexed or "input_types" in d) and len(shapes) != len(types)
        ):
            raise ValueError(f"Inconsistent operand descriptors at PC {pc}")
        for j, shape in enumerate(shapes):
            if (str(j) in registers) != (shape is None) or (
                shape is not None and (not shape or any(type(n) is not int or n < 1 for n in shape))
            ):
                raise ValueError(f"Invalid operand shape at PC {pc}")
    if indexed:
        address = int(bool(d.get("indexed")))
        mask = address + (i.op != "DMA.GATHER") + (i.op == "ATOMIC.CAS")
        expected = mask + bool(d.get("masked"))
        fill = i.op == "DMA.GATHER" and d.get("masked") and len(types) == expected + 1
        if len(types) != expected and not fill:
            raise ValueError(f"Invalid indexed operand count at PC {pc}")
        if address and types[0] not in ("i32", "i64"):
            raise ValueError(f"Invalid memory index at PC {pc}")
        if d.get("masked") and types[mask] != "i1":
            raise ValueError(f"Invalid memory mask at PC {pc}")


def _scalar_registers(i):
    # ISA operands share the same integer encoding for register IDs and VMEM
    # offsets. Only scalar operands count against the physical register file.
    d = i.desc
    if i.op in ("GET_PID", "GET_GRID", "LOOP", "MOV"):
        yield i.dst
        if i.op == "MOV" and i.flags:
            yield i.a
    elif i.op == "BR" and i.flags:
        yield i.a
    elif "shape" not in d and i.op in ("ADD", "SUB", "MUL", "DIV", "REM", "SHL", "CMP", "AND", "OR", "XOR"):
        yield from (i.dst, i.a, i.b)
    elif d.get("scalar_result"):
        yield i.dst
        if not i.op.startswith(("DMA.", "ATOMIC.")):
            yield from i.operands[1:1 + d.get("arity", 0)]
    for index in d.get("registers", {}):
        yield (i.a, i.b, i.c, i.token)[int(index)]
    if i.op.startswith("DMA."):
        yield from d.get("coords", ())


def _width_annotation(hw, opcode):
    units = hw.get("vpu_units")
    if not units:
        return f".W{hw['vpu_width']}"
    # Pure Python disassembly remains possible without the simulator library.
    try:
        from ._native import vector_unit
    except ImportError:
        return ""
    unit = units[vector_unit(opcode[5:-4].lower())]
    return f".W{unit['width'] * unit['count']}"


def dump(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True)


@dataclass(frozen=True, slots=True)
class Instruction:
    op: str
    dst: int = 0
    a: int = 0
    b: int = 0
    c: int = 0
    desc: dict = field(default_factory=dict)
    token: int = 0
    imm: int = 0
    flags: int = 0

    @property
    def operands(self):
        return self.dst, self.a, self.b, self.c


class Binary(bytes):
    def save(self, path):
        Path(path).write_bytes(self)


@dataclass
class Program:
    header: dict
    code: list[Instruction] = field(default_factory=list)

    def emit(self, op, *args, **kw):
        self.code.append(Instruction(op, *args, **kw))

    def check_core_limits(self, config):
        control = ControlUnitConfig(**config.get("control", {}))
        slots = RegisterFileConfig(**config.get("register_file", {})).scalar_registers
        if control.instruction_capacity and len(self.code) > control.instruction_capacity:
            raise ValueError(f"instruction_capacity exceeded (need {len(self.code)} words)")
        if not (slots or control.loop_stack_depth):
            return
        depth = 0
        for pc, i in enumerate(self.code):
            depth += (i.op == "LOOP") - (i.op == "ENDLOOP")
            if control.loop_stack_depth and depth > control.loop_stack_depth:
                raise ValueError(f"loop_stack_depth exceeded at PC {pc}")
            if slots and any(not 0 <= reg < slots for reg in _scalar_registers(i)):
                raise ValueError(f"scalar_registers exceeded at PC {pc}")

    def verify(self):
        if not self.code or self.code[-1].op != "HALT":
            raise ValueError("Missing HALT")
        if "entries" in self.header:
            # Branch addresses are local to each linked entry.
            offset = 0
            for e in self.header["entries"]:
                if e["start"] != offset or e["size"] < 1 or "entries" in e["program"]:
                    raise ValueError("Invalid entry table")
                end = offset + e["size"]
                Program(e["program"], self.code[offset:end]).verify()
                offset = end
            if offset != len(self.code) - 1:
                raise ValueError("Entry lengths do not cover the program")
            _verify_graph_types(self.header)
            return
        if not {"args", "outputs", "hw", "vmem", "counters"} <= self.header.keys():
            raise ValueError("Missing launch attributes")
        if not set(self.header["outputs"]).issubset(self.header["args"]):
            raise ValueError("Unknown output binding")
        dtypes = self.header.get("dtypes", {})
        if any(key not in self.header["args"] or value not in LANE_TYPES for key, value in dtypes.items()):
            raise ValueError("Invalid buffer type or binding")
        depth = 0
        levels = []
        for pc, i in enumerate(self.code):
            if i.op not in CODES or not isinstance(i.desc, dict):
                raise ValueError(f"Invalid opcode/descriptor at PC {pc}")
            levels.append(depth)
            if i.op == "HALT" and pc != len(self.code) - 1:
                raise ValueError("Unexpected HALT")
            if i.op in ("GET_PID", "GET_GRID") and i.imm not in (0, 1, 2):
                raise ValueError("Invalid PID axis")
            if i.op == "BR" and i.flags not in (0, 1, 2):
                raise ValueError("Unknown branch condition")
            if i.op.startswith("DMA.") and "binding" in i.desc and i.desc["binding"] not in self.header["args"]:
                raise ValueError(f"Unknown DMA binding at PC {pc}")
            if self.header["counters"] == "tile":
                _verify_tile_operands(i, pc, dtypes)
            if "shape" in i.desc and (
                not i.desc["shape"] or any(type(n) is not int or n < 1 for n in i.desc["shape"])
            ):
                raise ValueError(f"Invalid tensor shape at PC {pc}")
            if not 0 <= i.desc.get("arity", 0) <= 3:
                raise ValueError("Too many source operands")
            if i.op == "LOOP":
                if not i.imm:
                    raise ValueError("Empty LOOP")
                depth += 1
            if i.op == "ENDLOOP":
                depth -= 1
            if depth < 0 or (i.op == "BR" and i.imm >= len(self.code)):
                raise ValueError(f"Invalid branch at PC {pc}")
        if depth:
            raise ValueError("Unterminated LOOP")
        self.check_core_limits(self.header["hw"])
        for pc, i in enumerate(self.code):
            if i.op == "BR" and levels[i.imm] != levels[pc]:
                raise ValueError(f"Branch crosses loop boundary at PC {pc}")

    def encode(self):
        self.verify()
        table, words = {}, bytearray()
        for i in self.code:
            index = table.setdefault(dump(i.desc), len(table))
            words.extend(WORD.pack(CODES[i.op], i.flags, *i.operands, index, i.token, i.imm))
        data = dump([self.header, [json.loads(x) for x in table]]).encode()
        return Binary(HEADER.pack(MAGIC, len(data), len(self.code)) + data + words)

    @classmethod
    def decode(cls, binary):
        if len(binary) < HEADER.size:
            raise ValueError("Truncated NPU binary")
        magic, size, count = HEADER.unpack_from(binary)
        start = HEADER.size + size
        if magic != MAGIC or len(binary) != start + count * WORD.size:
            raise ValueError("Invalid NPU header or length")
        header, table = json.loads(binary[HEADER.size : start])
        if not isinstance(header, dict) or not isinstance(table, list):
            raise ValueError("Invalid tables")
        obj = cls(header)
        for op, flags, dst, a, b, c, idx, token, imm in WORD.iter_unpack(binary[start:]):
            if not 0 < op < len(OPS) or idx >= len(table):
                raise ValueError(f"Invalid opcode/descriptor at PC {len(obj.code)}")
            obj.emit(OPS[op], dst, a, b, c, table[idx], token, imm, flags)
        obj.verify()
        return obj

    def assembly(self):
        lines = [f"; {s}" for s in self.header.get("notes", ())]
        lines.append("; .kernel @" + self.header.get("name", "main"))
        lines.append(".program " + dump(self.header))
        for i in self.code:
            if "hw" in self.header and "bundle" in i.desc and i.op.startswith("VPU."):
                args = [f"vmem[0x{x:04x}]" for x in i.operands[: 1 + i.desc["arity"]]]
                for j, val in i.desc.get("constants", {}).items():
                    args[1 + int(j)] = f"#{float(val)}"
                lines.append(
                    f"; {i.op}{_width_annotation(self.header['hw'], i.op)}  {', '.join(args)}, len={i.desc['shape'][0]} ;"
                )
            fields = " ".join(hex(x) for x in (*i.operands, i.token, i.imm, i.flags))
            lines.append(f"  {i.op} {fields} {dump(i.desc)}")
        return "\n".join(lines) + "\n"


def assemble(text):
    lines = iter(s.strip() for s in text.splitlines() if s.strip() and not s.lstrip().startswith(";"))
    first = next(lines, "")
    if not first.startswith(".program "):
        raise ValueError("Expected .program header")
    prog = Program(json.loads(first[9:]))
    for line in lines:
        op, *values, desc = line.split(maxsplit=8)
        dst, a, b, c, token, imm, flags = (int(n, 0) for n in values)
        prog.emit(op, dst, a, b, c, json.loads(desc), token, imm, flags)
    return prog.encode()


def disassemble(binary):
    return Program.decode(binary).assembly()
