"""MiniNPU v1. Little-endian 256-bit words with indexed static descriptors."""

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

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
CODES = {name: i for i, name in enumerate(OPS) if i}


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
            return
        if not {"args", "outputs", "hw", "vmem", "counters"} <= self.header.keys():
            raise ValueError("Missing launch attributes")
        if not set(self.header["outputs"]).issubset(self.header["args"]):
            raise ValueError("Unknown output binding")
        depth = 0
        levels = []
        for pc, i in enumerate(self.code):
            if i.op not in CODES or not isinstance(i.desc, dict):
                raise ValueError(f"Invalid opcode/descriptor at PC {pc}")
            levels.append(depth)
            if i.op == "HALT" and pc != len(self.code) - 1:
                raise ValueError("Unexpected HALT")
            if i.op == "GET_PID" and i.imm not in (0, 1, 2):
                raise ValueError("Invalid PID axis")
            if i.op == "BR" and i.flags not in (0, 1, 2):
                raise ValueError("Unknown branch condition")
            if i.op.startswith("DMA.") and "binding" in i.desc and i.desc["binding"] not in self.header["args"]:
                raise ValueError(f"Unknown DMA binding at PC {pc}")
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
                    f"; {i.op}.W{self.header['hw']['vpu_width']}  {', '.join(args)}, len={i.desc['shape'][0]} ;"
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
