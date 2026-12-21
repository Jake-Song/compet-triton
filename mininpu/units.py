from functools import lru_cache

import numpy as np

from .layout import SwizzleEncoding, analyze_sram_bank_conflicts


def _sigmoid(x):
    magnitude = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0, magnitude) / (1.0 + magnitude)


_VPU = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "max": np.maximum,
    "min": np.minimum,
    "pow": np.power,
    "fma": lambda a, b, c: a * b + c,
    "cmplt": lambda a, b: np.where(a < b, 1.0, 0.0).astype(np.float32),
    "cmple": lambda a, b: np.where(a <= b, 1.0, 0.0).astype(np.float32),
    "cmpgt": lambda a, b: np.where(a > b, 1.0, 0.0).astype(np.float32),
    "cmpge": lambda a, b: np.where(a >= b, 1.0, 0.0).astype(np.float32),
    "cmpeq": lambda a, b: np.where(a == b, 1.0, 0.0).astype(np.float32),
    "cmpne": lambda a, b: np.where(a != b, 1.0, 0.0).astype(np.float32),
    "select": lambda c, a, b: np.where(c != 0.0, a, b),
    "abs": np.abs,
    "neg": np.negative,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "rsqrt": lambda x: 1.0 / np.sqrt(x),
    "tanh": np.tanh,
    "sigmoid": _sigmoid,
    "reduce_sum": np.sum,
    "reduce_mean": np.mean,
    "reduce_max": np.max,
    "reduce_min": np.min,
}


def _ceil(n, d):
    return (n + d - 1) // d


@lru_cache(maxsize=64)
def _indices(rows, cols, swizzle):
    if swizzle is None:
        return slice(0, rows), slice(0, cols)
    r = np.arange(rows)[:, None]
    phase = (r // swizzle.per_phase) % swizzle.max_phase
    return r, np.arange(cols)[None, :] ^ (phase * swizzle.vec)


def _view(vmem, offset, rows, cols):
    return np.frombuffer(vmem, dtype=np.float32, count=rows * cols, offset=offset).reshape(rows, cols)


def _load(buf, indices, src, shape):
    if src.shape != shape:
        padded = np.zeros(shape, dtype=np.float32)
        padded[: src.shape[0], : src.shape[1]] = src
        src = padded
    buf[indices] = src


_VPU["maxnum"] = np.fmax


def layouts(d):
    return tuple(
        SwizzleEncoding(**dict(x, order=tuple(x["order"]))) if x else None for x in d.get("layout", [None, None])
    )


class Units:
    def acc(self, addr, d, rank=0, *, write=False):
        offset = addr + self.job["slots"][rank] * d["stride"]
        return self.cores[self.ids[rank]].view(offset, self.job["extent"], pitch=d["pitch"], write=write)

    def mxu(self, i):
        d, hw, core = i.desc, self.hw, self.core
        if i.op == "MXU.ZERO":
            self.acc(i.dst, d, self.rank, write=True).fill(0)
            return
        if "stride" in d:
            dst = self.acc(i.dst, d, self.rank, write=True)
        else:
            dst = core.view(i.dst, d["shape"], write=True)
        rows, cols = dst.shape
        width = d["width"]
        bk, bn = d.get("pitches", (width, cols))
        sa, sb = layouts(d)
        x = core.view(i.a, (rows, bk))[_indices(rows, width, sa)]
        y = core.view(i.b, (width, bn))[_indices(width, cols, sb)]
        if not (i.flags & 1 or i.op == "MXU.MMA"):
            dst.fill(0)
        dim = hw.mxu_dim
        for r in range(0, rows, dim):
            for c in range(0, cols, dim):
                dst[r : r + dim, c : c + dim] += x[r : r + dim] @ y[:, c : c + dim]
                self.microtiles += 1
        if hw.sram:
            stalls, _ = hw.sram.matrix(i.a, i.b, rows, cols, width, bk, bn, sa, sb, pack_b=d.get("packed", False))
        else:
            left = analyze_sram_bank_conflicts(rows, bk, swizzle=sa)
            right = 1 if d.get("packed") else analyze_sram_bank_conflicts(width, bn, swizzle=sb)
            stalls = left + right - 2
        penalty = stalls * hw.bank_conflict_penalty
        macs = rows * cols * width
        compute = _ceil(macs, dim * dim)
        self.macs += macs
        self.compute += compute
        self.bank += penalty
        self.engine.issue(
            self.cid,
            "MXU",
            "npu.mxu_matmul",
            compute + penalty,
            tile=self.tile,
            k_tile=d.get("k_tile"),
            slot=d.get("slot"),
            bank_stall_cycles=penalty,
        )

    def network(self, i):
        hw, d = self.hw, i.desc
        if i.op == "SEND":
            key = (self.cid, d["peer"], i.token)
            if key in self.messages:
                raise RuntimeError("Duplicate SEND")
            self.messages[key] = self.core.view(i.a, d["shape"]).copy()
            return
        if i.op == "RECV":
            peer = d["peer"]
            src = self.messages.pop((peer, self.cid, i.token), None)
            if src is None:
                raise RuntimeError("Deadlock: unmatched RECV")
            self.core.view(i.dst, d["shape"], write=True)[:] = src
        else:
            peer = self.ids[d["peer"]]
            src = self.acc(i.a, d, d["peer"])
            dst = self.acc(i.dst, d, write=True)
            dst += src
        size = src.nbytes
        transfer = hw.interconnect_startup_cycles + _ceil(size, hw.interconnect_bytes_per_cycle)
        self.engine.issue(
            self.cid, "INTERCONNECT", "npu.reduce", transfer, tile=self.tile, nbytes=size, peer=peer
        )
        if i.op != "RECV":
            vpu = _ceil(src.size, hw.vpu_width)
            self.engine.issue(self.cid, "VPU", "npu.reduce", vpu, tile=self.tile)
            self.reduce += transfer + vpu
            self.reduce_bytes += size

    def vector(self, i):
        d, hw, core = i.desc, self.hw, self.core
        name = i.op.removeprefix("VPU.V").removesuffix(".F32").lower()
        if "stride" in d:
            dst = self.acc(i.dst, d, write=True)
            x = self.acc(i.a, d)
            if "rhs_stride" in d:
                y = core.view(i.b + self.slot * d["rhs_stride"], (1 if d["column"] else len(dst), dst.shape[1]))
                event = "npu.vpu_bias"
            else:
                y = d["constants"]["1"]
                event = "npu.vpu_relu"
            dst[:] = _VPU[name](x, y)
            cycles = _ceil(dst.size, hw.vpu_width)
            core.chain = self.engine.issue(
                self.cid, "VPU", event, cycles, tile=self.tile, asynchronous=d["overlap"], after=core.chain
            )
            self.epilogue += cycles
            return
        shape = d["shape"]
        args, sources = [], []
        for j, addr in enumerate(i.operands[1 : 1 + d.get("arity", 0)]):
            key = str(j)
            if key in d.get("constants", {}):
                args.append(np.full(shape, d["constants"][key], np.float32))
            elif key in d.get("registers", {}):
                args.append(core.regs[addr])
            else:
                sources.append(addr)
                args.append(core.view(addr, d["inputs"][j] if "inputs" in d else shape))
        dst = core.view(i.dst, shape, write=True)
        reduce = name.startswith("reduce_")
        with np.errstate(all="ignore"):
            if i.op == "VFILL":
                result = d["value"]
            elif i.op == "VRANGE":
                result = np.arange(dst.size) + i.imm
            elif i.op in ("ADD", "SUB", "MUL", "DIV", "REM", "SHL"):
                operation = {
                    "ADD": np.add,
                    "SUB": np.subtract,
                    "MUL": np.multiply,
                    "DIV": np.floor_divide,
                    "REM": np.remainder,
                    "SHL": np.left_shift,
                }[i.op]
                result = operation(*(np.asarray(a, np.int32) for a in args))
            elif i.op == "TRANSPOSE":
                result = args[0].T
            elif i.op in ("COPY", "VBROADCAST"):
                result = args[0]
            elif reduce:
                x = args[0]
                if self.length is not None:
                    x = x[: max(0, self.length - self.idx * self.h["block"])]
                result = _VPU[name](x, axis=-1, keepdims=True) if x.size else 0
            else:
                result = _VPU[name](*args)
            dst[:] = result
        n = dst.size
        count = _ceil(n, hw.vpu_width)
        if reduce:
            count += (min(args[0].shape[-1], hw.vpu_width) - 1).bit_length()
        self.vectors += count
        stalls = 0
        if hw.sram:
            read = hw.bank_conflict_penalty * hw.sram.contiguous(sources, n, width=hw.vpu_width)
            write = hw.bank_conflict_penalty * hw.sram.contiguous([i.dst], n, write=True, width=hw.vpu_width)
            self.bank += read
            self.bank_write += write
            stalls = read + write
        cycles = hw.vpu_op_latency + count + stalls
        self.vpu += cycles
        self.engine.issue(
            self.cid,
            "VPU",
            "npu.vpu_" + name,
            cycles,
            asynchronous=core.in_bundle,
            block=self.idx,
            bundle=d.get("bundle"),
            bank_stall_cycles=stalls,
        )
