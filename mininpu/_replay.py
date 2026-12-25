"""Logical ISA replay for the bit-exact checker.

The generator can run alone or in lockstep with native instruction writebacks.
Only the binary and initial bindings flow into the reference. Physical banking,
packing and timing are intentionally absent from the logical tensor operations.
"""

import operator
import struct
from math import prod

import numpy as np

from . import _ieee as fp
from .reference import BitMismatch, _bits, _map, _product, assert_bit_exact, cast

_FLOAT = ("f32", "f16", "bf16")
_INTEGER = {"i32": np.int32, "i64": np.int64, "i1": np.bool_}
_SCALAR = {
    "ADD": operator.add,
    "SUB": operator.sub,
    "MUL": operator.mul,
    "DIV": operator.floordiv,
    "REM": operator.mod,
    "SHL": operator.lshift,
    "AND": operator.and_,
    "OR": operator.or_,
    "XOR": operator.xor,
    "cmplt": operator.lt,
    "cmple": operator.le,
    "cmpeq": operator.eq,
    "cmpne": operator.ne,
    "cmpgt": operator.gt,
    "cmpge": operator.ge,
}
_SKIP = {"NOP", "SYNC.BARRIER", "FENCE", "DMA.STAGE", "WAIT_OUTPUT", "WAIT"}


def _lane(values, dtype):
    if dtype in _INTEGER:
        return np.asarray(values, _INTEGER[dtype])
    if dtype == "f32":
        # A typed numerical transfer quiets an sNaN while retaining its sign
        # and payload. Raw transfers (e.g. vector BITCAST) bypass this step.
        bits = _bits(values)
        nan = (bits & fp.MAG) > fp.INF
        if np.any(nan):
            bits = np.where(nan, bits | np.uint32(0x00400000), bits)
        return bits.view(np.float32)
    return cast(values, dtype).astype(np.float32, copy=False)


def _region(array, origin, shape):
    """Intersection of an HBM tensor and a possibly padded logical tile."""
    ext, local = [], []
    for start, count, size in zip(origin, shape, array.shape, strict=True):
        lo, hi = max(0, -start), min(count, size - start)
        if hi <= lo:
            return None
        local.append(slice(lo, hi))
        ext.append(slice(start + lo, start + hi))
    return tuple(ext), tuple(local)


def _load(array, origin, shape, fill=0):
    out = np.full(shape, fill, dtype=array.dtype)
    region = _region(array, origin, shape)
    if region:
        src, dst = region
        out[dst] = array[src]
    return out


def _args(i, v, regs):
    d = i.desc
    args = []
    for j, addr in enumerate((i.a, i.b, i.c, i.token)[: d.get("arity", len(d.get("inputs", ())))]):
        key = str(j)
        if key in d.get("constants", {}):
            arg = d["constants"][key]
        elif (d.get("scalar_result") and "inputs" not in d) or key in d.get("registers", {}):
            arg = regs[addr]
        else:
            arg = v[addr]
            if "inputs" in d:
                arg = arg.reshape(d["inputs"][j])
        args.append(arg)
    return args


class Replay:
    def __init__(self, sim, config, limit, pc_offset=0, *, verify_pe=False):
        self.h = sim.h
        self.code = sim.program.code
        self.grid = sim.grid
        self.config = config
        self.mem = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in sim.mem.items()}
        self.length = sim.length
        self.limit = limit
        self.offset = pc_offset
        self.verify_pe = verify_pe
        self.pending = None
        self.operands = None
        self.steps = self._steps()

    def _steps(self):
        jobs = self.h.get("jobs")
        if jobs is None:
            jobs = (
                {"pid": pid, "cores": [idx % self.config.get("num_cores", 1)]}
                for idx, pid in enumerate(np.ndindex(self.grid))
            )
        for idx, job in enumerate(jobs):
            self.start = idx * self.h.get("block", 0)
            self.pid = tuple(job["pid"] if "pid" in job else [*job["tile"], 0])
            self.spill = np.zeros(self.h.get("spill", 0) // 4, np.float32)
            self.buffers = [{} for _ in job["cores"]]
            self.regs = [{} for _ in job["cores"]]
            pc, loops = 0, []
            while True:
                if self.limit <= 0:
                    raise RuntimeError("Reference instruction budget exceeded")
                self.limit -= 1
                i = self.code[pc]
                op, d = i.op, i.desc
                rank = d.get("rank", 0)
                r = self.regs[rank]
                self.core = job["cores"][rank]
                self.pc = self.offset + pc
                self.context = f"PC {self.pc} {op} core {self.core} pid {self.pid}"
                if "k_tile" in d:
                    self.context += f" K tile {d['k_tile']}"
                pc += 1
                if op == "HALT":
                    break
                if op in _SKIP:
                    continue
                if op == "LOOP":
                    r[i.dst] = d.get("start", 0)
                    loops.append((pc, i.imm, i.dst, d.get("step", 1)))
                elif op == "ENDLOOP":
                    head, remaining, reg, step = loops.pop()
                    if remaining > 1:
                        r[reg] += step
                        pc = head
                        loops.append((head, remaining - 1, reg, step))
                elif op == "BR":
                    if i.flags == 0 or bool(r[i.a]) == (i.flags == 1):
                        pc = i.imm
                elif op in ("GET_PID", "GET_GRID"):
                    r[i.dst] = (self.pid if op == "GET_PID" else self.grid)[i.imm]
                elif op == "MOV":
                    if i.flags:
                        r[i.dst] = r[i.a]
                    elif "param" in d:
                        r[i.dst] = self.mem[d["param"]]
                    else:
                        r[i.dst] = d.get("value", i.imm)
                elif "shape" not in d and (op in _SCALAR or op == "CMP"):
                    key = d.get("predicate", "cmplt") if op == "CMP" else op
                    r[i.dst] = _SCALAR[key](r[i.a], r[i.b])
                else:
                    yield from self._issue(i, job, self.buffers[rank], r)

    def _issue(self, i, job, v, regs):
        op, d = i.op, i.desc
        if "sources" in d:
            # Read original dense bindings, regardless of DMA reuse or packing.
            row, col = job["origin"]
            m, n = job["extent"]
            k, width = d["origin"], d["width"]
            a, b = d["sources"]
            v[i.dst] = _load(self.mem[a], (row, k), (m, width))
            v[i.a] = _load(self.mem[b], (k, col), (width, n))
        elif op in ("DMA.LD.2D", "DMA.ST.2D", "DMA.ST.2D.ASYNC"):
            array = self.mem[d["binding"]]
            if "shape" in d:
                shape = d["shape"]
                pos = d["origin"] if "origin" in d else [int(regs[a]) for a in d["coords"]]
            else:
                shape, pos = job["extent"], job["origin"]
                if d.get("column"):
                    shape, pos = shape[1:], pos[1:]
            if op == "DMA.LD.2D":
                v[i.dst] = _lane(_load(array, pos, shape, d.get("other", 0)), d.get("dtype", "f32"))
            else:
                region = _region(array, pos, shape)
                if region:
                    dst, src = region
                    array[dst] = _lane(v[i.dst][src], d.get("dtype", "f32"))
        elif op in ("DMA.LD.ASYNC", "DMA.ST.ASYNC", "DMA.SPILL", "DMA.RELOAD"):
            self._linear(i, v)
        elif op in ("DMA.GATHER", "DMA.SCATTER") or op.startswith("ATOMIC."):
            self._indexed(i, v, regs)
        elif op in ("DMA.LD.BLOCK", "DMA.ST.BLOCK"):
            self._blocked(i, v, regs)
        elif op == "MXU.ZERO":
            v[i.dst] = np.zeros(job["extent"], np.float32)
        elif op in ("MXU.MATMUL", "MXU.MMA", "MXU.BATCH"):
            k = d["width"]
            a, b = v[i.a][..., :k], v[i.b][..., :k, :]
            part = _product(a, b, self.config.get("pe_mac", "mul_add"))
            if i.flags & 1 or op == "MXU.MMA":
                part = _map(fp.add, v[i.dst], part)
            v[i.dst] = part
            # MXU.BATCH issues one writeback per broadcast batch coordinate.
            context = self.context
            for batch in np.ndindex(part.shape[:-2]):
                if batch:
                    self.context = f"{context} batch {batch}"
                if self.verify_pe:
                    groups = part.shape[:-2]
                    m, n = part.shape[-2:]
                    self.operands = (
                        np.broadcast_to(_bits(a), groups + (m, k))[batch],
                        np.broadcast_to(_bits(b), groups + (k, n))[batch],
                    )
                    self.partials = {}
                    self.remaining = m * n * k
                yield part[batch]
        elif op == "REDUCE.ADD.F32":
            v[i.dst] = _map(fp.add, v[i.dst], self.buffers[d["peer"]][i.a])
            yield v[i.dst]
        else:
            if "stride" in d:
                args = [v[i.a], v[i.b] if "rhs_stride" in d else d["constants"]["1"]]
                shape = tuple(job["extent"])
            else:
                args = _args(i, v, regs)
                shape = tuple(d.get("shape", ()))
            dtype = d.get("dtype", "f32")
            result = self._vector(i, args, shape)
            value = np.broadcast_to(result, shape)
            if op != "BITCAST" or d.get("scalar_result"):
                value = _lane(value, dtype)
            if d.get("scalar_result"):
                regs[i.dst] = value.item()
            else:
                v[i.dst] = value
            if dtype in _FLOAT:
                yield value

    def _linear(self, i, v):
        d = i.desc
        count = d["tile_elems"]
        start = (0 if d.get("repeat") else self.start) + d.get("tile_offset", 0)
        valid = count if self.length is None else max(0, min(count, int(self.length) - start))
        if "spill_offset" in d:
            array, start = self.spill, d["spill_offset"] // 4
        else:
            array = self.mem[d["hbm_param"]].reshape(-1)
            if d.get("scalar") or d.get("broadcast_row"):
                start, valid = (0 if d.get("repeat") else self.pid[0]), 1
        region = array[start : start + valid]
        if i.op in ("DMA.LD.ASYNC", "DMA.RELOAD"):
            out = np.full(count, d.get("other", 0), np.float32)
            if d.get("broadcast_row") and region.size:
                out.fill(region[0])
            else:
                out[: region.size] = region
            v[i.dst] = out
        else:
            region[:] = v[i.dst].reshape(-1)[: region.size]

    def _blocked(self, i, v, regs):
        d = i.desc
        array = self.mem[d["binding"]]
        shape = d["shape"]
        base, *coords = (int(regs[j]) for j in d["coords"])
        dims, strides, origin = np.asarray(coords).reshape(3, len(shape)).tolist()
        load = i.op == "DMA.LD.BLOCK"
        tile = np.full(shape, np.nan if d.get("nan") else 0, array.dtype) if load else v[i.dst]
        for lane in np.ndindex(*shape):
            pos = [lo + offset for lo, offset in zip(origin, lane)]
            if any(not 0 <= p < n for p, n in zip(pos, dims)):
                continue
            address = base + sum(p * stride for p, stride in zip(pos, strides))
            if load:
                tile[lane] = array.flat[address]
            else:
                array.flat[address] = _lane(tile[lane], d["dtype"])
        if load:
            v[i.dst] = _lane(tile, d["dtype"])

    def _indexed(self, i, v, regs):
        d = i.desc
        shape = tuple(d["shape"])
        array = self.mem[d["binding"]]
        args = iter(_args(i, v, regs))
        indices = next(args) if d.get("indexed") else None
        load = i.op == "DMA.GATHER"
        atomic = i.op.startswith("ATOMIC.")
        data = None if load else np.broadcast_to(next(args), shape)
        if i.op == "ATOMIC.CAS":
            replacement = np.broadcast_to(next(args), shape)
        mask = np.broadcast_to(next(args), shape) if d.get("masked") else None
        if load or atomic:
            out = np.broadcast_to(_lane(next(args, 0), d["dtype"]), shape).copy()
        axis = d.get("axis", -1)
        if axis >= 0 and d.get("select"):
            if not load or mask is not None:
                raise NotImplementedError(self.context)
            out = np.take(array, indices, axis=axis)
        else:
            if indices is not None:
                indices = np.broadcast_to(indices, shape)
            for linear, pos in enumerate(np.ndindex(shape)):
                if mask is not None and not mask[pos]:
                    continue
                offset = linear if indices is None else int(indices[pos])
                if axis >= 0:
                    coords = (*pos[:axis], offset, *pos[axis + 1 :])
                    offset = np.ravel_multi_index(coords, array.shape)
                if offset < 0 or offset >= array.size:
                    raise IndexError(f"{self.context} HBM index {offset}")
                if load or atomic:
                    out[pos] = array.flat[offset]
                if not load:
                    value = data[pos].item()
                    if atomic:
                        old = out[pos].item()
                        op = i.op.split(".")[1]
                        if op == "CAS":
                            value = replacement[pos] if old == value else old
                        elif op == "ADD" and d["dtype"] == "f32":
                            value = _map(fp.add, old, value)
                        elif op != "XCHG":
                            value = {"MIN": min, "MAX": max, **_SCALAR}[op](old, value)
                    array.flat[offset] = _lane(value, d["dtype"])
        if load or atomic:
            value = _lane(out, d["dtype"])
            if d.get("scalar_result"):
                regs[i.dst] = value.item()
            else:
                v[i.dst] = value

    def _vector(self, i, args, shape):
        op, d = i.op, i.desc
        if op == "VFILL":
            return d["value"]
        if op == "VRANGE":
            return np.arange(prod(shape)).reshape(shape) + d.get("start", i.imm)
        if op in _SCALAR:
            return _SCALAR[op](*args)
        if op in ("COPY", "CAST", "VBROADCAST"):
            return args[0]
        if op == "BITCAST":
            dtype = np.int32 if d["dtype"] == "i32" else np.float32
            src = np.float32 if dtype == np.int32 else np.int32
            return np.asarray(args[0], src).view(dtype)
        if op == "TRANSPOSE":
            return args[0].T
        if op in ("GATHER", "SCATTER"):
            x, idx = args[:2]
            axis = d.get("axis", -1)
            # A smaller non-indexed extent selects the matching prefix.
            # Broadcasting would otherwise update untouched rows.
            if axis >= 0:
                prefix = tuple(slice(None) if i == axis else slice(n) for i, n in enumerate(idx.shape))
            if op == "GATHER":
                if d.get("select") or axis < 0:
                    return np.take(x, idx, axis=None if axis < 0 else axis)
                return np.take_along_axis(x[prefix], idx, axis)
            out = x.copy()
            if axis < 0:
                np.put(out, idx, args[2])
            else:
                np.put_along_axis(out[prefix], idx, args[2], axis)
            return out
        if op == "RESHAPE":
            return args[0].reshape(shape)
        if op == "FIRST":
            return args[0].reshape(prod(shape), -1)[:, 0].reshape(shape)
        if op == "REINDEX":
            coords = np.indices(shape)
            offsets = d.get("start", 0)
            for pos, stride, period in zip(coords, d["strides"], d.get("period", shape), strict=True):
                offsets = offsets + (pos % period) * stride
            return args[0].reshape(-1)[offsets]
        if op == "CAT":
            return np.concatenate(args, axis=d["axis"])
        name = op.removeprefix("VPU.V").removesuffix(".F32").lower()
        if name in _SCALAR and name.startswith("cmp"):
            return _SCALAR[name](*args)
        if name == "select":
            return np.where(*args)
        if name in ("isinf", "isnan"):
            mag = _bits(args[0]) & fp.MAG
            return mag == fp.INF if name == "isinf" else mag > fp.INF
        if name in ("round", "floor", "ceil", "trunc"):
            return _map(lambda x: fp.integral(x, name), args[0])
        if name in _ARITHMETIC:
            return _map(_ARITHMETIC[name], *args)
        if name.startswith("reduce_") or op in ("SCAN", "SORT", "TOPK", "ARGSORT"):
            x = args[0]
            axis = d.get("axis", x.ndim - 1)
            valid = x.shape[axis]
            if self.length is not None and x.ndim == 1:
                valid = max(0, min(valid, int(self.length) - self.start))
            if op in ("SORT", "TOPK", "ARGSORT"):
                return _sorted(x, axis, valid, shape, op, d)
            reduce = d["operation"] if op == "SCAN" else name.removeprefix("reduce_")
            if reduce in ("argmin", "argmax"):
                vals = x[:valid] if x.ndim == 1 else x
                choose = np.argmin if reduce == "argmin" else np.argmax
                return choose(vals, axis=axis).reshape(shape) if valid else 0
            scan = d if op == "SCAN" else None
            if reduce in ("all", "any") or x.dtype.kind in "biu":
                if reduce in ("sum", "prod", "min", "max", "all", "any"):
                    return _fold(x, axis, reduce, valid, scan, shape, integer=True)
            elif reduce in _FOLDS:
                return _fold(x, axis, reduce, valid, scan, shape)
        raise NotImplementedError(f"No bit-exact reference for {self.context}")

    def _expect(self, core, pc):
        if self.pending is None:
            self.pending = next(self.steps, None)
        if self.pending is None or (core, pc + self.offset) != (self.core, self.pc):
            raise AssertionError(f"Unexpected writeback at PC {pc + self.offset} core {core}")

    def check_pe(self, update):
        """Check the stream without retaining a trace or trusting native partial sums."""
        if update.preload:
            return
        self._expect(update.core, update.pc)
        if self.operands is None:
            raise AssertionError(f"Unexpected MAC at {self.context}")
        a, b = self.operands
        m, n, k = update.m, update.n, update.k
        step, before = self.partials.get((m, n), (0, 0))
        if k != step or k >= a.shape[1]:
            raise AssertionError(f"{self.context} ({m}, {n}) expected K={step}, got K={k}")
        x, y = int(a[m, k]), int(b[k, n])
        after = fp.fma(x, y, before) if self.config.get("pe_mac") == "fma" else fp.add(before, fp.mul(x, y))
        for field, bits in (("partial_in", before), ("partial_out", after)):
            actual = struct.unpack("<I", struct.pack("<f", getattr(update, field)))[0]
            if actual != bits:
                raise BitMismatch(f"{self.context} {field} K={k}", (m, n), actual, bits, 32)
        self.partials[m, n] = (step + 1, after)
        self.remaining -= 1

    def check(self, core, pc, values):
        """Consume one independent result per native numeric writeback."""
        self._expect(core, pc)
        if self.operands is not None and self.remaining:
            raise AssertionError(f"{self.context} missing {self.remaining} MACs")
        assert_bit_exact(values.reshape(self.pending.shape), self.pending, name=self.context)
        self.pending = self.operands = None

    def finish(self, actual=None):
        if actual is None:
            for _ in self.steps:
                pass
        elif self.pending is not None or next(self.steps, None) is not None:
            raise AssertionError(f"Missing writeback at {self.context}")
        output = {}
        for name in self.h["outputs"]:
            expected = self.mem[name]
            if actual is not None:
                assert_bit_exact(actual[name], expected, name=f"HBM {name}")
            if self.h.get("dtypes", {}).get(name) == "f16":
                expected = expected.astype(np.float16)
            output[name] = expected
        return output


def _minimum(a, b):
    if (a & fp.MAG) > fp.INF or (b & fp.MAG) > fp.INF:
        return fp.NAN
    return b if fp.order(b) < fp.order(a) else a


def _sign(x):
    if (x & fp.MAG) > fp.INF:
        return fp.NAN
    return (x & fp.SIGN) | fp.ONE if x & fp.MAG else 0


_ARITHMETIC = {
    "add": fp.add,
    "sub": lambda x, y: fp.add(x, y ^ fp.SIGN),
    "mul": fp.mul,
    "div": fp.div,
    "fma": fp.fma,
    "neg": lambda x: x ^ fp.SIGN,
    "abs": lambda x: x & fp.MAG,
    "reciprocal": lambda x: fp.div(fp.ONE, x),
    "sqrt": fp.sqrt,
    "rsqrt": lambda x: fp.div(fp.ONE, fp.sqrt(x)),
    "fmod": fp.fmod,
    "sign": _sign,
    "max": fp.maximum,
    "min": _minimum,
    "maxnum": lambda x, y: fp.maximum(x, y, True),
}
_FOLDS = {
    "sum": (0, fp.add),
    "mean": (0, fp.add),
    "prod": (fp.ONE, fp.mul),
    "min": (fp.INF, _minimum),
    "max": (fp.INF | fp.SIGN, fp.maximum),
}


def _sorted(x, axis, valid, shape, op, desc):
    """Order NaNs last in ascending order. Stable ties include the two zeros."""
    indices = op == "ARGSORT"
    out = np.zeros(shape, dtype=np.int64 if indices else x.dtype)
    rows = np.moveaxis(x, axis, -1)
    dst = np.moveaxis(out, axis, -1)
    for group in np.ndindex(rows.shape[:-1]):
        row = rows[group]
        if row.dtype.kind == "f":
            # The first component places all NaNs in one tie group.
            words = row.view(np.uint32)
            keys = [(1, 0) if (w & fp.MAG) > fp.INF else (0, fp.order(w)) for w in words.tolist()]
        else:
            keys = row.tolist()
        chosen = sorted(range(valid), key=keys.__getitem__, reverse=bool(desc.get("descending")))
        chosen = chosen[: dst.shape[-1]]
        if not desc.get("sorted", True):
            chosen.sort()
        dst[group][: len(chosen)] = chosen if indices else row[chosen]
        if indices and valid:
            dst[group][len(chosen) :] = -1
    return out


def _integer_fold(operation, dtype):
    if operation in ("min", "max"):
        low, high = (0, 1) if dtype.kind == "b" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
        return (low, max) if operation == "max" else (high, min)
    if operation in ("sum", "prod") and dtype.kind != "b":
        limit = 1 << (dtype.itemsize * 8 - 1)
        fn = operator.add if operation == "sum" else operator.mul
        return int(operation == "prod"), lambda a, b: (fn(a, b) + limit) % (2 * limit) - limit
    return {
        "sum": (0, operator.add),
        "prod": (1, operator.mul),
        "all": (True, lambda a, b: bool(a and b)),
        "any": (False, lambda a, b: bool(a or b)),
    }[operation]


def _fold(x, axis, operation, valid, scan, shape, *, integer=False):
    """Reduce each line in logical lane order, rounding after every step."""
    rows = np.moveaxis(x, axis, -1)
    if not integer:
        rows = rows.view(np.uint32)
    result = np.zeros_like(rows)
    initial, combine = _integer_fold(operation, x.dtype) if integer else _FOLDS[operation]
    if valid:
        for group in np.ndindex(rows.shape[:-1]):
            acc = initial
            for t in range(valid):
                j = valid - 1 - t if scan and scan.get("reverse") else t
                before = acc
                acc = combine(acc, rows[group][j].item())
                if scan:
                    result[group][j] = before if scan.get("exclusive") else acc
            if not scan:
                if operation == "mean":
                    acc = fp.div(acc, int(np.float32(valid).view(np.uint32)))
                result[group] = acc
    values = np.moveaxis(result if integer else result.view(np.float32), -1, axis)
    if values.size != prod(shape):
        values = values.take(0, axis=axis)
    return values.reshape(shape)
