"""Binary-only execution. A dispatch supplies per-rank physical cores and offsets."""

from dataclasses import asdict, replace
from itertools import product
from math import prod
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .events import EventEngine
from .fabric import FabricEngine, NPUFabricConfig
from .isa import Program
from .memory import Transfers
from .sram import NPUSRAMConfig
from .stats import GraphStats, NPUMatMulStats, NPUSimStats, TileProgramStats
from .units import _VPU


class HazardError(RuntimeError):
    pass


class Core:
    def __init__(self, capacity):
        self.vmem = bytearray(capacity)
        self.pending = {}
        self.outputs = {}
        self.resident = {}
        self.regs = {}
        self.pc = 0
        self.chain = 0
        self.bundle_id = None
        self.bundle = []
        self.count = 0
        self.accesses = None
        self.in_bundle = False
        self.unit = None

    def view(self, addr, shape, *, pitch=None, write=False):
        if any(n <= 0 for n in shape):
            raise ValueError("Invalid tensor shape")
        physical = (*shape[:-1], pitch or shape[-1])
        end = addr + 4 * prod(physical)
        if addr < 0 or addr % 4 or end > len(self.vmem) or physical[-1] < shape[-1]:
            raise MemoryError(f"VMEM out of bounds at PC {self.pc}: {addr}..{end}")
        if self.accesses is not None:
            self.accesses.append(("W" if write else "R", addr, end))
        for _, spans, _ in self.pending.values():
            if any(lo < end and addr < hi for lo, hi in spans):
                raise HazardError(f"Missing WAIT at PC {self.pc} (VMEM {addr})")
        for _, (lo, hi), _ in self.outputs.values():
            if write and lo < end and addr < hi:
                raise HazardError(f"Output slot still in flight at PC {self.pc}")
        for lo, hi, writer, pc, unit in self.bundle:
            if pc != self.pc and unit != self.unit and lo < end and addr < hi and (write or writer):
                raise HazardError(f"Conflicting VLIW access at PC {self.pc}")
        if self.in_bundle:
            self.bundle.append((addr, end, write, self.pc, self.unit))
        return np.frombuffer(self.vmem, np.float32, prod(physical), addr).reshape(physical)[..., : shape[-1]]


class NPUSimulator(Transfers):
    """A simulator instance can be reused. load_binary accepts bytes or a file path."""

    def __init__(self, hw_config=None):
        self.config = hw_config

    def load_binary(self, binary):
        if isinstance(binary, (str, Path)):
            binary = Path(binary).read_bytes()
        self.program = Program.decode(binary)
        self.h = self.program.header
        self.bindings = {}
        return self

    def bind_inputs(self, *args, **kw):
        if len(args) == 1 and isinstance(args[0], dict):
            self.bindings = dict(args[0])
        else:
            self.bindings = dict(zip(self.h["args"], args))
        if len(args) > len(self.h["args"]) and not isinstance(args[0], dict):
            raise ValueError("Too many kernel arguments")
        self.bindings.update(kw)
        if any(k not in self.h["args"] and v is not None for k, v in self.bindings.items()):
            raise ValueError("Unknown kernel argument")
        return self

    def read_output(self, name=None):
        return self.mem[self.h["outputs"][0] if name is None else name]

    def _run_entries(self, trace, max_steps):
        # Linked entry points have local PCs. Launch fences make intermediate
        # HBM bindings ready for the next entry, even across different grids.
        arrays = {}
        for k, shape in enumerate(self.h["shapes"]):
            val = self.bindings[k]
            if tuple(val.shape) != tuple(shape):
                raise ValueError("Unexpected model input shape")
            arrays[k] = val.detach().cpu().numpy() if hasattr(val, "detach") else val
        entries = self.h["entries"]
        last_use = {key: j for j, e in enumerate(entries) for key in e["inputs"].values()}
        self.history = [] if trace else None
        records = []
        for j, entry in enumerate(entries):
            start = entry["start"]
            part = Program(entry["program"], self.program.code[start : start + entry["size"]])
            part.verify()
            output = part.header["outputs"][0]
            bound = {name: arrays[key] for name, key in entry["inputs"].items()}
            out = np.empty(entry["shape"], np.float32)
            child = NPUSimulator(self.config)
            child.program, child.h = part, part.header
            child.bind_inputs({**bound, output: out})
            record = child.run(grid=entry["grid"], trace=trace, max_steps=max_steps)
            if trace:
                self.history.extend((core, pc + start, op, operands) for core, pc, op, operands in child.history)
                record = replace(
                    record,
                    timeline=tuple(
                        replace(e, pc=e.pc + start) if e.pc is not None else e for e in record.timeline
                    ),
                )
            records.append(record)
            arrays[len(self.h["args"]) + j] = out
            for key in entry["inputs"].values():
                if last_use[key] == j and key not in self.h["outputs"]:
                    arrays.pop(key, None)
        self.mem = arrays
        return GraphStats(tuple(records))

    def _reset(self, trace):
        h = self.h
        config = dict(
            num_cores=1,
            fabric=None,
            sram=None,
            dma_channels=1,
            dma_queue_depth=0,
            vpu_op_latency=0,
            mxu_dim=16,
            bank_conflict_penalty=1,
        )
        config.update(h["hw"])
        if self.config is not None:
            config.update(asdict(self.config))
        if config["sram"]:
            config["sram"] = NPUSRAMConfig(**config["sram"])
        if config["fabric"]:
            config["fabric"] = NPUFabricConfig(**config["fabric"])
        hw = self.hw = SimpleNamespace(**config)
        if not 0 <= h["vmem"] <= hw.vmem_size_bytes:
            raise MemoryError("VMEM overflow")
        self.report = h.get("report", {})
        if hw.fabric:
            self.engine = FabricEngine(hw, trace=trace, routing=self.report.get("noc_routing", "xy"))
        else:
            self.engine = EventEngine(
                hw.num_cores, trace=trace, dma_channels=hw.dma_channels, dma_queue_depth=hw.dma_queue_depth
            )
        self.cores = [Core(h["vmem"]) for _ in range(hw.num_cores)]
        self.scratch = bytearray(h.get("spill", 0))
        self.messages = {}
        self.history = [] if trace else None
        self.reused = self.a_loads = self.b_loads = self.multicast_saved = 0
        self.output_wait = self.shared_read = self.bank_write = self.vectors = 0
        self.compute = self.wait = self.bank = self.epilogue = self.store = 0
        self.reduce = self.reduce_bytes = self.stage = self.peak_shared = 0
        self.read = self.written = self.macs = self.microtiles = self.vpu = 0
        self.spill_read = self.spill_written = self.spill_cycles = self.reread = 0
        self.panels = {}
        self.mem = {}
        for name in h["args"]:
            val = self.bindings.get(name, h.get("scalars", {}).get(name))
            shape = h.get("shapes", {}).get(name)
            if name in h["outputs"] and val is None and not shape and h.get("length") in self.bindings:
                scalar = any(
                    inst.desc.get("scalar") and inst.desc.get("hbm_param") == name for inst in self.program.code
                )
                size = int(self.bindings[h["length"]])
                if scalar:
                    size = (size + h["block"] - 1) // h["block"]
                shape = [size]
            if name in h["outputs"] and val is None and shape:
                val = np.zeros(shape, np.float32)
            if val is None:
                raise ValueError(f"Missing binding {name}")
            if hasattr(val, "detach"):
                val = val.detach().cpu().numpy()
            if shape and tuple(np.shape(val)) != tuple(shape):
                raise ValueError(
                    "Expected bias shape" if name == "bias" else f"Expected static shapes for {name}"
                )
            if name in h.get("scalars", {}) and val != h["scalars"][name]:
                raise ValueError(f"Static argument {name} changed")
            self.mem[name] = np.array(val, dtype=np.float32, copy=True) if np.ndim(val) else val
        self.length = self.mem.get(h.get("length"))
        self.packed = {}
        # Packing is a host binding convention, outside simulated DMA time.
        for name, (rows, cols) in h.get("packing", {}).items():
            src = self.mem[name]
            padded = np.pad(src, ((0, -len(src) % rows), (0, -src.shape[1] % cols)))
            tiles = padded.reshape(len(padded) // rows, rows, -1, cols)
            self.packed[name] = tiles.transpose(0, 2, 1, 3).copy()
        self.wave = None
        self.broadcasts = {}

    def run(self, *, grid=1, trace=False, max_steps=10_000_000):
        if "entries" in self.h:
            return self._run_entries(trace, max_steps)
        self._reset(trace)
        grid = self.h.get("grid", grid)
        g = (grid,) if isinstance(grid, int) else tuple(grid)
        if not 1 <= len(g) <= 3 or any(int(n) <= 0 for n in g):
            raise ValueError("Invalid grid")
        self.grid = g + (1,) * (3 - len(g))
        jobs = self.h.get("jobs")
        if jobs is None:
            jobs = (
                dict(cores=[idx % len(self.cores)], slots=[0], tile=pid[:2], pid=pid)
                for idx, pid in enumerate(product(*(range(x) for x in self.grid)))
            )
        steps = 0
        for idx, job in enumerate(jobs):
            self.idx, self.job = idx, job
            if job.get("wave") != self.wave:
                self.wave = job["wave"]
                self.broadcasts.clear()
            self.ids, self.tile = job["cores"], tuple(job["tile"])
            self.pid = job.get("pid", (*self.tile, 0))
            if len(set(self.ids)) != len(self.ids) or not all(0 <= k < len(self.cores) for k in self.ids):
                raise ValueError("Invalid core mapping")
            for k in self.ids:
                self.cores[k].regs.clear()
                self.cores[k].count += 1
            pc, loops = 0, []
            while True:
                steps += 1
                if steps > max_steps:
                    raise HazardError("Instruction budget exceeded (possible deadlock)")
                i = self.program.code[pc]
                d = i.desc
                self.rank = rank = d.get("rank", 0)
                if rank < 0 or rank >= len(self.ids):
                    raise ValueError(f"Invalid rank at PC {pc}")
                self.cid = self.ids[rank]
                self.slot = job["slots"][rank]
                self.core = core = self.cores[self.cid]
                core.pc = pc
                core.in_bundle = "bundle" in d
                if core.in_bundle:
                    if core.bundle_id is not None and core.bundle_id != d["bundle"]:
                        raise HazardError(f"Missing bundle barrier at PC {pc}")
                    core.bundle_id = d["bundle"]
                core.unit = i.op.split(".")[0] if not i.op.startswith("DMA") else i.op
                self.engine.pc, self.engine.operands = pc, i.operands
                self.engine.instruction = i.op
                self.engine.accesses = []
                if trace:
                    core.accesses = self.engine.accesses
                    if i.op == "REDUCE.ADD.F32":
                        self.cores[self.ids[d["peer"]]].accesses = self.engine.accesses
                if self.history is not None:
                    self.history.append((self.cid, pc, i.op, i.operands))
                pc += 1
                if i.op == "HALT":
                    break
                if i.op == "LOOP":
                    loops.append([pc, i.imm, i.dst])
                    core.regs[i.dst] = d.get("start", 0)
                elif i.op == "ENDLOOP":
                    head, count, reg = loops[-1]
                    if count > 1:
                        core.regs[reg] += self.program.code[head - 1].desc.get("step", 1)
                        loops[-1][1] -= 1
                        pc = head
                    else:
                        loops.pop()
                elif i.op == "BR":
                    if not i.flags or bool(core.regs[i.a]) == (i.flags == 1):
                        pc = i.imm
                else:
                    self.issue(i)
            for k in self.ids:
                state = self.cores[k]
                if state.pending or state.bundle:
                    raise HazardError("HALT with unsynchronized DMA or bundle")
        if self.messages:
            raise HazardError("Unmatched SEND")
        for state in self.cores:
            for _, _, commit in state.outputs.values():
                commit()
        if self.hw.fabric:
            self.engine.finish()
            self.wait, self.output_wait = self.engine.input_wait, self.engine.output_wait
        for name in self.h["outputs"]:
            dst = self.bindings.get(name)
            if hasattr(dst, "detach"):
                import torch

                dst.copy_(torch.from_numpy(self.mem[name]).to(device=dst.device, dtype=dst.dtype))
            elif dst is not None:
                dst[...] = self.mem[name]
        return self.stats()

    def issue(self, i):
        op, d = i.op, i.desc
        c, core, e = self.cid, self.core, self.engine
        r = core.regs
        if "shape" in d and op in ("ADD", "SUB", "MUL", "DIV", "REM", "SHL"):
            return self.vector(i)
        if op == "NOP":
            return
        if op == "GET_PID":
            r[i.dst] = self.pid[i.imm]
        elif op == "MOV":
            r[i.dst] = d.get("value", i.imm) if not i.flags else r[i.a]
        elif op in ("ADD", "SUB", "MUL", "DIV", "REM", "SHL", "CMP"):
            x, y = r[i.a], r[i.b]
            r[i.dst] = {
                "ADD": lambda: x + y,
                "SUB": lambda: x - y,
                "MUL": lambda: x * y,
                "DIV": lambda: x // y,
                "REM": lambda: x % y,
                "SHL": lambda: x << y,
                "CMP": lambda: _VPU[d.get("predicate", "cmplt")](x, y).item(),
            }[op]()
        elif op == "WAIT_OUTPUT":
            prev = core.outputs.pop(self.slot, None)
            self.output_wait += e.begin_output(c, self.tile, self.slot, prev[0] if prev else 0)
            if prev:
                prev[2]()
            core.chain = 0
        elif op == "WAIT":
            if i.token not in core.pending:
                raise HazardError(f"Unmatched WAIT at PC {core.pc}")
            ready, _, write = core.pending.pop(i.token)
            self.wait += e.wait(c, ready, tile=self.tile, k_tile=d.get("k_tile"), slot=d.get("slot"))
            write()
        elif op in ("SYNC.BARRIER", "FENCE"):
            e.barrier(self.ids, drain=not d.get("group"))
            for k in self.ids:
                state = self.cores[k]
                state.bundle.clear()
                state.bundle_id = None
                if op == "FENCE":
                    for _, _, commit in (*state.pending.values(), *state.outputs.values()):
                        commit()
                    state.pending.clear()
                    state.outputs.clear()
        elif op.startswith("DMA."):
            self.dma(i)
        elif op.startswith("MXU."):
            self.mxu(i)
        elif op in ("REDUCE.ADD.F32", "SEND", "RECV"):
            self.network(i)
        else:
            self.vector(i)

    def stats(self):
        e, hw = self.engine, self.hw
        clocks = e.core_cycles
        common = dict(
            vmem_used_bytes=self.h["vmem"],
            vmem_capacity_bytes=hw.vmem_size_bytes,
            bank_write_stall_cycles=self.bank_write,
            dma_queue_stall_cycles=e.queue_stalls,
            resource_stats=e.resource_stats,
            timeline=e.timeline,
        )
        if self.h["counters"] == "vector":
            return NPUSimStats(
                prod(self.grid),
                max(clocks),
                sum(x.busy_cycles for x in e.resource_stats if x.resource != "CTRL"),
                self.read,
                self.written,
                self.vectors,
                bank_read_stall_cycles=self.bank,
                spill_storage_bytes=len(self.scratch),
                spill_bytes_written=self.spill_written,
                spill_bytes_read=self.spill_read,
                spill_cycles=self.spill_cycles,
                input_reread_bytes=self.reread,
                **common,
            )
        common.update(
            total_cycles=max(clocks),
            core_cycles=clocks,
            mxu_compute_cycles=self.compute,
            hbm_bytes_read=self.read,
            hbm_bytes_written=self.written,
        )
        if self.h["counters"] == "tile":
            return TileProgramStats(
                **common,
                grid=self.grid,
                programs_executed=prod(self.grid),
                vpu_compute_cycles=self.vpu,
                bank_read_stall_cycles=self.bank,
            )
        return NPUMatMulStats(
            **common,
            **self.report,
            core_tile_counts=tuple(c.count for c in self.cores),
            bank_conflict_stall_cycles=self.bank,
            dma_wait_stall_cycles=self.wait,
            epilogue_cycles=self.epilogue,
            store_cycles=self.store,
            reduction_cycles=self.reduce,
            reduction_bytes=self.reduce_bytes,
            shared_sram_used_bytes=self.peak_shared,
            shared_load_cycles=self.stage,
            shared_bytes_read=self.shared_read,
            executed_macs=self.macs,
            mxu_tiles=self.microtiles,
            vmem_reused_bytes=self.reused,
            a_loads=self.a_loads,
            b_loads=self.b_loads,
            output_wait_cycles=self.output_wait,
            hbm_wait_cycles=getattr(e, "hbm_wait", 0),
            link_wait_cycles=getattr(e, "link_wait", 0),
            noc_bytes=getattr(e, "link_bytes", 0),
            multicast_saved_bytes=self.multicast_saved,
        )
