"""Binary-only execution. A dispatch supplies per-rank physical cores and offsets."""

from dataclasses import asdict, replace
from math import prod
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .events import PE_DATAFLOWS, PEUpdate, decode_events, decode_resources, validate_dma
from .fabric import NPUFabricConfig
from .hardware import NPUHardwareSpec, normalize_core_config
from .isa import Program
from .options import CONTENTION_FIELDS, NPUSimulationOptions
from .sram import NPUSRAMConfig
from .stats import GraphStats, NPUMatMulStats, NPUSimStats, TileProgramStats


# BF16 is carried losslessly in the upper half of FP32 storage lanes.
_STORAGE = {"i1": np.bool_, "i32": np.int32, "i64": np.int64,
            "f16": np.float16, "bf16": np.float32, "f32": np.float32}


def _check_dtype(name, value, dtype, *, storage=False):
    expected = "bfloat16" if dtype == "bf16" and not storage else np.dtype(_STORAGE[dtype]).name
    actual = str(value.dtype).removeprefix("torch.")
    if actual != expected:
        raise TypeError(f"Expected {expected} for {name}, got {actual}")


class HazardError(RuntimeError):
    pass


class NPUSimulator:
    """A simulator instance can be reused. load_binary accepts bytes or a file path."""

    def __init__(self, hw_config=None):
        self.config = hw_config
        self._pc_offset = 0
        self._linked_storage = False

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
        name = self.h["outputs"][0] if name is None else name
        data = self.mem[name]
        if self.h.get("dtypes", {}).get(str(name)) == "f16":
            return data.astype(np.float16, copy=False)
        return data

    def read_torch_output(self, name=None):
        """Restore the declared tensor type without re-rounding BF16 NaN payloads."""
        import torch

        name = self.h["outputs"][0] if name is None else name
        data = self.read_output(name)
        if self.h.get("dtypes", {}).get(str(name)) == "bf16":
            raw = (data.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
            return torch.from_numpy(np.asarray(raw).view(np.int16)).view(torch.bfloat16)
        return torch.from_numpy(data)

    def _run_entries(self, options, reference_only=False):
        trace, on_pe_update = options.trace, options.on_pe_update
        # Linked entry points have local PCs. Launch fences make intermediate
        # HBM bindings ready for the next entry, even across different grids.
        arrays = {}
        dtypes = self.h.get("dtypes", {})
        for k, shape in enumerate(self.h["shapes"]):
            val = self.bindings[k]
            if tuple(val.shape) != tuple(shape):
                raise ValueError("Unexpected model input shape")
            dtype = dtypes.get(str(k), "f32")
            _check_dtype(k, val, dtype)
            if hasattr(val, "detach"):
                val = val.detach().cpu()
                val = (val.float() if dtype == "bf16" else val).numpy()
            arrays[k] = np.asarray(val, dtype=_STORAGE[dtype])
        entries = self.h["entries"]
        # Negative IDs describe shape-only aliases of an input or stage.
        # Account for their uses against the original allocation.
        roots = {}
        views = self.h.get("views", ())
        for i, view in enumerate(views, 1):
            key = view["source"]
            roots[-i] = roots[key] if key < 0 else key

        def resolve(key):
            if key >= 0:
                return arrays[key]
            return arrays[roots[key]].reshape(views[-key - 1]["shape"])

        last_use = {roots.get(key, key): j for j, e in enumerate(entries) for key in e["inputs"].values()}
        retained = {roots.get(k, k) for k in self.h["outputs"]}
        self.history = [] if trace else None
        records = []
        for j, entry in enumerate(entries):
            start = entry["start"]
            part = Program(entry["program"], self.program.code[start : start + entry["size"]])
            part.verify()
            output = part.header["outputs"][0]
            bound = {name: resolve(key) for name, key in entry["inputs"].items()}
            dtype = dtypes.get(str(len(self.h["args"]) + j), "f32")
            out = np.empty(entry["shape"], _STORAGE[dtype])
            child = NPUSimulator(self.config)
            child.program, child.h = part, part.header
            child._linked_storage = True
            child._pc_offset = start
            child.bind_inputs({**bound, output: out})
            callback = None
            if on_pe_update is not None:
                def callback(update, offset=start):
                    on_pe_update(update._replace(pc=update.pc + offset))

            if reference_only:
                out = child.reference(grid=entry["grid"], max_steps=options.max_steps)[output]
                record = None
            else:
                record = child.run(grid=entry["grid"], simulation=options, on_pe_update=callback)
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
                key = roots.get(key, key)
                if last_use[key] == j and key not in retained:
                    arrays.pop(key, None)
        arrays.update({k: resolve(k) for k in self.h["outputs"] if k < 0})
        self.mem = arrays
        if reference_only:
            return {k: arrays[k] for k in self.h["outputs"]}
        return GraphStats(tuple(records))

    def _bind(self):
        h = self.h
        config = dict(h["hw"])
        if self.config is not None:
            hardware = getattr(self.config, "hardware", self.config)
            config.update(hardware.v1_config() if isinstance(hardware, NPUHardwareSpec) else asdict(hardware))
        if config.get("pe_dataflow", "throughput") not in PE_DATAFLOWS:
            raise ValueError(f"pe_dataflow must be one of {PE_DATAFLOWS}")
        if config.get("pe_mac", "mul_add") not in ("mul_add", "fma"):
            raise ValueError("pe_mac must be 'mul_add' or 'fma'")
        validate_dma(config.get("dma_channels", 1), config.get("dma_queue_depth", 0))
        normalize_core_config(config)
        if self.config is not None:
            self.program.check_core_limits(config)
        # Older v1 images could omit entire components or embed a port switch.
        # Normalize a private copy, leaving the decoded image unchanged.
        layout = {} if config.get("sram") is None else dict(config["sram"])
        layout.pop("port_contention", None)
        config["sram"] = asdict(NPUSRAMConfig(**layout))
        fabric = {} if config.get("fabric") is None else config["fabric"]
        config["fabric"] = NPUFabricConfig(**fabric).v1_config()
        self.mem = {}
        for name in h["args"]:
            val = self.bindings.get(name, h.get("scalars", {}).get(name))
            shape = h.get("shapes", {}).get(name)
            dtype = h.get("dtypes", {}).get(name)
            if name in h["outputs"] and val is None and not shape and h.get("length") in self.bindings:
                scalar = any(
                    inst.desc.get("scalar") and inst.desc.get("hbm_param", inst.desc.get("binding")) == name
                    for inst in self.program.code
                )
                size = int(self.bindings[h["length"]])
                if scalar:
                    size = (size + h["block"] - 1) // h["block"]
                shape = [size]
            if name in h["outputs"] and val is None and shape:
                # BF16 values are already rounded by the DMA instruction.
                val = np.zeros(shape, _STORAGE.get(dtype, np.float32))
            elif dtype and hasattr(val, "dtype"):
                _check_dtype(name, val, dtype, storage=self._linked_storage)
            if val is None:
                raise ValueError(f"Missing binding {name}")
            if hasattr(val, "detach"):
                val = val.detach().cpu()
                val = (val.float() if dtype == "bf16" else val).numpy()
            if shape and tuple(np.shape(val)) != tuple(shape):
                raise ValueError(
                    "Expected bias shape" if name == "bias" else f"Expected static shapes for {name}"
                )
            if name in h.get("scalars", {}) and val != h["scalars"][name]:
                raise ValueError(f"Static argument {name} changed")
            internal = _STORAGE[dtype] if dtype in ("i32", "i64", "i1") else np.float32
            self.mem[name] = np.array(val, dtype=internal, copy=True, order="C") if np.ndim(val) else val
        self.length = self.mem.get(h.get("length"))
        if self.length is not None and (not isinstance(self.length, (int, np.integer)) or self.length < 0):
            raise ValueError("Vector length must be a nonnegative integer")
        self.packed = {}
        # Packing is a host binding convention, outside simulated DMA time.
        for name, (rows, cols) in h.get("packing", {}).items():
            src = self.mem[name]
            padded = np.pad(src, ((0, -len(src) % rows), (0, -src.shape[1] % cols)))
            tiles = padded.reshape(len(padded) // rows, rows, -1, cols)
            self.packed[name] = tiles.transpose(0, 2, 1, 3).copy()
        return config

    def _prepare(self, grid):
        grid = self.h.get("grid", grid)
        g = (grid,) if isinstance(grid, int) else tuple(grid)
        if not 1 <= len(g) <= 3 or any(int(n) <= 0 for n in g):
            raise ValueError("Invalid grid")
        self.grid = g + (1,) * (3 - len(g))
        if self.h["counters"] == "vector" and self.grid[1:] != (1, 1):
            raise ValueError("Contiguous vector kernels require a 1D grid")
        return self._bind()

    def reference(self, *, grid=1, max_steps=10_000_000):
        """Compute expected outputs by name, without running native code or modifying bindings."""
        from ._replay import Replay

        ref = NPUSimulator(self.config)
        ref.program, ref.h, ref.bindings = self.program, self.h, self.bindings
        ref._linked_storage = self._linked_storage
        if "entries" in self.h:
            return ref._run_entries(NPUSimulationOptions(max_steps=max_steps), reference_only=True)
        config = ref._prepare(grid)
        return Replay(ref, config, max_steps, self._pc_offset).finish()

    def run(self, *, grid=1, simulation: NPUSimulationOptions | None = None,
            trace=None, max_steps=None, on_pe_update=None, check_bits=None):
        """Run once. Explicit non-None keywords override the per-launch options."""
        options = NPUSimulationOptions.resolve(simulation, trace=trace, max_steps=max_steps,
                                               on_pe_update=on_pe_update, check_bits=check_bits)
        trace, check_bits = options.trace, options.check_bits
        max_steps, on_pe_update = options.max_steps, options.on_pe_update
        if "entries" in self.h:
            self._stats = self._run_entries(options)
            return self._stats
        try:
            from . import _native
        except ImportError as exc:
            raise RuntimeError("Build the C++ simulator with make -C mininpu") from exc
        config = self._prepare(grid)
        config["simulation"] = options.timing()
        detailed = config.get("pe_dataflow", "throughput") != "throughput"
        if check_bits:
            from ._replay import Replay

            reference = Replay(self, config, max_steps, self._pc_offset, verify_pe=detailed)
        observe = None
        if (on_pe_update is not None or (check_bits and detailed)) and self.h["counters"] != "vector":
            if not detailed:
                raise ValueError("on_pe_update requires output_stationary or weight_stationary")

            if on_pe_update is not None and config["simulation"]["mxu_input_model"] == "cycle":
                # Numeric verification runs synchronously. User updates use the
                # actual array clock once DMA and SRAM reservations are known.
                config["timed_pe"] = lambda *fields: on_pe_update(PEUpdate(*fields))

            def observe(*fields):
                update = PEUpdate(*fields)
                if check_bits:
                    reference.check_pe(update)
                if on_pe_update is not None and "timed_pe" not in config:
                    on_pe_update(update)

            if not check_bits and "timed_pe" in config:
                observe = None

        try:
            result = _native.run(
                self.h, self.program.code, config, self.mem, self.packed,
                int(self.length) if self.length is not None else -1, trace, self.grid, max_steps, observe,
                reference.check if check_bits else None,
            )
        except _native.HazardError as exc:
            raise HazardError(str(exc)) from exc
        if check_bits:
            expected = reference.finish(self.mem)
        self.history = result.pop("history") if trace else None
        self._stats = self._decode_stats(config, SimpleNamespace(**result))
        for name in self.h["outputs"]:
            dst = self.bindings.get(name)
            if hasattr(dst, "detach"):
                src = self.read_torch_output(name)
                dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
            elif dst is not None:
                dst[...] = self.mem[name]
            if check_bits and dst is not None:
                from .reference import assert_bit_exact

                assert_bit_exact(dst, expected[name], name=f"Output {name}")
        return self.stats()

    def stats(self):
        return self._stats

    def _decode_stats(self, config, s):
        clocks = tuple(s.core_cycles)
        resources = decode_resources(s.resources)
        common = dict(
            vmem_used_bytes=self.h["vmem"],
            vmem_capacity_bytes=config["vmem_size_bytes"],
            bank_write_stall_cycles=s.bank_write,
            dma_queue_stall_cycles=s.queue,
            port_stall_cycles=s.port_stalls,
            hbm_wait_cycles=s.hbm_wait,
            link_wait_cycles=s.link_wait,
            noc_bytes=s.link_bytes,
            contention={k: config["simulation"][k] for k in CONTENTION_FIELDS},
            mxu_input_model=config["simulation"]["mxu_input_model"],
            dma_access_model=config["simulation"]["dma_access_model"],
            mxu_sram_read_bytes=s.mxu_sram_read_bytes,
            mxu_sram_write_bytes=s.mxu_sram_write_bytes,
            mxu_input_stall_cycles=s.mxu_input_stall_cycles,
            dma_sram_read_bytes=s.dma_sram_read_bytes,
            dma_sram_write_bytes=s.dma_sram_write_bytes,
            dma_fifo_stall_cycles=s.dma_fifo_stall_cycles,
            vector_forwarding=config["simulation"]["vector_forwarding"],
            vpu_out_of_order=config["simulation"]["vpu_out_of_order"],
            vpu_forwarded_bytes=s.vpu_forwarded_bytes,
            vpu_register_stall_cycles=s.vpu_register_stall_cycles,
            vpu_queue_stall_cycles=s.vpu_queue_stall_cycles,
            vpu_scoreboard_stall_cycles=s.vpu_scoreboard_stall_cycles,
            vpu_reordered_instructions=s.vpu_reordered_instructions,
            sram_access_model=config["simulation"]["sram_access_model"],
            vpu_sram_read_bytes=s.vpu_read_words * 4,
            vpu_sram_write_bytes=s.vpu_write_words * 4,
            vpu_input_wait_cycles=s.vpu_input_wait,
            vpu_output_stall_cycles=s.vpu_output_stall,
            vpu_pipelining=config["simulation"]["vpu_pipelining"],
            vpu_coissued_instructions=s.vpu_coissues,
            vpu_overlap_cycles=s.vpu_overlap,
            resource_stats=resources,
            timeline=decode_events(s.events),
        )
        if self.h["counters"] == "vector":
            return NPUSimStats(
                prod(self.grid),
                max(clocks),
                sum(x.busy_cycles for x in resources if x.resource != "CTRL") + s.vpu_overlap,
                s.read,
                s.written,
                s.vectors,
                core_cycles=clocks,
                bank_read_stall_cycles=s.bank,
                spill_storage_bytes=self.h.get("spill", 0),
                spill_bytes_written=s.spill_written,
                spill_bytes_read=s.spill_read,
                spill_cycles=s.spill_cycles,
                input_reread_bytes=s.reread,
                **common,
            )
        common.update(
            total_cycles=max(clocks),
            core_cycles=clocks,
            mxu_compute_cycles=s.compute,
            mxu_dim=config.get("mxu_dim", 16),
            pe_dataflow=config.get("pe_dataflow", "throughput"),
            pe_wavefront_cycles=s.pe_wavefront,
            pe_preload_cycles=s.pe_preload,
            executed_macs=s.macs,
            mxu_tiles=s.microtiles,
            hbm_bytes_read=s.read,
            hbm_bytes_written=s.written,
        )
        if self.h["counters"] == "tile":
            return TileProgramStats(
                **common,
                grid=self.grid,
                programs_executed=prod(self.grid),
                vpu_compute_cycles=s.vpu,
                bank_read_stall_cycles=s.bank,
            )
        return NPUMatMulStats(
            **common,
            **self.h["report"],
            core_tile_counts=tuple(s.counts),
            bank_conflict_stall_cycles=s.bank,
            dma_wait_stall_cycles=s.wait,
            epilogue_cycles=s.epilogue,
            store_cycles=s.store,
            reduction_cycles=s.reduce,
            reduction_bytes=s.reduce_bytes,
            shared_sram_used_bytes=s.peak_shared,
            shared_load_cycles=s.stage,
            shared_bytes_read=s.shared_read,
            vmem_reused_bytes=s.reused,
            a_loads=s.a_loads,
            b_loads=s.b_loads,
            output_wait_cycles=s.output_wait,
            multicast_saved_bytes=s.multicast_saved,
        )
