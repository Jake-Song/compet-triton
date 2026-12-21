"""Optional shared HBM and store-and-forward XY mesh for matrix programs.

The interpreter supplies the same dependencies as for independent logical
cores. Shared resources must arbitrate in arrival order, so this backend
resolves the completion tickets with a discrete-event queue after submission.
"""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count

from .events import NPUEvent, ResourceTimeline


@dataclass(frozen=True)
class NPUFabricConfig:
    mesh_cols: int = 2
    memory_node: int = 0
    hbm_bytes_per_cycle: int = 64
    link_bytes_per_cycle: int = 128
    hop_cycles: int = 2

    def __post_init__(self):
        for name in ("mesh_cols", "memory_node", "hbm_bytes_per_cycle", "link_bytes_per_cycle", "hop_cycles"):
            value = getattr(self, name)
            minimum = 0 if name in ("memory_node", "hop_cycles") else 1
            if type(value) is not int or not minimum <= value <= 2**31 - 1:
                raise ValueError(f"Invalid fabric parameter {name}")

    def route(self, src: int, dst: int, routing: str = "xy"):
        """Directed links in X-then-Y or Y-then-X order. An incomplete last row has spare routers."""
        if routing == "yx":
            step = self.mesh_cols if dst // self.mesh_cols > src // self.mesh_cols else -self.mesh_cols
            while src // self.mesh_cols != dst // self.mesh_cols:
                yield src, src + step
                src += step
            dx = dst % self.mesh_cols - src % self.mesh_cols
            step = 1 if dx > 0 else -1
            for _ in range(abs(dx)):
                yield src, src + step
                src += step
            return
        x = src % self.mesh_cols
        dx = dst % self.mesh_cols - x
        step = 1 if dx > 0 else -1
        for _ in range(abs(dx)):
            yield src, src + step
            src += step
        step = self.mesh_cols if dst > src else -self.mesh_cols
        while src != dst:
            yield src, src + step
            src += step


class _Ticket:
    __slots__ = ("ready", "waiters")

    def __init__(self):
        self.ready = None
        self.waiters = []


class FabricEngine(ResourceTimeline):
    """Resolve per-core commands, DMA admission and shared transfers in virtual time."""

    def __init__(self, hw, *, trace=False, routing: str = "xy"):
        super().__init__(trace)
        self.config = hw.fabric
        self._routing = routing
        self._order = count()
        self._queue = []
        self._now = 0
        self._unfinished = 0
        self._cores = range(hw.num_cores)
        initial = _Ticket()
        initial.ready = 0
        self._tails = [initial for _ in self._cores]
        self._async = [[] for _ in self._cores]
        self._slots = [None for _ in self._cores]
        self._channels = tuple("DMA_LD" if i == 0 else f"DMA_LD.{i}" for i in range(hw.dma_channels))
        self._depth = hw.dma_queue_depth
        self._active = [0 for _ in self._cores]
        self._blocked = [None for _ in self._cores]
        self.queue_stalls = self.input_wait = self.output_wait = 0
        self.hbm_wait = self.link_wait = self.link_bytes = 0

    def _enqueue(self, task, cycle):
        heappush(self._queue, (cycle, next(self._order), task))

    def _submit(self, task):
        self._unfinished += 1
        self._enqueue(task, 0)

    def _signal(self, ticket):
        ticket.ready = self._now
        for task in ticket.waiters:
            self._enqueue(task, self._now)
        ticket.waiters.clear()

    def finish(self):
        # Each task yields an absolute wakeup cycle or an unresolved dependency.
        while self._queue:
            self._now, _, task = heappop(self._queue)
            while True:
                event = next(task, None)
                if event is None:
                    self._unfinished -= 1
                    break
                if isinstance(event, _Ticket):
                    if event.ready is not None:
                        continue
                    event.waiters.append(task)
                else:
                    self._enqueue(task, event)
                break
        if self._unfinished:
            raise RuntimeError("Unresolved NPU fabric dependencies")

    def _record(self, core, unit, op, issue, start, end, ready, meta):
        key = (core, unit)
        self._free[key] = end
        self._busy[key] = self._busy.get(key, 0) + end - start
        if self._events is not None:
            self._events.append(NPUEvent(core, unit, op, issue, start, end, ready, **meta))

    def _service(self, core, unit, op, cycles, meta, earliest=0):
        start = max(self._now, self._free.get((core, unit), 0))
        end = start + cycles
        if unit == "HBM":
            self.hbm_wait += start - self._now
        elif unit.startswith("LINK."):
            self.link_wait += start - self._now
        ready = max(end, earliest)
        self._record(core, unit, op, self._now, start, end, ready, meta)
        return ready

    def _route(self, src, dst, nbytes, meta):
        cfg = self.config
        cycles = cfg.hop_cycles + (nbytes + cfg.link_bytes_per_cycle - 1) // cfg.link_bytes_per_cycle
        mode = self._routing
        if mode == "adaptive" and src != dst:
            xy_links = list(cfg.route(src, dst, "xy"))
            yx_links = list(cfg.route(src, dst, "yx"))
            xy_peak = max((self._free.get((None, f"LINK.{a}->{b}"), 0) for a, b in xy_links), default=0)
            yx_peak = max((self._free.get((None, f"LINK.{a}->{b}"), 0) for a, b in yx_links), default=0)
            links = yx_links if yx_peak < xy_peak else xy_links
        else:
            links = cfg.route(src, dst, mode)
        for a, b in links:
            self.link_bytes += nbytes
            yield self._service(None, f"LINK.{a}->{b}", "npu.noc", cycles, dict(meta, nbytes=nbytes))

    def _memory(self, nbytes, op, meta):
        bw = self.config.hbm_bytes_per_cycle
        return self._service(None, "HBM", op, (nbytes + bw - 1) // bw, dict(meta, nbytes=nbytes))

    def _command(self, deps, done, admitted, core, unit, op, cycles, latency, peer, meta):
        for dep in deps:
            yield dep
        cfg = self.config
        external = {
            k: v
            for k, v in meta.items()
            if k in ("tile", "slot", "k_tile", "output_slot", "pc", "instruction", "operands", "accesses")
        }
        external["peer"] = core
        meta["peer"] = peer
        size = meta.get("nbytes", 0)
        if admitted is not None:
            # Only the head instruction of a core can be blocked on admission.
            if self._depth and self._active[core] == self._depth:
                blocked = self._blocked[core] = _Ticket()
                issue = self._now
                yield blocked
                self.queue_stalls += self._now - issue
                self._record(core, "CTRL", "npu.dma_queue_wait", issue, issue, self._now, self._now, external)
            self._active[core] += 1
            self._signal(admitted)
        issue = self._now
        if unit in ("DMA_LD", "SHARED_DMA"):
            direct = size - meta.get("shared_bytes", 0)
            if direct:
                yield self._memory(direct, "npu.hbm_read", external)
            if core is not None:
                yield from self._route(cfg.memory_node, core, size, external)
                unit = min(self._channels, key=lambda ch: self._free.get((core, ch), 0))
        elif unit == "INTERCONNECT":
            yield from self._route(peer, core, size, external)
        yield self._service(core, unit, op, cycles, meta, issue + latency)
        if unit == "DMA_ST":
            yield from self._route(core, cfg.memory_node, size, external)
            yield self._memory(size, "npu.hbm_write", external)
        if admitted is not None:
            self._active[core] -= 1
            if self._blocked[core] is not None:
                self._signal(self._blocked[core])
                self._blocked[core] = None
        self._signal(done)

    def issue(
        self, core, resource, opcode, cycles, *, asynchronous=False, min_latency=0, after=None, peer=None, **meta
    ):
        meta.update(
            pc=self.pc, operands=self.operands, instruction=self.instruction, accesses=tuple(self.accesses)
        )
        done = _Ticket()
        admitted = None
        if core is None:
            self.barrier(self._cores)
            deps = [self._tails[0]]
            self._tails = [done for _ in self._cores]
        else:
            deps = [self._tails[core]]
            if after:
                deps.append(after)
            meta["output_slot"] = self._slots[core]
            if asynchronous:
                self._async[core].append(done)
                if resource == "DMA_LD":
                    admitted = self._tails[core] = _Ticket()
            else:
                self._tails[core] = done
        self._submit(self._command(deps, done, admitted, core, resource, opcode, cycles, min_latency, peer, meta))
        return done

    def load(self, core, opcode, cycles, **details):
        return self.issue(core, "DMA_LD", opcode, cycles, asynchronous=True, **details)

    def _wait(self, core, ticket, op, meta):
        meta.update(
            pc=self.pc, operands=self.operands, instruction=self.instruction, accesses=tuple(self.accesses)
        )
        before, done = self._tails[core], _Ticket()
        self._tails[core] = done
        meta["output_slot"] = self._slots[core]

        def join():
            yield before
            start = self._now
            yield ticket
            if op == "npu.wait":
                self.input_wait += self._now - start
            else:
                self.output_wait += self._now - start
            if start < self._now or op == "npu.wait":
                self._record(core, "CTRL", op, start, start, self._now, self._now, meta)
            self._signal(done)

        self._submit(join())
        return 0  # Counters become available after finish().

    def wait(self, core, ready, **details):
        return self._wait(core, ready, "npu.wait", details)

    def begin_output(self, core, tile, slot, release):
        self._slots[core] = slot
        return self._wait(core, release, "npu.wait_output", dict(tile=tile)) if release else 0

    def barrier(self, cores, *, drain=True):
        deps = [self._tails[i] for i in cores]
        done = _Ticket()
        for i in cores:
            if drain:
                deps.extend(self._async[i])
                self._async[i].clear()
            self._tails[i] = done

        def join():
            for dep in deps:
                yield dep
            self._signal(done)

        self._submit(join())

    @property
    def core_cycles(self):
        return tuple(
            max([tail.ready] + [t.ready for t in pending])
            for tail, pending in zip(self._tails, self._async, strict=True)
        )
