"""Event timing for statically ordered NPU programs.

Instructions arrive in program order on each logical core. With fixed service
times we can resolve completion tickets at issue time, without stepping through
idle cycles. The ISA machine supplies instruction dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush


@dataclass(frozen=True, slots=True)
class NPUEvent:
    """A resource is occupied on [start_cycle, end_cycle). Its result can arrive later."""

    core: int | None  # None denotes a shared resource.
    resource: str
    opcode: str
    issue_cycle: int
    start_cycle: int
    end_cycle: int
    ready_cycle: int
    tile: tuple[int, int] | None = None
    k_tile: int | None = None
    slot: int | None = None
    block: int | None = None
    bundle: int | None = None
    nbytes: int = 0
    shared_bytes: int = 0
    bank_stall_cycles: int = 0
    reused_bytes: int = 0
    output_slot: int | None = None
    peer: int | None = None
    pc: int | None = None
    operands: tuple[int, ...] = ()
    instruction: str | None = None
    accesses: tuple[tuple[str, int, int], ...] = ()

    @property
    def duration(self) -> int:
        return self.end_cycle - self.start_cycle


@dataclass(frozen=True, slots=True)
class NPUResourceStats:
    core: int | None
    resource: str
    busy_cycles: int
    available_cycle: int


class ResourceTimeline:
    """Common occupancy counters and optional event capture for both timing modes."""

    def __init__(self, trace):
        if type(trace) is not bool:
            raise ValueError("trace must be boolean")
        self.pc, self.operands, self.instruction, self.accesses = None, (), None, []
        self._free: dict[tuple[int | None, str], int] = {}
        self._busy: dict[tuple[int | None, str], int] = {}
        self._events: list[NPUEvent] | None = [] if trace else None

    @property
    def resource_stats(self) -> tuple[NPUResourceStats, ...]:
        return tuple(
            NPUResourceStats(core, unit, busy, self._free[core, unit])
            for (core, unit), busy in self._busy.items()
        )

    @property
    def timeline(self) -> tuple[NPUEvent, ...]:
        if self._events is None:
            return ()
        return tuple(sorted(self._events, key=lambda event: event.start_cycle))


class EventEngine(ResourceTimeline):
    """One FIFO per (core, resource), with explicit waits and group barriers."""

    def __init__(
        self, num_cores: int = 1, *, trace: bool = False, dma_channels: int = 1, dma_queue_depth: int = 0
    ):
        if type(num_cores) is not int or num_cores < 1:
            raise ValueError("num_cores must be a positive integer")
        super().__init__(trace)
        validate_dma(dma_channels, dma_queue_depth)
        self._channels = tuple("DMA_LD" if i == 0 else f"DMA_LD.{i}" for i in range(dma_channels))
        self._depth = dma_queue_depth
        self._pending = [[] for _ in range(num_cores)]
        self.queue_stalls = 0
        self._output_slot: list[int | None] = [None] * num_cores
        self._cursor = [0] * num_cores  # Earliest issue time on each core.
        self._done = [0] * num_cores  # Includes outstanding asynchronous work.

    def _check_core(self, core: int) -> None:
        if type(core) is not int or not 0 <= core < len(self._cursor):
            raise ValueError("Invalid core index")

    def issue(
        self,
        core: int | None,
        resource: str,
        opcode: str,
        cycles: int,
        *,
        asynchronous: bool = False,
        min_latency: int = 0,
        after: int = 0,
        tile: tuple[int, int] | None = None,
        k_tile: int | None = None,
        slot: int | None = None,
        block: int | None = None,
        bundle: int | None = None,
        nbytes: int = 0,
        shared_bytes: int = 0,
        bank_stall_cycles: int = 0,
        reused_bytes: int = 0,
        peer: int | None = None,
    ) -> int:
        """Reserve a unit and return the cycle when the result becomes usable.

        A collective (core=None) fences all cores before and after its transfer.
        Asynchronous instructions leave the issuing core free to issue again.
        """
        if type(cycles) is not int or type(min_latency) is not int or cycles < 0 or min_latency < 0:
            raise ValueError("Event duration and latency must be nonnegative integers")
        if type(after) is not int or after < 0:
            raise ValueError("Expected a nonnegative dependency cycle")
        if core is None:
            if asynchronous:
                raise ValueError("Collective transfers must be synchronous")
            issue = max(max(self._done), after)
        else:
            self._check_core(core)
            issue = max(self._cursor[core], after)

        key = (core, resource)
        start = max(issue, self._free.get(key, 0))
        end = start + cycles
        ready = max(end, issue + min_latency)
        self._free[key] = end
        self._busy[key] = self._busy.get(key, 0) + cycles
        if core is None:
            self._cursor = [ready] * len(self._cursor)
            self._done = self._cursor.copy()
        else:
            self._done[core] = max(self._done[core], ready)
            if not asynchronous:
                self._cursor[core] = ready
        if self._events is not None:
            self._events.append(
                NPUEvent(
                    core,
                    resource,
                    opcode,
                    issue,
                    start,
                    end,
                    ready,
                    tile=tile,
                    k_tile=k_tile,
                    slot=slot,
                    block=block,
                    bundle=bundle,
                    nbytes=nbytes,
                    shared_bytes=shared_bytes,
                    bank_stall_cycles=bank_stall_cycles,
                    reused_bytes=reused_bytes,
                    output_slot=self._output_slot[core] if core is not None else None,
                    peer=peer,
                    pc=self.pc,
                    operands=self.operands,
                    instruction=self.instruction,
                    accesses=tuple(self.accesses),
                )
            )
        return ready

    def load(self, core: int, opcode: str, cycles: int, **details) -> int:
        """Enqueue a read on the first available channel. A ticket occupies
        a queue entry until the data arrives, even if the bus is free earlier.
        """
        self._check_core(core)
        pending = self._pending[core]
        if self._depth:
            while pending and pending[0] <= self._cursor[core]:
                heappop(pending)
            if len(pending) == self._depth:
                stall = heappop(pending) - self._cursor[core]
                self.queue_stalls += stall
                self.issue(
                    core,
                    "CTRL",
                    "npu.dma_queue_wait",
                    stall,
                    tile=details.get("tile"),
                    k_tile=details.get("k_tile"),
                    block=details.get("block"),
                    bundle=details.get("bundle"),
                )
        channel = min(self._channels, key=lambda name: self._free.get((core, name), 0))
        ready = self.issue(core, channel, opcode, cycles, asynchronous=True, **details)
        if self._depth:
            heappush(pending, ready)
        return ready

    def wait(
        self,
        core: int,
        ready: int,
        *,
        tile: tuple[int, int] | None = None,
        k_tile: int | None = None,
        slot: int | None = None,
    ) -> int:
        """Wait for one completion ticket. Other requests may still be in flight."""
        self._check_core(core)
        if type(ready) is not int or ready < 0:
            raise ValueError("Expected a nonnegative completion cycle")
        stall = max(0, ready - self._cursor[core])
        self.issue(core, "CTRL", "npu.wait", stall, tile=tile, k_tile=k_tile, slot=slot)
        return stall

    def begin_output(self, core, tile, slot, release):
        """Wait for the previous store from this accumulator, leaving other slots in flight."""
        self._check_core(core)
        self._output_slot[core] = slot
        stall = max(0, release - self._cursor[core])
        if stall:
            self.issue(core, "CTRL", "npu.wait_output", stall, tile=tile)
        return stall

    def barrier(self, cores: tuple[int, ...] | list[int], *, drain: bool = True) -> None:
        """A Split-K rendezvous need not drain unrelated asynchronous output stores."""
        if not cores:
            raise ValueError("A barrier requires at least one core")
        ready = 0
        for i in cores:
            self._check_core(i)
            ready = max(ready, self._done[i] if drain else self._cursor[i])
        for i in cores:
            self._cursor[i] = ready
            self._done[i] = max(self._done[i], ready)

    @property
    def core_cycles(self) -> tuple[int, ...]:
        return tuple(self._done)


def validate_dma(channels, depth):
    if type(channels) is not int or not 1 <= channels <= 256:
        raise ValueError("dma_channels must be an integer in [1, 256]")
    if type(depth) is not int or not 0 <= depth <= 2**31 - 1:
        raise ValueError("dma_queue_depth must be a nonnegative 32-bit integer")
