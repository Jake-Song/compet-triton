"""Python event records and low-level bindings to the MiniNPU C++ clock."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

# Same order as PEDataflow in native/PEArray.h.
PE_DATAFLOWS = ("throughput", "output_stationary", "weight_stationary")


class PEUpdate(NamedTuple):
    """One register update. Coordinates and cycle are local to the MXU instruction.

    A weight shift has m=-1 and only b, n and k are meaningful payloads.
    For a MAC, partial_out = partial_in + a*b in FP32. pe_mac selects
    separate mul/add rounding or a single fused rounding. The prior ISA
    accumulator is added after the array drains, outside these updates.
    """

    core: int
    pc: int
    pe_index: int
    cycle: int
    row: int
    col: int
    m: int
    n: int
    k: int
    a: float
    b: float
    partial_in: float
    partial_out: float

    @property
    def preload(self) -> bool:
        return self.m == -1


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
    pe_dataflow: str | None = None
    pe_dim: int | None = None
    pe_shape: tuple[int, int, int] | None = None
    pe_index: int | None = None

    @property
    def duration(self) -> int:
        return self.end_cycle - self.start_cycle


@dataclass(frozen=True, slots=True)
class NPUResourceStats:
    core: int | None
    resource: str
    busy_cycles: int
    available_cycle: int


def decode_resources(records):
    return tuple(NPUResourceStats(None if c < 0 else c, *fields) for c, *fields in records)


def decode_events(records):
    events = (NPUEvent(None if c < 0 else c, *fields, **meta) for c, *fields, meta in records)
    return tuple(sorted(events, key=lambda event: event.start_cycle))


class ResourceTimeline:
    """Expose native resource counters and the optional instruction trace."""

    @property
    def resource_stats(self):
        return decode_resources(self._clock.resources)

    @property
    def timeline(self):
        return decode_events(self._clock.events)


class EventEngine(ResourceTimeline):
    """Submit commands directly to the same clock used by compiled kernels."""

    def __init__(self, num_cores=1, *, trace=False, dma_channels=1, dma_queue_depth=0,
                 fabric=None, routing="xy"):
        if type(num_cores) is not int or num_cores < 1:
            raise ValueError("num_cores must be a positive integer")
        if type(trace) is not bool:
            raise ValueError("trace must be boolean")
        validate_dma(dma_channels, dma_queue_depth)
        from ._native import EventClock

        self.pc, self.operands, self.instruction, self.accesses = None, (), None, []
        self._slots = [None] * num_cores
        self._trace = trace
        self._clock = EventClock(num_cores, dma_channels, dma_queue_depth,
                                 {"fabric": fabric} if fabric else {},
                                 ("xy", "yx", "adaptive").index(routing), trace)

    def _check_core(self, core):
        if type(core) is not int or not 0 <= core < len(self._slots):
            raise ValueError("Invalid core index")

    def issue(self, core, resource, opcode, cycles, *, asynchronous=False, min_latency=0,
              after=0, peer=None, **meta):
        if type(cycles) is not int or type(min_latency) is not int or cycles < 0 or min_latency < 0:
            raise ValueError("Event duration and latency must be nonnegative integers")
        if type(after) is not int or after < 0:
            raise ValueError("Expected a nonnegative dependency cycle")
        if core is None:
            if asynchronous:
                raise ValueError("Collective transfers must be synchronous")
        else:
            self._check_core(core)
            meta["output_slot"] = self._slots[core]
        if peer is not None:
            self._check_core(peer)
            meta["peer"] = peer
        if self._trace:
            meta.update(opcode=opcode, pc=self.pc, operands=self.operands,
                        instruction=self.instruction, accesses=tuple(self.accesses))
        return self._clock.issue(-1 if core is None else core, resource, cycles,
                                 asynchronous, min_latency, after, meta)

    def load(self, core, opcode, cycles, **details):
        return self.issue(core, "DMA_LD", opcode, cycles, asynchronous=True, **details)

    def wait(self, core, ready, **details):
        return self.issue(core, "WAIT", "npu.wait", 0, after=ready, **details)

    def begin_output(self, core, tile, slot, release):
        self._check_core(core)
        self._slots[core] = slot
        return self.issue(core, "WAIT_OUTPUT", "npu.wait_output", 0, tile=tile, after=release) if release else 0

    def barrier(self, cores, *, drain=True):
        if not cores:
            raise ValueError("A barrier requires at least one core")
        for core in cores:
            self._check_core(core)
        self._clock.barrier(cores, drain)

    @property
    def core_cycles(self):
        return tuple(self._clock.core_cycles)

    @property
    def queue_stalls(self):
        return self._clock.queue_stalls


def validate_dma(channels, depth):
    if type(channels) is not int or not 1 <= channels <= 256:
        raise ValueError("dma_channels must be an integer in [1, 256]")
    if type(depth) is not int or not 0 <= depth <= 2**31 - 1:
        raise ValueError("dma_queue_depth must be a nonnegative 32-bit integer")
