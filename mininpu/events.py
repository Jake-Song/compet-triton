"""Python event records and low-level bindings to the MiniNPU C++ clock."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import NamedTuple

from .sram import NPUSRAMConfig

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
    """A request at issue_cycle occupies a resource on [start_cycle, end_cycle).

    Vector instructions issue to a pipeline at start_cycle after arbitration.
    Results can become available later than the end of resource occupancy.
    """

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
    event_id: int = 0
    dependency_ids: tuple[int, ...] = ()
    dependency_cycles: tuple[int, ...] = ()
    stall_reason: str | None = None
    port_stall_cycles: int = 0
    port_bank: int | None = None
    port_access: str | None = None
    execution_unit: str | None = None
    mxu_ticks: tuple[int, ...] = ()
    mxu_sram_read_bytes: int = 0
    mxu_sram_write_bytes: int = 0
    mxu_input_stall_cycles: int = 0
    dma_sram_read_bytes: int = 0
    dma_sram_write_bytes: int = 0
    dma_fifo_stall_cycles: int = 0
    vpu_reordered: bool = False
    vpu_forwarded_bytes: int = 0
    vpu_register_stall_cycles: int = 0
    vpu_queue_stall_cycles: int = 0
    vpu_scoreboard_stall_cycles: int = 0
    vpu_compute_cycles: int = 0
    vpu_sram_read_bytes: int = 0
    vpu_sram_write_bytes: int = 0
    vpu_input_wait_cycles: int = 0
    vpu_output_stall_cycles: int = 0
    # Group timestamps relative to start_cycle: fetch, execute, write request, ready.
    vpu_groups: tuple[tuple[int, int, int, int], ...] = ()
    # (relative cycle, words read, words written) for occupied SRAM cycles.
    sram_transfers: tuple[tuple[int, int, int], ...] = ()

    @property
    def duration(self) -> int:
        return self.end_cycle - self.start_cycle


@dataclass(frozen=True, slots=True)
class CriticalStep:
    event_id: int
    start_cycle: int
    end_cycle: int
    reason: str


def critical_path(events: tuple[NPUEvent, ...], target_id: int | None = None) -> tuple[CriticalStep, ...]:
    """Trace one latest-arriving dependency chain, breaking ties by emission ID.

    The edge time selects port release or result readiness. CTRL intervals
    overlap the producer they wait on and contribute no additional service.
    """
    if not events or not events[0].event_id:
        return ()
    index = {e.event_id: e for e in events}
    event = index[target_id] if target_id is not None else max(events, key=lambda e: (e.ready_cycle, -e.event_id))
    end = event.ready_cycle
    steps = []
    while True:
        if event.resource != "CTRL":
            if end > event.end_cycle:
                steps.append(CriticalStep(event.event_id, event.end_cycle, end, "latency"))
            stop = min(end, event.end_cycle)
            if stop > event.start_cycle:
                steps.append(CriticalStep(event.event_id, event.start_cycle, stop, "service"))
        if not event.dependency_ids:
            break
        end, parent = max(zip(event.dependency_cycles, event.dependency_ids, strict=True),
                          key=lambda pair: (pair[0], -pair[1]))
        if parent >= event.event_id:
            raise ValueError("Invalid event dependency order")
        event = index[parent]
    return tuple(reversed(steps))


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

    def __init__(self, num_cores=1, *, trace=None, simulation=None, dma_channels=1, dma_queue_depth=0,
                 fabric=None, routing="xy", sram: NPUSRAMConfig = NPUSRAMConfig()):
        if type(num_cores) is not int or num_cores < 1:
            raise ValueError("num_cores must be a positive integer")
        from .options import NPUSimulationOptions

        options = NPUSimulationOptions.resolve(simulation, trace=trace)
        trace = options.trace
        validate_dma(dma_channels, dma_queue_depth)
        from ._native import EventClock

        self.pc, self.operands, self.instruction, self.accesses = None, (), None, []
        self._slots = [None] * num_cores
        self._trace = trace
        config = {"fabric": fabric} if fabric else {}
        if not isinstance(sram, NPUSRAMConfig):
            raise TypeError("Expected NPUSRAMConfig for sram")
        config["sram"] = asdict(sram)
        config["simulation"] = options.contention()
        self._contention = options.sram_port_contention
        self._clock = EventClock(num_cores, dma_channels, dma_queue_depth, config,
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
        if self._trace or self._contention:
            meta.setdefault("accesses", tuple(self.accesses))
        if self._trace:
            meta.update(opcode=opcode, pc=self.pc, operands=self.operands, instruction=self.instruction)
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
    def port_stalls(self):
        return self._clock.port_stalls

    @property
    def queue_stalls(self):
        return self._clock.queue_stalls


def validate_dma(channels, depth):
    if type(channels) is not int or not 1 <= channels <= 256:
        raise ValueError("dma_channels must be an integer in [1, 256]")
    if type(depth) is not int or not 0 <= depth <= 2**31 - 1:
        raise ValueError("dma_queue_depth must be a nonnegative 32-bit integer")
