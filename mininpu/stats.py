from dataclasses import dataclass, field, replace

from .events import NPUEvent, NPUResourceStats
from .options import NPUSimulationOptions


@dataclass(frozen=True, kw_only=True)
class _ExecutionStats:
    mxu_input_model: str = NPUSimulationOptions.sram_access_model
    dma_access_model: str = NPUSimulationOptions.sram_access_model
    mxu_sram_read_bytes: int = 0
    mxu_sram_write_bytes: int = 0
    mxu_input_stall_cycles: int = 0
    dma_sram_read_bytes: int = 0
    dma_sram_write_bytes: int = 0
    dma_fifo_stall_cycles: int = 0
    vector_forwarding: bool = False
    vpu_out_of_order: bool = False
    vpu_forwarded_bytes: int = 0
    vpu_register_stall_cycles: int = 0
    vpu_queue_stall_cycles: int = 0
    vpu_scoreboard_stall_cycles: int = 0
    vpu_reordered_instructions: int = 0
    sram_access_model: str = NPUSimulationOptions.sram_access_model
    vpu_sram_read_bytes: int = 0
    vpu_sram_write_bytes: int = 0
    vpu_input_wait_cycles: int = 0
    vpu_output_stall_cycles: int = 0
    vpu_pipelining: bool = True
    vpu_coissued_instructions: int = 0
    vpu_overlap_cycles: int = 0
    hbm_wait_cycles: int = 0
    link_wait_cycles: int = 0
    noc_bytes: int = 0
    contention: dict[str, bool] = field(default_factory=dict, hash=False)


@dataclass(frozen=True)
class NPUSimStats(_ExecutionStats):
    blocks_executed: int
    vliw_cycles: int
    unpipelined_cycles: int
    dma_bytes_read: int
    dma_bytes_written: int
    vpu_vector_ops: int
    vmem_used_bytes: int
    vmem_capacity_bytes: int
    spill_storage_bytes: int = 0
    spill_bytes_written: int = 0
    spill_bytes_read: int = 0
    spill_cycles: int = 0
    input_reread_bytes: int = 0
    bank_read_stall_cycles: int = 0
    bank_write_stall_cycles: int = 0
    dma_queue_stall_cycles: int = 0
    resource_stats: tuple[NPUResourceStats, ...] = ()
    timeline: tuple[NPUEvent, ...] = field(default=(), repr=False, compare=False)
    port_stall_cycles: int = 0
    core_cycles: tuple[int, ...] = ()

    @property
    def pipeline_speedup(self) -> float:
        return self.unpipelined_cycles / max(1, self.vliw_cycles)


@dataclass(frozen=True, kw_only=True)
class _PEStats(_ExecutionStats):
    pe_dataflow: str = "throughput"
    mxu_dim: int = 16
    pe_wavefront_cycles: int = 0
    pe_preload_cycles: int = 0

    @property
    def pe_idle_slots(self) -> int | None:
        """PE cycles without a MAC, excluding DMA and bank stalls."""
        if self.pe_dataflow == "throughput":
            return None
        return self.mxu_dim**2 * self.mxu_compute_cycles - self.executed_macs

    @property
    def pe_utilization(self) -> float | None:
        if self.pe_dataflow == "throughput":
            return None
        return self.executed_macs / max(1, self.mxu_dim**2 * self.mxu_compute_cycles)


@dataclass(frozen=True)
class NPUMatMulStats(_PEStats):
    total_cycles: int
    mxu_compute_cycles: int
    bank_conflict_stall_cycles: int
    dma_wait_stall_cycles: int
    bank_conflicts_a: int
    bank_conflicts_b: int
    vmem_used_bytes: int
    vmem_capacity_bytes: int
    num_stages: int
    swizzled: bool
    epilogue_cycles: int = 0
    store_cycles: int = 0
    core_cycles: tuple[int, ...] = ()
    core_tile_counts: tuple[int, ...] = ()
    split_k: int = 1
    reduction_cycles: int = 0
    reduction_bytes: int = 0
    shared_sram_used_bytes: int = 0
    shared_load_cycles: int = 0
    shared_bytes_read: int = 0
    memory_policy: str = "direct"
    hbm_bytes_read: int = 0
    hbm_bytes_written: int = 0
    useful_macs: int = 0
    executed_macs: int = 0
    mxu_tiles: int = 0
    bank_padding_bytes: int = 0
    bank_write_stall_cycles: int = 0
    input_reuse: str = "none"
    vmem_reused_bytes: int = 0
    dma_queue_stall_cycles: int = 0
    a_loads: int = 0
    b_loads: int = 0
    output_stages: int = 1
    output_wait_cycles: int = 0
    core_mapping: str = "linear"
    noc_routing: str = "xy"
    weight_packing: bool = False
    multicast: bool = False
    multicast_saved_bytes: int = 0
    prefetch_distance: int = 0
    resource_stats: tuple[NPUResourceStats, ...] = ()
    timeline: tuple[NPUEvent, ...] = field(default=(), repr=False, compare=False)
    port_stall_cycles: int = 0

    @property
    def useful_mac_ratio(self) -> float:
        return self.useful_macs / max(1, self.executed_macs)

    @property
    def load_imbalance_cycles(self) -> int:
        return self.total_cycles - min(self.core_cycles, default=self.total_cycles)

    @property
    def mxu_utilization(self) -> float:
        cores = len(self.core_cycles) or 1
        return self.mxu_compute_cycles / max(1, self.total_cycles * cores)


@dataclass(frozen=True)
class TileProgramStats(_PEStats):
    total_cycles: int
    core_cycles: tuple[int, ...]
    grid: tuple[int, int, int]
    programs_executed: int
    mxu_compute_cycles: int
    vpu_compute_cycles: int
    hbm_bytes_read: int
    hbm_bytes_written: int
    vmem_used_bytes: int
    vmem_capacity_bytes: int
    dma_queue_stall_cycles: int = 0
    bank_read_stall_cycles: int = 0
    bank_write_stall_cycles: int = 0
    resource_stats: tuple[NPUResourceStats, ...] = ()
    timeline: tuple[NPUEvent, ...] = field(default=(), repr=False, compare=False)
    port_stall_cycles: int = 0
    executed_macs: int = 0
    mxu_tiles: int = 0


@dataclass(frozen=True)
class GraphStats:
    stages: tuple

    @property
    def mxu_input_model(self):
        return self.stages[0].mxu_input_model if self.stages else NPUSimulationOptions.sram_access_model

    @property
    def dma_access_model(self):
        return self.stages[0].dma_access_model if self.stages else NPUSimulationOptions.sram_access_model

    @property
    def mxu_sram_read_bytes(self):
        return sum(s.mxu_sram_read_bytes for s in self.stages)

    @property
    def mxu_sram_write_bytes(self):
        return sum(s.mxu_sram_write_bytes for s in self.stages)

    @property
    def mxu_input_stall_cycles(self):
        return sum(s.mxu_input_stall_cycles for s in self.stages)

    @property
    def dma_sram_read_bytes(self):
        return sum(s.dma_sram_read_bytes for s in self.stages)

    @property
    def dma_sram_write_bytes(self):
        return sum(s.dma_sram_write_bytes for s in self.stages)

    @property
    def dma_fifo_stall_cycles(self):
        return sum(s.dma_fifo_stall_cycles for s in self.stages)

    @property
    def vector_forwarding(self):
        return self.stages[0].vector_forwarding if self.stages else False

    @property
    def vpu_out_of_order(self):
        return self.stages[0].vpu_out_of_order if self.stages else False

    @property
    def vpu_forwarded_bytes(self):
        return sum(s.vpu_forwarded_bytes for s in self.stages)

    @property
    def vpu_register_stall_cycles(self):
        return sum(s.vpu_register_stall_cycles for s in self.stages)

    @property
    def vpu_queue_stall_cycles(self):
        return sum(s.vpu_queue_stall_cycles for s in self.stages)

    @property
    def vpu_scoreboard_stall_cycles(self):
        return sum(s.vpu_scoreboard_stall_cycles for s in self.stages)

    @property
    def vpu_reordered_instructions(self):
        return sum(s.vpu_reordered_instructions for s in self.stages)

    @property
    def sram_access_model(self):
        return self.stages[0].sram_access_model if self.stages else NPUSimulationOptions.sram_access_model

    @property
    def vpu_sram_read_bytes(self):
        return sum(s.vpu_sram_read_bytes for s in self.stages)

    @property
    def vpu_sram_write_bytes(self):
        return sum(s.vpu_sram_write_bytes for s in self.stages)

    @property
    def vpu_input_wait_cycles(self):
        return sum(s.vpu_input_wait_cycles for s in self.stages)

    @property
    def vpu_output_stall_cycles(self):
        return sum(s.vpu_output_stall_cycles for s in self.stages)

    @property
    def vpu_pipelining(self):
        return all(s.vpu_pipelining for s in self.stages)

    @property
    def vpu_coissued_instructions(self):
        return sum(s.vpu_coissued_instructions for s in self.stages)

    @property
    def vpu_overlap_cycles(self):
        return sum(s.vpu_overlap_cycles for s in self.stages)

    @property
    def contention(self):
        return self.stages[0].contention if self.stages else {}

    @property
    def hbm_wait_cycles(self) -> int:
        return sum(s.hbm_wait_cycles for s in self.stages)

    @property
    def link_wait_cycles(self) -> int:
        return sum(s.link_wait_cycles for s in self.stages)

    @property
    def noc_bytes(self) -> int:
        return sum(s.noc_bytes for s in self.stages)

    @property
    def total_cycles(self) -> int:
        return sum(s.total_cycles if hasattr(s, "total_cycles") else s.vliw_cycles for s in self.stages)

    @property
    def hbm_bytes_read(self) -> int:
        return sum(s.hbm_bytes_read if hasattr(s, "hbm_bytes_read") else s.dma_bytes_read for s in self.stages)

    @property
    def hbm_bytes_written(self) -> int:
        return sum(
            s.hbm_bytes_written if hasattr(s, "hbm_bytes_written") else s.dma_bytes_written for s in self.stages
        )

    @property
    def port_stall_cycles(self) -> int:
        return sum(s.port_stall_cycles for s in self.stages)

    @property
    def dma_queue_stall_cycles(self) -> int:
        return sum(s.dma_queue_stall_cycles for s in self.stages)

    @property
    def bank_read_stall_cycles(self) -> int:
        return sum(
            s.bank_conflict_stall_cycles if hasattr(s, "bank_conflict_stall_cycles") else s.bank_read_stall_cycles
            for s in self.stages
        )

    @property
    def bank_write_stall_cycles(self) -> int:
        return sum(s.bank_write_stall_cycles for s in self.stages)

    @property
    def vmem_used_bytes(self) -> int:
        return max((s.vmem_used_bytes for s in self.stages), default=0)

    @property
    def vmem_capacity_bytes(self) -> int:
        return max((s.vmem_capacity_bytes for s in self.stages), default=0)

    @property
    def resource_stats(self) -> tuple[NPUResourceStats, ...]:
        totals: dict[tuple[int | None, str], list[int]] = {}
        offset = 0
        for s in self.stages:
            for r in s.resource_stats:
                key = (r.core, r.resource)
                if key not in totals:
                    totals[key] = [0, 0]
                totals[key][0] += r.busy_cycles
                totals[key][1] = max(totals[key][1], r.available_cycle + offset)
            offset += s.total_cycles if hasattr(s, "total_cycles") else s.vliw_cycles
        return tuple(NPUResourceStats(core, unit, busy, avail) for (core, unit), (busy, avail) in totals.items())

    @property
    def timeline(self):
        offset = event_offset = fence = 0
        events = []
        for s in self.stages:
            for e in s.timeline:
                events.append(
                    replace(
                        e,
                        event_id=e.event_id + event_offset,
                        dependency_ids=tuple(i + event_offset for i in e.dependency_ids) or ((fence,) if fence else ()),
                        dependency_cycles=tuple(t + offset for t in e.dependency_cycles) or ((offset,) if fence else ()),
                        issue_cycle=e.issue_cycle + offset,
                        start_cycle=e.start_cycle + offset,
                        end_cycle=e.end_cycle + offset,
                        ready_cycle=e.ready_cycle + offset,
                    )
                )
            if s.timeline:
                last = max(s.timeline, key=lambda e: (e.ready_cycle, -e.event_id))
                fence = event_offset + last.event_id
                event_offset += len(s.timeline)
            offset += s.total_cycles if hasattr(s, "total_cycles") else s.vliw_cycles
        return tuple(events)
