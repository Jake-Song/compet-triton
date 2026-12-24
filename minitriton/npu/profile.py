"""Profile a traced matrix or vector execution and export a standalone timeline."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from mininpu.events import CriticalStep, NPUEvent, critical_path
from mininpu.stats import GraphStats, NPUMatMulStats, NPUSimStats, TileProgramStats


@dataclass(frozen=True)
class ResourceCounters:
    core: int | None
    resource: str
    operations: int
    busy_cycles: int
    idle_cycles: int
    transferred_bytes: int
    queue_cycles: int
    bank_stall_cycles: int
    port_stall_cycles: int = 0

    @property
    def utilization(self) -> float:
        return self.busy_cycles / max(1, self.busy_cycles + self.idle_cycles)


@dataclass(frozen=True)
class CoreCounters:
    core: int
    active_cycles: int
    idle_cycles: int
    dma_compute_overlap_cycles: int
    mxu_vpu_overlap_cycles: int
    mxu_vpu_store_overlap_cycles: int


@dataclass(frozen=True)
class PECounters:
    executed_macs: int
    idle_slots: int
    mxu_tiles: int
    mxu_compute_cycles: int
    wavefront_cycles: int
    preload_cycles: int

    @property
    def utilization(self) -> float:
        return self.executed_macs / max(1, self.executed_macs + self.idle_slots)


@dataclass(frozen=True)
class NPUProfile:
    total_cycles: int
    hbm_bytes_read: int
    hbm_bytes_written: int
    dma_queue_stall_cycles: int
    bank_read_stall_cycles: int
    bank_write_stall_cycles: int
    resources: tuple[ResourceCounters, ...]
    cores: tuple[CoreCounters, ...]
    pe: PECounters | None = None
    port_stall_cycles: int = 0
    critical_path: tuple[CriticalStep, ...] = ()


def _core_counters(core: int, events: list[NPUEvent], total: int) -> CoreCounters:
    # Sweep half-open intervals. Multiple active input channels contribute
    # once to the union. CTRL waits are not useful execution.
    changes = defaultdict(list)
    for e in events:
        if e.duration and e.resource != "CTRL":
            unit = e.resource.split(".")[0]
            changes[e.start_cycle].append((unit, 1))
            changes[e.end_cycle].append((unit, -1))
    running = defaultdict(int)
    previous = active = dma_compute = mxu_vpu = triple = 0
    for cycle in sorted(changes):
        delta = cycle - previous
        if any(running.values()):
            active += delta
        if (running["DMA_LD"] or running["DMA_ST"]) and (running["MXU"] or running["VPU"]):
            dma_compute += delta
        if running["MXU"] and running["VPU"]:
            mxu_vpu += delta
            if running["DMA_ST"]:
                triple += delta
        for unit, change in changes[cycle]:
            running[unit] += change
        previous = cycle
    return CoreCounters(core, active, total - active, dma_compute, mxu_vpu, triple)


def profile_npu(stats: Any) -> NPUProfile:
    """Measure service, queueing and overlap in virtual cycles over the full makespan."""
    if isinstance(stats, NPUMatMulStats):
        cycles, count = stats.total_cycles, len(stats.core_cycles)
        reads, writes = stats.hbm_bytes_read, stats.hbm_bytes_written
        read_stalls = stats.bank_conflict_stall_cycles
    elif isinstance(stats, NPUSimStats):
        cycles, count = stats.vliw_cycles, len(stats.core_cycles) or 1
        reads, writes = stats.dma_bytes_read, stats.dma_bytes_written
        read_stalls = stats.bank_read_stall_cycles
    elif hasattr(stats, "timeline") and hasattr(stats, "resource_stats") and hasattr(stats, "total_cycles"):
        cycles = stats.total_cycles
        core_ids = [e.core for e in stats.timeline if e.core is not None]
        count = (max(core_ids) + 1) if core_ids else 1
        reads, writes = stats.hbm_bytes_read, stats.hbm_bytes_written
        read_stalls = stats.bank_read_stall_cycles
    else:
        raise TypeError("Expected matrix, vector, graph or tile NPU simulation statistics")
    timeline = stats.timeline
    if not timeline:
        raise ValueError("Run a nonempty kernel with trace=True before profiling")
    units = defaultdict(list)
    cores = defaultdict(list)
    for event in timeline:
        units[event.core, event.resource].append(event)
        if event.core is not None:
            cores[event.core].append(event)
    resources = []
    for unit in stats.resource_stats:
        events = units[unit.core, unit.resource]
        resources.append(ResourceCounters(
            unit.core, unit.resource, len(events), unit.busy_cycles, cycles - unit.busy_cycles,
            sum(e.nbytes for e in events), sum(e.start_cycle - e.issue_cycle for e in events),
            sum(e.bank_stall_cycles for e in events), sum(e.port_stall_cycles for e in events),
        ))
    stages = [s for s in getattr(stats, "stages", (stats,))
              if getattr(s, "pe_idle_slots", None) is not None and s.mxu_compute_cycles]
    pe = None
    if stages:
        pe = PECounters(
            sum(s.executed_macs for s in stages), sum(s.pe_idle_slots for s in stages),
            sum(s.mxu_tiles for s in stages), sum(s.mxu_compute_cycles for s in stages),
            sum(s.pe_wavefront_cycles for s in stages), sum(s.pe_preload_cycles for s in stages),
        )
    return NPUProfile(cycles, reads, writes, stats.dma_queue_stall_cycles, read_stalls,
                      stats.bank_write_stall_cycles, tuple(resources),
                      tuple(_core_counters(i, cores[i], cycles) for i in range(count)), pe,
                      sum(r.port_stall_cycles for r in resources), critical_path(timeline))


def timeline_data(source) -> dict:
    """Collect the same report for the web profiler and offline timeline.

    Only simulator metadata and counters are exported. A compiled kernel also
    supplies its selected schedule and any executed autotuning trials.
    """
    kernel = getattr(source, "kernel", source)
    stats = getattr(kernel, "last_stats", getattr(kernel, "last_sim_stats", kernel))
    if stats is None:
        raise ValueError("Run the kernel with trace=True before exporting")
    report = profile_npu(stats)
    matrix = isinstance(stats, NPUMatMulStats)
    data = dict(profile=asdict(report), matrix=matrix, events=[asdict(e) for e in stats.timeline],
                vmem=stats.vmem_used_bytes, capacity=stats.vmem_capacity_bytes,
                contention=stats.contention, hbmWait=stats.hbm_wait_cycles, linkWait=stats.link_wait_cycles,
                noc=stats.noc_bytes, vpuPipelining=stats.vpu_pipelining,
                sramAccessModel=stats.sram_access_model,
                mxuInputModel=stats.mxu_input_model, dmaAccessModel=stats.dma_access_model,
                vectorForwarding=stats.vector_forwarding, vpuOutOfOrder=stats.vpu_out_of_order,
                vpuCoissued=stats.vpu_coissued_instructions, vpuOverlap=stats.vpu_overlap_cycles)
    if isinstance(stats, GraphStats):
        data.update(kind="graph", stageCount=len(stats.stages))
    elif isinstance(stats, TileProgramStats):
        data.update(kind="tile", grid=stats.grid)
    if matrix:
        data.update(flow=stats.pe_dataflow, dim=stats.mxu_dim)
    hw = getattr(kernel, "hw" if matrix else "target", None)
    if hw:
        hw = hw.hardware
        dma, layout = hw.core.dma, hw.core.vmem.layout
        data.update(dmaChannels=dma.channels, dmaBandwidth=dma.bytes_per_cycle,
                    dmaStartup=dma.startup_cycles, queueDepth=dma.queue_depth,
                    mxuConfig=asdict(hw.core.mxu), dmaConfig=asdict(dma),
                    sram=asdict(layout), fabric=hw.fabric.v1_config(),
                    vpuUnits=asdict(hw.core.vpu), control=asdict(hw.core.control),
                    scalar=asdict(hw.core.scalar), registerFile=asdict(hw.core.register_file),
                    order=kernel.grid.core_order if matrix else list(range(hw.num_cores)))
    if matrix:
        data.update(stages=stats.num_stages, outputs=stats.output_stages, split=stats.split_k,
                    mapping=stats.core_mapping, reuse=stats.input_reuse, policy=stats.memory_policy,
                    reused=stats.vmem_reused_bytes, dmaWait=stats.dma_wait_stall_cycles,
                    outputWait=stats.output_wait_cycles, mxu=stats.mxu_utilization,
                    aLoads=stats.a_loads, bLoads=stats.b_loads, shared=stats.shared_bytes_read,
                    padding=stats.bank_padding_bytes, useful=stats.useful_mac_ratio, xor=stats.swizzled)
        if hasattr(kernel, "ir"):
            ir = kernel.ir
            data.update(shape=[ir.m, ir.n, ir.k], tile=[ir.block_m, ir.block_n, ir.block_k])
            if kernel.estimated_cost:
                data["estimated"] = kernel.estimated_cost.total_cycles
            summary = kernel.tuning_summary
            if summary:
                data["tuning"] = asdict(summary)
                data["trials"] = [
                    dict(rank=t.predicted_rank, estimated=t.candidate.total_cycles, measured=t.stats.total_cycles,
                         error=t.prediction_error_pct, tile=t.candidate.tile, stages=t.candidate.num_stages,
                         outputs=t.candidate.output_stages, split=t.candidate.split_k, swizzle=t.candidate.swizzle,
                         mapping=t.candidate.core_mapping, reuse=t.candidate.input_reuse,
                         policy=t.candidate.memory_policy, vmem=t.stats.vmem_used_bytes)
                    for t in kernel.autotune_results
                ]
    else:
        data.update(blocks=getattr(stats, "blocks_executed", 1),
                    spill=getattr(stats, "spill_cycles", 0),
                    speedup=getattr(stats, "pipeline_speedup", 1.0),
                    reread=getattr(stats, "input_reread_bytes", 0),
                    spillRead=getattr(stats, "spill_bytes_read", 0),
                    spillWritten=getattr(stats, "spill_bytes_written", 0),
                    vpuOps=getattr(stats, "vpu_vector_ops", 0))
    return data


def timeline_html(data: dict | None) -> str:
    """A null initial report enables the local simulator controls."""
    def asset(name):
        return Path(__file__).with_name(name).read_text(encoding="utf-8")

    template = asset("timeline.html").replace("__NPU_STYLE__", asset("timeline.css"))
    template = template.replace("__NPU_SCRIPT__", asset("timeline.js"))
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return template.replace("__NPU_DATA__", payload)


def write_npu_timeline(source, path: str | Path) -> Path:
    """Write an offline HTML timeline from a kernel, an NPUProgram or traced stats."""
    html = timeline_html(timeline_data(source))
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return output
