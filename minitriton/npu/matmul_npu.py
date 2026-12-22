"""NPU Backend & Cycle-Model Simulator for 2D MatMul (Tiling + Swizzling + Multi-Buffering + DMA Pipelining).

Models logical TPU/NPU cores with:
  - 2D Systolic Array MXU (`mxu_dim x mxu_dim`, e.g., 16x16 MACs/cycle)
  - 32-bank on-chip VMEM scratchpad (`bytearray`) with real XOR-swizzled 2D storage
  - Asynchronous 2D HBM <-> VMEM DMA engine with finite startup latency + burst bandwidth
  - N-stage ring-buffer software pipelining (`num_stages = 1, 2, 3, ...`) + static VLIW hazard verifier
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter_ns
from typing import Any, Callable, Literal

import numpy as np

from mininpu import Binary, NPUSimulator, PEUpdate, disassemble
from mininpu.events import PE_DATAFLOWS
from mininpu.stats import NPUMatMulStats
from minitriton.ir.matmul_ir import MatMulIR
from minitriton.npu.codegen import matrix_program
from minitriton.npu.events import validate_dma
from minitriton.npu.fabric import NPUFabricConfig
from minitriton.npu.mlir.matrix import (
    MAPPINGS,
    PLACEMENTS,
    RETENTION,
    ROUTINGS,
    DMADescriptor,
    MatMulCost,
    MatrixGrid,
    MatrixStep,
    lower_matrix,
)
from minitriton.npu.sram import NPUSRAMConfig
from minitriton.passes.pass_manager import PassSnapshot


@dataclass(frozen=True)
class NPUMatMulHWConfig:
    """Hardware parameters for the 2D MatMul NPU core simulator."""

    name: str = "minitpu-mxu-v1"
    vmem_size_bytes: int = 64 * 1024
    mxu_dim: int = 16              # 16x16 = 256 MACs/cycle systolic array
    dma_startup_cycles: int = 100  # High HBM round-trip latency (hidden by multi-buffering!)
    dma_bytes_per_cycle: int = 64  # HBM burst transfer bandwidth
    bank_conflict_penalty: int = 4 # Extra stall cycles per bank conflict way per K-step
    vpu_width: int = 128
    num_cores: int = 1
    shared_sram_bytes: int = 0  # Optional full-K panel cache above per-core VMEM
    shared_bytes_per_cycle: int = 256
    interconnect_startup_cycles: int = 20
    interconnect_bytes_per_cycle: int = 128
    sram: NPUSRAMConfig | None = None
    dma_channels: int = 1
    dma_queue_depth: int = 0
    fabric: NPUFabricConfig | None = None
    pe_dataflow: Literal["throughput", "output_stationary", "weight_stationary"] = "throughput"
    pe_mac: Literal["mul_add", "fma"] = "mul_add"

    def __post_init__(self):
        if self.pe_dataflow not in PE_DATAFLOWS:
            raise ValueError(f"pe_dataflow must be one of {PE_DATAFLOWS}")
        if self.pe_mac not in ("mul_add", "fma"):
            raise ValueError("pe_mac must be 'mul_add' or 'fma'")


def validate_tile(tile):
    if tile is not None and (not isinstance(tile, tuple) or len(tile) != 3 or
                             any(type(x) is not int or not 0 < x <= 2**31 - 1 for x in tile)):
        raise ValueError("tile must be a positive integer tuple (BM, BN, BK)")


@dataclass(frozen=True)
class MatMulHints:
    """Preferences among legal schedules within slack_percent of the best estimated cycles."""

    tile: tuple[int, int, int] | None = None
    num_stages: int | None = None
    split_k: int | None = None
    swizzle: bool | None = None
    input_reuse: str | None = None
    memory_policy: str | None = None
    prefetch: bool | None = None
    core_mapping: str | None = None
    output_stages: int | None = None
    noc_routing: str | None = None
    slack_percent: int = 5

    def __post_init__(self):
        validate_tile(self.tile)
        if type(self.slack_percent) is not int or not 0 <= self.slack_percent <= 100:
            raise ValueError("slack_percent must be in [0,100]")
        for v in (self.num_stages, self.split_k, self.output_stages):
            if v is not None and (type(v) is not int or not 0 < v <= 2**31 - 1):
                raise ValueError("stage, output_stages and split hints must be positive integers")
        for v in (self.swizzle, self.prefetch):
            if v is not None and type(v) is not bool:
                raise TypeError("swizzle and prefetch hints must be boolean")
        for v, choices in ((self.input_reuse, RETENTION), (self.memory_policy, PLACEMENTS),
                           (self.core_mapping, MAPPINGS), (self.noc_routing, ROUTINGS)):
            if v is not None and v not in choices:
                raise ValueError(f"Expected one of {choices} for hint, got {v!r}")

    def options(self):
        attrs = {"hint_slack": self.slack_percent}
        if self.tile:
            attrs.update(zip(("hint_bm", "hint_bn", "hint_bk"), self.tile))
        for name, value in (("stages", self.num_stages), ("split", self.split_k),
                            ("swizzle", self.swizzle), ("prefetch", self.prefetch),
                            ("outputs", self.output_stages)):
            if value is not None:
                attrs[f"hint_{name}"] = int(value)
        for name, value, choices in (("promotion", self.memory_policy, PLACEMENTS),
                                     ("retain", self.input_reuse, RETENTION),
                                     ("mapping", self.core_mapping, MAPPINGS),
                                     ("routing", self.noc_routing, ROUTINGS)):
            if value is not None:
                attrs[f"hint_{name}"] = choices.index(value)
        return attrs


@dataclass(frozen=True)
class MatMulPolicy:
    cost_model: bool = False
    autotune: bool = False
    split_k: int | None = None
    tail_policy: Literal["pad", "shrink"] = "pad"
    load_balance: bool = True
    memory_policy: str | None = None
    bank_aware: bool = True
    input_reuse: str = "none"
    output_stages: int | None = 1
    core_mapping: str = "linear"
    noc_routing: str = "xy"
    weight_packing: bool | Literal["auto"] = False
    multicast: bool | Literal["auto"] = False
    prefetch_distance: int | Literal["auto"] | None = None
    autotune_top_k: int | None = None
    hints: MatMulHints | None = None

    def __post_init__(self):
        if self.hints is not None and not isinstance(self.hints, MatMulHints):
            raise TypeError("Expected MatMulHints")
        if self.autotune_top_k is not None and (type(self.autotune_top_k) is not int or self.autotune_top_k <= 0):
            raise ValueError("autotune_top_k must be a positive integer")
        if self.core_mapping not in (*MAPPINGS, "auto"):
            raise ValueError("core_mapping must be linear, compact, snake or auto")
        if self.noc_routing not in (*ROUTINGS, "auto"):
            raise ValueError("noc_routing must be xy, yx, adaptive or auto")
        if self.weight_packing not in (False, True, "auto"):
            raise ValueError("weight_packing must be boolean or 'auto'")
        if self.multicast not in (False, True, "auto"):
            raise ValueError("multicast must be boolean or 'auto'")
        if (self.prefetch_distance is not None and self.prefetch_distance != "auto" and
                (type(self.prefetch_distance) is not int or not 0 <= self.prefetch_distance <= 16)):
            raise ValueError("prefetch_distance must be None, 'auto' or an integer in [0, 16]")
        if self.output_stages is not None and (type(self.output_stages) is not int or not 1 <= self.output_stages <= 16):
            raise ValueError("output_stages must be None or an integer in [1, 16]")
        if self.input_reuse not in (*RETENTION, "auto"):
            raise ValueError("input_reuse must be none, a, b or auto")
        if type(self.bank_aware) is not bool:
            raise ValueError("bank_aware must be boolean")
        if any(type(v) is not bool for v in (self.cost_model, self.autotune, self.load_balance)):
            raise ValueError("cost_model, autotune and load_balance must be boolean")
        if self.split_k is not None and (type(self.split_k) is not int or self.split_k <= 0):
            raise ValueError("split_k must be a positive integer")
        if self.memory_policy not in (None, "auto", *PLACEMENTS):
            raise ValueError("memory_policy must be auto, direct, shared_a, shared_b or shared")
        if self.tail_policy not in ("pad", "shrink"):
            raise ValueError("tail_policy must be 'pad' or 'shrink'")

    @property
    def tune(self):
        return self.autotune or self.autotune_top_k is not None

    @property
    def search(self):
        return self.cost_model or self.tune or self.hints is not None


@dataclass(frozen=True)
class MatMulEpilogue:
    """Operations on the completed FP32 accumulator before its only HBM store."""

    bias: Literal["none", "column", "matrix"] = "none"
    activation: Literal["none", "relu", "maxnum"] = "none"


@dataclass(frozen=True)
class MatMulTrial:
    candidate: MatMulCost
    stats: NPUMatMulStats
    predicted_rank: int = 1

    @property
    def prediction_error_pct(self) -> float:
        return 100 * (self.candidate.total_cycles - self.stats.total_cycles) / self.stats.total_cycles

    def rank(self):
        c = self.candidate
        return (self.stats.total_cycles, self.stats.vmem_used_bytes, c.split_k, c.num_stages, c.tile,
                c.swizzle, PLACEMENTS.index(c.memory_policy), RETENTION.index(c.input_reuse), c.output_stages,
                MAPPINGS.index(c.core_mapping), ROUTINGS.index(c.noc_routing), c.weight_packing, c.multicast,
                c.prefetch_distance)


@dataclass(frozen=True)
class MatMulTuningSummary:
    candidate_count: int
    evaluated_count: int
    winner_predicted_rank: int
    baseline_cycles: int  # Simulated time of the static cost model's first choice.
    winner_cycles: int
    mean_absolute_error_pct: float

    @property
    def speedup(self) -> float:
        return self.baseline_cycles / self.winner_cycles


@dataclass
class CompiledNPUMatMul:
    ir: MatMulIR
    hw: NPUMatMulHWConfig
    pass_trace: list[PassSnapshot]
    binary: Binary
    grid: MatrixGrid
    a_slot_offsets: list[int]
    b_slot_offsets: list[int]
    c_acc_offset: int
    total_vmem_bytes: int
    epilogue: MatMulEpilogue = MatMulEpilogue()
    last_stats: NPUMatMulStats | None = None
    cost_candidates: tuple[MatMulCost, ...] = ()
    autotune_results: tuple[MatMulTrial, ...] = ()
    autotune_seconds: float = 0.0
    dma_descriptors: tuple[DMADescriptor, ...] = ()

    @property
    def tuning_summary(self) -> MatMulTuningSummary | None:
        trials = self.autotune_results
        if not trials:
            return None
        baseline = next(t for t in trials if t.predicted_rank == 1)
        return MatMulTuningSummary(
            len(self.cost_candidates), len(trials), trials[0].predicted_rank,
            baseline.stats.total_cycles, trials[0].stats.total_cycles,
            sum(abs(t.prediction_error_pct) for t in trials) / len(trials),
        )

    @property
    def split_k(self) -> int:
        return len(self.grid.partitions)

    @property
    def schedule(self) -> tuple[MatrixStep, ...]:
        return tuple(step for part in self.grid.partitions for step in part)

    @property
    def estimated_cost(self) -> MatMulCost | None:
        if self.autotune_results:
            return self.autotune_results[0].candidate
        return self.cost_candidates[0] if self.cost_candidates else None

    @property
    def npuir(self) -> str:
        return self.pass_trace[-1].ir_text

    @property
    def npuasm(self):
        return disassemble(self.binary)

    def run(self, a: Any, b: Any, c: Any, *, bias: Any = None, trace: bool = False, check_bits: bool = False,
            on_pe_update: Callable[[PEUpdate], None] | None = None) -> NPUMatMulStats:
        """Retain instruction timings with trace=True or stream array values with on_pe_update."""
        sim = NPUSimulator().load_binary(self.binary)
        if ("bias" in sim.h["args"]) != (bias is not None):
            raise ValueError("Expected bias shape matching the compiled program")
        sim.bind_inputs(A=a, B=b, C=c, bias=bias)
        stats = sim.run(trace=trace, on_pe_update=on_pe_update, check_bits=check_bits)
        self.last_stats = stats
        return stats


def _verify_matmul_vliw_hazards(
    num_stages: int,
    a_offsets: list[int],
    b_offsets: list[int],
    c_offset: int,
    a_bytes: int,
    b_bytes: int,
    c_bytes: int,
) -> None:
    """Static VLIW verifier: verify all ring buffer slots & C accumulator are disjoint, and S>=2 avoids RAW/WAR."""
    regions = [
        *[(f"a_s{i}", off, off + a_bytes) for i, off in enumerate(a_offsets)],
        *[(f"b_s{i}", off, off + b_bytes) for i, off in enumerate(b_offsets)],
        ("c_acc", c_offset, c_offset + c_bytes),
    ]
    for i in range(len(regions)):
        n1, l1, r1 = regions[i]
        for j in range(i + 1, len(regions)):
            n2, l2, r2 = regions[j]
            if l1 < r2 and l2 < r1:
                raise RuntimeError(f"VMEM static allocation overlap: {n1}[{l1},{r1}) vs {n2}[{l2},{r2})")

    if num_stages >= 2:
        prefetch = num_stages - 1
        for t in range(num_stages * 2):
            cur_slot = t % num_stages
            next_slot = (t + prefetch) % num_stages
            if cur_slot == next_slot:
                raise RuntimeError(f"VLIW multi-buffer hazard at step {t}: cur_slot == next_slot == {cur_slot}")


def compile_npu_matmul(
    m: int,
    n: int,
    k: int,
    *,
    name: str = "matmul_kernel",
    block_m: int | None = None,
    block_n: int | None = None,
    block_k: int | None = None,
    swizzle: bool | None = None,
    num_stages: int | None = None,
    cost_model: bool = False,
    autotune: bool = False,
    split_k: int | None = None,
    tail_policy: Literal["pad", "shrink"] = "pad",
    load_balance: bool = True,
    memory_policy: str | None = None,
    bank_aware: bool = True,
    input_reuse: str = "none",
    output_stages: int | None = 1,
    core_mapping: str = "linear",
    noc_routing: str = "xy",
    weight_packing: bool | Literal["auto"] = False,
    multicast: bool | Literal["auto"] = False,
    prefetch_distance: int | Literal["auto"] | None = None,
    autotune_top_k: int | None = None,
    hints: MatMulHints | None = None,
    hw: NPUMatMulHWConfig | None = None,
    epilogue: MatMulEpilogue = MatMulEpilogue(),
) -> CompiledNPUMatMul:
    """Rank legal settings statically (cost_model) or by simulation (autotune).

    Defaults to (32, 32, 16), two slots, XOR and one K partition. Search
    respects pinned settings and tries legal split counts on multicore targets.
    memory_policy="auto" compares direct DMA and feasible panel promotions.
    input_reuse="auto", output_stages=None and core_mapping="auto" search
    residency, output pipelining and physical placement, respectively.
    autotune_top_k=N enables simulation for only the first N static candidates.
    """
    policy = MatMulPolicy(
        cost_model=cost_model, autotune=autotune, split_k=split_k, tail_policy=tail_policy,
        load_balance=load_balance, memory_policy=memory_policy, bank_aware=bank_aware,
        input_reuse=input_reuse, output_stages=output_stages, core_mapping=core_mapping,
        noc_routing=noc_routing, weight_packing=weight_packing, multicast=multicast,
        prefetch_distance=prefetch_distance, autotune_top_k=autotune_top_k, hints=hints,
    )
    tile = (block_m, block_n, block_k)
    if not policy.search:
        tile = tuple(default if d is None else d for d, default in zip(tile, (32, 32, 16)))
        num_stages = 2 if num_stages is None else num_stages
    return _compile_matmul(name, m, n, k, tile, num_stages, swizzle,
                           hw or NPUMatMulHWConfig(), epilogue or MatMulEpilogue(), policy=policy)


def _compile_matmul(name, m, n, k, tile, num_stages, swizzle, cfg, epilogue, module=None, *, policy):
    validate_dma(cfg.dma_channels, cfg.dma_queue_depth)
    if cfg.fabric is not None and not isinstance(cfg.fabric, NPUFabricConfig):
        raise TypeError("Expected NPUFabricConfig for fabric")
    if cfg.fabric is None and policy.core_mapping != "linear":
        raise ValueError("Physical core_mapping requires a fabric")
    if cfg.fabric is None and policy.noc_routing != "xy":
        raise ValueError("Physical noc_routing requires a fabric")
    if cfg.sram is not None and not isinstance(cfg.sram, NPUSRAMConfig):
        raise TypeError("Expected NPUSRAMConfig for sram")
    dims = (m, n, k, *(d for d in tile or () if d is not None),
            cfg.mxu_dim, cfg.vpu_width, cfg.vmem_size_bytes, cfg.dma_bytes_per_cycle,
            cfg.num_cores, cfg.shared_bytes_per_cycle, cfg.interconnect_bytes_per_cycle)
    if swizzle is not None and type(swizzle) is not bool:
        raise ValueError("swizzle must be boolean")
    nonnegative = (cfg.dma_startup_cycles, cfg.bank_conflict_penalty,
                   cfg.shared_sram_bytes, cfg.interconnect_startup_cycles)
    if any(type(d) is not int or d < 0 for d in nonnegative):
        raise ValueError("Startup cycles, bank penalty and shared SRAM must be nonnegative integers")
    if any(type(d) is not int or d <= 0 for d in dims):
        raise ValueError("Matrix dimensions, tile sizes and hardware dimensions must be positive integers")
    if cfg.fabric and cfg.fabric.memory_node >= cfg.num_cores:
        raise ValueError("memory_node must be an active core ID")
    if num_stages is not None and (type(num_stages) is not int or num_stages < 1):
        raise ValueError("num_stages must be a positive integer")
    if epilogue.bias not in ("none", "column", "matrix") or epilogue.activation not in ("none", "relu", "maxnum"):
        raise ValueError("Unsupported matmul epilogue")
    started = perf_counter_ns()
    (ir, trace, grid, a_offsets, b_offsets, c_offset, cursor, epilogue, costs) = lower_matrix(
        name, m, n, k, tile, num_stages, swizzle, cfg, epilogue, module, policy
    )
    block_m, block_n, block_k = ir.block_m, ir.block_n, ir.block_k
    num_stages = ir.num_stages
    a_bytes, b_bytes, c_bytes = block_m * block_k * 4, block_k * block_n * 4, block_m * block_n * 4
    _verify_matmul_vliw_hazards(num_stages, a_offsets, b_offsets, c_offset,
                                a_bytes, b_bytes, grid.output_stages * c_bytes)

    source_a = "shared" if grid.promote_a else "hbm"
    source_b = "shared" if grid.promote_b else "hbm"
    # L6/L8: Lower verified DMA steps into deduplicated hardware DMA descriptors.
    desc_counts: dict[tuple[Any, ...], int] = {}
    desc_order: list[tuple[Any, ...]] = []

    def add_desc(direction, src_space, dst_space, vmem_offset, rows, cols, stride_bytes, phase, sync_id):
        key = (direction, src_space, dst_space, vmem_offset, rows, cols, stride_bytes, phase, sync_id)
        if key not in desc_counts:
            desc_counts[key] = 0
            desc_order.append(key)
        desc_counts[key] += 1

    phase_a = ir.swizzle_a.max_phase if ir.swizzle_a else 1
    phase_b = ir.swizzle_b.max_phase if ir.swizzle_b else 1
    for schedule in grid.partitions:
        for step in schedule:
            if step.opcode == "npu.dma_load_2d":
                t = step.tile
                add_desc("load_a", source_a, "vmem", a_offsets[t % len(a_offsets)],
                         block_m, block_k, k * 4, phase_a, step.sync_id)
                add_desc("load_b", source_b, "vmem", b_offsets[t % len(b_offsets)],
                         block_k, block_n, (block_n if grid.weight_packing else n) * 4, phase_b, step.sync_id)
    for out_slot in range(grid.output_stages):
        add_desc("store_c", "vmem", "hbm", c_offset + out_slot * c_bytes,
                 block_m, block_n, n * 4, 1, None)
    descriptors = tuple(
        DMADescriptor(idx, *key, reuse_count=desc_counts[key])
        for idx, key in enumerate(desc_order)
    )

    kernel = CompiledNPUMatMul(
        ir=ir,
        hw=cfg,
        pass_trace=trace,
        binary=Binary(),
        grid=grid,
        a_slot_offsets=a_offsets,
        b_slot_offsets=b_offsets,
        c_acc_offset=c_offset,
        total_vmem_bytes=cursor,
        epilogue=epilogue,
        cost_candidates=costs,
        dma_descriptors=descriptors,
    )
    kernel.binary = matrix_program(kernel).encode()
    if policy.tune:
        kernel = _autotune(kernel, policy, module)
        kernel.autotune_seconds = (perf_counter_ns() - started) / 1e9
    return kernel


def _autotune(initial, policy, module):
    """Execute the selected prefix of the static ranking on one FP32 workload."""
    ir, ep = initial.ir, initial.epilogue
    rng = np.random.default_rng(0)
    a = rng.standard_normal((ir.m, ir.k), dtype=np.float32) / np.float32(ir.k ** 0.5)
    b = rng.standard_normal((ir.k, ir.n), dtype=np.float32)
    expected = a @ b
    bias = None
    if ep.bias != "none":
        bias = rng.standard_normal(ir.n if ep.bias == "column" else expected.shape, dtype=np.float32)
        expected += bias
    if ep.activation != "none":
        np.maximum(expected, 0, out=expected)
    out = np.empty_like(expected)
    trials = []
    best = None
    winner = initial
    for index, candidate in enumerate(initial.cost_candidates[:policy.autotune_top_k]):
        kernel = initial if index == 0 else _compile_matmul(
            ir.name, ir.m, ir.n, ir.k, candidate.tile, candidate.num_stages, candidate.swizzle,
            initial.hw, ep, module,
            policy=replace(policy, cost_model=True, autotune=False, autotune_top_k=None, split_k=candidate.split_k,
                           memory_policy=candidate.memory_policy, input_reuse=candidate.input_reuse,
                           output_stages=candidate.output_stages, core_mapping=candidate.core_mapping,
                           noc_routing=candidate.noc_routing, weight_packing=candidate.weight_packing,
                           multicast=candidate.multicast, prefetch_distance=candidate.prefetch_distance),
        )
        out.fill(np.nan)
        stats = kernel.run(a, b, out, bias=bias)
        np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4, err_msg=str(candidate))
        trial = MatMulTrial(candidate, stats, index + 1)
        if best is None or trial.rank() < best.rank():
            winner, best = kernel, trial
        trials.append(trial)
    winner.cost_candidates = initial.cost_candidates
    winner.autotune_results = tuple(sorted(trials, key=MatMulTrial.rank))
    winner.last_stats = None
    return winner
