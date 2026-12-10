"""Fair head-to-head benchmarking harness comparing ctriton vs Triton on sm_75."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Callable

import torch

from ctriton.target.sm75 import SM75


@dataclass
class BenchTiming:
    median_ms: float
    p20_ms: float
    p80_ms: float
    min_ms: float
    gbps: float | None = None
    tflops: float | None = None
    samples: int = 0
    warmup: int = 0


@dataclass
class Correctness:
    passed: bool
    max_abs_err: float | None
    max_rel_err: float | None


@dataclass
class CompileTiming:
    wall_ms: float
    cache_status: str
    stages_ms: dict[str, float] = field(default_factory=dict)
    passes_ms: dict[str, float] = field(default_factory=dict)
    ptxas_process_ms: float | None = None


@dataclass
class KernelDiagnostics:
    grid: tuple[int, ...]
    threads_per_block: int
    registers_per_thread: int | None
    shared_bytes_per_block: int | None
    compile: CompileTiming
    first_call_host_ms: float
    config: dict[str, int | float | str | bool | None]
    estimated_occupancy: float | None = None
    local_words_per_thread: int | None = None
    spill_store_bytes: int | None = None
    spill_load_bytes: int | None = None
    stack_frame_bytes: int | None = None


@dataclass
class TuningTiming:
    wall_ms: float
    candidates: int
    measured_candidates: int


@dataclass
class ComparisonResult:
    name: str
    shape_desc: str
    triton: BenchTiming
    ctriton: BenchTiming
    max_abs_err: float | None
    max_rel_err: float | None
    passed: bool
    triton_regs: int | None = None
    ctriton_regs: int | None = None
    triton_spills: int | None = None
    ctriton_spills: int | None = None
    ctriton_smem: int | None = None
    triton_compile_ms: float | None = None
    ctriton_compile_ms: float | None = None
    ref_timing: BenchTiming | None = None  # e.g., PyTorch/cuBLAS ceiling
    mode: str = "fixed"
    triton_correctness: Correctness | None = None
    ctriton_correctness: Correctness | None = None
    atol: float | None = None
    rtol: float | None = None
    triton_diagnostics: KernelDiagnostics | None = None
    ctriton_diagnostics: KernelDiagnostics | None = None
    triton_tuning: TuningTiming | None = None
    ctriton_tuning: TuningTiming | None = None
    logical_bytes: int | None = None
    effective_flops: int | None = None
    output_dtype: str | None = None

    @property
    def speedup(self) -> float | None:
        if self.passed and min(self.triton.median_ms, self.ctriton.median_ms) > 0:
            return self.triton.median_ms / self.ctriton.median_ms
        return None


# Touch 16 MiB before each measured invocation to evict prior workload data.
L2_FLUSH_BYTES = 16 * 1024 * 1024
_L2_FLUSH_BUFFERS: dict[int, torch.Tensor] = {}


def flush_l2_cache() -> None:
    device = torch.cuda.current_device()
    if device not in _L2_FLUSH_BUFFERS:
        _L2_FLUSH_BUFFERS[device] = torch.empty(L2_FLUSH_BYTES // 4, dtype=torch.int32, device="cuda")
    _L2_FLUSH_BUFFERS[device].zero_()


def benchmark_fn(
    fn: Callable[[], None],
    *,
    warmup: int = 25,
    rep: int = 100,
    bytes_moved: int | None = None,
    flops: int | None = None,
    flush_l2: bool = True,
) -> BenchTiming:
    """Measure GPU kernel latency using CUDA Events with L2 cache flush between iterations."""
    if rep < 1:
        raise ValueError("rep must be positive")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]

    for i in range(rep):
        if flush_l2:
            flush_l2_cache()
        start_events[i].record()
        fn()
        end_events[i].record()

    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(start_events, end_events))
    med = statistics.median(times)
    if len(times) == 1:
        p20 = p80 = med
    else:
        p20, _, _, p80 = statistics.quantiles(times, n=5, method="inclusive")
    mn = times[0]

    gbps = (bytes_moved / (med * 1e-3)) / 1e9 if bytes_moved is not None and med > 0 else None
    tflops = (flops / (med * 1e-3)) / 1e12 if flops is not None and med > 0 else None
    return BenchTiming(
        median_ms=med, p20_ms=p20, p80_ms=p80, min_ms=mn, gbps=gbps,
        tflops=tflops, samples=rep, warmup=warmup,
    )


def check_correctness(
    actual: torch.Tensor,
    expected: torch.Tensor,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> tuple[bool, float, float]:
    a = actual.float()
    b = expected.float()
    diff = (a - b).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    denom = b.abs().clamp(min=1e-7)
    max_rel = float((diff / denom).max().item()) if diff.numel() > 0 else 0.0
    ok = bool(torch.allclose(a, b, atol=atol, rtol=rtol))
    return ok, max_abs, max_rel


def format_results_table(results: list[ComparisonResult], device_name: str | None = None) -> str:
    """Format a Markdown comparison table."""
    lines = [
        f"### Benchmark Results on {device_name or torch.cuda.get_device_name()} (`{SM75.arch}`)",
        "",
        "| Kernel | Shape | Mode | Triton µs p50 [p20–p80] | ctriton µs p50 [p20–p80] | Speedup | Effective throughput (T/C) | Regs (T/C) | Correct (T/C) |",
        "|---|---|---|---:|---:|---:|---|---:|:---:|",
    ]
    for r in results:
        if r.triton.tflops is not None and r.ctriton.tflops is not None:
            tput = f"{r.triton.tflops:.2f} / {r.ctriton.tflops:.2f} TFLOPS"
        elif r.triton.gbps is not None and r.ctriton.gbps is not None:
            tput = f"{r.triton.gbps:.1f} / {r.ctriton.gbps:.1f} GB/s"
        else:
            tput = "-"
        regs_str = " / ".join("-" if value is None else str(value) for value in (r.triton_regs, r.ctriton_regs))
        status = " / ".join(
            "-" if check is None else "PASS" if check.passed else "FAIL"
            for check in (r.triton_correctness, r.ctriton_correctness)
        )
        speedup = f"**{r.speedup:.2f}x**" if r.speedup is not None else "-"
        latency = [
            f"{t.median_ms * 1000:.2f} [{t.p20_ms * 1000:.2f}–{t.p80_ms * 1000:.2f}]"
            for t in (r.triton, r.ctriton)
        ]
        lines.append(
            f"| {r.name} | {r.shape_desc} | {r.mode} | {latency[0]} | {latency[1]} "
            f"| {speedup} | {tput} | {regs_str} | {status} |"
        )
    return "\n".join(lines)
