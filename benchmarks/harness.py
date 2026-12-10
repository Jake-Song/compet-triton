"""Fair head-to-head benchmarking harness comparing ctriton vs Triton on sm_75."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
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


@dataclass
class ComparisonResult:
    name: str
    shape_desc: str
    triton: BenchTiming
    ctriton: BenchTiming
    max_abs_err: float
    max_rel_err: float
    passed: bool
    triton_regs: int | None = None
    ctriton_regs: int | None = None
    triton_spills: int | None = None
    ctriton_spills: int | None = None
    ctriton_smem: int | None = None
    triton_compile_ms: float | None = None
    ctriton_compile_ms: float | None = None
    ref_timing: BenchTiming | None = None  # e.g., PyTorch/cuBLAS ceiling

    @property
    def speedup(self) -> float:
        return self.triton.median_ms / self.ctriton.median_ms if self.ctriton.median_ms > 0 else 0.0


# 16 MiB buffer (4x Turing's 4 MiB L2) to guarantee full L2 eviction between timed runs
_L2_FLUSH_BUF: torch.Tensor | None = None


def flush_l2_cache() -> None:
    global _L2_FLUSH_BUF
    if _L2_FLUSH_BUF is None:
        _L2_FLUSH_BUF = torch.empty(4 * 1024 * 1024, dtype=torch.int32, device="cuda")
    _L2_FLUSH_BUF.zero_()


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
    p20 = times[int(0.2 * len(times))]
    p80 = times[int(0.8 * len(times))]
    mn = times[0]

    gbps = (bytes_moved / (med * 1e-3)) / 1e9 if bytes_moved is not None and med > 0 else None
    tflops = (flops / (med * 1e-3)) / 1e12 if flops is not None and med > 0 else None
    return BenchTiming(median_ms=med, p20_ms=p20, p80_ms=p80, min_ms=mn, gbps=gbps, tflops=tflops)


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


def format_results_table(results: list[ComparisonResult]) -> str:
    """Format a Markdown comparison table."""
    lines = [
        f"### Benchmark Results on {SM75.name} (`{SM75.arch}`, Peak {SM75.peak_bandwidth_gbps:.0f} GB/s)",
        "",
        "| Kernel | Shape | Triton (ms) | ctriton (ms) | Speedup | Throughput (Triton / ctriton) | Regs (T/C) | MaxAbsErr | Status |",
        "|---|---|---:|---:|---:|---|---:|---:|:---:|",
    ]
    for r in results:
        if r.triton.tflops is not None and r.ctriton.tflops is not None:
            tput = f"{r.triton.tflops:.2f} / {r.ctriton.tflops:.2f} TFLOPS"
        elif r.triton.gbps is not None and r.ctriton.gbps is not None:
            tput = f"{r.triton.gbps:.1f} / {r.ctriton.gbps:.1f} GB/s"
        else:
            tput = "-"
        regs_str = f"{r.triton_regs or '-'} / {r.ctriton_regs or '-'}"
        status = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| {r.name} | {r.shape_desc} | {r.triton.median_ms:.4f} | {r.ctriton.median_ms:.4f} "
            f"| **{r.speedup:.2f}x** | {tput} | {regs_str} | {r.max_abs_err:.2e} | {status} |"
        )
    return "\n".join(lines)
