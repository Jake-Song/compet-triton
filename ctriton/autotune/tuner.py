"""sm_75-aware autotuner for Compet-Triton kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from triton.runtime.jit import JITFunction

from benchmarks.harness import benchmark_fn
from ctriton.compiler import CompileArtifacts, CompileOptions, compile_triton_kernel


@dataclass
class TuneResult:
    best_artifacts: CompileArtifacts
    best_options: CompileOptions
    best_kwargs: dict[str, Any]
    best_ms: float
    all_trials: list[tuple[dict[str, Any], float, int, int]]  # (desc, ms, regs, spills)


def autotune_gemm(
    fn: JITFunction,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    grid_fn: Callable[[dict[str, Any]], tuple[int, ...]],
    configs: list[tuple[dict[str, Any], CompileOptions]],
    *,
    warmup: int = 10,
    rep: int = 30,
) -> TuneResult:
    """Search (tile constexprs, CompileOptions) on sm_75 and return the fastest valid kernel."""
    M, K = a.shape
    _, N = b.shape
    best_ms = float("inf")
    best_art: CompileArtifacts | None = None
    best_opt: CompileOptions | None = None
    best_kw: dict[str, Any] = {}
    trials: list[tuple[dict[str, Any], float, int, int]] = []

    for kw, opt in configs:
        try:
            art = compile_triton_kernel(
                fn,
                a, b, c, M, N, K,
                a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                options=opt,
                **kw,
            )
            grid = grid_fn(kw)
            pos_constexprs = [kw[k] for k in kw]
            timing = benchmark_fn(
                lambda: art.kernel[grid](
                    a, b, c, M, N, K,
                    a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                    *pos_constexprs,
                ),
                warmup=warmup,
                rep=rep,
            )
            ms = timing.median_ms
            trials.append(({**kw, "wm": opt.warps_m, "wn": opt.warps_n, "st": opt.num_stages, "mr": opt.maxrregcount}, ms, art.kernel.stats.registers, art.kernel.stats.spill_stores))
            if ms < best_ms:
                best_ms = ms
                best_art = art
                best_opt = opt
                best_kw = dict(kw)
        except Exception:
            continue

    assert best_art is not None and best_opt is not None, "All GEMM autotune configs failed"
    return TuneResult(
        best_artifacts=best_art,
        best_options=best_opt,
        best_kwargs=best_kw,
        best_ms=best_ms,
        all_trials=trials,
    )
