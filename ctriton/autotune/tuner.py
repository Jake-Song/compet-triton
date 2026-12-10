"""sm_75-aware autotuner for Compet-Triton kernels."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import torch
from triton.runtime.jit import JITFunction

from benchmarks.harness import benchmark_fn
from ctriton.compiler import CompileArtifacts, CompileOptions, compile_triton_kernel
from ctriton.runtime.launcher import TritonKernel


@dataclass
class TuneResult:
    best_artifacts: CompileArtifacts
    best_options: CompileOptions
    best_kwargs: dict[str, Any]
    best_ms: float
    all_trials: list[tuple[dict[str, Any], float, int, int | None]]  # (desc, ms, regs, spill-store bytes)
    first_call_host_ms: float = 0.0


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
    flush_l2: bool = True,
    validate: Callable[[], bool] | None = None,
) -> TuneResult:
    """Search (tile constexprs, CompileOptions) on sm_75 and return the fastest valid kernel."""
    M, K = a.shape
    _, N = b.shape
    best_ms = float("inf")
    best_art: CompileArtifacts | None = None
    best_opt: CompileOptions | None = None
    best_kw: dict[str, Any] = {}
    best_host_ms = 0.0
    trials: list[tuple[dict[str, Any], float, int, int | None]] = []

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
            launch_kernel = art.kernel[grid]

            def launch():
                launch_kernel(
                    a, b, c, M, N, K,
                    a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                    *pos_constexprs,
                )

            start = time.perf_counter()
            launch()
            host_ms = (time.perf_counter() - start) * 1000
            if validate is not None and not validate():
                continue
            timing = benchmark_fn(
                launch,
                warmup=warmup,
                rep=rep,
                flush_l2=flush_l2,
            )
            ms = timing.median_ms
            if isinstance(art.kernel, TritonKernel):
                registers, spill_stores = art.kernel.compiled.n_regs, None
            else:
                registers, spill_stores = art.kernel.stats.registers, art.kernel.stats.spill_stores
            config = {**kw, "wm": opt.warps_m, "wn": opt.warps_n, "st": opt.num_stages, "mr": opt.maxrregcount}
            if opt.num_warps is not None:
                config["num_warps"] = opt.num_warps
            trials.append((config, ms, registers, spill_stores))
            if ms < best_ms:
                best_ms = ms
                best_art = art
                best_opt = opt
                best_kw = dict(kw)
                best_host_ms = host_ms
        except Exception:
            continue

    assert best_art is not None and best_opt is not None, "All GEMM autotune configs failed"
    return TuneResult(
        best_artifacts=best_art,
        best_options=best_opt,
        best_kwargs=best_kw,
        best_ms=best_ms,
        all_trials=trials,
        first_call_host_ms=best_host_ms,
    )
