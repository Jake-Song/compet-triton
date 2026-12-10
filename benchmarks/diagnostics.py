"""Collect compiler and launch diagnostics outside the GPU timing interval."""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from functools import partial
from typing import Any, Callable

import torch
import triton

from benchmarks.harness import (
    ComparisonResult,
    CompileTiming,
    Correctness,
    KernelDiagnostics,
    benchmark_fn,
    check_correctness,
)
from ctriton import CompileOptions, compile_triton_kernel
from ctriton.compiler import CompileArtifacts
from ctriton.runtime.launcher import TritonKernel
from ctriton.target.sm75 import SM75


def compile_triton(fn, grid, args, config):
    """Compile for the actual arguments, including pointer specialization, without launching."""
    compilation = getattr(getattr(triton, "knobs", None), "compilation", None)
    supported = hasattr(compilation, "listener")
    previous = compilation.listener if supported else None
    timings: dict[str, float] = {}
    cache_status = "jit_hit" if supported else "unknown"

    def listener(**event):
        nonlocal cache_status
        if event["cache_hit"]:
            cache_status = "compiler_cache_hit"
        else:
            cache_status = "miss"
            times = event["times"]
            timings["ir_initialization"] = times.ir_initialization / 1000
            timings.update((name, elapsed / 1000) for name, elapsed in times.lowering_stages)
            timings["store_metadata"] = times.store_results / 1000
        if previous is not None:
            previous(**event)

    if supported:
        compilation.listener = listener
    try:
        start = time.perf_counter()
        compiled = fn.run(*args, grid=grid, warmup=True, **config)
        elapsed_ms = (time.perf_counter() - start) * 1000
    finally:
        if supported:
            compilation.listener = previous
    return compiled, CompileTiming(elapsed_ms, cache_status, timings)


def first_call_ms(launch: Callable[[], Any]) -> float:
    """Measure the host call, including lazy module loading when applicable."""
    start = time.perf_counter()
    launch()
    return (time.perf_counter() - start) * 1000


def triton_diagnostics(compiled, compile_timing, grid, config, host_ms) -> KernelDiagnostics:
    block = int(compiled.metadata.num_warps) * SM75.warp_size
    regs = getattr(compiled, "n_regs", None)
    shared = getattr(compiled.metadata, "shared", None)
    return KernelDiagnostics(
        grid=grid,
        threads_per_block=block,
        registers_per_thread=regs,
        shared_bytes_per_block=shared,
        estimated_occupancy=SM75.occupancy(block, regs, shared) if regs and shared is not None else None,
        local_words_per_thread=getattr(compiled, "n_spills", None),
        compile=compile_timing,
        first_call_host_ms=host_ms,
        config=config,
    )


def ctriton_diagnostics(
    art: CompileArtifacts, grid, constexprs, options: CompileOptions, host_ms: float
) -> KernelDiagnostics:
    kernel = art.kernel
    config = {**asdict(options), **constexprs}
    if isinstance(kernel, TritonKernel):
        timing = CompileTiming(art.total_compile_ms, "unknown")
        return triton_diagnostics(kernel.compiled, timing, grid, config, host_ms)

    stats = kernel.stats
    cache_hit = kernel.compiled.cache_hit
    block = math.prod(kernel.block_dim)
    shared = stats.smem_bytes + kernel.shared_mem_bytes
    return KernelDiagnostics(
        grid=grid,
        threads_per_block=block,
        registers_per_thread=stats.registers or None,
        shared_bytes_per_block=shared,
        estimated_occupancy=SM75.occupancy(block, stats.registers, shared) if stats.registers else None,
        spill_store_bytes=stats.spill_stores,
        spill_load_bytes=stats.spill_loads,
        stack_frame_bytes=stats.stack_frame_bytes,
        compile=CompileTiming(
            art.total_compile_ms,
            "assembly_hit" if cache_hit else "miss",
            {
                **(art.extracted.stage_timings_ms if art.extracted is not None else {}),
                "ptx_codegen": art.codegen_time_ms,
                "assembly": art.assembly_time_ms,
            },
            art.pass_timings_ms,
            None if cache_hit else stats.ptxas_time_ms,
        ),
        first_call_host_ms=host_ms,
        config=config,
    )


def _correctness(actual, ref, atol, rtol) -> Correctness:
    passed, abs_err, rel_err = check_correctness(actual, ref, atol, rtol)
    return Correctness(
        passed and math.isfinite(abs_err) and math.isfinite(rel_err),
        abs_err if math.isfinite(abs_err) else None,
        rel_err if math.isfinite(rel_err) else None,
    )


def compare(
    name, shape, launch_t, launch_c, diag_t, diag_c, out_t, out_c, ref,
    *, atol, rtol, warmup=25, rep=100, bytes_moved=None, flops=None, flush_l2=True,
    mode="fixed", reference_launch=None, triton_tuning=None, ctriton_tuning=None,
) -> ComparisonResult:
    correct_t = _correctness(out_t, ref, atol, rtol)
    correct_c = _correctness(out_c, ref, atol, rtol)
    bench = partial(
        benchmark_fn, warmup=warmup, rep=rep, bytes_moved=bytes_moved, flops=flops, flush_l2=flush_l2,
    )
    return ComparisonResult(
        name=name,
        shape_desc=shape,
        mode=mode,
        triton=bench(launch_t),
        ctriton=bench(launch_c),
        max_abs_err=correct_c.max_abs_err,
        max_rel_err=correct_c.max_rel_err,
        passed=correct_t.passed and correct_c.passed,
        triton_correctness=correct_t,
        ctriton_correctness=correct_c,
        atol=atol,
        rtol=rtol,
        triton_regs=diag_t.registers_per_thread,
        ctriton_regs=diag_c.registers_per_thread,
        triton_spills=diag_t.local_words_per_thread,
        ctriton_spills=diag_c.spill_store_bytes,
        ctriton_smem=diag_c.shared_bytes_per_block,
        triton_compile_ms=diag_t.compile.wall_ms,
        ctriton_compile_ms=diag_c.compile.wall_ms,
        triton_diagnostics=diag_t,
        ctriton_diagnostics=diag_c,
        triton_tuning=triton_tuning,
        ctriton_tuning=ctriton_tuning,
        logical_bytes=bytes_moved,
        effective_flops=flops,
        output_dtype=str(out_t.dtype).removeprefix("torch."),
        ref_timing=bench(reference_launch) if reference_launch is not None else None,
    )


def compare_fixed(
    name, shape, fn, grid, args_t, args_c, constexprs, triton_options, ctriton_options,
    out_t, out_c, ref, **bench_options,
) -> ComparisonResult:
    config_t = {**constexprs, **triton_options}
    compiled, timing = compile_triton(fn, grid, args_t, config_t)
    launch_t = partial(fn[grid], *args_t, **config_t)
    art = compile_triton_kernel(fn, *args_c, options=ctriton_options, **constexprs)
    positional_constants = [constexprs[name] for name in fn.arg_names[len(args_c):]]
    launch_c = partial(art.kernel[grid], *args_c, *positional_constants)
    host_t = first_call_ms(launch_t)
    host_c = first_call_ms(launch_c)
    diag_t = triton_diagnostics(compiled, timing, grid, config_t, host_t)
    diag_c = ctriton_diagnostics(art, grid, constexprs, ctriton_options, host_c)
    return compare(
        name, shape, launch_t, launch_c, diag_t, diag_c, out_t, out_c, ref, **bench_options,
    )
