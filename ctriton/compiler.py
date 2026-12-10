"""Compile for sm_75 using Triton or the direct PTX backend."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import triton
from triton.backends.compiler import GPUTarget
from triton.runtime.jit import JITFunction

from ctriton.codegen.ptx_lower import lower_to_ptx
from ctriton.codegen.ptxas import assemble_ptx
from ctriton.frontend.triton_bridge import ExtractedTTIR, extract_raw_ttir, prepare_triton_source
from ctriton.passes.cache_hint import CacheHintPass
from ctriton.passes.code_motion import CodeMotionPass
from ctriton.passes.contiguity import ContiguityAnalysisPass
from ctriton.passes.fast_math import FastMathPass
from ctriton.passes.layout_assign import LayoutAssignPass
from ctriton.passes.pipeline import PassPipeline
from ctriton.passes.reduction_opt import ReductionOptPass
from ctriton.passes.reg_budget import RegBudgetPass
from ctriton.passes.scalar_opt import ScalarOptPass
from ctriton.runtime.launcher import CompiledKernel, TritonKernel
from ctriton.target.sm75 import SM75, SM75Target


CompilerBackend = Literal["triton", "direct"]


@dataclass
class CompileOptions:
    num_warps: int | None = None
    vec_width: int | None = None
    maxnreg: int | None = None
    maxrregcount: int | None = None
    enable_fast_exp: bool = True
    enable_hoist_rcp: bool = True
    streaming_stores: bool = False
    streaming_loads: bool = False
    verify_ir: bool = False
    trace_passes: bool = False
    # Stage 2/3 options
    num_stages: int | None = None
    use_xor_swizzle: bool = True
    warps_m: int | None = None
    warps_n: int | None = None
    backend: CompilerBackend = "triton"


@dataclass
class CompileArtifacts:
    kernel: CompiledKernel | TritonKernel
    extracted: ExtractedTTIR | None = None
    pass_timings_ms: dict[str, float] = field(default_factory=dict)
    codegen_time_ms: float = 0.0
    total_compile_ms: float = 0.0
    assembly_time_ms: float = 0.0


def _compile_with_triton(
    fn: JITFunction,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    options: CompileOptions,
    target: SM75Target,
) -> CompileArtifacts:
    direct_options = {
        "vec_width": options.vec_width is not None,
        "enable_fast_exp": not options.enable_fast_exp,
        "enable_hoist_rcp": not options.enable_hoist_rcp,
        "streaming_stores": options.streaming_stores,
        "streaming_loads": options.streaming_loads,
        "verify_ir": options.verify_ir,
        "trace_passes": options.trace_passes,
        "use_xor_swizzle": not options.use_xor_swizzle,
        "warps_m": options.warps_m is not None,
        "warps_n": options.warps_n is not None,
    }
    unsupported = [name for name, enabled in direct_options.items() if enabled]
    if unsupported:
        raise ValueError(f'Use backend="direct" for {", ".join(unsupported)}')

    start = time.perf_counter()
    cuda_target = GPUTarget("cuda", int(target.arch.removeprefix("sm_")), target.warp_size)
    source, launch_options, _ = prepare_triton_source(fn, args, kwargs, cuda_target)
    compile_options = {
        **vars(launch_options),
        "debug": launch_options.debug or fn.debug or triton.knobs.runtime.debug,
    }
    if options.num_stages is not None:
        compile_options["num_stages"] = options.num_stages
    if options.num_warps is not None:
        compile_options["num_warps"] = options.num_warps
    if options.maxnreg is not None:
        compile_options["maxnreg"] = options.maxnreg
    if options.maxrregcount is not None:
        flags = compile_options.get("ptx_options") or ""
        compile_options["ptx_options"] = f"{flags} --maxrregcount={options.maxrregcount}".strip()

    compiled = triton.compile(source, target=cuda_target, options=compile_options)
    elapsed_ms = (time.perf_counter() - start) * 1000
    return CompileArtifacts(kernel=TritonKernel(compiled, elapsed_ms), total_compile_ms=elapsed_ms)


def build_stage1_pipeline(options: CompileOptions, target: SM75Target = SM75) -> PassPipeline:
    return PassPipeline(
        passes=[
            ScalarOptPass(),
            FastMathPass(
                enable_fast_exp=options.enable_fast_exp,
                enable_hoist_rcp=options.enable_hoist_rcp,
            ),
            ScalarOptPass(),  # clean up dead ops exposed by fast_math
            CodeMotionPass(),  # shrink live register ranges across reductions
            ContiguityAnalysisPass(),
            LayoutAssignPass(num_warps=options.num_warps, forced_vec_width=options.vec_width),
            ReductionOptPass(),
            CacheHintPass(
                streaming_stores=options.streaming_stores,
                streaming_loads=options.streaming_loads,
            ),
            RegBudgetPass(maxnreg=options.maxnreg),
        ],
        target=target,
        verify_each=options.verify_ir,
        trace=options.trace_passes,
    )


def compile_triton_kernel(
    fn: JITFunction,
    *sample_args: Any,
    options: CompileOptions | None = None,
    target: SM75Target = SM75,
    **sample_kwargs: Any,
) -> CompileArtifacts:
    """Compile a @triton.jit function through the standard Triton pipeline by default."""
    opts = options or CompileOptions()
    if opts.backend == "triton":
        return _compile_with_triton(fn, sample_args, sample_kwargs, opts, target)
    if opts.backend != "direct":
        raise ValueError(f"Unsupported compiler backend: {opts.backend}")
    if opts.num_stages is None:
        opts = replace(opts, num_stages=2)

    t_total = time.perf_counter()

    # 1. Frontend: Triton AST -> raw pre-optimization TTIR -> CompetIR
    extracted = extract_raw_ttir(fn, *sample_args, arch=75, verify=opts.verify_ir, **sample_kwargs)
    mod = extracted.module

    # 2. Check if Stage 2/3 (GEMM / FlashAttention) specialized path applies
    fn_ir = mod.kernel
    has_dot = any(op.opcode == "tt.dot" for op in fn_ir.walk_ops())

    if has_dot:
        # Delegate to Stage 2/3 GEMM / Attention optimizer & codegen (added in Phase 2/3)
        from ctriton.passes.gemm_opt import compile_dot_kernel  # type: ignore

        return compile_dot_kernel(fn, extracted, opts, target, t_total)

    # 3. Stage 1 Optimization Pipeline
    pipeline = build_stage1_pipeline(opts, target=target)
    pipeline.run(mod)

    # 4. Direct PTX 8.0 Emission
    t_cg = time.perf_counter()
    lowered = lower_to_ptx(fn_ir, target=target)
    t_asm = time.perf_counter()
    cg_ms = (t_asm - t_cg) * 1000.0

    # 5. Assemble PTX -> CUBIN via ptxas --gpu-name=sm_75
    cubin = assemble_ptx(
        lowered.ptx,
        lowered.kernel_name,
        target=target,
        maxrregcount=opts.maxrregcount,
    )

    t_assembled = time.perf_counter()

    # Determine which original positional indices were elided (constexpr or equal_to_1)
    total_orig_params = len(fn.params)
    kept = set(extracted.runtime_arg_indices)
    elided_indices = {i for i in range(total_orig_params) if i not in kept}

    compiled_kernel = CompiledKernel(
        compiled=cubin,
        param_types=lowered.param_types,
        block_dim=lowered.block_dim,
        shared_mem_bytes=lowered.shared_mem_bytes,
        ttir=extracted.raw_ttir,
        constexpr_indices=elided_indices,
    )
    total_ms = (time.perf_counter() - t_total) * 1000.0
    compiled_kernel.compile_time_ms = total_ms
    return CompileArtifacts(
        kernel=compiled_kernel,
        extracted=extracted,
        pass_timings_ms=dict(pipeline.timings_ms),
        codegen_time_ms=cg_ms,
        total_compile_ms=total_ms,
        assembly_time_ms=(t_assembled - t_asm) * 1000.0,
    )
