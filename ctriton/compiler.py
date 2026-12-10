"""Top-level Compet-Triton compiler driver: @triton.jit -> raw TTIR -> CompetIR -> Passes -> PTX -> CUBIN."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from triton.runtime.jit import JITFunction

from ctriton.codegen.ptx_lower import lower_to_ptx
from ctriton.codegen.ptxas import assemble_ptx
from ctriton.frontend.triton_bridge import ExtractedTTIR, extract_raw_ttir
from ctriton.passes.cache_hint import CacheHintPass
from ctriton.passes.code_motion import CodeMotionPass
from ctriton.passes.contiguity import ContiguityAnalysisPass
from ctriton.passes.fast_math import FastMathPass
from ctriton.passes.layout_assign import LayoutAssignPass
from ctriton.passes.pipeline import PassPipeline
from ctriton.passes.reduction_opt import ReductionOptPass
from ctriton.passes.reg_budget import RegBudgetPass
from ctriton.passes.scalar_opt import ScalarOptPass
from ctriton.runtime.launcher import CompiledKernel
from ctriton.target.sm75 import SM75, SM75Target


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
    num_stages: int = 2
    use_xor_swizzle: bool = True
    warps_m: int | None = None
    warps_n: int | None = None


@dataclass
class CompileArtifacts:
    kernel: CompiledKernel
    extracted: ExtractedTTIR
    pass_timings_ms: dict[str, float] = field(default_factory=dict)
    codegen_time_ms: float = 0.0
    total_compile_ms: float = 0.0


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
    """Compile a @triton.jit function through ctriton's optimizer and direct PTX backend for sm_75."""
    opts = options or CompileOptions()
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
    cg_ms = (time.perf_counter() - t_cg) * 1000.0

    # 5. Assemble PTX -> CUBIN via ptxas --gpu-name=sm_75
    cubin = assemble_ptx(
        lowered.ptx,
        lowered.kernel_name,
        target=target,
        maxrregcount=opts.maxrregcount,
    )

    total_ms = (time.perf_counter() - t_total) * 1000.0

    # Determine which original positional indices were elided (constexpr or equal_to_1)
    total_orig_params = len(fn.params)
    kept = set(extracted.runtime_arg_indices)
    elided_indices = {i for i in range(total_orig_params) if i not in kept}

    compiled_kernel = CompiledKernel(
        compiled=cubin,
        param_types=lowered.param_types,
        block_dim=lowered.block_dim,
        shared_mem_bytes=lowered.shared_mem_bytes,
        compile_time_ms=total_ms,
        ttir=extracted.raw_ttir,
        constexpr_indices=elided_indices,
    )
    return CompileArtifacts(
        kernel=compiled_kernel,
        extracted=extracted,
        pass_timings_ms=dict(pipeline.timings_ms),
        codegen_time_ms=cg_ms,
        total_compile_ms=total_ms,
    )
