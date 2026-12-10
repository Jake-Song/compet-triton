"""Stage 3 FlashAttention pattern recognition & Turing sm_75 Tensor Core lowering bridge.

Recognizes standard `@triton.jit` FlashAttention forward kernels containing two `tt.dot` ops
inside a KV `scf.for` loop:
  1. `S = tt.dot(Q, K^T)` -> scale + optional causal mask -> online softmax (`max`, `exp`/`exp2`, `sum`)
  2. `O = O * alpha + tt.dot(P, V)` -> epilogue `O / l_i` -> `tt.store`

Lowers the exact scalar prologue (batch/head pointer arithmetic & start_m) directly from CompetIR,
then emits our register-resident Zero-SMEM MMA-to-MMA FlashAttention kernel via `ptx_attention_sm75.py`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from triton.runtime.jit import JITFunction

from ctriton.codegen.ptx_attention_sm75 import (
    AttentionRuntimeRegs,
    AttentionSchedule,
    emit_sm75_attention_body,
)
from ctriton.codegen.ptx_builder import PTXBuilder, PTXParam
from ctriton.codegen.ptx_lower import _param_ptx_type
from ctriton.codegen.ptxas import assemble_ptx
from ctriton.frontend.triton_bridge import ExtractedTTIR
from ctriton.ir.ops import Function, Op, Value
from ctriton.ir.types import F32, PointerType, ScalarType, TensorType
from ctriton.passes.gemm_opt import _extract_row_base, _lower_scalar_prologue, _trace_row_col_expr
from ctriton.passes.scalar_opt import ScalarOptPass
from ctriton.runtime.launcher import CompiledKernel
from ctriton.target.sm75 import SM75, SM75Target


@dataclass
class ExtractedAttentionPattern:
    block_m: int
    block_n: int
    head_dim: int
    causal: bool
    q_ptr: Value
    k_ptr: Value
    v_ptr: Value
    o_ptr: Value
    m_start: Value
    seq_len: Value
    stride_qm: Value
    stride_kn: Value
    stride_vn: Value
    stride_om: Value
    sm_scale: Value
    prologue_ops: list[Op]


def _trace_base_ptr_scalar(val: Value) -> Value | None:
    """Trace a pointer tensor back to its scalar base pointer (including per-batch/head tt.addptr)."""
    visited: set[Value] = set()

    def _walk(v: Value) -> Value | None:
        if v in visited:
            return None
        visited.add(v)
        if isinstance(v.type, PointerType):
            return v
        op = v.defining_op
        if op is None:
            return None
        if op.opcode == "tt.splat" and isinstance(op.operands[0].type, PointerType):
            return op.operands[0]
        if op.opcode in ("tt.addptr", "tt.broadcast", "tt.expand_dims"):
            for o in op.operands:
                r = _walk(o)
                if r is not None:
                    return r
        return None

    return _walk(val)


def match_attention_pattern(fn: Function, constexprs: dict[str, Any]) -> ExtractedAttentionPattern:
    """Extract FlashAttention tile sizes, pointers, strides, scale, and causal flag from CompetIR."""
    for_op: Op | None = None
    dots: list[Op] = []
    for op in fn.body.ops:
        if op.opcode == "scf.for":
            sub_dots = [s for s in op.regions[0].entry.ops if s.opcode == "tt.dot"]
            if len(sub_dots) >= 2:
                for_op = op
                dots = sub_dots
                break
    assert for_op is not None and len(dots) >= 2, "Expected FlashAttention scf.for with 2 tt.dot ops"

    dot_qk, dot_pv = dots[0], dots[1]
    q_ty = dot_qk.operands[0].type
    s_ty = dot_qk.result.type
    o_ty = dot_pv.result.type
    assert isinstance(q_ty, TensorType) and isinstance(s_ty, TensorType) and isinstance(o_ty, TensorType)

    BM, D = q_ty.shape
    BN = s_ty.shape[1]
    assert o_ty.shape == (BM, D), f"Unexpected O shape {o_ty.shape}, expected ({BM}, {D})"

    # Detect causal flag from constexprs or IR (presence of row >= col comparison inside KV loop)
    causal = bool(constexprs.get("IS_CAUSAL", constexprs.get("CAUSAL", False)))
    body = for_op.regions[0].entry
    if not causal:
        for sub in body.ops:
            if sub.opcode == "arith.cmpi" and sub.attrs.get("pred") in ("sge", "sgt"):
                if isinstance(sub.result.type, TensorType) and sub.result.type.shape == (BM, BN):
                    causal = True
                    break

    def _resolve_for_init(v: Value) -> Value:
        if v.block_arg_owner is body and v.block_arg_index >= 1:
            return for_op.operands[3 + (v.block_arg_index - 1)]
        return v

    # Trace Q load before loop
    q_load = dot_qk.operands[0].defining_op
    assert q_load is not None and q_load.opcode == "tt.load"
    q_ptr_tensor = q_load.operands[0]
    q_ptr_s = _trace_base_ptr_scalar(q_ptr_tensor)
    _, stride_qm, _ = _trace_row_col_expr(q_ptr_tensor)
    m_start = _extract_row_base(q_ptr_tensor)

    # Trace K load (may pass through tt.trans before dot_qk!)
    k_src = dot_qk.operands[1]
    if k_src.defining_op and k_src.defining_op.opcode == "tt.trans":
        k_src = k_src.defining_op.operands[0]
    k_load = k_src.defining_op
    assert k_load is not None and k_load.opcode == "tt.load"
    k_ptr_init = _resolve_for_init(k_load.operands[0])
    k_ptr_s = _trace_base_ptr_scalar(k_ptr_init)
    _, stride_kn, _ = _trace_row_col_expr(k_ptr_init)

    # Trace V load
    v_load = dot_pv.operands[1].defining_op
    assert v_load is not None and v_load.opcode == "tt.load"
    v_ptr_init = _resolve_for_init(v_load.operands[0])
    v_ptr_s = _trace_base_ptr_scalar(v_ptr_init)
    _, stride_vn, _ = _trace_row_col_expr(v_ptr_init)

    # Trace O store after loop
    o_store = next((op for op in fn.body.ops if op.opcode == "tt.store"), None)
    assert o_store is not None
    o_ptr_tensor = o_store.operands[0]
    o_ptr_s = _trace_base_ptr_scalar(o_ptr_tensor)
    _, stride_om, _ = _trace_row_col_expr(o_ptr_tensor)

    # Extract seq_len & sm_scale from params (or loop/multiply op)
    param_by_name = {p.name.lstrip("%").lower(): p for p in fn.params}
    seq_len: Value | None = None
    for cand in ("n_ctx", "seq_len", "seqlen", "n", "l"):
        if cand in param_by_name:
            seq_len = param_by_name[cand]
            break
    if seq_len is None:
        seq_len = for_op.operands[1]

    sm_scale: Value | None = None
    for cand in ("sm_scale", "scale", "softmax_scale"):
        if cand in param_by_name:
            sm_scale = param_by_name[cand]
            break
    if sm_scale is None:
        # Look for f32 param
        for p in fn.params:
            if p.type == F32:
                sm_scale = p
                break

    assert all(x is not None for x in (q_ptr_s, k_ptr_s, v_ptr_s, o_ptr_s, m_start, seq_len, stride_qm, stride_kn, stride_vn, stride_om, sm_scale)), (
        f"Failed to resolve all FlashAttention runtime values: "
        f"q={q_ptr_s}, k={k_ptr_s}, v={v_ptr_s}, o={o_ptr_s}, m={m_start}, seq={seq_len}, "
        f"strides=({stride_qm},{stride_kn},{stride_vn},{stride_om}), scale={sm_scale}"
    )

    needed_vals = {
        q_ptr_s, k_ptr_s, v_ptr_s, o_ptr_s, m_start, seq_len,
        stride_qm, stride_kn, stride_vn, stride_om, sm_scale,
    }
    work = list(needed_vals)
    needed_ops: set[Op] = set()
    while work:
        v = work.pop()
        dop = v.defining_op
        if dop is not None and dop not in needed_ops:
            needed_ops.add(dop)
            for o in dop.operands:
                work.append(o)
    prologue_ops = [op for op in fn.body.ops if op in needed_ops]

    return ExtractedAttentionPattern(
        block_m=BM,
        block_n=BN,
        head_dim=D,
        causal=causal,
        q_ptr=q_ptr_s,       # type: ignore[arg-type]
        k_ptr=k_ptr_s,       # type: ignore[arg-type]
        v_ptr=v_ptr_s,       # type: ignore[arg-type]
        o_ptr=o_ptr_s,       # type: ignore[arg-type]
        m_start=m_start,     # type: ignore[arg-type]
        seq_len=seq_len,     # type: ignore[arg-type]
        stride_qm=stride_qm, # type: ignore[arg-type]
        stride_kn=stride_kn, # type: ignore[arg-type]
        stride_vn=stride_vn, # type: ignore[arg-type]
        stride_om=stride_om, # type: ignore[arg-type]
        sm_scale=sm_scale,   # type: ignore[arg-type]
        prologue_ops=prologue_ops,
    )


def compile_attention_kernel(
    fn: JITFunction,
    extracted: ExtractedTTIR,
    opts: Any,
    target: SM75Target,
    t_start: float,
) -> Any:
    """Compile a FlashAttention forward kernel for Turing sm_75."""
    from ctriton.compiler import CompileArtifacts

    fn_ir = extracted.module.kernel
    t_p0 = time.perf_counter()
    ScalarOptPass().run(fn_ir, target)
    t_match = time.perf_counter()

    pat = match_attention_pattern(fn_ir, extracted.constexpr_values)
    t_schedule = time.perf_counter()
    sched = AttentionSchedule(
        block_m=pat.block_m,
        block_n=pat.block_n,
        head_dim=pat.head_dim,
        num_warps=pat.block_m // 16,
        causal=pat.causal,
        use_xor_swizzle=opts.use_xor_swizzle,
    )

    t_cg = time.perf_counter()
    smem_bytes = sched.total_smem_bytes
    use_dynamic_smem = smem_bytes > target.default_smem_per_block

    params = [
        PTXParam(name=f"p_{i}", ptx_type=_param_ptx_type(p.type))
        for i, p in enumerate(fn_ir.params)
    ]
    ptx_builder = PTXBuilder(
        kernel_name=fn_ir.name,
        params=params,
        ptx_version=target.ptx_version,
        arch=target.arch,
        reqntid=(sched.num_threads, 1, 1),
        maxnreg=opts.maxnreg,
        static_smem_bytes=0 if use_dynamic_smem else smem_bytes,
        dynamic_smem=use_dynamic_smem,
    )

    val_map = _lower_scalar_prologue(ptx_builder, fn_ir, pat.prologue_ops)
    rregs = AttentionRuntimeRegs(
        q_ptr=val_map[pat.q_ptr],
        k_ptr=val_map[pat.k_ptr],
        v_ptr=val_map[pat.v_ptr],
        o_ptr=val_map[pat.o_ptr],
        m_start=val_map[pat.m_start],
        seq_len=val_map[pat.seq_len],
        stride_qm=val_map[pat.stride_qm],
        stride_kn=val_map[pat.stride_kn],
        stride_vn=val_map[pat.stride_vn],
        stride_om=val_map[pat.stride_om],
        sm_scale=val_map[pat.sm_scale],
    )
    emit_sm75_attention_body(ptx_builder, sched, rregs)
    ptx_src = ptx_builder.build()
    t_asm = time.perf_counter()
    cg_ms = (t_asm - t_cg) * 1000.0

    cubin = assemble_ptx(
        ptx_src,
        fn_ir.name,
        target=target,
        maxrregcount=opts.maxrregcount,
    )
    t_assembled = time.perf_counter()

    param_types: list[str] = []
    for p in fn_ir.params:
        if isinstance(p.type, PointerType):
            param_types.append("ptr")
        elif isinstance(p.type, ScalarType):
            param_types.append(p.type.ptx_type)

    total_orig_params = len(fn.params)
    kept = set(extracted.runtime_arg_indices)
    elided_indices = {i for i in range(total_orig_params) if i not in kept}

    compiled_kernel = CompiledKernel(
        compiled=cubin,
        param_types=param_types,
        block_dim=(sched.num_threads, 1, 1),
        shared_mem_bytes=smem_bytes if use_dynamic_smem else 0,
        ttir=extracted.raw_ttir,
        constexpr_indices=elided_indices,
    )
    total_ms = (time.perf_counter() - t_start) * 1000.0
    compiled_kernel.compile_time_ms = total_ms
    return CompileArtifacts(
        kernel=compiled_kernel,
        extracted=extracted,
        pass_timings_ms={
            "scalar_opt": (t_match - t_p0) * 1000.0,
            "attention_pattern_match": (t_schedule - t_match) * 1000.0,
            "attention_schedule": (t_cg - t_schedule) * 1000.0,
        },
        codegen_time_ms=cg_ms,
        total_compile_ms=total_ms,
        assembly_time_ms=(t_assembled - t_asm) * 1000.0,
    )
