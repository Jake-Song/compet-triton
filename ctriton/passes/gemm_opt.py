"""Stage 2/3 GEMM & Attention pattern recognition and sm_75 Tensor Core lowering bridge.

Takes a CompetIR Function containing `tt.dot` inside `scf.for`:
1. Runs ScalarOptPass on the prologue & body to clean up constants/CSE/DCE.
2. Recognizes either FlashAttention (2+ `tt.dot` ops in the same loop) or GEMM (1 `tt.dot`).
3. For GEMM:
   - Extracts scalar prologue values (base pointers, strides, M/N/K, and arbitrary
     PID-to-(m_start, n_start) computation including L2 Group-M swizzling!)
   - Lowers the exact scalar prologue from CompetIR to PTX 8.0
   - Invokes `emit_sm75_gemm_body()` for XOR-swizzled ldmatrix + mma.sync.m16n8k8 + pipelined K-loop
   - Assembles via `ptxas --gpu-name=sm_75` and returns `CompileArtifacts`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from triton.runtime.jit import JITFunction

from ctriton.codegen.ptx_builder import PTXBuilder, PTXParam
from ctriton.codegen.ptx_lower import _param_ptx_type, _ptx_f32_hex, _reg_class, _scalar_of
from ctriton.codegen.ptx_mma_sm75 import (
    GemmRuntimeRegs,
    choose_sm75_gemm_schedule,
    emit_sm75_gemm_body,
)
from ctriton.codegen.ptxas import assemble_ptx
from ctriton.frontend.triton_bridge import ExtractedTTIR
from ctriton.ir.ops import Function, Op, Value
from ctriton.ir.types import F16, F32, I1, I32, I64, PointerType, ScalarType, TensorType
from ctriton.passes.scalar_opt import ScalarOptPass
from ctriton.runtime.launcher import CompiledKernel
from ctriton.target.sm75 import SM75, SM75Target


@dataclass
class ExtractedGemmPattern:
    block_m: int
    block_n: int
    block_k: int
    acc_dtype: str
    out_dtype: str
    a_ptr: Value
    b_ptr: Value
    c_ptr: Value
    m_start: Value
    n_start: Value
    dim_m: Value
    dim_n: Value
    dim_k: Value
    stride_am: Value
    stride_bk: Value
    stride_cm: Value
    prologue_ops: list[Op]  # scalar ops needed to compute m_start, n_start, etc.


def _trace_scalar_base(val: Value) -> Value | None:
    """Trace a 1D/2D pointer or index tensor back to its scalar base (e.g. splat(%base) + range)."""
    op = val.defining_op
    if op is None:
        return val if not isinstance(val.type, TensorType) else None
    if op.opcode == "tt.splat":
        return op.operands[0]
    if op.opcode in ("tt.broadcast", "tt.expand_dims"):
        return _trace_scalar_base(op.operands[0])
    if op.opcode in ("arith.addi", "tt.addptr"):
        a, b = op.operands
        # If one operand is splat/scalar and the other is range/offset
        if a.defining_op and a.defining_op.opcode == "tt.splat":
            return a.defining_op.operands[0]
        if b.defining_op and b.defining_op.opcode == "tt.splat":
            return b.defining_op.operands[0]
        ra = _trace_scalar_base(a)
        if ra is not None:
            return ra
        return _trace_scalar_base(b)
    return None


def _trace_row_col_expr(ptr_tensor: Value) -> tuple[Value | None, Value | None, Value | None]:
    """From a 2D pointer tensor `base_ptr + row_offs[:, None] * stride_r + col_offs[None, :] * stride_c`,
    extract `(base_ptr_scalar, row_idx_1d_tensor, stride_row_scalar)`.
    """
    base_ptr: Value | None = None
    row_stride: Value | None = None
    row_base_scalar: Value | None = None
    col_base_scalar: Value | None = None

    visited: set[Value] = set()

    def _walk(v: Value) -> None:
        nonlocal base_ptr, row_stride, row_base_scalar, col_base_scalar
        if v in visited:
            return
        visited.add(v)
        op = v.defining_op
        if op is None:
            if isinstance(v.type, PointerType) and base_ptr is None:
                base_ptr = v
            return
        if op.opcode == "tt.splat":
            s = op.operands[0]
            if isinstance(s.type, PointerType) and base_ptr is None:
                base_ptr = s
            return
        if op.opcode == "tt.addptr":
            _walk(op.operands[0])
            _walk(op.operands[1])
            return
        if op.opcode == "tt.broadcast":
            _walk(op.operands[0])
            return
        if op.opcode == "arith.addi":
            _walk(op.operands[0])
            _walk(op.operands[1])
            return
        if op.opcode == "arith.muli":
            # Look for expand_dims(shape Mx1) * splat(stride)
            lhs, rhs = op.operands
            if (
                lhs.defining_op
                and lhs.defining_op.opcode == "tt.expand_dims"
                and isinstance(lhs.type, TensorType)
                and lhs.type.rank == 2
                and lhs.type.shape[1] == 1
            ):
                if rhs.defining_op and rhs.defining_op.opcode == "tt.splat":
                    row_stride = rhs.defining_op.operands[0]
                row_base_scalar = _extract_range_base(lhs.defining_op.operands[0])
                return
            if (
                rhs.defining_op
                and rhs.defining_op.opcode == "tt.expand_dims"
                and isinstance(rhs.type, TensorType)
                and rhs.type.rank == 2
                and rhs.type.shape[1] == 1
            ):
                if lhs.defining_op and lhs.defining_op.opcode == "tt.splat":
                    row_stride = lhs.defining_op.operands[0]
                row_base_scalar = _extract_range_base(rhs.defining_op.operands[0])
                return
            _walk(lhs)
            _walk(rhs)
            return
        if op.opcode == "tt.expand_dims" and isinstance(v.type, TensorType) and v.type.rank == 2:
            if v.type.shape[1] == 1 and row_base_scalar is None:
                row_base_scalar = _extract_range_base(op.operands[0])
            elif v.type.shape[0] == 1 and col_base_scalar is None:
                col_base_scalar = _extract_range_base(op.operands[0])
            return

    _walk(ptr_tensor)
    return base_ptr, row_stride, (row_base_scalar if row_base_scalar is not None else col_base_scalar)


def _extract_range_base(v: Value) -> Value | None:
    """Given a 1D tensor like `splat(pid_m * BLOCK_M) + make_range(0, BLOCK_M)` (optionally `% M`),
    return the scalar starting offset `pid_m * BLOCK_M` (or None if it's just `make_range(0, BK)`).
    """
    op = v.defining_op
    if op is None:
        return None
    if op.opcode == "tt.make_range":
        return None
    if op.opcode in ("arith.remsi", "arith.remui"):
        return _extract_range_base(op.operands[0])
    if op.opcode == "arith.addi":
        a, b = op.operands
        if a.defining_op and a.defining_op.opcode == "tt.splat":
            return a.defining_op.operands[0]
        if b.defining_op and b.defining_op.opcode == "tt.splat":
            return b.defining_op.operands[0]
        ra = _extract_range_base(a)
        return ra if ra is not None else _extract_range_base(b)
    return None


def _extract_col_base(ptr_tensor: Value) -> Value | None:
    """Extract the scalar starting offset along axis 0 (column dim) from a 2D pointer tensor."""
    visited: set[Value] = set()
    found: Value | None = None

    def _walk(v: Value) -> None:
        nonlocal found
        if v in visited or found is not None:
            return
        visited.add(v)
        op = v.defining_op
        if op is None:
            return
        if op.opcode == "tt.expand_dims" and isinstance(v.type, TensorType) and v.type.rank == 2 and v.type.shape[0] == 1:
            found = _extract_range_base(op.operands[0])
            return
        for o in op.operands:
            _walk(o)

    _walk(ptr_tensor)
    return found


def _extract_row_base(ptr_tensor: Value) -> Value | None:
    """Extract the scalar starting offset along axis 1 (row dim) from a 2D pointer tensor."""
    visited: set[Value] = set()
    found: Value | None = None

    def _walk(v: Value) -> None:
        nonlocal found
        if v in visited or found is not None:
            return
        visited.add(v)
        op = v.defining_op
        if op is None:
            return
        if op.opcode == "tt.expand_dims" and isinstance(v.type, TensorType) and v.type.rank == 2 and v.type.shape[1] == 1:
            found = _extract_range_base(op.operands[0])
            return
        for o in op.operands:
            _walk(o)

    _walk(ptr_tensor)
    return found


def _extract_mask_bounds(mask_val: Value | None) -> tuple[Value | None, Value | None]:
    """From `c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)`, extract `(M_scalar, N_scalar)`."""
    if mask_val is None:
        return None, None
    dim_m: Value | None = None
    dim_n: Value | None = None
    visited: set[Value] = set()

    def _walk(v: Value) -> None:
        nonlocal dim_m, dim_n
        if v in visited:
            return
        visited.add(v)
        op = v.defining_op
        if op is None:
            return
        if op.opcode in ("arith.andi", "tt.broadcast"):
            for o in op.operands:
                _walk(o)
            return
        if op.opcode == "arith.cmpi" and op.attrs.get("pred") in ("slt", "ult"):
            lhs, rhs = op.operands
            if rhs.defining_op and rhs.defining_op.opcode == "tt.splat":
                bound = rhs.defining_op.operands[0]
                if isinstance(lhs.type, TensorType) and lhs.type.rank == 2:
                    if lhs.type.shape[1] == 1:
                        dim_m = bound
                    elif lhs.type.shape[0] == 1:
                        dim_n = bound

    _walk(mask_val)
    return dim_m, dim_n


def match_gemm_pattern(fn: Function) -> ExtractedGemmPattern:
    """Analyze a CompetIR Function containing a single `tt.dot` inside `scf.for`."""
    # Find the scf.for containing tt.dot
    dot_op: Op | None = None
    for_op: Op | None = None
    for op in fn.body.ops:
        if op.opcode == "scf.for":
            for sub in op.regions[0].entry.ops:
                if sub.opcode == "tt.dot":
                    dot_op = sub
                    for_op = op
                    break
    if dot_op is None or for_op is None:
        raise ValueError("GEMM pattern matcher expected `tt.dot` inside top-level `scf.for`")

    a_ty = dot_op.operands[0].type
    b_ty = dot_op.operands[1].type
    c_ty = dot_op.result.type
    assert isinstance(a_ty, TensorType) and isinstance(b_ty, TensorType) and isinstance(c_ty, TensorType)
    BM, BK = a_ty.shape
    BK2, BN = b_ty.shape
    assert BK == BK2, f"Mismatched dot K dims: {BK} vs {BK2}"

    acc_dtype = "f32" if c_ty.elem_type == F32 else "f16"

    # Trace A and B pointer init values from scf.for iter_args
    body = for_op.regions[0].entry
    a_load = dot_op.operands[0].defining_op
    b_load = dot_op.operands[1].defining_op
    assert a_load and a_load.opcode == "tt.load" and b_load and b_load.opcode == "tt.load"

    def _resolve_for_init(v: Value) -> Value:
        if v.block_arg_owner is body and v.block_arg_index >= 1:
            return for_op.operands[3 + (v.block_arg_index - 1)]
        return v

    a_ptr_init = _resolve_for_init(a_load.operands[0])
    b_ptr_init = _resolve_for_init(b_load.operands[0])

    a_ptr_s, stride_am, _ = _trace_row_col_expr(a_ptr_init)
    b_ptr_s, stride_bk, _ = _trace_row_col_expr(b_ptr_init)
    m_start = _extract_row_base(a_ptr_init)
    n_start = _extract_col_base(b_ptr_init)

    # Find C store after scf.for
    c_store: Op | None = None
    for op in fn.body.ops:
        if op.opcode == "tt.store":
            c_store = op
    assert c_store is not None, "GEMM kernel missing tt.store"
    c_ptr_tensor = c_store.operands[0]
    c_data = c_store.operands[1]
    c_mask = c_store.operands[2] if len(c_store.operands) >= 3 else None

    assert isinstance(c_data.type, TensorType)
    out_dtype = "f16" if c_data.type.elem_type == F16 else "f32"
    c_ptr_s, stride_cm, _ = _trace_row_col_expr(c_ptr_tensor)
    if m_start is None:
        m_start = _extract_row_base(c_ptr_tensor)
    if n_start is None:
        n_start = _extract_col_base(c_ptr_tensor)

    # Extract M, N from c_mask (fallback to function params named M/N if unmasked)
    dim_m, dim_n = _extract_mask_bounds(c_mask)
    # K is the scf.for upper bound (or if loop is over 0..cdiv(K, BK), find param K!)
    dim_k: Value | None = for_op.operands[1]
    # Check if loop step is 1 (cdiv(K, BK) style loop like official Triton matmul tutorial!)
    step_op = for_op.operands[2].defining_op
    if step_op and step_op.opcode == "arith.constant" and step_op.attrs.get("value") == 1:
        # Loop runs `for k in range(0, tl.cdiv(K, BLOCK_K))` -> trace K from ub or mask inside loop!
        for sub in body.ops:
            if sub.opcode == "arith.subi" and not isinstance(sub.result.type, TensorType):
                # `K - k * BLOCK_K`
                dim_k = sub.operands[0]
                break

    # Fallback by parameter name matching if any bound wasn't statically masked
    param_by_name = {p.name.lstrip("%").lower(): p for p in fn.params}
    if dim_m is None:
        dim_m = param_by_name.get("m")
    if dim_n is None:
        dim_n = param_by_name.get("n")
    if dim_k is None:
        dim_k = param_by_name.get("k")

    assert a_ptr_s is not None and b_ptr_s is not None and c_ptr_s is not None, "Could not resolve A/B/C base pointers"
    assert m_start is not None and n_start is not None, "Could not resolve m_start / n_start"
    assert dim_m is not None and dim_n is not None and dim_k is not None, "Could not resolve M, N, K"
    assert stride_am is not None and stride_bk is not None and stride_cm is not None, "Could not resolve matrix strides"

    # Collect all scalar prologue ops needed to evaluate the extracted scalar Values
    needed_vals = {a_ptr_s, b_ptr_s, c_ptr_s, m_start, n_start, dim_m, dim_n, dim_k, stride_am, stride_bk, stride_cm}
    work = list(needed_vals)
    needed_ops: set[Op] = set()
    while work:
        v = work.pop()
        dop = v.defining_op
        if dop is not None and dop not in needed_ops:
            needed_ops.add(dop)
            for o in dop.operands:
                work.append(o)

    # Order prologue ops in original program order
    prologue_ops = [op for op in fn.body.ops if op in needed_ops]

    return ExtractedGemmPattern(
        block_m=BM,
        block_n=BN,
        block_k=BK,
        acc_dtype=acc_dtype,
        out_dtype=out_dtype,
        a_ptr=a_ptr_s,
        b_ptr=b_ptr_s,
        c_ptr=c_ptr_s,
        m_start=m_start,
        n_start=n_start,
        dim_m=dim_m,
        dim_n=dim_n,
        dim_k=dim_k,
        stride_am=stride_am,
        stride_bk=stride_bk,
        stride_cm=stride_cm,
        prologue_ops=prologue_ops,
    )


def _lower_scalar_prologue(
    b: PTXBuilder,
    fn: Function,
    prologue_ops: list[Op],
) -> dict[Value, str]:
    """Lower the scalar parameter loads and prologue ops (including arbitrary PID swizzling) to PTX."""
    val_map: dict[Value, str] = {}
    for i, p in enumerate(fn.params):
        rc = _reg_class(p.type)
        reg = b.new_reg(rc)
        ptype = _param_ptx_type(p.type)
        if p.type == I1:
            tmp = b.new_reg("b16")
            b.emit(f"ld.param.u8 {tmp}, [p_{i}];")
            b.emit(f"setp.ne.u16 {reg}, {tmp}, 0;")
        else:
            b.emit(f"ld.param.{ptype} {reg}, [p_{i}];")
        val_map[p] = reg

    for op in prologue_ops:
        code = op.opcode
        if code == "arith.constant":
            ty = _scalar_of(op.result.type)
            r = b.new_reg(ty.ptx_reg_type)
            if ty == F32:
                b.emit(f"mov.f32 {r}, {_ptx_f32_hex(float(op.attrs['value']))};")
            else:
                b.emit(f"mov.{ty.ptx_type} {r}, {int(op.attrs['value'])};")
            val_map[op.result] = r
        elif code == "tt.get_program_id":
            axis = ["x", "y", "z"][int(op.attrs["axis"])]
            r = b.new_reg("b32")
            b.emit(f"mov.u32 {r}, %ctaid.{axis};")
            val_map[op.result] = r
        elif code == "tt.get_num_programs":
            axis = ["x", "y", "z"][int(op.attrs["axis"])]
            r = b.new_reg("b32")
            b.emit(f"mov.u32 {r}, %nctaid.{axis};")
            val_map[op.result] = r
        elif code == "tt.addptr":
            assert isinstance(op.result.type, PointerType)
            args = [val_map[o] for o in op.operands]
            eb = op.result.type.elem_type.bytewidth
            off_ty = _scalar_of(op.operands[1].type)
            dst = b.new_reg("b64")
            bo = b.new_reg("b64")
            if off_ty == I32:
                b.emit(f"mul.wide.s32 {bo}, {args[1]}, {eb};")
            else:
                b.emit(f"mul.lo.s64 {bo}, {args[1]}, {eb};")
            b.emit(f"add.s64 {dst}, {args[0]}, {bo};")
            val_map[op.result] = dst
        else:
            args = [val_map[o] for o in op.operands]
            res_ty = _scalar_of(op.result.type)
            in0_ty = _scalar_of(op.operands[0].type)
            dst = b.new_reg(res_ty.ptx_reg_type)
            if code == "arith.addi":
                b.emit(f"add.{res_ty.ptx_type} {dst}, {args[0]}, {args[1]};")
            elif code == "arith.subi":
                b.emit(f"sub.{res_ty.ptx_type} {dst}, {args[0]}, {args[1]};")
            elif code == "arith.muli":
                b.emit(f"mul.lo.{res_ty.ptx_type} {dst}, {args[0]}, {args[1]};")
            elif code == "arith.divsi":
                b.emit(f"div.s{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
            elif code == "arith.divui":
                b.emit(f"div.u{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
            elif code == "arith.remsi":
                b.emit(f"rem.s{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
            elif code == "arith.remui":
                b.emit(f"rem.u{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
            elif code == "arith.shli":
                b.emit(f"shl.b{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
            elif code == "arith.shrsi":
                b.emit(f"shr.s{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
            elif code == "arith.shrui":
                b.emit(f"shr.u{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
            elif code == "arith.minsi":
                b.emit(f"min.s{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
            elif code == "arith.maxsi":
                b.emit(f"max.s{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
            elif code == "arith.cmpi":
                pred = op.attrs["pred"]
                cmp_map = {
                    "eq": ("eq", "s"), "ne": ("ne", "s"),
                    "slt": ("lt", "s"), "sle": ("le", "s"),
                    "sgt": ("gt", "s"), "sge": ("ge", "s"),
                    "ult": ("lt", "u"), "ule": ("le", "u"),
                    "ugt": ("gt", "u"), "uge": ("ge", "u"),
                }
                p_op, sign = cmp_map[pred]
                b.emit(f"setp.{p_op}.{sign}{in0_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
            elif code == "arith.select":
                b.emit(f"selp.{res_ty.ptx_reg_type} {dst}, {args[1]}, {args[2]}, {args[0]};")
            elif code == "arith.extsi":
                b.emit(f"cvt.s{res_ty.bitwidth}.s{in0_ty.bitwidth} {dst}, {args[0]};")
            elif code == "arith.trunci":
                b.emit(f"cvt.u{res_ty.bitwidth}.u{in0_ty.bitwidth} {dst}, {args[0]};")
            elif code == "arith.bitcast":
                b.emit(f"mov.b{res_ty.bitwidth} {dst}, {args[0]};")
            elif code == "arith.andi":
                if res_ty == I1:
                    b.emit(f"and.pred {dst}, {args[0]}, {args[1]};")
                else:
                    b.emit(f"and.b{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
            elif code == "arith.ori":
                if res_ty == I1:
                    b.emit(f"or.pred {dst}, {args[0]}, {args[1]};")
                else:
                    b.emit(f"or.b{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
            elif code == "tt.addptr":
                assert isinstance(op.result.type, PointerType)
                eb = op.result.type.elem_type.bytewidth
                bo = b.new_reg("b64")
                b.emit(f"mul.wide.s32 {bo}, {args[1]}, {eb};")
                b.emit(f"add.s64 {dst}, {args[0]}, {bo};")
            else:
                raise NotImplementedError(f"Unsupported scalar prologue op in GEMM: {code}")
            val_map[op.result] = dst
    return val_map


def compile_dot_kernel(
    fn: JITFunction,
    extracted: ExtractedTTIR,
    opts: Any,
    target: SM75Target,
    t_start: float,
) -> Any:
    """Compile a GEMM or FlashAttention kernel (containing `tt.dot`) for sm_75."""
    from ctriton.compiler import CompileArtifacts

    fn_ir = extracted.module.kernel
    # Check if FlashAttention (2+ tt.dot ops in same loop)
    dot_ops = [op for op in fn_ir.walk_ops() if op.opcode == "tt.dot"]
    if len(dot_ops) >= 2:
        from ctriton.passes.attention_opt import compile_attention_kernel  # type: ignore

        return compile_attention_kernel(fn, extracted, opts, target, t_start)

    # 1. Scalar clean-up pass
    t_p0 = time.perf_counter()
    ScalarOptPass().run(fn_ir, target)
    t_match = time.perf_counter()

    # 2. Match GEMM pattern from CompetIR
    pat = match_gemm_pattern(fn_ir)
    t_schedule = time.perf_counter()

    # Check divisibility hints from Triton specialization for fast unpredicated inner loads
    m_div = int(pat.dim_m.meta.get("divisibility", 1))
    n_div = int(pat.dim_n.meta.get("divisibility", 1))
    k_div = int(pat.dim_k.meta.get("divisibility", 1))

    sched = choose_sm75_gemm_schedule(
        pat.block_m,
        pat.block_n,
        pat.block_k,
        acc_dtype=pat.acc_dtype,
        out_dtype=pat.out_dtype,
        warps_m=opts.warps_m,
        warps_n=opts.warps_n,
        num_stages=opts.num_stages,
        use_xor_swizzle=opts.use_xor_swizzle,
        m_divisible=(m_div >= pat.block_m),
        n_divisible=(n_div >= pat.block_n),
        k_divisible=(k_div >= pat.block_k),
    )

    # 3. Build PTX 8.0 with dynamic shared memory if > 48KB (64KB opt-in on Turing!)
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
    rregs = GemmRuntimeRegs(
        a_ptr=val_map[pat.a_ptr],
        b_ptr=val_map[pat.b_ptr],
        c_ptr=val_map[pat.c_ptr],
        m_start=val_map[pat.m_start],
        n_start=val_map[pat.n_start],
        dim_m=val_map[pat.dim_m],
        dim_n=val_map[pat.dim_n],
        dim_k=val_map[pat.dim_k],
        stride_am=val_map[pat.stride_am],
        stride_bk=val_map[pat.stride_bk],
        stride_cm=val_map[pat.stride_cm],
    )
    emit_sm75_gemm_body(ptx_builder, sched, rregs)
    ptx_src = ptx_builder.build()
    t_asm = time.perf_counter()
    cg_ms = (t_asm - t_cg) * 1000.0

    # 4. Assemble via ptxas --gpu-name=sm_75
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
            "gemm_pattern_match": (t_schedule - t_match) * 1000.0,
            "gemm_schedule": (t_cg - t_schedule) * 1000.0,
        },
        codegen_time_ms=cg_ms,
        total_compile_ms=total_ms,
        assembly_time_ms=(t_assembled - t_asm) * 1000.0,
    )
