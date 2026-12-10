"""NVIDIA Turing (sm_75) Register-Resident FlashAttention Forward PTX 8.0 code generator.

Architecture (FlashAttention-2 Split-Q specialized for Turing sm_75):
- CTA tile: BLOCK_M=64, BLOCK_N=64, HEAD_DIM in {64, 128}, 4 warps (128 threads, 16 Q rows/warp)
- Q tile:
  * HEAD_DIM == 64: loaded once into smem -> ldmatrix.x4 -> kept 100% resident in registers
    for the entire KV loop (ZERO Q ldmatrix inside KV loop!)
  * HEAD_DIM == 128: loaded once into XOR-swizzled Q_smem (16 KB) and streamed per D-slice
- S = Q @ K^T:
  * K loaded 128-bit vectorized into XOR-swizzled K_smem
  * ldmatrix.x4 (non-transposed!) loads K^T directly from row-major K_smem[n, d]
  * mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 -> S in 32 f32 regs (16x64 per warp)
- Zero-SMEM Register-Resident Online Softmax:
  * Every row of S is owned by exactly 4 lanes (tig=0..3) -> 2 butterfly shuffles (offset 2, 1)!
  * Base-2 log-domain exp2: P = ex2.approx.ftz.f32(S * (scale * LOG2E) - m_new)
  * Rescale O in registers by alpha = ex2.approx.ftz.f32(m_old - m_new)
- Zero-SMEM MMA-to-MMA P -> V:
  * S/P fragment layout matches m16n8k8 A-operand bit-for-bit -> cvt.rn.f16.f32 + mov.b32 directly!
  * V loaded 128-bit vectorized into XOR-swizzled V_smem -> ldmatrix.x4.trans -> mma.sync(P, V)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ctriton.codegen.ptx_builder import PTXBuilder
from ctriton.codegen.ptx_lower import _ptx_f32_hex
from ctriton.codegen.ptx_mma_sm75 import _emit_swizzled_smem_offset

LOG2E = 1.4426950408889634


@dataclass
class AttentionSchedule:
    block_m: int = 64
    block_n: int = 64
    head_dim: int = 64
    num_warps: int = 4
    causal: bool = False
    use_xor_swizzle: bool = True

    @property
    def num_threads(self) -> int:
        return self.num_warps * 32

    @property
    def warp_m(self) -> int:
        return self.block_m // self.num_warps  # 16 rows per warp for BM=64, 4 warps

    @property
    def q_in_regs(self) -> bool:
        return self.head_dim <= 64 and self.warp_m == 16

    @property
    def smem_q_bytes(self) -> int:
        return self.block_m * self.head_dim * 2

    @property
    def smem_k_bytes(self) -> int:
        return self.block_n * self.head_dim * 2

    @property
    def smem_v_bytes(self) -> int:
        return self.block_n * self.head_dim * 2

    @property
    def share_kv_smem(self) -> bool:
        """For D > 64, reuse the same 16KB smem buffer for K then V so total smem is 32KB -> 2 CTAs/SM on sm_75!"""
        return not self.q_in_regs

    @property
    def total_smem_bytes(self) -> int:
        if self.q_in_regs:
            # Q uses K_smem briefly in prologue, then K_smem + V_smem are live in loop (16KB -> 4 CTAs/SM)
            return max(self.smem_q_bytes, self.smem_k_bytes + self.smem_v_bytes)
        if self.share_kv_smem:
            # Q_smem (16KB) + shared KV_smem (16KB) = 32KB -> 2 CTAs/SM on Turing's 64KB SMEM!
            return self.smem_q_bytes + max(self.smem_k_bytes, self.smem_v_bytes)
        return self.smem_q_bytes + self.smem_k_bytes + self.smem_v_bytes


@dataclass
class AttentionRuntimeRegs:
    q_ptr: str       # b64: base pointer to Q[bh, 0, 0]
    k_ptr: str       # b64: base pointer to K[bh, 0, 0]
    v_ptr: str       # b64: base pointer to V[bh, 0, 0]
    o_ptr: str       # b64: base pointer to O[bh, 0, 0]
    m_start: str     # b32: start_m * BLOCK_M
    seq_len: str     # b32: N_CTX (sequence length)
    stride_qm: str   # b32: row stride of Q (in elements)
    stride_kn: str   # b32: row stride of K (in elements)
    stride_vn: str   # b32: row stride of V (in elements)
    stride_om: str   # b32: row stride of O (in elements)
    sm_scale: str    # f32: softmax scale (e.g. 1 / sqrt(D))


def emit_sm75_attention_body(
    b: PTXBuilder,
    sched: AttentionSchedule,
    regs: AttentionRuntimeRegs,
) -> None:
    """Emit complete Turing sm_75 Register-Resident FlashAttention Forward kernel body."""
    BM, BN, D = sched.block_m, sched.block_n, sched.head_dim
    T = sched.num_threads
    WM = sched.warp_m
    use_swiz = sched.use_xor_swizzle

    assert WM == 16, f"FlashAttention Split-Q expects 16 rows/warp (BM=64, 4 warps), got WM={WM}"
    assert BN % 16 == 0 and D % 16 == 0
    assert (BM * D) % (T * 8) == 0 and (BN * D) % (T * 8) == 0

    b.comment(f"=== sm_75 Register-Resident FlashAttention: BM={BM}, BN={BN}, D={D}, causal={sched.causal}, q_in_regs={sched.q_in_regs} ===")

    r_tid = b.new_reg("b32")
    r_lane = b.new_reg("b32")
    r_warp = b.new_reg("b32")
    r_gid = b.new_reg("b32")
    r_tig = b.new_reg("b32")
    r_tig2 = b.new_reg("b32")
    b.emit(f"mov.u32 {r_tid}, %tid.x;")
    b.emit(f"and.b32 {r_lane}, {r_tid}, 31;")
    b.emit(f"shr.u32 {r_warp}, {r_tid}, 5;")
    b.emit(f"shr.u32 {r_gid}, {r_lane}, 2;")   # 0..7
    b.emit(f"and.b32 {r_tig}, {r_lane}, 3;")   # 0..3
    b.emit(f"shl.b32 {r_tig2}, {r_tig}, 1;")   # 0, 2, 4, 6

    r_wm_base = b.new_reg("b32")
    b.emit(f"shl.b32 {r_wm_base}, {r_warp}, 4;")  # warp * 16

    r_smem_base = b.new_reg("b32")
    b.emit(f"mov.u32 {r_smem_base}, smem;")

    # Shared memory layout:
    #   if q_in_regs:      K at 0, V at smem_k_bytes (16KB total for D=64)
    #   elif share_kv_smem: Q at 0, K & V share smem_q_bytes (32KB total for D=128 -> 2 CTAs/SM!)
    #   else:              Q at 0, K at smem_q_bytes, V at smem_q_bytes + smem_k_bytes
    q_smem_off = 0
    k_smem_off = 0 if sched.q_in_regs else sched.smem_q_bytes
    v_smem_off = k_smem_off if sched.share_kv_smem else (k_smem_off + sched.smem_k_bytes)

    # Scale in log2 domain: qk_scale_log2 = sm_scale * LOG2E
    f_qk_scale = b.new_reg("f32")
    b.emit(f"mul.f32 {f_qk_scale}, {regs.sm_scale}, {_ptx_f32_hex(LOG2E)};")

    # Convert row strides to byte strides (fp16 = 2 bytes)
    rd_sq_b = b.new_reg("b64")
    rd_sk_b = b.new_reg("b64")
    rd_sv_b = b.new_reg("b64")
    rd_so_b = b.new_reg("b64")
    b.emit(f"mul.wide.s32 {rd_sq_b}, {regs.stride_qm}, 2;")
    b.emit(f"mul.wide.s32 {rd_sk_b}, {regs.stride_kn}, 2;")
    b.emit(f"mul.wide.s32 {rd_sv_b}, {regs.stride_vn}, 2;")
    b.emit(f"mul.wide.s32 {rd_so_b}, {regs.stride_om}, 2;")

    # --- 1. Cooperative Load of Q[BM, D] -> Q_smem (XOR swizzled) ---
    d_chunks = D // 8
    q_iters = (BM * d_chunks) // T
    q_rows_per_iter = T // d_chunks
    d_cshift = d_chunks.bit_length() - 1

    r_d_chunk = b.new_reg("b32")
    r_q_row0 = b.new_reg("b32")
    b.emit(f"and.b32 {r_d_chunk}, {r_tid}, {d_chunks - 1};")
    b.emit(f"shr.u32 {r_q_row0}, {r_tid}, {d_cshift};")
    r_d_elem = b.new_reg("b32")
    b.emit(f"shl.b32 {r_d_elem}, {r_d_chunk}, 3;")
    rd_d_off = b.new_reg("b64")
    b.emit(f"mul.wide.u32 {rd_d_off}, {r_d_elem}, 2;")

    tmp4 = b.new_regs("b32", 4)
    for it in range(q_iters):
        r_rl = b.new_reg("b32")
        if it == 0:
            b.emit(f"mov.u32 {r_rl}, {r_q_row0};")
        else:
            b.emit(f"add.u32 {r_rl}, {r_q_row0}, {it * q_rows_per_iter};")
        r_rg = b.new_reg("b32")
        b.emit(f"add.s32 {r_rg}, {regs.m_start}, {r_rl};")
        p_ok = b.new_reg("pred")
        b.emit(f"setp.lt.s32 {p_ok}, {r_rg}, {regs.seq_len};")

        rd_ro = b.new_reg("b64")
        rd_gp = b.new_reg("b64")
        b.emit(f"mul.wide.s32 {rd_ro}, {r_rg}, 1;")
        b.emit(f"mul.lo.s64 {rd_ro}, {rd_ro}, {rd_sq_b};")
        b.emit(f"add.s64 {rd_gp}, {regs.q_ptr}, {rd_ro};")
        b.emit(f"add.s64 {rd_gp}, {rd_gp}, {rd_d_off};")
        for rr in tmp4:
            b.emit_pred(p_ok, f"mov.b32 {rr}, 0;", negate=True)
        b.emit_pred(p_ok, f"ld.global.v4.b32 {{{', '.join(tmp4)}}}, [{rd_gp}];")

        r_sw = _emit_swizzled_smem_offset(b, r_rl, r_d_chunk, d_chunks, use_swiz)
        b.emit(f"add.u32 {r_sw}, {r_sw}, {r_smem_base};")
        if q_smem_off > 0:
            b.emit(f"add.u32 {r_sw}, {r_sw}, {q_smem_off};")
        b.emit(f"st.shared.v4.b32 [{r_sw}], {{{', '.join(tmp4)}}};")

    b.emit("bar.sync 0;")

    # --- Precompute ldmatrix offsets for Q (16x16 tiles along D) ---
    num_d16 = D // 16
    num_n16 = BN // 16
    num_n8 = BN // 8
    num_d8 = D // 8

    r_ld_row16 = b.new_reg("b32")
    r_ld_csub = b.new_reg("b32")
    b.emit(f"and.b32 {r_ld_row16}, {r_lane}, 15;")
    b.emit(f"shr.u32 {r_ld_csub}, {r_lane}, 4;")

    r_q_ld_row = b.new_reg("b32")
    b.emit(f"add.u32 {r_q_ld_row}, {r_wm_base}, {r_ld_row16};")

    q_ldm_offs: list[str] = []
    for d16 in range(num_d16):
        r_c = b.new_reg("b32")
        if d16 == 0:
            b.emit(f"mov.u32 {r_c}, {r_ld_csub};")
        else:
            b.emit(f"add.u32 {r_c}, {r_ld_csub}, {d16 * 2};")
        r_off = _emit_swizzled_smem_offset(b, r_q_ld_row, r_c, d_chunks, use_swiz)
        b.emit(f"add.u32 {r_off}, {r_off}, {r_smem_base};")
        if q_smem_off > 0:
            b.emit(f"add.u32 {r_off}, {r_off}, {q_smem_off};")
        q_ldm_offs.append(r_off)

    # If q_in_regs (D == 64): load Q ONCE into persistent frag_q[num_d16][4] registers!
    frag_q: list[list[str]] = []
    if sched.q_in_regs:
        for d16 in range(num_d16):
            fq = b.new_regs("b32", 4)
            b.emit(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{fq[0]}, {fq[1]}, {fq[2]}, {fq[3]}}}, [{q_ldm_offs[d16]}];")
            frag_q.append(fq)
        # Ensure all warps finished reading Q from smem before K overwrites offset 0!
        b.emit("bar.sync 0;")
    else:
        frag_q.append(b.new_regs("b32", 4))

    # --- Precompute K and V Global Copy Geometries (BN x D) ---
    kv_iters = (BN * d_chunks) // T
    kv_rows_per_iter = T // d_chunks
    k_g_ptrs: list[str] = []
    v_g_ptrs: list[str] = []
    k_smem_w_addrs: list[str] = []
    v_smem_w_addrs: list[str] = []
    kv_row_locals: list[str] = []

    for it in range(kv_iters):
        r_rl = b.new_reg("b32")
        if it == 0:
            b.emit(f"mov.u32 {r_rl}, {r_q_row0};")
        else:
            b.emit(f"add.u32 {r_rl}, {r_q_row0}, {it * kv_rows_per_iter};")
        kv_row_locals.append(r_rl)

        rd_ro_k = b.new_reg("b64")
        rd_gp_k = b.new_reg("b64")
        b.emit(f"mul.wide.u32 {rd_ro_k}, {r_rl}, 1;")
        b.emit(f"mul.lo.s64 {rd_ro_k}, {rd_ro_k}, {rd_sk_b};")
        b.emit(f"add.s64 {rd_gp_k}, {regs.k_ptr}, {rd_ro_k};")
        b.emit(f"add.s64 {rd_gp_k}, {rd_gp_k}, {rd_d_off};")
        k_g_ptrs.append(rd_gp_k)

        rd_ro_v = b.new_reg("b64")
        rd_gp_v = b.new_reg("b64")
        b.emit(f"mul.wide.u32 {rd_ro_v}, {r_rl}, 1;")
        b.emit(f"mul.lo.s64 {rd_ro_v}, {rd_ro_v}, {rd_sv_b};")
        b.emit(f"add.s64 {rd_gp_v}, {regs.v_ptr}, {rd_ro_v};")
        b.emit(f"add.s64 {rd_gp_v}, {rd_gp_v}, {rd_d_off};")
        v_g_ptrs.append(rd_gp_v)

        r_sw_k = _emit_swizzled_smem_offset(b, r_rl, r_d_chunk, d_chunks, use_swiz)
        r_ak = b.new_reg("b32")
        b.emit(f"add.u32 {r_ak}, {r_sw_k}, {r_smem_base};")
        if k_smem_off > 0:
            b.emit(f"add.u32 {r_ak}, {r_ak}, {k_smem_off};")
        k_smem_w_addrs.append(r_ak)
        if sched.share_kv_smem:
            v_smem_w_addrs.append(r_ak)
        else:
            r_av = b.new_reg("b32")
            b.emit(f"add.u32 {r_av}, {r_sw_k}, {r_smem_base};")
            if v_smem_off > 0:
                b.emit(f"add.u32 {r_av}, {r_av}, {v_smem_off};")
            v_smem_w_addrs.append(r_av)

    rd_k_step_b = b.new_reg("b64")
    rd_v_step_b = b.new_reg("b64")
    b.emit(f"mul.lo.s64 {rd_k_step_b}, {rd_sk_b}, {BN};")
    b.emit(f"mul.lo.s64 {rd_v_step_b}, {rd_sv_b}, {BN};")

    # --- Precompute K ldmatrix.x4 (non-transposed!) read addresses for K^T ---
    # K_smem is [BN, D] row-major (D contiguous).
    # For Q[16, 16] @ K^T[16, 16] (n16 in 0..BN/16-1, d16 in 0..D/16-1):
    #   ldmatrix.m8n8.x4 (NO .trans!):
    #     lanes 0..7   -> K[n16*16 + lane,     d16*16 + 0..7]  -> fk[0] = (k_d=0..7,  n=0..7)
    #     lanes 8..15  -> K[n16*16 + lane,     d16*16 + 0..7]  -> fk[1] = (k_d=0..7,  n=8..15)
    #     lanes 16..23 -> K[n16*16 + lane-16,  d16*16 + 8..15] -> fk[2] = (k_d=8..15, n=0..7)
    #     lanes 24..31 -> K[n16*16 + lane-16,  d16*16 + 8..15] -> fk[3] = (k_d=8..15, n=8..15)
    #   Check mma.sync.m16n8k8.row.col B operand:
    #     thread (gid, tig) needs (k=2*tig..2*tig+1, n=gid) -> in K[n, k], that's row=gid, col=2*tig..2*tig+1!
    #     Which is EXACTLY what non-transposed ldmatrix.x4 delivers!!
    k_ldm_addrs0: list[str] = []  # [d16] for n16=0; n16>0 just adds constant n16 * 16 * D * 2!
    for d16 in range(num_d16):
        r_c = b.new_reg("b32")
        if d16 == 0:
            b.emit(f"mov.u32 {r_c}, {r_ld_csub};")
        else:
            b.emit(f"add.u32 {r_c}, {r_ld_csub}, {d16 * 2};")
        r_off = _emit_swizzled_smem_offset(b, r_ld_row16, r_c, d_chunks, use_swiz)
        b.emit(f"add.u32 {r_off}, {r_off}, {r_smem_base};")
        if k_smem_off > 0:
            b.emit(f"add.u32 {r_off}, {r_off}, {k_smem_off};")
        k_ldm_addrs0.append(r_off)

    # --- Precompute V ldmatrix.x4.trans read addresses ---
    # V_smem is [BN, D] row-major (D contiguous).
    # For P[16, 16] @ V[16, 16] (n16 in 0..BN/16-1, d16 in 0..D/16-1):
    #   Exact same ldmatrix.x4.trans geometry as GEMM B!
    r_v_k_lo = b.new_reg("b32")
    r_v_k_hi = b.new_reg("b32")
    r_v_k_sub = b.new_reg("b32")
    r_v_c_sub = b.new_reg("b32")
    b.emit(f"and.b32 {r_v_k_lo}, {r_lane}, 7;")
    b.emit(f"shr.u32 {r_v_k_hi}, {r_lane}, 4;")
    b.emit(f"shl.b32 {r_v_k_hi}, {r_v_k_hi}, 3;")
    b.emit(f"or.b32 {r_v_k_sub}, {r_v_k_lo}, {r_v_k_hi};")
    b.emit(f"shr.u32 {r_v_c_sub}, {r_lane}, 3;")
    b.emit(f"and.b32 {r_v_c_sub}, {r_v_c_sub}, 1;")

    v_ldm_addrs0: list[str] = []  # [d16] for n16=0; n16>0 adds n16 * 16 * D * 2!
    for d16 in range(num_d16):
        r_c = b.new_reg("b32")
        if d16 == 0:
            b.emit(f"mov.u32 {r_c}, {r_v_c_sub};")
        else:
            b.emit(f"add.u32 {r_c}, {r_v_c_sub}, {d16 * 2};")
        r_off = _emit_swizzled_smem_offset(b, r_v_k_sub, r_c, d_chunks, use_swiz)
        b.emit(f"add.u32 {r_off}, {r_off}, {r_smem_base};")
        if v_smem_off > 0:
            b.emit(f"add.u32 {r_off}, {r_off}, {v_smem_off};")
        v_ldm_addrs0.append(r_off)

    # --- Initialize Online Softmax State (m_i, l_i for 2 rows per thread: gid and gid+8) & O Acc ---
    f_m0 = b.new_reg("f32")
    f_m1 = b.new_reg("f32")
    f_l0 = b.new_reg("f32")
    f_l1 = b.new_reg("f32")
    b.emit(f"mov.f32 {f_m0}, {_ptx_f32_hex(-math.inf)};")
    b.emit(f"mov.f32 {f_m1}, {_ptx_f32_hex(-math.inf)};")
    b.emit(f"mov.f32 {f_l0}, 0f00000000;")
    b.emit(f"mov.f32 {f_l1}, 0f00000000;")

    # O accumulator: num_d8 tiles of m16n8 (4 f32 regs each)
    o_acc: list[list[str]] = [b.new_regs("f32", 4) for _ in range(num_d8)]
    for tile in o_acc:
        for r in tile:
            b.emit(f"mov.f32 {r}, 0f00000000;")

    # S / P scratchpad registers: num_n8 tiles of m16n8 (4 f32 regs each)
    s_regs: list[list[str]] = [b.new_regs("f32", 4) for _ in range(num_n8)]
    # Packed P fragments for O += P @ V (2 b32 regs per n8 tile)
    p_regs: list[list[str]] = [b.new_regs("b32", 2) for _ in range(num_n8)]
    frag_kv = b.new_regs("b32", 4)

    # Global row indices owned by this thread (for causal & seq_len masking)
    r_q_row_g0 = b.new_reg("b32")
    r_q_row_g1 = b.new_reg("b32")
    b.emit(f"add.s32 {r_q_row_g0}, {regs.m_start}, {r_wm_base};")
    b.emit(f"add.s32 {r_q_row_g0}, {r_q_row_g0}, {r_gid};")
    b.emit(f"add.s32 {r_q_row_g1}, {r_q_row_g0}, 8;")

    # Loop bound over KV:
    #   non-causal: kv_end = seq_len
    #   causal:     kv_end = min(seq_len, m_start + BM)
    r_kv_end = b.new_reg("b32")
    if sched.causal:
        r_m_end = b.new_reg("b32")
        b.emit(f"add.s32 {r_m_end}, {regs.m_start}, {BM};")
        b.emit(f"min.s32 {r_kv_end}, {regs.seq_len}, {r_m_end};")
    else:
        b.emit(f"mov.s32 {r_kv_end}, {regs.seq_len};")

    r_kv_start = b.new_reg("b32")
    b.emit(f"mov.s32 {r_kv_start}, 0;")

    lbl_loop = b.new_label("FA_KV_LOOP")
    lbl_done = b.new_label("FA_KV_DONE")
    p_loop = b.new_reg("pred")
    b.emit(f"setp.lt.s32 {p_loop}, {r_kv_start}, {r_kv_end};")
    b.emit_pred(p_loop, f"bra {lbl_done};", negate=True)

    n16_byte_step = 16 * D * 2
    r_addr_tmp = b.new_reg("b32")
    h0, h1, h2, h3 = b.new_regs("b16", 4)

    # === Main KV Loop ===
    b.label(lbl_loop)

    # A. Cooperatively load K (and V if not sharing KV smem) into smem
    for it in range(kv_iters):
        r_kg = b.new_reg("b32")
        p_k_ok = b.new_reg("pred")
        b.emit(f"add.s32 {r_kg}, {r_kv_start}, {kv_row_locals[it]};")
        b.emit(f"setp.lt.s32 {p_k_ok}, {r_kg}, {regs.seq_len};")
        for rr in tmp4:
            b.emit_pred(p_k_ok, f"mov.b32 {rr}, 0;", negate=True)
        b.emit_pred(p_k_ok, f"ld.global.v4.b32 {{{', '.join(tmp4)}}}, [{k_g_ptrs[it]}];")
        b.emit(f"st.shared.v4.b32 [{k_smem_w_addrs[it]}], {{{', '.join(tmp4)}}};")

        if not sched.share_kv_smem:
            for rr in tmp4:
                b.emit_pred(p_k_ok, f"mov.b32 {rr}, 0;", negate=True)
            b.emit_pred(p_k_ok, f"ld.global.v4.b32 {{{', '.join(tmp4)}}}, [{v_g_ptrs[it]}];")
            b.emit(f"st.shared.v4.b32 [{v_smem_w_addrs[it]}], {{{', '.join(tmp4)}}};")

    b.emit("bar.sync 0;")

    # B. Compute S[16, BN] = Q[16, D] @ K^T[D, BN] via Turing Tensor Core mma.sync.m16n8k8
    for n8 in range(num_n8):
        for r in s_regs[n8]:
            b.emit(f"mov.f32 {r}, 0f00000000;")

    for d16 in range(num_d16):
        if sched.q_in_regs:
            fq = frag_q[d16]
        else:
            fq = frag_q[0]
            b.emit(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{fq[0]}, {fq[1]}, {fq[2]}, {fq[3]}}}, [{q_ldm_offs[d16]}];")
        for n16 in range(num_n16):
            if n16 == 0:
                b.emit(f"mov.u32 {r_addr_tmp}, {k_ldm_addrs0[d16]};")
            else:
                b.emit(f"add.u32 {r_addr_tmp}, {k_ldm_addrs0[d16]}, {n16 * n16_byte_step};")
            b.emit(
                f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                f"{{{frag_kv[0]}, {frag_kv[1]}, {frag_kv[2]}, {frag_kv[3]}}}, [{r_addr_tmp}];"
            )
            for k_sub in (0, 1):
                a_lo, a_hi = 2 * k_sub, 2 * k_sub + 1
                b_base = 2 * k_sub
                for n_sub in (0, 1):
                    sr = s_regs[n16 * 2 + n_sub]
                    c_str = f"{{{sr[0]}, {sr[1]}, {sr[2]}, {sr[3]}}}"
                    b.emit(
                        f"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        f"{c_str}, {{{fq[a_lo]}, {fq[a_hi]}}}, {{{frag_kv[b_base + n_sub]}}}, {c_str};"
                    )

    # C. Scale S by (sm_scale * LOG2E) + Apply seq_len and optional Causal mask in registers
    f_ninf = b.new_reg("f32")
    b.emit(f"mov.f32 {f_ninf}, {_ptx_f32_hex(-math.inf)};")

    r_col_base = b.new_reg("b32")
    b.emit(f"add.s32 {r_col_base}, {r_kv_start}, {r_tig2};")

    for n8 in range(num_n8):
        sr = s_regs[n8]
        for idx in range(4):
            b.emit(f"mul.f32 {sr[idx]}, {sr[idx]}, {f_qk_scale};")

        # Column indices for pair (0,1) and (2,3): c0 = col_base + n8*8, c1 = c0 + 1
        r_c0 = b.new_reg("b32")
        r_c1 = b.new_reg("b32")
        if n8 == 0:
            b.emit(f"mov.s32 {r_c0}, {r_col_base};")
        else:
            b.emit(f"add.s32 {r_c0}, {r_col_base}, {n8 * 8};")
        b.emit(f"add.s32 {r_c1}, {r_c0}, 1;")

        # Mask out-of-bounds KV columns (c >= seq_len)
        p_v0 = b.new_reg("pred")
        p_v1 = b.new_reg("pred")
        b.emit(f"setp.lt.s32 {p_v0}, {r_c0}, {regs.seq_len};")
        b.emit(f"setp.lt.s32 {p_v1}, {r_c1}, {regs.seq_len};")

        if sched.causal:
            p_m00 = b.new_reg("pred")
            p_m01 = b.new_reg("pred")
            p_m10 = b.new_reg("pred")
            p_m11 = b.new_reg("pred")
            b.emit(f"setp.ge.s32 {p_m00}, {r_q_row_g0}, {r_c0};")
            b.emit(f"setp.ge.s32 {p_m01}, {r_q_row_g0}, {r_c1};")
            b.emit(f"setp.ge.s32 {p_m10}, {r_q_row_g1}, {r_c0};")
            b.emit(f"setp.ge.s32 {p_m11}, {r_q_row_g1}, {r_c1};")
            b.emit(f"and.pred {p_m00}, {p_m00}, {p_v0};")
            b.emit(f"and.pred {p_m01}, {p_m01}, {p_v1};")
            b.emit(f"and.pred {p_m10}, {p_m10}, {p_v0};")
            b.emit(f"and.pred {p_m11}, {p_m11}, {p_v1};")
            b.emit(f"selp.f32 {sr[0]}, {sr[0]}, {f_ninf}, {p_m00};")
            b.emit(f"selp.f32 {sr[1]}, {sr[1]}, {f_ninf}, {p_m01};")
            b.emit(f"selp.f32 {sr[2]}, {sr[2]}, {f_ninf}, {p_m10};")
            b.emit(f"selp.f32 {sr[3]}, {sr[3]}, {f_ninf}, {p_m11};")
        else:
            b.emit(f"selp.f32 {sr[0]}, {sr[0]}, {f_ninf}, {p_v0};")
            b.emit(f"selp.f32 {sr[1]}, {sr[1]}, {f_ninf}, {p_v1};")
            b.emit(f"selp.f32 {sr[2]}, {sr[2]}, {f_ninf}, {p_v0};")
            b.emit(f"selp.f32 {sr[3]}, {sr[3]}, {f_ninf}, {p_v1};")

    # D. Zero-SMEM Online Softmax (2-shuffle row-max -> exp2 -> 2-shuffle row-sum -> rescale O)
    f_mij0 = b.new_reg("f32")
    f_mij1 = b.new_reg("f32")
    b.emit(f"max.f32 {f_mij0}, {s_regs[0][0]}, {s_regs[0][1]};")
    b.emit(f"max.f32 {f_mij1}, {s_regs[0][2]}, {s_regs[0][3]};")
    for n8 in range(1, num_n8):
        b.emit(f"max.f32 {f_mij0}, {f_mij0}, {s_regs[n8][0]};")
        b.emit(f"max.f32 {f_mij0}, {f_mij0}, {s_regs[n8][1]};")
        b.emit(f"max.f32 {f_mij1}, {f_mij1}, {s_regs[n8][2]};")
        b.emit(f"max.f32 {f_mij1}, {f_mij1}, {s_regs[n8][3]};")

    # 4-thread group butterfly reduction (ONLY offset 2 and offset 1!)
    r_sh0, r_sh1 = b.new_reg("b32"), b.new_reg("b32")
    f_sh = b.new_reg("f32")
    for off in (2, 1):
        b.emit(f"mov.b32 {r_sh0}, {f_mij0};")
        b.emit(f"shfl.sync.bfly.b32 {r_sh1}, {r_sh0}, {off}, 31, 0xffffffff;")
        b.emit(f"mov.b32 {f_sh}, {r_sh1};")
        b.emit(f"max.f32 {f_mij0}, {f_mij0}, {f_sh};")

        b.emit(f"mov.b32 {r_sh0}, {f_mij1};")
        b.emit(f"shfl.sync.bfly.b32 {r_sh1}, {r_sh0}, {off}, 31, 0xffffffff;")
        b.emit(f"mov.b32 {f_sh}, {r_sh1};")
        b.emit(f"max.f32 {f_mij1}, {f_mij1}, {f_sh};")

    f_mnew0 = b.new_reg("f32")
    f_mnew1 = b.new_reg("f32")
    b.emit(f"max.f32 {f_mnew0}, {f_m0}, {f_mij0};")
    b.emit(f"max.f32 {f_mnew1}, {f_m1}, {f_mij1};")

    # Guard against -inf - (-inf) = NaN for fully masked causal rows:
    # if m_new == -inf, keep alpha = 1.0 and P = 0.0
    f_alpha0 = b.new_reg("f32")
    f_alpha1 = b.new_reg("f32")
    f_diff = b.new_reg("f32")
    p_valid_m0 = b.new_reg("pred")
    p_valid_m1 = b.new_reg("pred")
    b.emit(f"setp.gt.f32 {p_valid_m0}, {f_mnew0}, {_ptx_f32_hex(-1e30)};")
    b.emit(f"setp.gt.f32 {p_valid_m1}, {f_mnew1}, {_ptx_f32_hex(-1e30)};")

    b.emit(f"sub.f32 {f_diff}, {f_m0}, {f_mnew0};")
    b.emit(f"ex2.approx.ftz.f32 {f_alpha0}, {f_diff};")
    b.emit(f"selp.f32 {f_alpha0}, {f_alpha0}, 0f3f800000, {p_valid_m0};")

    b.emit(f"sub.f32 {f_diff}, {f_m1}, {f_mnew1};")
    b.emit(f"ex2.approx.ftz.f32 {f_alpha1}, {f_diff};")
    b.emit(f"selp.f32 {f_alpha1}, {f_alpha1}, 0f3f800000, {p_valid_m1};")

    # Compute P = exp2(S - m_new), accumulate row-sum l_ij, and pack directly into FP16x2 p_regs!
    f_lij0 = b.new_reg("f32")
    f_lij1 = b.new_reg("f32")
    b.emit(f"mov.f32 {f_lij0}, 0f00000000;")
    b.emit(f"mov.f32 {f_lij1}, 0f00000000;")
    f_p = b.new_regs("f32", 4)

    for n8 in range(num_n8):
        sr = s_regs[n8]
        b.emit(f"sub.f32 {f_p[0]}, {sr[0]}, {f_mnew0};")
        b.emit(f"ex2.approx.ftz.f32 {f_p[0]}, {f_p[0]};")
        b.emit(f"selp.f32 {f_p[0]}, {f_p[0]}, 0f00000000, {p_valid_m0};")

        b.emit(f"sub.f32 {f_p[1]}, {sr[1]}, {f_mnew0};")
        b.emit(f"ex2.approx.ftz.f32 {f_p[1]}, {f_p[1]};")
        b.emit(f"selp.f32 {f_p[1]}, {f_p[1]}, 0f00000000, {p_valid_m0};")

        b.emit(f"sub.f32 {f_p[2]}, {sr[2]}, {f_mnew1};")
        b.emit(f"ex2.approx.ftz.f32 {f_p[2]}, {f_p[2]};")
        b.emit(f"selp.f32 {f_p[2]}, {f_p[2]}, 0f00000000, {p_valid_m1};")

        b.emit(f"sub.f32 {f_p[3]}, {sr[3]}, {f_mnew1};")
        b.emit(f"ex2.approx.ftz.f32 {f_p[3]}, {f_p[3]};")
        b.emit(f"selp.f32 {f_p[3]}, {f_p[3]}, 0f00000000, {p_valid_m1};")

        b.emit(f"add.f32 {f_lij0}, {f_lij0}, {f_p[0]};")
        b.emit(f"add.f32 {f_lij0}, {f_lij0}, {f_p[1]};")
        b.emit(f"add.f32 {f_lij1}, {f_lij1}, {f_p[2]};")
        b.emit(f"add.f32 {f_lij1}, {f_lij1}, {f_p[3]};")

        # Direct bit-exact register packing for next mma.sync(P, V)!
        b.emit(f"cvt.rn.f16.f32 {h0}, {f_p[0]};")
        b.emit(f"cvt.rn.f16.f32 {h1}, {f_p[1]};")
        b.emit(f"mov.b32 {p_regs[n8][0]}, {{{h0}, {h1}}};")
        b.emit(f"cvt.rn.f16.f32 {h2}, {f_p[2]};")
        b.emit(f"cvt.rn.f16.f32 {h3}, {f_p[3]};")
        b.emit(f"mov.b32 {p_regs[n8][1]}, {{{h2}, {h3}}};")

    # 2-shuffle row-sum reduction across 4 lanes
    for off in (2, 1):
        b.emit(f"mov.b32 {r_sh0}, {f_lij0};")
        b.emit(f"shfl.sync.bfly.b32 {r_sh1}, {r_sh0}, {off}, 31, 0xffffffff;")
        b.emit(f"mov.b32 {f_sh}, {r_sh1};")
        b.emit(f"add.f32 {f_lij0}, {f_lij0}, {f_sh};")

        b.emit(f"mov.b32 {r_sh0}, {f_lij1};")
        b.emit(f"shfl.sync.bfly.b32 {r_sh1}, {r_sh0}, {off}, 31, 0xffffffff;")
        b.emit(f"mov.b32 {f_sh}, {r_sh1};")
        b.emit(f"add.f32 {f_lij1}, {f_lij1}, {f_sh};")

    # Update l_i = l_i * alpha + l_ij, m_i = m_new
    b.emit(f"fma.rn.f32 {f_l0}, {f_l0}, {f_alpha0}, {f_lij0};")
    b.emit(f"fma.rn.f32 {f_l1}, {f_l1}, {f_alpha1}, {f_lij1};")
    b.emit(f"mov.f32 {f_m0}, {f_mnew0};")
    b.emit(f"mov.f32 {f_m1}, {f_mnew1};")

    # Rescale O accumulator in registers
    for d8 in range(num_d8):
        oa = o_acc[d8]
        b.emit(f"mul.f32 {oa[0]}, {oa[0]}, {f_alpha0};")
        b.emit(f"mul.f32 {oa[1]}, {oa[1]}, {f_alpha0};")
        b.emit(f"mul.f32 {oa[2]}, {oa[2]}, {f_alpha1};")
        b.emit(f"mul.f32 {oa[3]}, {oa[3]}, {f_alpha1};")

    # If sharing KV smem (D=128): sync after all warps finished reading K, then load V into KV smem!
    if sched.share_kv_smem:
        b.emit("bar.sync 0;")
        for it in range(kv_iters):
            r_kg = b.new_reg("b32")
            p_k_ok = b.new_reg("pred")
            b.emit(f"add.s32 {r_kg}, {r_kv_start}, {kv_row_locals[it]};")
            b.emit(f"setp.lt.s32 {p_k_ok}, {r_kg}, {regs.seq_len};")
            for rr in tmp4:
                b.emit_pred(p_k_ok, f"mov.b32 {rr}, 0;", negate=True)
            b.emit_pred(p_k_ok, f"ld.global.v4.b32 {{{', '.join(tmp4)}}}, [{v_g_ptrs[it]}];")
            b.emit(f"st.shared.v4.b32 [{v_smem_w_addrs[it]}], {{{', '.join(tmp4)}}};")
        b.emit("bar.sync 0;")

    # E. Compute O[16, D] += P[16, BN] @ V[BN, D] (ZERO SMEM roundtrip for P!)
    for n16 in range(num_n16):
        pa0 = p_regs[n16 * 2]
        pa1 = p_regs[n16 * 2 + 1]
        for d16 in range(num_d16):
            if n16 == 0:
                b.emit(f"mov.u32 {r_addr_tmp}, {v_ldm_addrs0[d16]};")
            else:
                b.emit(f"add.u32 {r_addr_tmp}, {v_ldm_addrs0[d16]}, {n16 * n16_byte_step};")
            b.emit(
                f"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                f"{{{frag_kv[0]}, {frag_kv[1]}, {frag_kv[2]}, {frag_kv[3]}}}, [{r_addr_tmp}];"
            )
            # k_sub = 0 -> pa0 with frag_kv[0], frag_kv[1]
            # k_sub = 1 -> pa1 with frag_kv[2], frag_kv[3]
            for d_sub in (0, 1):
                oa = o_acc[d16 * 2 + d_sub]
                c_str = f"{{{oa[0]}, {oa[1]}, {oa[2]}, {oa[3]}}}"
                b.emit(
                    f"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    f"{c_str}, {{{pa0[0]}, {pa0[1]}}}, {{{frag_kv[d_sub]}}}, {c_str};"
                )
                b.emit(
                    f"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    f"{c_str}, {{{pa1[0]}, {pa1[1]}}}, {{{frag_kv[2 + d_sub]}}}, {c_str};"
                )

    # Sync before next iteration overwrites K_smem / V_smem
    b.emit("bar.sync 0;")

    # Advance KV pointers & counter
    for it in range(kv_iters):
        b.emit(f"add.s64 {k_g_ptrs[it]}, {k_g_ptrs[it]}, {rd_k_step_b};")
        b.emit(f"add.s64 {v_g_ptrs[it]}, {v_g_ptrs[it]}, {rd_v_step_b};")
    b.emit(f"add.s32 {r_kv_start}, {r_kv_start}, {BN};")
    b.emit(f"setp.lt.s32 {p_loop}, {r_kv_start}, {r_kv_end};")
    b.emit_pred(p_loop, f"bra {lbl_loop};")

    # === Epilogue: Normalize O /= l_i and write FP16 O[BM, D] to Global Memory ===
    b.label(lbl_done)
    f_inv_l0 = b.new_reg("f32")
    f_inv_l1 = b.new_reg("f32")
    b.emit(f"rcp.rn.f32 {f_inv_l0}, {f_l0};")
    b.emit(f"rcp.rn.f32 {f_inv_l1}, {f_l1};")

    p_r0_ok = b.new_reg("pred")
    p_r1_ok = b.new_reg("pred")
    b.emit(f"setp.lt.s32 {p_r0_ok}, {r_q_row_g0}, {regs.seq_len};")
    b.emit(f"setp.lt.s32 {p_r1_ok}, {r_q_row_g1}, {regs.seq_len};")

    rd_r0_off = b.new_reg("b64")
    rd_r1_off = b.new_reg("b64")
    b.emit(f"mul.wide.s32 {rd_r0_off}, {r_q_row_g0}, 1;")
    b.emit(f"mul.lo.s64 {rd_r0_off}, {rd_r0_off}, {rd_so_b};")
    b.emit(f"mul.wide.s32 {rd_r1_off}, {r_q_row_g1}, 1;")
    b.emit(f"mul.lo.s64 {rd_r1_off}, {rd_r1_off}, {rd_so_b};")

    r_p01 = b.new_reg("b32")
    r_p23 = b.new_reg("b32")
    for d8 in range(num_d8):
        oa = o_acc[d8]
        b.emit(f"mul.f32 {oa[0]}, {oa[0]}, {f_inv_l0};")
        b.emit(f"mul.f32 {oa[1]}, {oa[1]}, {f_inv_l0};")
        b.emit(f"mul.f32 {oa[2]}, {oa[2]}, {f_inv_l1};")
        b.emit(f"mul.f32 {oa[3]}, {oa[3]}, {f_inv_l1};")

        b.emit(f"cvt.rn.f16.f32 {h0}, {oa[0]};")
        b.emit(f"cvt.rn.f16.f32 {h1}, {oa[1]};")
        b.emit(f"mov.b32 {r_p01}, {{{h0}, {h1}}};")
        b.emit(f"cvt.rn.f16.f32 {h2}, {oa[2]};")
        b.emit(f"cvt.rn.f16.f32 {h3}, {oa[3]};")
        b.emit(f"mov.b32 {r_p23}, {{{h2}, {h3}}};")

        r_c = b.new_reg("b32")
        if d8 == 0:
            b.emit(f"mov.u32 {r_c}, {r_tig2};")
        else:
            b.emit(f"add.u32 {r_c}, {r_tig2}, {d8 * 8};")
        rd_co = b.new_reg("b64")
        rd_p0 = b.new_reg("b64")
        rd_p1 = b.new_reg("b64")
        b.emit(f"mul.wide.u32 {rd_co}, {r_c}, 2;")
        b.emit(f"add.s64 {rd_p0}, {regs.o_ptr}, {rd_r0_off};")
        b.emit(f"add.s64 {rd_p0}, {rd_p0}, {rd_co};")
        b.emit(f"add.s64 {rd_p1}, {regs.o_ptr}, {rd_r1_off};")
        b.emit(f"add.s64 {rd_p1}, {rd_p1}, {rd_co};")

        b.emit_pred(p_r0_ok, f"st.global.b32 [{rd_p0}], {r_p01};")
        b.emit_pred(p_r1_ok, f"st.global.b32 [{rd_p1}], {r_p23};")
