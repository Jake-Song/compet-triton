"""NVIDIA Turing (sm_75) Tensor Core GEMM PTX 8.0 code generator.

Implements:
- Zero-bank-conflict XOR-swizzled shared memory layouts for A and B tiles
- 128-bit vectorized global loads (ld.global.v4.b32) with safe tail predication
- Turing Register-Buffered Software Pipelining (overlaps ld.global.v4 of tile k+1 with
  mma.sync of tile k using double-buffered smem and ONLY 1 bar.sync per K-iteration!)
- Native ldmatrix.sync.aligned.m8n8.x4 / .x4.trans + mma.sync.aligned.m16n8k8
  (supporting both FP16->FP32 accumulate and FP16->FP16 accumulate)
- Coalesced Shared-Memory-staged Epilogue (128-bit st.global.v4.b32 for FP16/FP32 output)
"""

from __future__ import annotations

from dataclasses import dataclass

from ctriton.codegen.ptx_builder import PTXBuilder


@dataclass
class GemmSchedule:
    block_m: int
    block_n: int
    block_k: int
    warps_m: int
    warps_n: int
    num_stages: int = 2
    acc_dtype: str = "f32"       # "f32" or "f16"
    out_dtype: str = "f16"       # "f16" or "f32"
    a_k_contiguous: bool = True  # True if stride_ak == 1 (Row-Major A)
    b_n_contiguous: bool = True  # True if stride_bn == 1 (Row-Major B), False if stride_bk == 1 (Col-Major B)
    c_n_contiguous: bool = True  # True if stride_cn == 1 (Row-Major C)
    use_xor_swizzle: bool = True
    use_smem_epilogue: bool = True
    k_divisible: bool = False    # True if K is statically divisible by block_k
    m_divisible: bool = False
    n_divisible: bool = False

    @property
    def num_warps(self) -> int:
        return self.warps_m * self.warps_n

    @property
    def num_threads(self) -> int:
        return self.num_warps * 32

    @property
    def warp_m(self) -> int:
        assert self.block_m % self.warps_m == 0
        return self.block_m // self.warps_m

    @property
    def warp_n(self) -> int:
        assert self.block_n % self.warps_n == 0
        return self.block_n // self.warps_n

    @property
    def smem_stage_a_bytes(self) -> int:
        return self.block_m * self.block_k * 2

    @property
    def smem_stage_b_bytes(self) -> int:
        return self.block_k * self.block_n * 2

    @property
    def smem_stage_bytes(self) -> int:
        return self.smem_stage_a_bytes + self.smem_stage_b_bytes

    @property
    def total_smem_bytes(self) -> int:
        k_smem = self.num_stages * self.smem_stage_bytes
        if self.use_smem_epilogue:
            # Staging C tile: block_m * block_n * out_elem_bytes (reuse k_smem buffer!)
            elem_b = 2 if self.out_dtype == "f16" else 4
            epi_smem = self.block_m * self.block_n * elem_b
            # If epi_smem exceeds 48KB/64KB or k_smem, we can stage in row-slices or cap at 64KB
            if epi_smem <= 65536:
                return max(k_smem, epi_smem)
        return k_smem


def choose_sm75_gemm_schedule(
    block_m: int,
    block_n: int,
    block_k: int,
    *,
    acc_dtype: str = "f32",
    out_dtype: str = "f16",
    warps_m: int | None = None,
    warps_n: int | None = None,
    num_stages: int = 2,
    use_xor_swizzle: bool = True,
    b_n_contiguous: bool = True,
    k_divisible: bool = False,
    m_divisible: bool = False,
    n_divisible: bool = False,
) -> GemmSchedule:
    """Pick a high-occupancy Turing sm_75 warp & smem schedule for (BM, BN, BK)."""
    if warps_m is None or warps_n is None:
        if block_m >= 128 and block_n >= 128:
            warps_m, warps_n = 2, 4  # 8 warps (256 thr): 64x32/warp -> 64 acc regs
        elif block_m >= 128 and block_n >= 64:
            warps_m, warps_n = 2, 2  # 4 warps (128 thr): 64x32/warp
        elif block_m >= 64 and block_n >= 128:
            warps_m, warps_n = 2, 2  # 4 warps (128 thr): 32x64/warp
        elif block_m >= 64 and block_n >= 64:
            warps_m, warps_n = 2, 2  # 4 warps (128 thr): 32x32/warp -> 32 acc regs
        elif block_m >= 32 and block_n >= 32:
            warps_m, warps_n = 2, 2 if block_n >= 32 else 1
        else:
            warps_m, warps_n = 1, 1

    # Ensure warp tile is divisible by 16x16 (for ldmatrix.x4)
    while block_m // warps_m < 16 and warps_m > 1:
        warps_m //= 2
    while block_n // warps_n < 16 and warps_n > 1:
        warps_n //= 2

    # Check 64KB sm_75 shared memory limit
    stage_bytes = (block_m * block_k + block_k * block_n) * 2
    if stage_bytes * num_stages > 65536:
        num_stages = 1

    out_elem_b = 2 if out_dtype == "f16" else 4
    use_smem_epi = (block_m * block_n * out_elem_b) <= 65536

    return GemmSchedule(
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warps_m=warps_m,
        warps_n=warps_n,
        num_stages=num_stages,
        acc_dtype=acc_dtype,
        out_dtype=out_dtype,
        b_n_contiguous=b_n_contiguous,
        use_xor_swizzle=use_xor_swizzle,
        use_smem_epilogue=use_smem_epi,
        k_divisible=k_divisible,
        m_divisible=m_divisible,
        n_divisible=n_divisible,
    )


@dataclass
class GemmRuntimeRegs:
    """Scalar PTX register names produced by the prologue before entering the GEMM loop."""

    a_ptr: str       # b64: base pointer of A
    b_ptr: str       # b64: base pointer of B
    c_ptr: str       # b64: base pointer of C
    m_start: str     # b32: CTA M starting row (e.g. pid_m * BLOCK_M)
    n_start: str     # b32: CTA N starting col (e.g. pid_n * BLOCK_N)
    dim_m: str       # b32: M
    dim_n: str       # b32: N
    dim_k: str       # b32: K
    stride_am: str   # b32: stride_am (in elements)
    stride_bk: str   # b32: stride_bk (in elements) - or stride_bn if col-major B
    stride_cm: str   # b32: stride_cm (in elements)
    stride_ak: str | None = None  # None means 1
    stride_bn: str | None = None  # None means 1
    stride_cn: str | None = None  # None means 1


def _swizzle_params(row_chunks_16b: int) -> tuple[int, int]:
    """Return (phase_shift, phase_mask) for zero-bank-conflict XOR swizzle on 16B chunks.

    - row_chunks_16b == 4 (64B/row, e.g., BLOCK_K=32 fp16): shift=1, mask=3 -> chunk ^ ((row >> 1) & 3)
    - row_chunks_16b >= 8 (>=128B/row, e.g., BLOCK_N=64/128 fp16): shift=0, mask=7 -> chunk ^ (row & 7)
    - row_chunks_16b == 2 (32B/row, e.g., BLOCK_K=16 fp16): shift=2, mask=1 -> chunk ^ ((row >> 2) & 1)
    """
    if row_chunks_16b >= 8:
        return 0, 7
    if row_chunks_16b == 4:
        return 1, 3
    if row_chunks_16b == 2:
        return 2, 1
    return 0, 0


def _emit_swizzled_smem_offset(
    b: PTXBuilder,
    r_row: str,
    r_chunk: str,
    row_chunks: int,
    use_swizzle: bool,
) -> str:
    """Compute byte offset in shared memory: (row * row_chunks + swiz(row, chunk)) * 16."""
    r_swiz = r_chunk
    if use_swizzle and row_chunks >= 2:
        shift, mask = _swizzle_params(row_chunks)
        if mask > 0:
            r_ph = b.new_reg("b32")
            if shift > 0:
                b.emit(f"shr.u32 {r_ph}, {r_row}, {shift};")
                b.emit(f"and.b32 {r_ph}, {r_ph}, {mask};")
            else:
                b.emit(f"and.b32 {r_ph}, {r_row}, {mask};")
            r_swiz = b.new_reg("b32")
            b.emit(f"xor.b32 {r_swiz}, {r_chunk}, {r_ph};")

    # byte_offset = (r_row * row_chunks + r_swiz) * 16
    r_linear = b.new_reg("b32")
    b.emit(f"mad.lo.u32 {r_linear}, {r_row}, {row_chunks}, {r_swiz};")
    r_bytes = b.new_reg("b32")
    b.emit(f"shl.b32 {r_bytes}, {r_linear}, 4;")
    return r_bytes


def emit_sm75_gemm_body(
    b: PTXBuilder,
    sched: GemmSchedule,
    regs: GemmRuntimeRegs,
) -> None:
    """Emit the complete Turing sm_75 Tensor Core GEMM K-loop + Epilogue into PTXBuilder `b`."""
    BM, BN, BK = sched.block_m, sched.block_n, sched.block_k
    WM, WN = sched.warp_m, sched.warp_n
    T = sched.num_threads
    use_swiz = sched.use_xor_swizzle
    acc_f32 = sched.acc_dtype == "f32"

    assert BK % 16 == 0, f"BLOCK_K must be multiple of 16 for ldmatrix.x4, got {BK}"
    assert WM % 16 == 0 and WN % 16 == 0, f"Warp tile ({WM}x{WN}) must be multiple of 16x16"
    assert (BM * BK) % (T * 8) == 0, f"A tile ({BM}x{BK}) must divide evenly across {T} threads x 8 fp16"
    assert (BK * BN) % (T * 8) == 0, f"B tile ({BK}x{BN}) must divide evenly across {T} threads x 8 fp16"

    b.comment(f"=== sm_75 Tensor Core GEMM: {BM}x{BN}x{BK}, warps={sched.warps_m}x{sched.warps_n}, stages={sched.num_stages}, swizzle={use_swiz}, acc={sched.acc_dtype} ===")

    # Thread / warp / lane IDs
    r_tid = b.new_reg("b32")
    r_lane = b.new_reg("b32")
    r_warp = b.new_reg("b32")
    r_warp_m = b.new_reg("b32")
    r_warp_n = b.new_reg("b32")
    b.emit(f"mov.u32 {r_tid}, %tid.x;")
    b.emit(f"and.b32 {r_lane}, {r_tid}, 31;")
    b.emit(f"shr.u32 {r_warp}, {r_tid}, 5;")
    if sched.warps_n > 1:
        b.emit(f"and.b32 {r_warp_n}, {r_warp}, {sched.warps_n - 1};")
        wn_shift = sched.warps_n.bit_length() - 1
        b.emit(f"shr.u32 {r_warp_m}, {r_warp}, {wn_shift};")
    else:
        b.emit(f"mov.u32 {r_warp_n}, 0;")
        b.emit(f"mov.u32 {r_warp_m}, {r_warp};")

    # Shared memory base address (generic -> shared 32-bit address via cvta.shared or mov.u32)
    # In PTX, `mov.u32 %r, smem;` yields the 32-bit shared state-space address directly!
    r_smem_base = b.new_reg("b32")
    b.emit(f"mov.u32 {r_smem_base}, smem;")
    stage_bytes = sched.smem_stage_bytes
    stage_a_bytes = sched.smem_stage_a_bytes

    # Convert element strides to byte strides (fp16 = 2 bytes)
    rd_stride_am_b = b.new_reg("b64")
    rd_stride_bk_b = b.new_reg("b64")
    b.emit(f"mul.wide.s32 {rd_stride_am_b}, {regs.stride_am}, 2;")
    b.emit(f"mul.wide.s32 {rd_stride_bk_b}, {regs.stride_bk}, 2;")

    # --- Precompute Global -> Shared Copy Geometries (128-bit = 8 fp16 chunks) ---
    # A tile: BM rows x (BK // 8) chunks of 16B
    a_chunks_per_row = BK // 8
    a_iters = (BM * a_chunks_per_row) // T  # number of 128-bit loads per thread for A
    a_rows_per_iter = T // a_chunks_per_row

    # Precompute each thread's A copy coordinates & smem write offset (stage 0) & global ptrs
    a_g_ptrs: list[str] = []
    a_row_preds: list[str] = []
    a_smem_w_offs: list[str] = []
    a_k_offs: list[str] = []

    r_a_chunk = b.new_reg("b32")
    r_a_row0 = b.new_reg("b32")
    b.emit(f"and.b32 {r_a_chunk}, {r_tid}, {a_chunks_per_row - 1};")
    a_cshift = a_chunks_per_row.bit_length() - 1
    b.emit(f"shr.u32 {r_a_row0}, {r_tid}, {a_cshift};")
    r_a_col_elem = b.new_reg("b32")
    b.emit(f"shl.b32 {r_a_col_elem}, {r_a_chunk}, 3;")  # * 8 fp16

    for it in range(a_iters):
        r_row_local = b.new_reg("b32")
        if it == 0:
            b.emit(f"mov.u32 {r_row_local}, {r_a_row0};")
        else:
            b.emit(f"add.u32 {r_row_local}, {r_a_row0}, {it * a_rows_per_iter};")
        r_row_global = b.new_reg("b32")
        b.emit(f"add.s32 {r_row_global}, {regs.m_start}, {r_row_local};")
        p_m_ok = b.new_reg("pred")
        b.emit(f"setp.lt.s32 {p_m_ok}, {r_row_global}, {regs.dim_m};")
        a_row_preds.append(p_m_ok)

        # Global pointer: a_ptr + row_global * stride_am_b + col_elem * 2
        rd_row_off = b.new_reg("b64")
        rd_col_off = b.new_reg("b64")
        rd_ptr = b.new_reg("b64")
        b.emit(f"mul.wide.s32 {rd_row_off}, {r_row_global}, 1;")
        b.emit(f"mul.lo.s64 {rd_row_off}, {rd_row_off}, {rd_stride_am_b};")
        b.emit(f"mul.wide.u32 {rd_col_off}, {r_a_col_elem}, 2;")
        b.emit(f"add.s64 {rd_ptr}, {regs.a_ptr}, {rd_row_off};")
        b.emit(f"add.s64 {rd_ptr}, {rd_ptr}, {rd_col_off};")
        a_g_ptrs.append(rd_ptr)
        a_k_offs.append(r_a_col_elem)

        # Swizzled smem write offset (relative to stage base)
        r_sw = _emit_swizzled_smem_offset(b, r_row_local, r_a_chunk, a_chunks_per_row, use_swiz)
        a_smem_w_offs.append(r_sw)

    # B tile: BK rows x (BN // 8) chunks of 16B (row-major B[k, n])
    b_chunks_per_row = BN // 8
    b_iters = (BK * b_chunks_per_row) // T
    b_rows_per_iter = T // b_chunks_per_row

    b_g_ptrs: list[str] = []
    b_col_preds: list[str] = []
    b_smem_w_offs: list[str] = []
    b_k_locals: list[str] = []

    r_b_chunk = b.new_reg("b32")
    r_b_row0 = b.new_reg("b32")
    b.emit(f"and.b32 {r_b_chunk}, {r_tid}, {b_chunks_per_row - 1};")
    b_cshift = b_chunks_per_row.bit_length() - 1
    b.emit(f"shr.u32 {r_b_row0}, {r_tid}, {b_cshift};")
    r_b_col_local = b.new_reg("b32")
    b.emit(f"shl.b32 {r_b_col_local}, {r_b_chunk}, 3;")
    r_b_col_global = b.new_reg("b32")
    b.emit(f"add.s32 {r_b_col_global}, {regs.n_start}, {r_b_col_local};")
    p_b_n_ok = b.new_reg("pred")
    b.emit(f"setp.lt.s32 {p_b_n_ok}, {r_b_col_global}, {regs.dim_n};")

    for it in range(b_iters):
        r_k_local = b.new_reg("b32")
        if it == 0:
            b.emit(f"mov.u32 {r_k_local}, {r_b_row0};")
        else:
            b.emit(f"add.u32 {r_k_local}, {r_b_row0}, {it * b_rows_per_iter};")
        b_k_locals.append(r_k_local)
        b_col_preds.append(p_b_n_ok)

        # Global pointer: b_ptr + k_local * stride_bk_b + col_global * 2
        rd_k_off = b.new_reg("b64")
        rd_col_off = b.new_reg("b64")
        rd_ptr = b.new_reg("b64")
        b.emit(f"mul.wide.u32 {rd_k_off}, {r_k_local}, 1;")
        b.emit(f"mul.lo.s64 {rd_k_off}, {rd_k_off}, {rd_stride_bk_b};")
        b.emit(f"mul.wide.s32 {rd_col_off}, {r_b_col_global}, 2;")
        b.emit(f"add.s64 {rd_ptr}, {regs.b_ptr}, {rd_k_off};")
        b.emit(f"add.s64 {rd_ptr}, {rd_ptr}, {rd_col_off};")
        b_g_ptrs.append(rd_ptr)

        # Swizzled smem write offset (relative to B section of stage)
        r_sw = _emit_swizzled_smem_offset(b, r_k_local, r_b_chunk, b_chunks_per_row, use_swiz)
        b.emit(f"add.u32 {r_sw}, {r_sw}, {stage_a_bytes};")
        b_smem_w_offs.append(r_sw)

    # K-step byte advances for global pointers
    a_k_step_bytes = BK * 2
    rd_b_k_step_bytes = b.new_reg("b64")
    b.emit(f"mul.lo.s64 {rd_b_k_step_bytes}, {rd_stride_bk_b}, {BK};")

    # --- Precompute ldmatrix Shared Read Offsets (relative to stage base!) ---
    # Each warp owns WM x WN, tiled into (WM // 16) x (WN // 16) of 16x16 macro-tiles
    # For each k16 step in [0, BK // 16):
    #   A ldmatrix.x4:
    #     lanes 0..15 -> (row = warp_m*WM + tm*16 + lane, chunk = k16*2 + 0)
    #     lanes 16..31 -> (row = warp_m*WM + tm*16 + (lane - 16), chunk = k16*2 + 1)
    #   B ldmatrix.x4.trans:
    #     lanes 0..7   -> (k = k16*16 + lane,       chunk = (warp_n*WN + tn*16)/8 + 0)
    #     lanes 8..15  -> (k = k16*16 + (lane - 8), chunk = (warp_n*WN + tn*16)/8 + 1)
    #     lanes 16..23 -> (k = k16*16 + (lane - 8), chunk = (warp_n*WN + tn*16)/8 + 0)  [k+8!]
    #     lanes 24..31 -> (k = k16*16 + (lane - 16), chunk = (warp_n*WN + tn*16)/8 + 1) [k+8!]
    num_tm = WM // 16
    num_tn = WN // 16
    num_k16 = BK // 16

    r_wm_base = b.new_reg("b32")
    r_wn_base = b.new_reg("b32")
    b.emit(f"mul.lo.u32 {r_wm_base}, {r_warp_m}, {WM};")
    b.emit(f"mul.lo.u32 {r_wn_base}, {r_warp_n}, {WN};")

    # A ldmatrix lane coordinates
    r_a_ld_row_in_tile = b.new_reg("b32")
    r_a_ld_chunk_sub = b.new_reg("b32")
    b.emit(f"and.b32 {r_a_ld_row_in_tile}, {r_lane}, 15;")  # 0..15
    b.emit(f"shr.u32 {r_a_ld_chunk_sub}, {r_lane}, 4;")     # 0 (lanes 0..15) or 1 (lanes 16..31)

    # Precompute ldmatrix Shared Read Offsets for k16 = 0 ONLY!
    # For k16 > 0 (BLOCK_K = 32, 64, ...):
    #   A: adding k16*2 chunks to chunk (0 or 1) is bit-disjoint XOR `(k16*2) << 4 = k16 * 32` (for BK=32)!
    #      In general, compute exact XOR/add only when needed so we save (num_k16-1)*(num_tm+num_tn) regs!
    #   B: adding k16*16 rows preserves (row & 7) swizzle -> exact constant byte offset `+(k16 * 16 * BN * 2)`!
    a_ldm_offs0: list[str] = []  # [tm] -> byte offset for k16=0
    for tm in range(num_tm):
        r_row_a = b.new_reg("b32")
        b.emit(f"add.u32 {r_row_a}, {r_wm_base}, {r_a_ld_row_in_tile};")
        if tm > 0:
            b.emit(f"add.u32 {r_row_a}, {r_row_a}, {tm * 16};")
        a_ldm_offs0.append(_emit_swizzled_smem_offset(b, r_row_a, r_a_ld_chunk_sub, a_chunks_per_row, use_swiz))

    # B ldmatrix.x4.trans lane coordinates
    r_b_ld_k_lo = b.new_reg("b32")
    r_b_ld_k_hi = b.new_reg("b32")
    r_b_ld_k_sub = b.new_reg("b32")
    r_b_ld_c_sub = b.new_reg("b32")
    b.emit(f"and.b32 {r_b_ld_k_lo}, {r_lane}, 7;")
    b.emit(f"shr.u32 {r_b_ld_k_hi}, {r_lane}, 4;")
    b.emit(f"shl.b32 {r_b_ld_k_hi}, {r_b_ld_k_hi}, 3;")
    b.emit(f"or.b32 {r_b_ld_k_sub}, {r_b_ld_k_lo}, {r_b_ld_k_hi};")
    b.emit(f"shr.u32 {r_b_ld_c_sub}, {r_lane}, 3;")
    b.emit(f"and.b32 {r_b_ld_c_sub}, {r_b_ld_c_sub}, 1;")

    r_wn_chunk_base = b.new_reg("b32")
    b.emit(f"shr.u32 {r_wn_chunk_base}, {r_wn_base}, 3;")  # / 8 fp16 per chunk

    b_ldm_offs0: list[str] = []  # [tn] -> byte offset for k16=0
    for tn in range(num_tn):
        r_chunk_b = b.new_reg("b32")
        b.emit(f"add.u32 {r_chunk_b}, {r_wn_chunk_base}, {r_b_ld_c_sub};")
        if tn > 0:
            b.emit(f"add.u32 {r_chunk_b}, {r_chunk_b}, {tn * 2};")
        r_off = _emit_swizzled_smem_offset(b, r_b_ld_k_sub, r_chunk_b, b_chunks_per_row, use_swiz)
        b.emit(f"add.u32 {r_off}, {r_off}, {stage_a_bytes};")
        b_ldm_offs0.append(r_off)

    # --- Initialize MMA Accumulator Registers ---
    # Each (tm, tn) 16x16 macro-tile consists of TWO m16n8 tiles: tn_sub = 0 (cols 0..7) and 1 (cols 8..15)
    # For f32 acc: 4 f32 regs per m16n8 -> 8 f32 regs per 16x16 macro-tile
    # For f16 acc: 2 b32 (f16x2) regs per m16n8 -> 4 b32 regs per 16x16 macro-tile
    acc_regs: list[list[list[str]]] = []  # [tm][tn*2 + sub] -> list of 4 f32 or 2 b32 regs
    for tm in range(num_tm):
        tm_list: list[list[str]] = []
        for n8 in range(num_tn * 2):
            if acc_f32:
                rs = b.new_regs("f32", 4)
                for r in rs:
                    b.emit(f"mov.f32 {r}, 0f00000000;")
            else:
                rs = b.new_regs("b32", 2)
                for r in rs:
                    b.emit(f"mov.b32 {r}, 0;")
            tm_list.append(rs)
        acc_regs.append(tm_list)

    # Prefetch registers for Turing Register-Buffered Pipelining (4 x b32 = 128-bit per copy iter)
    pref_a: list[list[str]] = [b.new_regs("b32", 4) for _ in range(a_iters)]
    pref_b: list[list[str]] = [b.new_regs("b32", 4) for _ in range(b_iters)]

    # Fragment registers: double-buffered 2 slots for A (8 regs instead of num_tm*4!) + num_tn slots for B
    a_frag_slots = min(2, num_tm)
    frag_a: list[list[str]] = [b.new_regs("b32", 4) for _ in range(a_frag_slots)]
    frag_b: list[list[str]] = [b.new_regs("b32", 4) for _ in range(num_tn)]

    # Helper to emit global load into pref_a, pref_b for K-offset `r_k_cur`
    def _emit_global_prefetch(r_k_cur: str, check_k_bound: bool) -> None:
        for it in range(a_iters):
            regs4 = pref_a[it]
            p_ok = a_row_preds[it]
            if check_k_bound:
                r_k_g = b.new_reg("b32")
                p_k = b.new_reg("pred")
                p_both = b.new_reg("pred")
                b.emit(f"add.s32 {r_k_g}, {r_k_cur}, {a_k_offs[it]};")
                b.emit(f"setp.lt.s32 {p_k}, {r_k_g}, {regs.dim_k};")
                b.emit(f"and.pred {p_both}, {p_ok}, {p_k};")
                p_ok = p_both
            if sched.m_divisible and not check_k_bound:
                b.emit(f"ld.global.v4.b32 {{{', '.join(regs4)}}}, [{a_g_ptrs[it]}];")
            else:
                for rr in regs4:
                    b.emit_pred(p_ok, f"mov.b32 {rr}, 0;", negate=True)
                b.emit_pred(p_ok, f"ld.global.v4.b32 {{{', '.join(regs4)}}}, [{a_g_ptrs[it]}];")

        for it in range(b_iters):
            regs4 = pref_b[it]
            p_ok = b_col_preds[it]
            if check_k_bound:
                r_k_g = b.new_reg("b32")
                p_k = b.new_reg("pred")
                p_both = b.new_reg("pred")
                b.emit(f"add.s32 {r_k_g}, {r_k_cur}, {b_k_locals[it]};")
                b.emit(f"setp.lt.s32 {p_k}, {r_k_g}, {regs.dim_k};")
                b.emit(f"and.pred {p_both}, {p_ok}, {p_k};")
                p_ok = p_both
            if sched.n_divisible and not check_k_bound:
                b.emit(f"ld.global.v4.b32 {{{', '.join(regs4)}}}, [{b_g_ptrs[it]}];")
            else:
                for rr in regs4:
                    b.emit_pred(p_ok, f"mov.b32 {rr}, 0;", negate=True)
                b.emit_pred(p_ok, f"ld.global.v4.b32 {{{', '.join(regs4)}}}, [{b_g_ptrs[it]}];")

    def _emit_commit_to_smem(r_stage_ptr: str) -> None:
        r_addr = b.new_reg("b32")
        for it in range(a_iters):
            b.emit(f"add.u32 {r_addr}, {r_stage_ptr}, {a_smem_w_offs[it]};")
            b.emit(f"st.shared.v4.b32 [{r_addr}], {{{', '.join(pref_a[it])}}};")
        for it in range(b_iters):
            b.emit(f"add.u32 {r_addr}, {r_stage_ptr}, {b_smem_w_offs[it]};")
            b.emit(f"st.shared.v4.b32 [{r_addr}], {{{', '.join(pref_b[it])}}};")

    def _emit_advance_global_ptrs() -> None:
        for it in range(a_iters):
            b.emit(f"add.s64 {a_g_ptrs[it]}, {a_g_ptrs[it]}, {a_k_step_bytes};")
        for it in range(b_iters):
            b.emit(f"add.s64 {b_g_ptrs[it]}, {b_g_ptrs[it]}, {rd_b_k_step_bytes};")

    def _emit_mma_tile(r_stage_ptr: str) -> None:
        """Compute full BLOCK_K worth of ldmatrix + mma.sync.aligned.m16n8k8 with double-buffered frag_a!"""
        r_ld_addr = b.new_reg("b32")
        r_tmp_off = b.new_reg("b32")
        b_k16_byte_step = 16 * BN * 2

        def _load_a_frag(k16: int, tm: int, slot: int) -> None:
            fa = frag_a[slot]
            if k16 == 0:
                b.emit(f"add.u32 {r_ld_addr}, {r_stage_ptr}, {a_ldm_offs0[tm]};")
            else:
                # XOR chunk bit for k16 (exact for power-of-2 swizzle on 16B chunks!)
                b.emit(f"xor.b32 {r_tmp_off}, {a_ldm_offs0[tm]}, {k16 * 32};")
                b.emit(f"add.u32 {r_ld_addr}, {r_stage_ptr}, {r_tmp_off};")
            b.emit(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{fa[0]}, {fa[1]}, {fa[2]}, {fa[3]}}}, [{r_ld_addr}];")

        for k16 in range(num_k16):
            # Load all B fragments for this k16 slice
            for tn in range(num_tn):
                b.emit(f"add.u32 {r_ld_addr}, {r_stage_ptr}, {b_ldm_offs0[tn]};")
                if k16 > 0:
                    b.emit(f"add.u32 {r_ld_addr}, {r_ld_addr}, {k16 * b_k16_byte_step};")
                fb = frag_b[tn]
                b.emit(f"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{fb[0]}, {fb[1]}, {fb[2]}, {fb[3]}}}, [{r_ld_addr}];")

            # Prefetch first A fragment into slot 0
            _load_a_frag(k16, 0, 0)

            for tm in range(num_tm):
                cur_slot = tm % a_frag_slots
                # Overlap next tm's ldmatrix with current tm's mma.sync!
                if tm + 1 < num_tm and a_frag_slots >= 2:
                    _load_a_frag(k16, tm + 1, (tm + 1) % a_frag_slots)

                fa = frag_a[cur_slot]
                for k_sub in (0, 1):
                    a_lo, a_hi = 2 * k_sub, 2 * k_sub + 1
                    b_base = 2 * k_sub
                    for tn in range(num_tn):
                        fb = frag_b[tn]
                        for n_sub in (0, 1):
                            acc = acc_regs[tm][tn * 2 + n_sub]
                            if acc_f32:
                                c_str = f"{{{acc[0]}, {acc[1]}, {acc[2]}, {acc[3]}}}"
                                b.emit(
                                    f"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                                    f"{c_str}, {{{fa[a_lo]}, {fa[a_hi]}}}, {{{fb[b_base + n_sub]}}}, {c_str};"
                                )
                            else:
                                c_str = f"{{{acc[0]}, {acc[1]}}}"
                                b.emit(
                                    f"mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
                                    f"{c_str}, {{{fa[a_lo]}, {fa[a_hi]}}}, {{{fb[b_base + n_sub]}}}, {c_str};"
                                )

    # --- K-Loop Execution ---
    # Compute num_k_tiles = (K + BK - 1) / BK
    r_k_tiles = b.new_reg("b32")
    r_k_cur = b.new_reg("b32")
    b.emit(f"add.s32 {r_k_tiles}, {regs.dim_k}, {BK - 1};")
    bk_shift = BK.bit_length() - 1
    b.emit(f"shr.s32 {r_k_tiles}, {r_k_tiles}, {bk_shift};")

    lbl_epilogue = b.new_label("GEMM_EPI")
    p_k_empty = b.new_reg("pred")
    b.emit(f"setp.le.s32 {p_k_empty}, {r_k_tiles}, 0;")
    b.emit_pred(p_k_empty, f"bra {lbl_epilogue};")

    if sched.num_stages >= 2:
        # === Turing Register-Buffered Double-Buffering Pipeline ===
        r_cur_smem = b.new_reg("b32")
        r_nxt_smem = b.new_reg("b32")
        r_smem_xor = b.new_reg("b32")
        b.emit(f"mov.u32 {r_cur_smem}, {r_smem_base};")
        b.emit(f"add.u32 {r_nxt_smem}, {r_smem_base}, {stage_bytes};")
        b.emit(f"xor.b32 {r_smem_xor}, {r_cur_smem}, {r_nxt_smem};")

        # Prologue: load tile 0 -> smem[0] -> bar.sync 0
        b.emit(f"mov.s32 {r_k_cur}, 0;")
        _emit_global_prefetch(r_k_cur, check_k_bound=not sched.k_divisible)
        _emit_commit_to_smem(r_cur_smem)
        b.emit("bar.sync 0;")
        _emit_advance_global_ptrs()

        # Main pipelined loop: iterations 0 .. (num_k_tiles - 2)
        r_rem = b.new_reg("b32")
        b.emit(f"sub.s32 {r_rem}, {r_k_tiles}, 1;")
        b.emit(f"add.s32 {r_k_cur}, {r_k_cur}, {BK};")

        lbl_loop = b.new_label("K_PIPE_LOOP")
        lbl_tail = b.new_label("K_PIPE_TAIL")
        p_loop = b.new_reg("pred")
        b.emit(f"setp.le.s32 {p_loop}, {r_rem}, 0;")
        b.emit_pred(p_loop, f"bra {lbl_tail};")

        b.label(lbl_loop)
        # 1. Issue global loads for NEXT tile into prefetch regs BEFORE Tensor Core math!
        _emit_global_prefetch(r_k_cur, check_k_bound=not sched.k_divisible)
        # 2. Compute CURRENT tile from smem[r_cur_smem] (overlaps DRAM latency!)
        _emit_mma_tile(r_cur_smem)
        # 3. Store prefetch regs into smem[r_nxt_smem] (disjoint buffer -> NO barrier before store!)
        _emit_commit_to_smem(r_nxt_smem)
        # 4. Single bar.sync per K-iteration!
        b.emit("bar.sync 0;")
        # 5. Swap stage pointers & advance K
        b.emit(f"xor.b32 {r_cur_smem}, {r_cur_smem}, {r_smem_xor};")
        b.emit(f"xor.b32 {r_nxt_smem}, {r_nxt_smem}, {r_smem_xor};")
        _emit_advance_global_ptrs()
        b.emit(f"add.s32 {r_k_cur}, {r_k_cur}, {BK};")
        b.emit(f"sub.s32 {r_rem}, {r_rem}, 1;")
        b.emit(f"setp.gt.s32 {p_loop}, {r_rem}, 0;")
        b.emit_pred(p_loop, f"bra {lbl_loop};")

        # Drain final tile already resident in smem[r_cur_smem]
        b.label(lbl_tail)
        _emit_mma_tile(r_cur_smem)
    else:
        # Single-stage K-loop (for large tiles where 2 stages exceed 64KB smem)
        r_rem = b.new_reg("b32")
        b.emit(f"mov.s32 {r_rem}, {r_k_tiles};")
        b.emit(f"mov.s32 {r_k_cur}, 0;")
        lbl_loop = b.new_label("K_LOOP")
        p_loop = b.new_reg("pred")
        b.label(lbl_loop)
        _emit_global_prefetch(r_k_cur, check_k_bound=not sched.k_divisible)
        _emit_commit_to_smem(r_smem_base)
        b.emit("bar.sync 0;")
        _emit_mma_tile(r_smem_base)
        b.emit("bar.sync 0;")
        _emit_advance_global_ptrs()
        b.emit(f"add.s32 {r_k_cur}, {r_k_cur}, {BK};")
        b.emit(f"sub.s32 {r_rem}, {r_rem}, 1;")
        b.emit(f"setp.gt.s32 {p_loop}, {r_rem}, 0;")
        b.emit_pred(p_loop, f"bra {lbl_loop};")

    # --- Epilogue: Write C tile [BM x BN] ---
    b.label(lbl_epilogue)
    _emit_epilogue(b, sched, regs, acc_regs, r_tid, r_lane, r_wm_base, r_wn_base, r_smem_base)


def _emit_epilogue(
    b: PTXBuilder,
    sched: GemmSchedule,
    regs: GemmRuntimeRegs,
    acc_regs: list[list[list[str]]],
    r_tid: str,
    r_lane: str,
    r_wm_base: str,
    r_wn_base: str,
    r_smem_base: str,
) -> None:
    """Emit either Shared-Memory Coalesced Epilogue (128-bit st.global.v4) or direct register store."""
    BM, BN = sched.block_m, sched.block_n
    WM, WN = sched.warp_m, sched.warp_n
    T = sched.num_threads
    num_tm = WM // 16
    num_tn = WN // 16
    acc_f32 = sched.acc_dtype == "f32"
    out_f16 = sched.out_dtype == "f16"
    elem_bytes = 2 if out_f16 else 4

    # Lane coordinates inside m16n8 output fragment:
    #   groupID = lane >> 2 (0..7)
    #   tid_in_group = lane & 3 (0..3)
    #   d0, d1 -> row = groupID,     col = 2*tid_in_group, 2*tid_in_group+1
    #   d2, d3 -> row = groupID + 8, col = 2*tid_in_group, 2*tid_in_group+1
    r_gid = b.new_reg("b32")
    r_tig2 = b.new_reg("b32")
    b.emit(f"shr.u32 {r_gid}, {r_lane}, 2;")
    b.emit(f"and.b32 {r_tig2}, {r_lane}, 3;")
    b.emit(f"shl.b32 {r_tig2}, {r_tig2}, 1;")  # 0, 2, 4, 6

    rd_stride_cm_b = b.new_reg("b64")
    b.emit(f"mul.wide.s32 {rd_stride_cm_b}, {regs.stride_cm}, {elem_bytes};")

    if sched.use_smem_epilogue and out_f16 and (BM * BN) % (T * 8) == 0:
        # === Coalesced 128-bit Epilogue via Shared Memory ===
        # Reuse smem after bar.sync 0 so all K-loop smem reads have finished!
        b.emit("bar.sync 0;")
        # 1. Each thread writes its packed f16x2 pairs into smem[row, col] (linear row-major BN)
        r_row0_base = b.new_reg("b32")
        r_col0_base = b.new_reg("b32")
        b.emit(f"add.u32 {r_row0_base}, {r_wm_base}, {r_gid};")
        b.emit(f"add.u32 {r_col0_base}, {r_wn_base}, {r_tig2};")

        r_smem_off = b.new_reg("b32")
        r_p01 = b.new_reg("b32")
        r_p23 = b.new_reg("b32")
        h_t0 = b.new_reg("b16")
        h_t1 = b.new_reg("b16")
        h_t2 = b.new_reg("b16")
        h_t3 = b.new_reg("b16")
        for tm in range(num_tm):
            for tn in range(num_tn):
                for n_sub in (0, 1):
                    acc = acc_regs[tm][tn * 2 + n_sub]
                    if acc_f32:
                        b.emit(f"cvt.rn.f16.f32 {h_t0}, {acc[0]};")
                        b.emit(f"cvt.rn.f16.f32 {h_t1}, {acc[1]};")
                        b.emit(f"mov.b32 {r_p01}, {{{h_t0}, {h_t1}}};")
                        b.emit(f"cvt.rn.f16.f32 {h_t2}, {acc[2]};")
                        b.emit(f"cvt.rn.f16.f32 {h_t3}, {acc[3]};")
                        b.emit(f"mov.b32 {r_p23}, {{{h_t2}, {h_t3}}};")
                    else:
                        b.emit(f"mov.b32 {r_p01}, {acc[0]};")
                        b.emit(f"mov.b32 {r_p23}, {acc[1]};")

                    col_delta = tn * 16 + n_sub * 8
                    row_delta = tm * 16
                    # off0 = ((r_row0_base + row_delta) * BN + (r_col0_base + col_delta)) * 2
                    r_r = b.new_reg("b32")
                    r_c = b.new_reg("b32")
                    b.emit(f"add.u32 {r_r}, {r_row0_base}, {row_delta};")
                    b.emit(f"add.u32 {r_c}, {r_col0_base}, {col_delta};")
                    b.emit(f"mad.lo.u32 {r_smem_off}, {r_r}, {BN}, {r_c};")
                    b.emit(f"shl.b32 {r_smem_off}, {r_smem_off}, 1;")
                    b.emit(f"add.u32 {r_smem_off}, {r_smem_off}, {r_smem_base};")
                    b.emit(f"st.shared.b32 [{r_smem_off}], {r_p01};")
                    b.emit(f"st.shared.b32 [{r_smem_off}+{8 * BN * 2}], {r_p23};")

        b.emit("bar.sync 0;")

        # 2. All T threads cooperatively read 128-bit chunks from smem and write st.global.v4.b32!
        chunks_per_row = BN // 8
        iters = (BM * chunks_per_row) // T
        rows_per_iter = T // chunks_per_row

        r_c_chunk = b.new_reg("b32")
        r_c_row0 = b.new_reg("b32")
        b.emit(f"and.b32 {r_c_chunk}, {r_tid}, {chunks_per_row - 1};")
        cshift = chunks_per_row.bit_length() - 1
        b.emit(f"shr.u32 {r_c_row0}, {r_tid}, {cshift};")
        r_c_col_local = b.new_reg("b32")
        b.emit(f"shl.b32 {r_c_col_local}, {r_c_chunk}, 3;")
        r_c_col_g = b.new_reg("b32")
        b.emit(f"add.s32 {r_c_col_g}, {regs.n_start}, {r_c_col_local};")
        p_n_ok = b.new_reg("pred")
        b.emit(f"setp.lt.s32 {p_n_ok}, {r_c_col_g}, {regs.dim_n};")

        v4 = b.new_regs("b32", 4)
        for it in range(iters):
            r_rl = b.new_reg("b32")
            if it == 0:
                b.emit(f"mov.u32 {r_rl}, {r_c_row0};")
            else:
                b.emit(f"add.u32 {r_rl}, {r_c_row0}, {it * rows_per_iter};")
            # smem read addr = smem_base + (r_rl * chunks_per_row + r_c_chunk) * 16
            r_s = b.new_reg("b32")
            b.emit(f"mad.lo.u32 {r_s}, {r_rl}, {chunks_per_row}, {r_c_chunk};")
            b.emit(f"shl.b32 {r_s}, {r_s}, 4;")
            b.emit(f"add.u32 {r_s}, {r_s}, {r_smem_base};")
            b.emit(f"ld.shared.v4.b32 {{{', '.join(v4)}}}, [{r_s}];")

            # global store addr = c_ptr + (m_start + r_rl) * stride_cm_b + col_g * 2
            r_rg = b.new_reg("b32")
            b.emit(f"add.s32 {r_rg}, {regs.m_start}, {r_rl};")
            p_m_ok = b.new_reg("pred")
            p_both = b.new_reg("pred")
            b.emit(f"setp.lt.s32 {p_m_ok}, {r_rg}, {regs.dim_m};")
            b.emit(f"and.pred {p_both}, {p_m_ok}, {p_n_ok};")

            rd_ro = b.new_reg("b64")
            rd_co = b.new_reg("b64")
            rd_gp = b.new_reg("b64")
            b.emit(f"mul.wide.s32 {rd_ro}, {r_rg}, 1;")
            b.emit(f"mul.lo.s64 {rd_ro}, {rd_ro}, {rd_stride_cm_b};")
            b.emit(f"mul.wide.s32 {rd_co}, {r_c_col_g}, 2;")
            b.emit(f"add.s64 {rd_gp}, {regs.c_ptr}, {rd_ro};")
            b.emit(f"add.s64 {rd_gp}, {rd_gp}, {rd_co};")
            if sched.m_divisible and sched.n_divisible:
                b.emit(f"st.global.v4.b32 [{rd_gp}], {{{', '.join(v4)}}};")
            else:
                b.emit_pred(p_both, f"st.global.v4.b32 [{rd_gp}], {{{', '.join(v4)}}};")
        return

    # === Direct Register Epilogue (works for both f16 and f32 outputs, arbitrary sizes) ===
    r_row0_base = b.new_reg("b32")
    r_col0_base = b.new_reg("b32")
    b.emit(f"add.s32 {r_row0_base}, {regs.m_start}, {r_wm_base};")
    b.emit(f"add.s32 {r_row0_base}, {r_row0_base}, {r_gid};")
    b.emit(f"add.s32 {r_col0_base}, {regs.n_start}, {r_wn_base};")
    b.emit(f"add.s32 {r_col0_base}, {r_col0_base}, {r_tig2};")

    for tm in range(num_tm):
        r_r0 = b.new_reg("b32")
        r_r1 = b.new_reg("b32")
        b.emit(f"add.s32 {r_r0}, {r_row0_base}, {tm * 16};")
        b.emit(f"add.s32 {r_r1}, {r_r0}, 8;")
        p_r0 = b.new_reg("pred")
        p_r1 = b.new_reg("pred")
        b.emit(f"setp.lt.s32 {p_r0}, {r_r0}, {regs.dim_m};")
        b.emit(f"setp.lt.s32 {p_r1}, {r_r1}, {regs.dim_m};")

        rd_r0_off = b.new_reg("b64")
        rd_r1_off = b.new_reg("b64")
        b.emit(f"mul.wide.s32 {rd_r0_off}, {r_r0}, 1;")
        b.emit(f"mul.lo.s64 {rd_r0_off}, {rd_r0_off}, {rd_stride_cm_b};")
        b.emit(f"mul.wide.s32 {rd_r1_off}, {r_r1}, 1;")
        b.emit(f"mul.lo.s64 {rd_r1_off}, {rd_r1_off}, {rd_stride_cm_b};")

        for tn in range(num_tn):
            for n_sub in (0, 1):
                acc = acc_regs[tm][tn * 2 + n_sub]
                r_c = b.new_reg("b32")
                b.emit(f"add.s32 {r_c}, {r_col0_base}, {tn * 16 + n_sub * 8};")
                p_c = b.new_reg("pred")
                b.emit(f"setp.lt.s32 {p_c}, {r_c}, {regs.dim_n};")

                rd_co = b.new_reg("b64")
                rd_p0 = b.new_reg("b64")
                rd_p1 = b.new_reg("b64")
                b.emit(f"mul.wide.s32 {rd_co}, {r_c}, {elem_bytes};")
                b.emit(f"add.s64 {rd_p0}, {regs.c_ptr}, {rd_r0_off};")
                b.emit(f"add.s64 {rd_p0}, {rd_p0}, {rd_co};")
                b.emit(f"add.s64 {rd_p1}, {regs.c_ptr}, {rd_r1_off};")
                b.emit(f"add.s64 {rd_p1}, {rd_p1}, {rd_co};")

                p_ok0 = b.new_reg("pred")
                p_ok1 = b.new_reg("pred")
                b.emit(f"and.pred {p_ok0}, {p_r0}, {p_c};")
                b.emit(f"and.pred {p_ok1}, {p_r1}, {p_c};")

                if out_f16:
                    r_p01 = b.new_reg("b32")
                    r_p23 = b.new_reg("b32")
                    if acc_f32:
                        ht0, ht1, ht2, ht3 = b.new_regs("b16", 4)
                        b.emit(f"cvt.rn.f16.f32 {ht0}, {acc[0]};")
                        b.emit(f"cvt.rn.f16.f32 {ht1}, {acc[1]};")
                        b.emit(f"mov.b32 {r_p01}, {{{ht0}, {ht1}}};")
                        b.emit(f"cvt.rn.f16.f32 {ht2}, {acc[2]};")
                        b.emit(f"cvt.rn.f16.f32 {ht3}, {acc[3]};")
                        b.emit(f"mov.b32 {r_p23}, {{{ht2}, {ht3}}};")
                    else:
                        b.emit(f"mov.b32 {r_p01}, {acc[0]};")
                        b.emit(f"mov.b32 {r_p23}, {acc[1]};")
                    b.emit_pred(p_ok0, f"st.global.b32 [{rd_p0}], {r_p01};")
                    b.emit_pred(p_ok1, f"st.global.b32 [{rd_p1}], {r_p23};")
                else:
                    # f32 output: 64-bit v2.f32 store per pair!
                    if acc_f32:
                        b.emit_pred(p_ok0, f"st.global.v2.f32 [{rd_p0}], {{{acc[0]}, {acc[1]}}};")
                        b.emit_pred(p_ok1, f"st.global.v2.f32 [{rd_p1}], {{{acc[2]}, {acc[3]}}};")
                    else:
                        h0, h1, h2, h3 = b.new_regs("b16", 4)
                        f0, f1, f2, f3 = b.new_regs("f32", 4)
                        b.emit(f"mov.b32 {{{h0}, {h1}}}, {acc[0]};")
                        b.emit(f"mov.b32 {{{h2}, {h3}}}, {acc[1]};")
                        b.emit(f"cvt.f32.f16 {f0}, {h0};")
                        b.emit(f"cvt.f32.f16 {f1}, {h1};")
                        b.emit(f"cvt.f32.f16 {f2}, {h2};")
                        b.emit(f"cvt.f32.f16 {f3}, {h3};")
                        b.emit_pred(p_ok0, f"st.global.v2.f32 [{rd_p0}], {{{f0}, {f1}}};")
                        b.emit_pred(p_ok1, f"st.global.v2.f32 [{rd_p1}], {{{f2}, {f3}}};")
