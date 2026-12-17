"""2D MatMul MLIR-style IR supporting Tiling, Swizzling, Multi-Buffering, and DMA Pipelining.

Represents a 2D GEMM (`C[M, N] = A[M, K] @ B[K, N]`) across progressive MLIR stages:
  Stage 0 (Untiled):   `linalg.matmul ins(%A, %B) outs(%C)`
  Stage 1 (Tiled):     `scf.for %k = 0 to K step BK` with `(BM, BN, BK)` tiles
  Stage 2 (Swizzled):  attaches `#ttg.swizzled_shared<{vec, perPhase, maxPhase}>` XOR bank layout
  Stage 3 (MultiBuf):  expands single SRAM/SMEM tile into `num_stages` ring-buffer slots
  Stage 4 (Pipelined): explicit Prologue (S-1 prefetches) + Steady-State (overlapped DMA + Dot) + Epilogue
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SwizzleEncoding:
    """Mirrors Triton's `#ttg.swizzled_shared<{vec, perPhase, maxPhase, order}>`.

    Maps logical `(row, col)` inside a 2D SRAM / Shared Memory tile to a swizzled column:
        `swizzled_col = col ^ (((row // per_phase) % max_phase) * vec)`
    Eliminates SRAM/Shared-Memory bank conflicts during column-wise reads.
    """

    vec: int = 1
    per_phase: int = 1
    max_phase: int = 16
    order: tuple[int, int] = (1, 0)

    def swizzle_col(self, row: int, col: int) -> int:
        phase = (row // self.per_phase) % self.max_phase
        return col ^ (phase * self.vec)

    def mlir_attr_str(self) -> str:
        return (
            f"#ttg.swizzled_shared<{{vec = {self.vec}, perPhase = {self.per_phase}, "
            f"maxPhase = {self.max_phase}, order = [{self.order[0]}, {self.order[1]}]}}>"
        )


def analyze_sram_bank_conflicts(
    rows: int,
    cols: int,
    *,
    access_pattern: str = "column",
    swizzle: SwizzleEncoding | None = None,
    num_banks: int = 32,
    access_width: int = 16,
) -> int:
    """Compute the worst-case bank conflict factor (1 = conflict-free, N = N-way conflict).

    Simulates a simultaneous read of `access_width` elements (e.g., 16 rows of a fixed column
    in a 2D SRAM/SMEM tile of shape `(rows, cols)` of 4-byte f32 elements).
    """
    n_elems = min(access_width, rows if access_pattern == "column" else cols)
    bank_hits: dict[int, int] = {}

    for i in range(n_elems):
        r, c = (i, 0) if access_pattern == "column" else (0, i)
        sc = swizzle.swizzle_col(r, c) if swizzle is not None else c
        linear_word = r * cols + sc
        bank = linear_word % num_banks
        bank_hits[bank] = bank_hits.get(bank, 0) + 1

    return max(bank_hits.values()) if bank_hits else 1


@dataclass
class MatMulPipelineStage:
    """Symbolic MLIR stage entry for Prologue / Steady-State / Epilogue printing."""

    phase: str  # "prologue", "steady", "epilogue"
    ops: list[str] = field(default_factory=list)


@dataclass
class MatMulIR:
    """Progressive MLIR module representing a 2D MatMul through Tiling -> Swizzle -> MultiBuffer -> Pipeline."""

    name: str
    m: int
    n: int
    k: int
    # Populated by Tiling2DPass
    block_m: int = 0
    block_n: int = 0
    block_k: int = 0
    tiled: bool = False
    # Populated by SwizzlePass
    swizzle_a: SwizzleEncoding | None = None
    swizzle_b: SwizzleEncoding | None = None
    bank_conflicts_a_before: int = 1
    bank_conflicts_b_before: int = 1
    bank_conflicts_a_after: int = 1
    bank_conflicts_b_after: int = 1
    # Populated by MultiBufferPass
    num_stages: int = 1
    smem_a_bytes: int = 0
    smem_b_bytes: int = 0
    total_sram_bytes: int = 0
    # Populated by DMAPipelinePass
    pipelined: bool = False
    pipeline_stages: list[MatMulPipelineStage] = field(default_factory=list)

    mlir_text: str | None = None

    @property
    def num_k_tiles(self) -> int:
        if not self.tiled or self.block_k <= 0:
            return 1
        return (self.k + self.block_k - 1) // self.block_k

    def dump(self) -> str:
        if self.mlir_text is not None:
            return self.mlir_text
        lines: list[str] = []
        if self.swizzle_a is not None:
            lines.append(f"#swizzle_a = {self.swizzle_a.mlir_attr_str()}")
        if self.swizzle_b is not None:
            lines.append(f"#swizzle_b = {self.swizzle_b.mlir_attr_str()}")

        attrs = [
            f"M = {self.m} : i32",
            f"N = {self.n} : i32",
            f"K = {self.k} : i32",
            f"tiled = {str(self.tiled).lower()}",
            f"num_stages = {self.num_stages} : i32",
            f"sram_bytes = {self.total_sram_bytes} : i32",
            f"pipelined = {str(self.pipelined).lower()}",
        ]
        lines.append(f"module attributes {{{', '.join(attrs)}}} {{")
        lines.append(
            f"  tt.func public @{self.name}(%A: !tt.ptr<f32>, %B: !tt.ptr<f32>, %C: !tt.ptr<f32>, "
            f"%M: i32, %N: i32, %K: i32) {{"
        )

        if not self.tiled:
            lines.append(
                f"    %c = linalg.matmul ins(%A : memref<{self.m}x{self.k}xf32>, "
                f"%B : memref<{self.k}x{self.n}xf32>) outs(%C : memref<{self.m}x{self.n}xf32>)"
            )
            lines.append("    tt.return")
            lines.append("  }")
            lines.append("}")
            return "\n".join(lines)

        a_enc = ", #swizzle_a" if self.swizzle_a is not None else ""
        b_enc = ", #swizzle_b" if self.swizzle_b is not None else ""
        a_shape = f"{self.num_stages}x{self.block_m}x{self.block_k}" if self.num_stages > 1 else f"{self.block_m}x{self.block_k}"
        b_shape = f"{self.num_stages}x{self.block_k}x{self.block_n}" if self.num_stages > 1 else f"{self.block_k}x{self.block_n}"

        lines.append("    %pid_m = tt.get_program_id y : i32")
        lines.append("    %pid_n = tt.get_program_id x : i32")
        lines.append(f"    %acc_init = arith.constant dense<0.0> : tensor<{self.block_m}x{self.block_n}xf32>")
        lines.append(
            f"    %smem_a = ttg.local_alloc : () -> !ttg.memdesc<{a_shape}xf32{a_enc}, #sram> "
            f"// {self.smem_a_bytes}B, bank_conflicts: {self.bank_conflicts_a_before} -> {self.bank_conflicts_a_after}"
        )
        lines.append(
            f"    %smem_b = ttg.local_alloc : () -> !ttg.memdesc<{b_shape}xf32{b_enc}, #sram> "
            f"// {self.smem_b_bytes}B, bank_conflicts: {self.bank_conflicts_b_before} -> {self.bank_conflicts_b_after}"
        )

        if self.pipelined and self.pipeline_stages:
            for st in self.pipeline_stages:
                lines.append(f"    // --- [{st.phase}] ---")
                for op_s in st.ops:
                    lines.append(f"    {op_s}")
        else:
            lines.append(f"    %acc = scf.for %k = 0 to %K step {self.block_k} iter_args(%cur = %acc_init) {{")
            lines.append(f"      %a_tile = ttg.async_copy_global_to_local %A[%pid_m, %k] -> %smem_a[0] : tensor<{self.block_m}x{self.block_k}xf32{a_enc}>")
            lines.append(f"      %b_tile = ttg.async_copy_global_to_local %B[%k, %pid_n] -> %smem_b[0] : tensor<{self.block_k}x{self.block_n}xf32{b_enc}>")
            lines.append("      ttg.async_wait {num = 0 : i32}")
            lines.append(f"      %next = tt.dot %a_tile, %b_tile, %cur : tensor<{self.block_m}x{self.block_k}xf32> * tensor<{self.block_k}x{self.block_n}xf32> -> tensor<{self.block_m}x{self.block_n}xf32>")
            lines.append("      scf.yield %next")
            lines.append("    }")

        lines.append(f"    tt.store %C[%pid_m, %pid_n], %acc : tensor<{self.block_m}x{self.block_n}xf32>")
        lines.append("    tt.return")
        lines.append("  }")
        lines.append("}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.dump()
