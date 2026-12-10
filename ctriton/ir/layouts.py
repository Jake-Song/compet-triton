"""Tensor memory and register layouts specialized for NVIDIA Turing (sm_75)."""

from __future__ import annotations

from dataclasses import dataclass


class Layout:
    """Base class for CompetIR tensor layouts."""


@dataclass(frozen=True)
class BlockedLayout(Layout):
    """Blocked thread-register layout for coalesced & vectorized elementwise/reduction ops.

    Each thread owns `size_per_thread[d]` contiguous elements along dim `d`,
    tiled across `threads_per_warp[d]` lanes and `warps_per_cta[d]` warps.
    `order` specifies fastest-varying dimension first (e.g., (1, 0) for row-major 2D, (0,) for 1D).
    """

    size_per_thread: tuple[int, ...]
    threads_per_warp: tuple[int, ...]
    warps_per_cta: tuple[int, ...]
    order: tuple[int, ...]

    @property
    def num_warps(self) -> int:
        p = 1
        for w in self.warps_per_cta:
            p *= w
        return p

    @property
    def num_threads(self) -> int:
        return self.num_warps * 32

    def elems_per_thread(self, shape: tuple[int, ...]) -> int:
        total = 1
        for d in shape:
            total *= d
        return max(1, (total + self.num_threads - 1) // self.num_threads)

    @property
    def vec_width(self) -> int:
        return self.size_per_thread[self.order[0]]

    def __str__(self) -> str:
        return (
            f"#blocked<spt={list(self.size_per_thread)}, tpw={list(self.threads_per_warp)}, "
            f"wpc={list(self.warps_per_cta)}, ord={list(self.order)}>"
        )


@dataclass(frozen=True)
class SharedSwizzleLayout(Layout):
    """XOR-swizzled shared memory layout for bank-conflict-free ld.global.v4 -> smem -> ldmatrix.

    For row r and 16B chunk c along the contiguous dimension:
        swizzled_chunk = c ^ ((r // per_phase) % max_phase)
    """

    vec: int          # elements per 16B chunk (e.g. 8 for fp16, 4 for fp32)
    per_phase: int    # rows per swizzle phase (typically 1)
    max_phase: int    # power-of-2 phase wrap (typically 4 or 8)
    order: tuple[int, int] = (1, 0)

    def swizzle_chunk(self, row: int, chunk: int) -> int:
        return chunk ^ ((row // self.per_phase) % self.max_phase)

    def __str__(self) -> str:
        return f"#shared<vec={self.vec}, perPhase={self.per_phase}, maxPhase={self.max_phase}>"


@dataclass(frozen=True)
class TuringMmaLayout(Layout):
    """NVIDIA sm_75 Tensor Core mma.sync.aligned.m16n8k8 register fragment layout."""

    warps_per_cta: tuple[int, int]
    instr_m: int = 16
    instr_n: int = 8
    instr_k: int = 8

    @property
    def num_warps(self) -> int:
        return self.warps_per_cta[0] * self.warps_per_cta[1]

    def __str__(self) -> str:
        return f"#mma_sm75<wpc={list(self.warps_per_cta)}, inst={self.instr_m}x{self.instr_n}x{self.instr_k}>"


@dataclass(frozen=True)
class SliceLayout(Layout):
    """Layout resulting from reducing/slicing a dimension of a parent layout."""

    dim: int
    parent: Layout

    def __str__(self) -> str:
        return f"#slice<dim={self.dim}, parent={self.parent}>"
