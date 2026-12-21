"""Matrix tile metadata and VMEM addressing for the NPU simulator."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SwizzleEncoding:
    """Maps logical `(row, col)` inside a 2D SRAM / Shared Memory tile to a swizzled column:
        `swizzled_col = col ^ (((row // per_phase) % max_phase) * vec)`
    Distributes column-wise reads across SRAM banks.
    """

    vec: int = 1
    per_phase: int = 1
    max_phase: int = 16
    order: tuple[int, int] = (1, 0)

    def swizzle_col(self, row: int, col: int) -> int:
        phase = (row // self.per_phase) % self.max_phase
        return col ^ (phase * self.vec)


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
