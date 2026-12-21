"""Bank service for simultaneous FP32 accesses to a core's private SRAM."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NPUSRAMConfig:
    """Interleaved 4-byte banks with independent read and write ports."""

    banks: int = 32
    read_ports: int = 1
    write_ports: int = 1
    lanes: int = 16

    def __post_init__(self):
        if any(
            type(v) is not int or not 1 <= v <= 256
            for v in (self.banks, self.read_ports, self.write_ports, self.lanes)
        ):
            raise ValueError("SRAM banks, ports and lanes must be integers in [1, 256]")

    def options(self):
        return dict(
            banks=self.banks, read_ports=self.read_ports, write_ports=self.write_ports, bank_lanes=self.lanes
        )

    def bank(self, byte_address: int) -> int:
        if byte_address < 0 or byte_address % 4:
            raise ValueError("Expected a nonnegative FP32-aligned address")
        return (byte_address // 4) % self.banks

    def stalls(self, addresses, *, write=False):
        """Extra service rounds for one simultaneous group of requests."""
        hits = [0] * self.banks
        for address in addresses:
            hits[self.bank(address)] += 1
        ports = self.write_ports if write else self.read_ports
        return max(0, max(hits) - 1) // ports

    def contiguous(self, offsets, count, *, write=False, width=None):
        """Each full beat shifts all operands by the same number of banks."""
        lanes = min(self.lanes, width) if width else self.lanes
        full, tail = divmod(count, lanes)

        def cost(n):
            return self.stalls((base + 4 * i for base in offsets for i in range(n)), write=write)

        return (full * cost(lanes) if full else 0) + (cost(tail) if tail else 0)

    def matrix(self, a, b, rows, cols, width, bk, bn, swizzle_a, swizzle_b, hit="none", *, pack_b=False):
        """Sample one joint column read and one joint ingress row per K step."""
        reads, writes = [], []
        operands = [(a, rows, 0 if hit == "a" else width, bk, swizzle_a)]
        if not pack_b:
            operands.append((b, width, 0 if hit == "b" else cols, bn, swizzle_b))
        for base, height, length, stride, layout in operands:
            for r in range(min(height, self.lanes)):
                col = layout.swizzle_col(r, 0) if layout else 0
                reads.append(base + 4 * (r * stride + col))
            writes.extend(base + 4 * i for i in range(min(length, self.lanes)))
        return self.stalls(reads), self.stalls(writes, write=True)
