"""Bank service for simultaneous FP32 accesses to a core's private SRAM."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class NPUSRAMConfig:
    """Interleaved 4-byte banks with independent read and write ports."""

    banks: int = 32
    read_ports: int = 1
    write_ports: int = 1
    lanes: int = 16
    port_width_bytes: int = 4
    read_latency: int = 1
    write_latency: int = 1

    def __post_init__(self):
        if (type(self.port_width_bytes) is not int or self.port_width_bytes % 4
                or not 4 <= self.port_width_bytes <= 1024):
            raise ValueError("port_width_bytes must be a multiple of 4 in [4, 1024]")
        for field in ("read_latency", "write_latency"):
            value = getattr(self, field)
            if type(value) is not int or not 1 <= value <= 2**31 - 1:
                raise ValueError(f"{field} must be a positive 32-bit integer")
        if any(
            type(v) is not int or not 1 <= v <= 256
            for v in (self.banks, self.read_ports, self.write_ports, self.lanes)
        ):
            raise ValueError("SRAM banks, ports and lanes must be integers in [1, 256]")

    def options(self):
        return dict(
            banks=self.banks, read_ports=self.read_ports, write_ports=self.write_ports, bank_lanes=self.lanes,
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
        from ._native import matrix_banks

        layouts = [asdict(s) if s else None for s in (swizzle_a, swizzle_b)]
        return matrix_banks(asdict(self), layouts, a, b, rows, cols, width, bk, bn,
                            ("none", "a", "b").index(hit), pack_b)
