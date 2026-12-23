"""Shared HBM and mesh configuration for the native simulator."""

from dataclasses import asdict, dataclass

from .events import EventEngine


@dataclass(frozen=True)
class NPUFabricConfig:
    mesh_cols: int = 2
    memory_node: int = 0
    hbm_bytes_per_cycle: int = 64
    link_bytes_per_cycle: int = 128
    hop_cycles: int = 2

    def __post_init__(self):
        for name in ("mesh_cols", "memory_node", "hbm_bytes_per_cycle", "link_bytes_per_cycle", "hop_cycles"):
            value = getattr(self, name)
            minimum = 0 if name in ("memory_node", "hop_cycles") else 1
            if type(value) is not int or not minimum <= value <= 2**31 - 1:
                raise ValueError(f"Invalid fabric parameter {name}")

    def route(self, src: int, dst: int, routing: str = "xy"):
        """Directed links in X-then-Y or Y-then-X order. An incomplete last row has spare routers."""
        from ._native import next_hop

        while src != dst:
            hop = next_hop(self.mesh_cols, src, dst, routing == "yx")
            yield src, hop
            src = hop


class FabricEngine(EventEngine):
    """Resolve submitted completion tickets in chronological order at finish()."""

    def __init__(self, hw, *, trace=False, routing="xy"):
        self.config = hw.fabric
        super().__init__(hw.num_cores, trace=trace, dma_channels=hw.dma_channels,
                         dma_queue_depth=hw.dma_queue_depth, fabric=asdict(hw.fabric), routing=routing,
                         sram=getattr(hw, "sram", None))

    def finish(self):
        self._clock.finish()

    @property
    def input_wait(self):
        return self._clock.input_wait

    @property
    def output_wait(self):
        return self._clock.output_wait

    @property
    def hbm_wait(self):
        return self._clock.hbm_wait

    @property
    def link_wait(self):
        return self._clock.link_wait

    @property
    def link_bytes(self):
        return self._clock.link_bytes
