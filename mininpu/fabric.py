"""Shared HBM and mesh configuration for the native simulator."""

from dataclasses import dataclass, replace

from .events import EventEngine


def _check_range(name, value, minimum=1):
    if type(value) is not int or not minimum <= value <= 2**31 - 1:
        raise ValueError(f"Invalid fabric parameter {name}")


@dataclass(frozen=True)
class HBMConfig:
    memory_node: int = 0
    bytes_per_cycle: int = 64

    def __post_init__(self):
        _check_range("memory_node", self.memory_node, 0)
        _check_range("hbm_bytes_per_cycle", self.bytes_per_cycle)


@dataclass(frozen=True)
class NoCConfig:
    mesh_cols: int = 2
    link_bytes_per_cycle: int = 128
    hop_cycles: int = 2

    def __post_init__(self):
        _check_range("mesh_cols", self.mesh_cols)
        _check_range("link_bytes_per_cycle", self.link_bytes_per_cycle)
        _check_range("hop_cycles", self.hop_cycles, 0)


@dataclass(frozen=True, init=False)
class NPUFabricConfig:
    """Physical HBM port and directed mesh. Arbitration is selected per run."""

    hbm: HBMConfig
    noc: NoCConfig

    def __init__(self, *args, hbm=HBMConfig(), noc=NoCConfig(), **legacy):
        if not isinstance(hbm, HBMConfig) or not isinstance(noc, NoCConfig):
            raise TypeError("Expected HBMConfig and NoCConfig")
        names = ("mesh_cols", "memory_node", "hbm_bytes_per_cycle", "link_bytes_per_cycle", "hop_cycles")
        if len(args) > len(names):
            raise TypeError("Too many positional arguments for NPUFabricConfig")
        for key, value in zip(names, args):
            if key in legacy:
                raise TypeError(f"Multiple values for {key}")
            legacy[key] = value
        if "memory_node" in legacy:
            hbm = replace(hbm, memory_node=legacy.pop("memory_node"))
        if "hbm_bytes_per_cycle" in legacy:
            hbm = replace(hbm, bytes_per_cycle=legacy.pop("hbm_bytes_per_cycle"))
        object.__setattr__(self, "hbm", hbm)
        object.__setattr__(self, "noc", replace(noc, **legacy) if legacy else noc)

    def v1_config(self):
        return dict(mesh_cols=self.noc.mesh_cols, memory_node=self.hbm.memory_node,
                    hbm_bytes_per_cycle=self.hbm.bytes_per_cycle,
                    link_bytes_per_cycle=self.noc.link_bytes_per_cycle, hop_cycles=self.noc.hop_cycles)

    def __getattr__(self, name):
        if name not in ("hbm", "noc"):
            try:
                return self.v1_config()[name]
            except KeyError:
                pass
        raise AttributeError(name)

    def route(self, src: int, dst: int, routing: str = "xy"):
        """Directed links in X-then-Y or Y-then-X order. An incomplete last row has spare routers."""
        from ._native import next_hop

        while src != dst:
            hop = next_hop(self.noc.mesh_cols, src, dst, routing == "yx")
            yield src, hop
            src = hop


class FabricEngine(EventEngine):
    """Resolve submitted completion tickets in chronological order at finish()."""

    def __init__(self, hw, *, trace=None, simulation=None, routing="xy"):
        chip = getattr(hw, "hardware", hw)
        self.config = chip.fabric
        super().__init__(chip.num_cores, trace=trace, dma_channels=chip.core.dma.channels,
                         dma_queue_depth=chip.core.dma.queue_depth, fabric=chip.fabric.v1_config(), routing=routing,
                         sram=chip.core.vmem.layout, simulation=simulation)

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
