"""Per-run controls shared by the standalone simulator and compiler launchers."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

from .events import PEUpdate

CONTENTION_FIELDS = ("hbm_contention", "noc_contention", "sram_bank_conflicts", "sram_port_contention")


@dataclass(frozen=True, kw_only=True)
class NPUSimulationOptions:
    """Per-launch vector issue, contention models, observation, verification and instruction budget."""

    trace: bool = False
    check_bits: bool = False
    max_steps: int = 10_000_000
    on_pe_update: Callable[[PEUpdate], None] | None = None
    hbm_contention: bool = True
    noc_contention: bool = True
    sram_bank_conflicts: bool = True
    sram_port_contention: bool = True
    vpu_pipelining: bool = True
    sram_access_model: Literal["interval", "cycle"] = "interval"

    # None inherits the common SRAM model. Explicit overrides isolate each path.
    mxu_input_model: Literal["interval", "cycle"] | None = None
    dma_access_model: Literal["interval", "cycle"] | None = None
    vector_forwarding: bool = False
    vpu_out_of_order: bool = False

    def timing(self):
        return dict(self.contention(), vpu_pipelining=self.vpu_pipelining,
                    sram_access_model=self.sram_access_model,
                    mxu_input_model=self.mxu_input_model or self.sram_access_model,
                    dma_access_model=self.dma_access_model or self.sram_access_model,
                    vector_forwarding=self.vector_forwarding, vpu_out_of_order=self.vpu_out_of_order)

    def contention(self) -> dict[str, bool]:
        """Resource contention switches, independent of the vector issue model."""
        return {name: getattr(self, name) for name in CONTENTION_FIELDS}

    def __post_init__(self):
        for name in ("trace", "check_bits", "vpu_pipelining", "vector_forwarding", "vpu_out_of_order", *CONTENTION_FIELDS):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        for name in ("mxu_input_model", "dma_access_model"):
            if getattr(self, name) not in (None, "interval", "cycle"):
                raise ValueError(f"{name} must be 'interval' or 'cycle'")
        if self.vpu_out_of_order and not self.vpu_pipelining:
            raise ValueError("vpu_out_of_order requires vpu_pipelining")
        if self.vector_forwarding and self.sram_access_model != "cycle":
            raise ValueError("vector_forwarding requires sram_access_model='cycle'")
        if self.sram_access_model not in ("interval", "cycle"):
            raise ValueError("sram_access_model must be 'interval' or 'cycle'")
        if type(self.max_steps) is not int or not 1 <= self.max_steps <= 2**63 - 1:
            raise ValueError("max_steps must be a positive 64-bit integer")
        if self.on_pe_update is not None and not callable(self.on_pe_update):
            raise TypeError("on_pe_update must be callable")

    @classmethod
    def resolve(cls, simulation, **overrides):
        """Explicit launch keywords, including False, override the shared options."""
        if simulation is not None and not isinstance(simulation, cls):
            raise TypeError("Expected NPUSimulationOptions for simulation")
        values = {key: value for key, value in overrides.items() if value is not None}
        if simulation is None:
            return cls(**values)
        return replace(simulation, **values) if values else simulation
