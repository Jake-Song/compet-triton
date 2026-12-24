"""Per-run controls shared by the standalone simulator and compiler launchers."""

from collections.abc import Callable
from dataclasses import dataclass, replace

from .events import PEUpdate


@dataclass(frozen=True, kw_only=True)
class NPUSimulationOptions:
    """Observation, verification and instruction budget for one launch."""

    trace: bool = False
    check_bits: bool = False
    max_steps: int = 10_000_000
    on_pe_update: Callable[[PEUpdate], None] | None = None

    def __post_init__(self):
        if type(self.trace) is not bool:
            raise ValueError("trace must be boolean")
        if type(self.check_bits) is not bool:
            raise ValueError("check_bits must be boolean")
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
