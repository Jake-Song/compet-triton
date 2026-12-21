"""Compatibility exports from the standalone machine."""

from mininpu.events import (
    EventEngine,
    NPUEvent,
    NPUResourceStats,
    ResourceTimeline,
    validate_dma,
)

__all__ = ["EventEngine", "NPUEvent", "NPUResourceStats", "ResourceTimeline", "validate_dma"]
