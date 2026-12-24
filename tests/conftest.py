"""Timing controls for tests comparing GEMM execution with the static cost model."""

from functools import partialmethod

import pytest


@pytest.fixture
def interval_autotune(monkeypatch):
    """Run autotune trials with the same interval model as their static predictions."""
    import minitriton as mt

    options = mt.NPUSimulationOptions(sram_access_model="interval")
    kernel = mt.CompiledNPUMatMul
    monkeypatch.setattr(kernel, "run", partialmethod(kernel.run, simulation=options))
