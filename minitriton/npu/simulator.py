"""Compatibility launch API. Only binary bytes cross the execution boundary."""

from mininpu import NPUSimulator
from mininpu.stats import NPUSimStats


class NPURuntime:
    def execute(self, compiled, grid, runtime_args, *, trace=None, check_bits=None, simulation=None):
        sim = NPUSimulator().load_binary(compiled.binary).bind_inputs(*runtime_args)
        return sim.run(grid=grid, trace=trace, check_bits=check_bits, simulation=simulation)


__all__ = ["NPUSimStats", "NPURuntime"]
