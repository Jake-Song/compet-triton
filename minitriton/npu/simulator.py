"""Compatibility launch API. Only binary bytes cross the execution boundary."""

from mininpu import NPUSimulator
from mininpu.stats import NPUSimStats


class NPURuntime:
    def execute(self, compiled, grid, runtime_args, *, trace=False):
        return NPUSimulator().load_binary(compiled.binary).bind_inputs(*runtime_args).run(grid=grid, trace=trace)


__all__ = ["NPUSimStats", "NPURuntime"]
