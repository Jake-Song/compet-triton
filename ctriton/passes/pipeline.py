"""Pass infrastructure with optional IR verification and pass-by-pass tracing."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field

from ctriton.ir.ops import Function, Module
from ctriton.ir.verifier import verify_module
from ctriton.target.sm75 import SM75, SM75Target


class Pass(ABC):
    name: str = "unnamed_pass"

    @abstractmethod
    def run(self, fn: Function, target: SM75Target) -> bool:
        """Run the pass on `fn`. Returns True if IR was modified."""


@dataclass
class PassPipeline:
    passes: list[Pass] = field(default_factory=list)
    target: SM75Target = SM75
    verify_each: bool = False
    trace: bool = False
    timings_ms: dict[str, float] = field(default_factory=dict)

    def run(self, mod: Module) -> Module:
        self.timings_ms.clear()
        occurrences: Counter[str] = Counter()
        for p in self.passes:
            occurrences[p.name] += 1
            occurrence = occurrences[p.name]
            name = p.name if occurrence == 1 else f"{p.name}#{occurrence}"
            t0 = time.perf_counter()
            for fn in mod.functions:
                p.run(fn, self.target)
            dt = (time.perf_counter() - t0) * 1000.0
            self.timings_ms[name] = dt
            if self.verify_each:
                verify_module(mod)
            if self.trace:
                print(f"=== After {name} ({dt:.2f} ms) ===")
                print(mod.dump())
        return mod
