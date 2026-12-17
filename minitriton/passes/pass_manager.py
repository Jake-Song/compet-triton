"""MLIR-style Pass and PassManager infrastructure with per-pass IR snapshots."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from minitriton.ir.ops import Module


class Pass(ABC):
    name: str

    @abstractmethod
    def run(self, module: Module) -> Module:
        raise NotImplementedError


@dataclass(frozen=True)
class PassSnapshot:
    pass_name: str
    ir_text: str


class PassManager:
    """Runs a pipeline of passes on a Module, recording the IR after each pass."""

    def __init__(self, passes: list[Pass] | None = None) -> None:
        self.passes: list[Pass] = list(passes or [])
        self.history: list[PassSnapshot] = []

    def add_pass(self, p: Pass) -> None:
        self.passes.append(p)

    def run(self, module: Module, record_history: bool = True) -> Module:
        self.history.clear()
        cur = module
        for p in self.passes:
            cur = p.run(cur)
            if record_history:
                self.history.append(PassSnapshot(pass_name=p.name, ir_text=cur.dump()))
        return cur
