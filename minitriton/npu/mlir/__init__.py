"""In-process NPU passes shared by the Torch and DSL frontends."""

from __future__ import annotations

import json

from minitriton.passes.pass_manager import PassSnapshot


def _run(source, mode="", *, pattern="", options=None) -> str:
    from minitriton._mlir import native

    try:
        if isinstance(source, str):
            return native.run_text(source, mode)
        return native.run_module(source, mode, pattern, options or {})
    except ValueError as exc:
        if "overflow" in str(exc).partition("\n")[0]:
            raise MemoryError(str(exc)) from exc
        raise


def verify_npu_ir(source: str) -> str:
    """Parse, verify and print a module with the native NPU dialect loaded."""
    return _run(source)


def compile_module(body, options: dict[str, int], names: tuple[str, ...], *, pattern=None):
    if pattern is None:
        attrs = ", ".join(f"npu.{key} = {int(value)} : i64" for key, value in options.items())
        body = f"module attributes {{{attrs}}} {{\n{body}\n}}"
    plan = json.loads(_run(body, "--compile", pattern=pattern or "", options=options))
    trace = [PassSnapshot(name, ir) for name, ir in zip(names, plan.pop("snapshots"), strict=True)]
    return plan, trace


def lower_model(module):
    """Select tensor graph operations on a clone of the imported MLIR module."""
    return json.loads(_run(module, "--lower-graph"))
