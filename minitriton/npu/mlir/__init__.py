"""Process boundary between the IREE wheel and native upstream MLIR."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess

from minitriton.passes.pass_manager import PassSnapshot


def _driver() -> str:
    custom = os.environ.get("MINITRITON_NPU_OPT")
    if custom:
        return custom
    root = Path(__file__).resolve().parents[3]
    binary = root / "build/npu/npu-opt"
    if binary.is_file():
        return str(binary)
    installed = shutil.which("npu-opt")
    if installed:
        return installed
    raise RuntimeError(
        "Missing MLIR NPU compiler. Build it with make -C minitriton/npu/mlir "
        "(LLVM/MLIR 20), or set MINITRITON_NPU_OPT. See docs/NPU_MLIR.md."
    )


def _run(source: str, *args: str) -> str:
    result = subprocess.run([_driver(), *args], input=source, text=True, capture_output=True)
    if result.returncode:
        detail = result.stderr.strip() or f"npu-opt exited with code {result.returncode}"
        if "overflow" in detail:
            raise MemoryError(detail)
        raise ValueError(detail)
    return result.stdout


def verify_npu_ir(source: str) -> str:
    """Parse, verify and print a module with the native NPU dialect loaded."""
    return _run(source)


def compile_module(body, options: dict[str, int], names: tuple[str, ...], *, pattern=None):
    if pattern is None:
        attrs = ", ".join(f"npu.{key} = {int(value)} : i64" for key, value in options.items())
        source = f"module attributes {{{attrs}}} {{\n{body}\n}}"
    else:
        # Keep the original Linalg snapshot independent of target policy.
        from iree.compiler import ir

        module = body.operation.clone()
        module.attributes["npu.pattern"] = ir.StringAttr.get(pattern)
        for key, value in options.items():
            module.attributes[f"npu.{key}"] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), int(value))
        source = str(module)
    plan = json.loads(_run(source, "--compile"))
    trace = [PassSnapshot(name, ir) for name, ir in zip(names, plan.pop("snapshots"), strict=True)]
    return plan, trace


def lower_model(module):
    """Run native tensor graph selection before lowering individual kernels."""
    return json.loads(_run(str(module), "--lower-graph"))
