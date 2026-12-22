"""MLIR bindings built from the same tree as the NPU dialect."""

import os
from pathlib import Path

_default = Path(__file__).resolve().parents[2] / "build/native/python"
__path__.append(os.environ.get("MINITRITON_MLIR_PATH", str(_default)))

if not any((Path(root) / "_mlir_libs").is_dir() for root in __path__):
    raise ImportError("Build the MLIR compiler with make -C minitriton/npu/mlir. See docs/NPU_MLIR.md.")

from ._mlir_libs import _site_initialize_0 as native
