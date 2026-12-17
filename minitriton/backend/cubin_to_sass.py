"""Layer 7: CUBIN -> SASS disassembly via NVIDIA `nvdisasm` / `cuobjdump`."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from minitriton.backend.ptx_to_cubin import find_nvidia_tool


def disassemble_cubin_to_sass(cubin: bytes) -> str:
    """Layer 7 entry point: disassemble compiled CUBIN ELF bytes into GPU SASS."""
    with tempfile.TemporaryDirectory(prefix="minitriton_sass_") as tmpdir:
        cubin_path = Path(tmpdir) / "kernel.cubin"
        cubin_path.write_bytes(cubin)

        try:
            nvdisasm = find_nvidia_tool("nvdisasm")
            proc = subprocess.run(
                [nvdisasm, "-c", str(cubin_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            return proc.stdout
        except (FileNotFoundError, subprocess.CalledProcessError):
            cuobjdump = find_nvidia_tool("cuobjdump")
            proc = subprocess.run(
                [cuobjdump, "--dump-sass", str(cubin_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            return proc.stdout
