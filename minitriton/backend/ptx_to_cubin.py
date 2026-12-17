"""Layer 6: PTX -> CUBIN binary assembly via NVIDIA `ptxas`."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PtxasStats:
    registers: int = 0
    smem_bytes: int = 0
    cmem0_bytes: int = 0
    raw_log: str = ""


@dataclass(frozen=True)
class CubinArtifact:
    cubin: bytes
    arch: str
    stats: PtxasStats


_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_SMEM = re.compile(r"(\d+)\s+bytes\s+smem")
_RE_CMEM0 = re.compile(r"(\d+)\s+bytes\s+cmem\[0\]")


def find_nvidia_tool(tool_name: str) -> str:
    """Locate an NVIDIA binary tool (`ptxas`, `nvdisasm`, `cuobjdump`) on PATH or in CUDA paths."""
    found = shutil.which(tool_name)
    if found:
        return found
    for prefix in (Path("/usr/local/cuda/bin"), Path("/usr/bin")):
        candidate = prefix / tool_name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise FileNotFoundError(f"Could not find `{tool_name}` executable in PATH")


def assemble_ptx_to_cubin(ptx: str, *, arch: str = "sm_75", opt_level: int = 3) -> CubinArtifact:
    """Layer 6 entry point: invoke `ptxas` to assemble PTX into an executable CUBIN ELF."""
    ptxas = find_nvidia_tool("ptxas")

    with tempfile.TemporaryDirectory(prefix="minitriton_ptxas_") as tmpdir:
        ptx_path = Path(tmpdir) / "kernel.ptx"
        cubin_path = Path(tmpdir) / "kernel.cubin"
        ptx_path.write_text(ptx, encoding="utf-8")

        cmd = [
            ptxas,
            "-v",
            f"--gpu-name={arch}",
            f"--opt-level={opt_level}",
            str(ptx_path),
            "-o",
            str(cubin_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ptxas failed (code={proc.returncode}):\n{proc.stderr}\n--- PTX ---\n{ptx}"
            )

        cubin_bytes = cubin_path.read_bytes()
        log = proc.stderr
        regs = int(m.group(1)) if (m := _RE_REGS.search(log)) else 0
        smem = int(m.group(1)) if (m := _RE_SMEM.search(log)) else 0
        cmem0 = int(m.group(1)) if (m := _RE_CMEM0.search(log)) else 0

    return CubinArtifact(
        cubin=cubin_bytes,
        arch=arch,
        stats=PtxasStats(registers=regs, smem_bytes=smem, cmem0_bytes=cmem0, raw_log=log),
    )
