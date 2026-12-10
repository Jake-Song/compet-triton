"""PTX -> CUBIN assembler wrapper around ptxas with resource statistics and caching."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

from ctriton.target.sm75 import SM75, SM75Target


@dataclass
class PtxasStats:
    registers: int = 0
    smem_bytes: int = 0
    cmem0_bytes: int = 0
    spill_stores: int = 0
    spill_loads: int = 0
    stack_frame_bytes: int = 0
    ptxas_time_ms: float = 0.0
    raw_log: str = ""


@dataclass
class CompiledCubin:
    cubin: bytes
    ptx: str
    kernel_name: str
    stats: PtxasStats
    arch: str = "sm_75"
    cache_hit: bool = False


_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_SMEM = re.compile(r"(\d+)\s+bytes\s+smem")
_RE_CMEM0 = re.compile(r"(\d+)\s+bytes\s+cmem\[0\]")
_RE_SPILL = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
_RE_STACK = re.compile(r"(\d+)\s+bytes\s+stack\s+frame")

_MEM_CACHE: dict[str, CompiledCubin] = {}


def find_ptxas() -> str:
    """Locate the newest available ptxas binary (preferring Triton's bundled ptxas if newer, else system)."""
    # Try system ptxas first; CUDA 12.0 ptxas is verified for sm_75 PTX 8.0
    candidates: list[str] = []
    sys_ptxas = shutil.which("ptxas")
    if sys_ptxas:
        candidates.append(sys_ptxas)
    try:
        import triton.backends.nvidia as nv_backend  # type: ignore

        bundled = Path(nv_backend.__file__).parent / "bin" / "ptxas"
        if bundled.exists():
            candidates.insert(0, str(bundled))
    except Exception:
        pass
    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError("Could not find ptxas executable in PATH or Triton package")


def parse_ptxas_verbose(stderr: str) -> PtxasStats:
    stats = PtxasStats(raw_log=stderr)
    m = _RE_REGS.search(stderr)
    if m:
        stats.registers = int(m.group(1))
    m = _RE_SMEM.search(stderr)
    if m:
        stats.smem_bytes = int(m.group(1))
    m = _RE_CMEM0.search(stderr)
    if m:
        stats.cmem0_bytes = int(m.group(1))
    m = _RE_SPILL.search(stderr)
    if m:
        stats.spill_stores = int(m.group(1))
        stats.spill_loads = int(m.group(2))
    m = _RE_STACK.search(stderr)
    if m:
        stats.stack_frame_bytes = int(m.group(1))
    return stats


def assemble_ptx(
    ptx: str,
    kernel_name: str,
    target: SM75Target = SM75,
    maxrregcount: int | None = None,
    opt_level: int = 3,
    extra_flags: tuple[str, ...] = (),
    use_cache: bool = True,
) -> CompiledCubin:
    """Assemble PTX source into an sm_75 CUBIN via ptxas and parse resource usage."""
    cache_key = hashlib.sha256(
        f"{target.arch}|{maxrregcount}|{opt_level}|{extra_flags}|{ptx}".encode("utf-8")
    ).hexdigest()
    if use_cache and cache_key in _MEM_CACHE:
        return replace(_MEM_CACHE[cache_key], cache_hit=True)

    ptxas_bin = find_ptxas()
    with tempfile.TemporaryDirectory(prefix="ctriton_ptxas_") as tmpdir:
        ptx_path = os.path.join(tmpdir, f"{kernel_name}.ptx")
        cubin_path = os.path.join(tmpdir, f"{kernel_name}.cubin")
        with open(ptx_path, "w", encoding="utf-8") as f:
            f.write(ptx)

        cmd = [
            ptxas_bin,
            f"-arch={target.arch}",
            f"-O{opt_level}",
            "-v",
            "-o",
            cubin_path,
            ptx_path,
        ]
        if maxrregcount is not None:
            cmd.extend(["--maxrregcount", str(maxrregcount)])
        cmd.extend(extra_flags)

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if proc.returncode != 0:
            raise RuntimeError(
                f"ptxas failed (exit {proc.returncode}) for kernel '{kernel_name}':\n"
                f"CMD: {' '.join(cmd)}\n"
                f"STDERR:\n{proc.stderr}\n"
                f"STDOUT:\n{proc.stdout}\n"
                f"--- PTX (first 120 lines) ---\n"
                + "\n".join(f"{i+1:4d}: {l}" for i, l in enumerate(ptx.splitlines()[:120]))
            )

        with open(cubin_path, "rb") as f:
            cubin = f.read()

        stats = parse_ptxas_verbose(proc.stderr)
        stats.ptxas_time_ms = elapsed_ms
        result = CompiledCubin(
            cubin=cubin,
            ptx=ptx,
            kernel_name=kernel_name,
            stats=stats,
            arch=target.arch,
        )
        if use_cache:
            _MEM_CACHE[cache_key] = result
        return result
