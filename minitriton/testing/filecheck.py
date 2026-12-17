"""MLIR-style FileCheck IR unit test runner.

Supports standard LLVM/MLIR FileCheck directives:
  - `// CHECK: ...`
  - `// CHECK-NEXT: ...`
  - `// CHECK-NOT: ...`
  - `// CHECK-LABEL: ...`
  - Regex `{{...}}` and variable capture/backref `[[NAME:...]]` / `[[NAME]]`

Prefers the real LLVM `FileCheck` executable if installed (e.g., on PATH or inside
the local `.venv`), with a pure-Python fallback so tests run everywhere.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def find_filecheck() -> str | None:
    found = shutil.which("FileCheck")
    if found:
        return found
    # Check local venv triton package for bundled LLVM FileCheck binary
    venv_fc = Path(".venv/lib/python3.11/site-packages/triton/FileCheck")
    if venv_fc.is_file() and os.access(venv_fc, os.X_OK):
        return str(venv_fc.resolve())
    return None


def filecheck(ir_text: str, check_spec: str, *, use_native_binary: bool = True) -> None:
    """Verify `ir_text` against an MLIR-style FileCheck specification."""
    native = find_filecheck() if use_native_binary else None
    if native is not None:
        with tempfile.TemporaryDirectory(prefix="minitriton_fc_") as tmpdir:
            ir_file = Path(tmpdir) / "input.mlir"
            chk_file = Path(tmpdir) / "checks.mlir"
            ir_file.write_text(ir_text, encoding="utf-8")
            chk_file.write_text(check_spec, encoding="utf-8")
            proc = subprocess.run(
                [native, str(chk_file), "--input-file", str(ir_file)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise AssertionError(
                    f"FileCheck failed:\n{proc.stderr}{proc.stdout}\n--- IR ---\n{ir_text}"
                )
        return

    _python_filecheck(ir_text, check_spec)


def _compile_pattern(pattern: str, captures: dict[str, str]) -> re.Pattern[str]:
    """Convert a FileCheck pattern with `{{regex}}`, `[[VAR:regex]]`, and `[[VAR]]` into Python regex."""
    out: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        if pattern.startswith("{{", i):
            end = pattern.index("}}", i + 2)
            out.append(pattern[i + 2 : end])
            i = end + 2
        elif pattern.startswith("[[", i):
            end = pattern.index("]]", i + 2)
            body = pattern[i + 2 : end]
            if ":" in body:
                vname, vpat = body.split(":", 1)
                out.append(f"(?P<{vname}>{vpat})")
            else:
                out.append(re.escape(captures[body]))
            i = end + 2
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out))


def _python_filecheck(ir_text: str, check_spec: str) -> None:
    lines = ir_text.splitlines()
    directives: list[tuple[str, str]] = []
    for raw in check_spec.splitlines():
        s = raw.strip()
        for kind in ("CHECK-LABEL:", "CHECK-NEXT:", "CHECK-NOT:", "CHECK:"):
            marker = f"// {kind}"
            if s.startswith(marker):
                directives.append((kind[:-1], s[len(marker) :].strip()))
                break

    pos = 0
    captures: dict[str, str] = {}
    pending_nots: list[str] = []

    def check_nots(start: int, end: int) -> None:
        for pat_s in pending_nots:
            rx = _compile_pattern(pat_s, captures)
            for ln in lines[start:end]:
                if rx.search(ln):
                    raise AssertionError(
                        f"CHECK-NOT failed: matched `{pat_s}` on line:\n  {ln}\n--- IR ---\n{ir_text}"
                    )
        pending_nots.clear()

    for kind, pat in directives:
        if kind == "CHECK-NOT":
            pending_nots.append(pat)
            continue

        rx = _compile_pattern(pat, captures)
        if kind == "CHECK-NEXT":
            if pos >= len(lines) or not rx.search(lines[pos]):
                got = lines[pos] if pos < len(lines) else "<EOF>"
                raise AssertionError(f"CHECK-NEXT failed for `{pat}`.\nGot: {got}\n--- IR ---\n{ir_text}")
            m = rx.search(lines[pos])
            assert m is not None
            captures.update(m.groupdict())
            pos += 1
            continue

        # CHECK or CHECK-LABEL
        found_idx: int | None = None
        for idx in range(pos, len(lines)):
            m = rx.search(lines[idx])
            if m:
                check_nots(pos, idx)
                captures.update(m.groupdict())
                found_idx = idx
                break
        if found_idx is None:
            raise AssertionError(f"{kind} failed: `{pat}` not found after line {pos}\n--- IR ---\n{ir_text}")
        pos = found_idx + 1

    check_nots(pos, len(lines))
