"""Structured PTX 8.0 code emitter targeting NVIDIA Turing (sm_75)."""

from __future__ import annotations

from dataclasses import dataclass, field


_REG_PREFIX = {
    "pred": "%p",
    "b16": "%h",
    "b32": "%r",
    "b64": "%rd",
    "f32": "%f",
    "f64": "%fd",
}


@dataclass
class PTXParam:
    name: str
    ptx_type: str  # u64, s32, u32, f32, f64, b16, etc.


class PTXBuilder:
    """Builds clean, well-typed PTX 8.0 kernel source for sm_75."""

    def __init__(
        self,
        kernel_name: str,
        params: list[PTXParam],
        *,
        ptx_version: str = "8.0",
        arch: str = "sm_75",
        reqntid: tuple[int, int, int] | None = None,
        maxnreg: int | None = None,
        maxntid: tuple[int, int, int] | None = None,
        minnctapersm: int | None = None,
        static_smem_bytes: int = 0,
        dynamic_smem: bool = False,
    ) -> None:
        self.kernel_name = kernel_name
        self.params = params
        self.ptx_version = ptx_version
        self.arch = arch
        self.reqntid = reqntid
        self.maxnreg = maxnreg
        self.maxntid = maxntid
        self.minnctapersm = minnctapersm
        self.static_smem_bytes = static_smem_bytes
        self.dynamic_smem = dynamic_smem

        self._reg_counts: dict[str, int] = {k: 0 for k in _REG_PREFIX}
        self._label_counter: int = 0
        self._body_lines: list[str] = []

    def new_reg(self, reg_type: str) -> str:
        """Allocate a new virtual register of type pred/b16/b32/b64/f32/f64."""
        if reg_type not in _REG_PREFIX:
            raise ValueError(f"Unsupported PTX reg_type '{reg_type}'")
        idx = self._reg_counts[reg_type]
        self._reg_counts[reg_type] = idx + 1
        return f"{_REG_PREFIX[reg_type]}{idx}"

    def new_regs(self, reg_type: str, count: int) -> list[str]:
        return [self.new_reg(reg_type) for _ in range(count)]

    def new_label(self, prefix: str = "L") -> str:
        idx = self._label_counter
        self._label_counter += 1
        return f"{prefix}_{idx}"

    def emit(self, inst: str) -> None:
        self._body_lines.append(f"    {inst}")

    def emit_pred(self, pred: str, inst: str, negate: bool = False) -> None:
        bang = "!" if negate else ""
        self._body_lines.append(f"    @{bang}{pred} {inst}")

    def label(self, name: str) -> None:
        self._body_lines.append(f"{name}:")

    def comment(self, text: str) -> None:
        self._body_lines.append(f"    // {text}")

    def build(self) -> str:
        lines: list[str] = [
            f".version {self.ptx_version}",
            f".target {self.arch}",
            ".address_size 64",
            "",
        ]
        if self.dynamic_smem:
            lines.append(".extern .shared .align 16 .b8 smem[];")
            lines.append("")

        param_decls = [f"    .param .{p.ptx_type} {p.name}" for p in self.params]
        lines.append(f".visible .entry {self.kernel_name}(")
        lines.append(",\n".join(param_decls))
        lines.append(")")
        if self.reqntid is not None:
            lines.append(f".reqntid {self.reqntid[0]}, {self.reqntid[1]}, {self.reqntid[2]}")
        if self.maxntid is not None:
            lines.append(f".maxntid {self.maxntid[0]}, {self.maxntid[1]}, {self.maxntid[2]}")
        if self.minnctapersm is not None:
            lines.append(f".minnctapersm {self.minnctapersm}")
        if self.maxnreg is not None:
            lines.append(f".maxnreg {self.maxnreg}")
        lines.append("{")

        # Declare virtual registers
        for reg_type, count in self._reg_counts.items():
            if count > 0:
                lines.append(f"    .reg .{reg_type} {_REG_PREFIX[reg_type]}<{count}>;")

        if self.static_smem_bytes > 0 and not self.dynamic_smem:
            aligned = ((self.static_smem_bytes + 15) // 16) * 16
            lines.append(f"    .shared .align 16 .b8 smem[{aligned}];")

        lines.append("")
        lines.extend(self._body_lines)
        lines.append("    ret;")
        lines.append("}")
        lines.append("")
        return "\n".join(lines)
