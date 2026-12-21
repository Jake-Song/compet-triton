"""Import tile SSA and structured regions into MLIR, then encode the selected operations."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any

from mininpu import Binary, NPUSimulator, disassemble
from mininpu.stats import TileProgramStats
from minitriton.ir.elementwise import VPU_OPS
from minitriton.ir.ops import Module
from minitriton.ir.types import PointerType, TensorType
from minitriton.npu.codegen import machine
from minitriton.npu.ir import NPUTargetConfig
from minitriton.npu.matmul_npu import NPUMatMulHWConfig
from minitriton.npu.mlir import _run
from minitriton.passes.pass_manager import PassSnapshot

_SELECT = {
    "tt.get_program_id": "GET_PID",
    "tt.make_range": "VRANGE",
    "tt.splat": "VBROADCAST",
    "tt.broadcast": "VBROADCAST",
    "tt.zeros": "VFILL",
    "tt.full": "VFILL",
    "arith.addi": "ADD",
    "arith.subi": "SUB",
    "arith.muli": "MUL",
    "arith.shli": "SHL",
    "arith.divsi": "DIV",
    "arith.remsi": "REM",
}
_DIALECT = {
    "tt.dot": "mxu_tile_matmul",
    "tt.trans": "tile_transpose",
    "tt.load_tile": "dma_load_tile",
    "tt.store_tile": "dma_store_tile",
}


def _kind(op):
    tensor = op.result and isinstance(op.result.ty, TensorType)
    if op.opcode == "tt.copy":
        return "COPY" if tensor else "MOV"
    if op.opcode in VPU_OPS:
        return VPU_OPS[op.opcode]
    if op.opcode == "arith.constant":
        return "VFILL" if tensor else "MOV"
    if op.opcode == "arith.cmpi":
        return f"VPU.VCMP{op.attrs['predicate'].lstrip('s').upper()}.F32" if tensor else "CMP"
    if op.opcode in _DIALECT:
        return op.opcode
    if op.opcode not in _SELECT:
        raise ValueError(f"Unsupported explicit tile operation {op.opcode}")
    return _SELECT[op.opcode]


def _source(fn, hw):
    lines = [f"module attributes {{npu.capacity = {hw.vmem_size_bytes} : i64}} {{", f"func.func @{fn.name}() {{"]
    stack = []
    for idx, op in enumerate(fn.body.ops):
        a, code = op.attrs, op.opcode
        if code == "tt.return":
            continue
        if code in ("tt.for", "tt.if"):
            stack.append(code)
            types = ", ".join(a["types"])
            label = f"{a['label']}:{len(a['types'])} = " if types else ""
            suffix = f" -> ({types})" if types else ""
            if code == "tt.if":
                lines.append(f"{label}scf.if {op.operands[0].name}{suffix} {{")
            else:
                for key in ("start", "end", "step"):
                    lines.append(f"%{key}{idx} = arith.constant {a[key]} : index")
                args = ", ".join(f"{name} = {v.name}" for name, v in zip(a["args"], op.operands))
                iters = f" iter_args({args})" if args else ""
                lines.append(
                    f"{label}scf.for %j{idx} = %start{idx} to %end{idx} step %step{idx}{iters}{suffix} {{"
                )
                lines.append(f"{a['iv']} = arith.index_cast %j{idx} : index to i32")
            continue
        if code == "tt.yield":
            vals = ", ".join(v.name for v in op.operands)
            types = ", ".join(v.ty.mlir_str() for v in op.operands)
            lines.append(f"scf.yield {vals} : {types}" if types else "scf.yield")
            if stack.pop() == "tt.if":
                lines.append("} else {")
                stack.append("else")
            else:
                lines.append("}")
            continue
        args = op.operands
        attr = [f'kind = "{_kind(op)}"', f"npu.id = {idx} : i64"]
        if code in ("tt.load_tile", "tt.store_tile"):
            attr.append(f'npu.binding = "{args[0].name[1:]}"')
            args = args[1:]
        if a:
            attr.append("npu.params = " + json.dumps(json.dumps(a)))
        vals = ", ".join(v.name for v in args)
        types = ", ".join(v.ty.mlir_str() for v in args)
        dst = op.result.name + " = " if op.result else ""
        ty = op.result.ty.mlir_str() if op.result else "()"
        mnemonic = _DIALECT.get(code, "tile_compute")
        lines.append(f'{dst}"npu.{mnemonic}"({vals}) {{{", ".join(attr)}}} : ({types}) -> {ty}')
    return "\n".join([*lines, "return", "}", "}"])


def _copy(p, dst, src, types):
    for target, source, ty in zip(dst, src, types, strict=True):
        if target == source:
            continue
        if ty.startswith("tensor"):
            shape = list(map(int, ty[7:-1].split("x")[:-1]))
            p.emit("COPY", target, source, desc=dict(shape=shape, arity=1))
        else:
            p.emit("MOV", target, source, flags=1)


def _encode(p, fn, plan):
    regions = iter(op for op in fn.body.ops if op.opcode in ("tt.for", "tt.if"))
    stack, offsets = [], {}
    for node in plan:
        name, src = node["op"], node["src"]
        if name in ("LOOP", "IF"):
            attrs = next(regions).attrs
            targets = node["dst"]
            if name == "LOOP":
                _copy(p, targets, src[3:], attrs["types"])
                seq = range(attrs["start"], attrs["end"], attrs["step"])
                p.emit("LOOP", node["iv"], imm=len(seq), desc=dict(start=seq.start, step=seq.step))
            else:
                p.emit("BR", a=src[0], flags=2)
            stack.append((name, targets, attrs["types"], len(p.code) - 1))
            continue
        if name == "YIELD":
            branch, targets, types, pc = stack.pop()
            _copy(p, targets, src, types)
            if branch == "LOOP":
                p.emit("ENDLOOP")
            else:
                if branch == "IF":
                    stack.append(("ELSE", targets, types, len(p.code)))
                    p.emit("BR")
                p.code[pc] = replace(p.code[pc], imm=len(p.code))
            continue
        op = fn.body.ops[node["id"]]
        a = op.attrs
        dst = node["dst"][0] if node["dst"] else 0
        tensor = op.result and isinstance(op.result.ty, TensorType)
        if tensor:
            offsets[id(op.result)] = dst
        if name in ("DMA.LD.2D", "DMA.ST.2D"):
            load = name == "DMA.LD.2D"
            ty = op.result.ty if load else op.operands[-1].ty
            p.emit(
                name,
                dst if load else src[-1],
                desc=dict(
                    binding=op.operands[0].name[1:],
                    coords=src if load else src[:-1],
                    shape=ty.shape,
                    other=a.get("other", 0.0),
                ),
            )
        elif name == "GET_PID":
            p.emit(name, dst, imm="xyz".index(a["axis"]))
        elif name == "VRANGE":
            p.emit(name, dst, imm=a["start"], desc=dict(shape=op.result.ty.shape))
        elif name == "MOV" and src:
            p.emit(name, dst, src[0], flags=1)
        elif name in ("MOV", "VFILL"):
            desc = dict(value=a.get("value", 0))
            if tensor:
                desc["shape"] = op.result.ty.shape
            p.emit(name, dst, desc=desc)
        elif name == "MXU.MATMUL":
            p.emit(name, dst, *src, desc=dict(shape=op.result.ty.shape, width=op.operands[0].ty.shape[1]))
        elif tensor:
            inputs = [getattr(v.ty, "shape", None) for v in op.operands]
            regs = {str(j): True for j, shape in enumerate(inputs) if shape is None}
            p.emit(
                name,
                dst,
                *src,
                desc=dict(arity=len(src), inputs=inputs, registers=regs, shape=op.result.ty.shape),
            )
        else:
            p.emit(
                name, dst, *src, desc=dict(predicate="cmp" + a["predicate"].lstrip("s")) if name == "CMP" else {}
            )
    p.emit("HALT")
    return offsets


@dataclass
class CompiledTileProgram:
    """Verified explicit-tile NPU program executed across a 1D/2D/3D grid on NPU cores."""

    module: Module
    hw: NPUMatMulHWConfig
    runtime_param_names: list[str]
    buffer_shapes: dict[str, tuple[int, ...]]
    scalars: tuple[tuple[int, int], ...]
    vmem_offsets: dict[int, int]
    total_vmem_bytes: int
    npuir: str
    binary: Binary
    npu_pass_trace: list[PassSnapshot]
    constexprs: dict[str, Any]
    python_source: str
    python_ast: str
    raw_ttir: str
    ttir: str
    ttir_pass_trace: list[PassSnapshot]
    last_sim_stats: TileProgramStats | None = None

    @property
    def npuasm(self):
        return disassemble(self.binary)

    @property
    def name(self) -> str:
        return self.module.function.name

    @property
    def target(self) -> NPUMatMulHWConfig:
        return self.hw

    def launch(
        self,
        grid: int | tuple[int, ...],
        runtime_args: list[Any],
        sync: bool = True,
        *,
        trace: bool = False,
    ) -> TileProgramStats:
        if isinstance(grid, int):
            g = (grid, 1, 1)
        elif len(grid) == 1:
            g = (int(grid[0]), 1, 1)
        elif len(grid) == 2:
            g = (int(grid[0]), int(grid[1]), 1)
        elif len(grid) == 3:
            g = (int(grid[0]), int(grid[1]), int(grid[2]))
        else:
            raise ValueError(f"Expected 1D/2D/3D grid, got {grid!r}")
        if any(d <= 0 for d in g):
            raise ValueError(f"Grid dimensions must be positive, got {g}")
        if any(runtime_args[i] != value for i, value in self.scalars):
            raise ValueError("Static tile loop arguments changed. Recompile for the new dimensions.")

        sim = NPUSimulator().load_binary(self.binary).bind_inputs(*runtime_args)
        self.last_sim_stats = sim.run(grid=g, trace=trace)
        return self.last_sim_stats


def lower_tile_program(
    module: Module,
    hw: NPUMatMulHWConfig | NPUTargetConfig | None,
    **artifacts: Any,
) -> CompiledTileProgram:
    """Validate, allocate VMEM for, and lower an explicit tile TTIR module."""
    if hw is None:
        cfg = NPUMatMulHWConfig()
    elif isinstance(hw, NPUTargetConfig):
        cfg = NPUMatMulHWConfig(
            name=hw.name,
            vmem_size_bytes=hw.vmem_size_bytes,
            vpu_width=hw.vpu_width,
            dma_startup_cycles=hw.dma_startup_cycles,
            dma_bytes_per_cycle=hw.dma_bytes_per_cycle,
            dma_channels=hw.dma_channels,
            dma_queue_depth=hw.dma_queue_depth,
            sram=hw.sram,
        )
    else:
        cfg = hw

    fn = module.function
    outputs = sorted({op.operands[0].name[1:] for op in fn.body.ops if op.opcode == "tt.store_tile"})
    if not outputs:
        raise ValueError("Explicit tile program requires at least one store_tile")
    source = _source(fn, cfg)
    plan = json.loads(_run(source, "--select-tiles"))
    npuir, peak_bytes = plan["ir"], plan["bytes"]
    buffer_shapes = {
        p.name.lstrip("%"): p.ty.shape
        for p in fn.params
        if isinstance(p.ty, TensorType) and isinstance(p.ty.elem_type, PointerType)
    }
    scalars = tuple(
        (i, p.attrs["tt.specialized"]) for i, p in enumerate(fn.params) if "tt.specialized" in p.attrs
    )
    names = [v.name[1:] for v in fn.params]
    program = machine(
        fn.name,
        cfg,
        names,
        outputs,
        peak_bytes,
        "tile",
        shapes=buffer_shapes,
        scalars={names[idx]: value for idx, value in scalars},
    )
    offsets = _encode(program, fn, plan["ops"])
    artifacts.pop("tile_launch", None)
    return CompiledTileProgram(
        module=module,
        hw=cfg,
        runtime_param_names=[p.name.lstrip("%") for p in fn.params],
        buffer_shapes=buffer_shapes,
        scalars=scalars,
        vmem_offsets=offsets,
        total_vmem_bytes=peak_bytes,
        npuir=npuir,
        binary=program.encode(),
        npu_pass_trace=[PassSnapshot("ttir.tile", source), PassSnapshot("npu.select_tiles", npuir)],
        **artifacts,
    )
