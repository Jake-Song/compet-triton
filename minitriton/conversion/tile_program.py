"""Import tile SSA and structured regions into MLIR, then encode the selected operations."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any

from mininpu import Binary, NPUSimulator, disassemble
from mininpu.stats import TileProgramStats
from minitriton.conversion.addressing import IndexedAccess, linear_length
from minitriton.conversion.batch import tile_product
from minitriton.conversion.tensor import BLOCK_OPS, INDEXED_OPS, normalize_memory
from minitriton.ir.elementwise import VPU_OPS
from minitriton.ir.ops import Module
from minitriton.ir.types import PointerType, TensorType, element
from minitriton.npu.codegen import machine
from minitriton.npu.ir import NPUTargetConfig
from minitriton.npu.matmul_npu import NPUMatMulHWConfig
from minitriton.npu.mlir import _run
from minitriton.passes.pass_manager import PassSnapshot

_SELECT = {
    "tt.cast": "CAST",
    "tt.bitcast": "BITCAST",
    "tt.parameter": "MOV",
    "tt.reshape": "RESHAPE",
    "tt.permute": "REINDEX",
    "tt.slice": "REINDEX",
    "tt.repeat": "REINDEX",
    "tt.cat": "CAT",
    "tt.first": "FIRST",
    "tt.gather": "GATHER",
    "tt.scatter": "SCATTER",
    "tt.get_program_id": "GET_PID",
    "tt.num_programs": "GET_GRID",
    "tt.make_range": "VRANGE",
    "tt.splat": "VBROADCAST",
    "tt.broadcast": "VBROADCAST",
    "tt.zeros": "VFILL",
    "tt.full": "VFILL",
    "arith.addi": "ADD",
    "arith.andi": "AND",
    "arith.ori": "OR",
    "arith.xori": "XOR",
    "arith.subi": "SUB",
    "arith.muli": "MUL",
    "arith.shli": "SHL",
    "arith.divsi": "DIV",
    "arith.remsi": "REM",
}
_DIALECT = {
    "tt.block_load": "dma_load_tile",
    "tt.block_store": "dma_store_tile",
    "tt.index_load": "dma_gather",
    "tt.index_store": "dma_scatter",
    "tt.index_atomic": "atomic",
    "tt.bmm": "mxu_batch_matmul",
    "tt.dot": "mxu_tile_matmul",
    "tt.trans": "tile_transpose",
    "tt.load_tile": "dma_load_tile",
    "tt.store_tile": "dma_store_tile",
}


def _kind(op):
    tensor = op.result and isinstance(op.result.ty, TensorType)
    if op.opcode == "tt.index_atomic":
        return "ATOMIC." + op.attrs["operation"].upper()
    if op.opcode == "tt.copy":
        return "COPY" if tensor else "MOV"
    if op.opcode in VPU_OPS:
        return VPU_OPS[op.opcode]
    if op.opcode.startswith("tt.reduce_") or op.opcode in ("tt.scan", "tt.topk", "tt.sort", "tt.argsort"):
        return op.opcode[3:].upper()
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
        if code in ("tt.load_tile", "tt.store_tile") or code in INDEXED_OPS | BLOCK_OPS:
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
            dtype = ty[:-1].split("x")[-1]
            p.emit("COPY", target, source, desc=dict(shape=shape, arity=1, dtype=dtype, input_types=[dtype]))
        else:
            p.emit("MOV", target, source, flags=1)


def _operands(values):
    shapes = [getattr(v.ty, "shape", None) for v in values]
    regs = {str(j): True for j, shape in enumerate(shapes) if shape is None}
    return dict(inputs=shapes, registers=regs, input_types=[element(v.ty).name for v in values])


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
        if op.opcode in BLOCK_OPS:
            load = op.opcode == "tt.block_load"
            base = op.operands[0]
            desc = dict(a, binding=base.name[1:], dtype=element(base.ty).elem_type.name,
                        coords=src if load else src[:-1])
            p.emit("DMA.LD.BLOCK" if load else "DMA.ST.BLOCK", dst if load else src[-1], desc=desc)
        elif op.opcode in INDEXED_OPS:
            desc = dict(a, binding=op.operands[0].name[1:], **_operands(op.operands[1:]))
            desc["dtype"] = element(op.operands[0].ty).elem_type.name
            desc["scalar_result"] = bool(op.result and not tensor)
            # CAS can use the fourth source slot for a predicate.
            p.emit(name, dst, *src[:3], token=src[3] if len(src) == 4 else 0, desc=desc)
        elif name in ("DMA.LD.2D", "DMA.ST.2D"):
            load = name == "DMA.LD.2D"
            ty = op.result.ty if load else op.operands[-1].ty
            p.emit(
                name,
                dst if load else src[-1],
                desc=dict(
                    binding=op.operands[0].name[1:],
                    coords=src if load else src[:-1],
                    shape=ty.shape,
                    dtype=ty.elem_type.name,
                    other=a.get("other", 0.0),
                ),
            )
        elif name in ("GET_PID", "GET_GRID"):
            p.emit(name, dst, imm="xyz".index(a["axis"]))
        elif name == "VRANGE":
            p.emit(name, dst, desc=dict(start=a["start"], dtype="i32", shape=op.result.ty.shape))
        elif op.opcode == "tt.parameter":
            p.emit("MOV", dst, desc=a)
        elif name == "MOV" and src:
            p.emit(name, dst, src[0], flags=1)
        elif name in ("MOV", "VFILL"):
            desc = dict(value=a.get("value", 0))
            if tensor:
                desc["shape"] = op.result.ty.shape
                desc["dtype"] = element(op.result.ty).name
            p.emit(name, dst, desc=desc)
        elif name in ("MXU.MATMUL", "MXU.BATCH"):
            shape_a, shape_b = (v.ty.shape for v in op.operands)
            desc = dict(shape=op.result.ty.shape, width=shape_a[-1])
            if name == "MXU.BATCH":
                desc.update(batch_a=shape_a[:-2], batch_b=shape_b[:-2])
            p.emit(name, dst, *src, desc=desc)
        elif tensor:
            desc = dict(a, **_operands(op.operands))
            desc.update(arity=len(src), shape=op.result.ty.shape, dtype=element(op.result.ty).name)
            p.emit(
                name,
                dst,
                *src,
                desc=desc,
            )
        else:
            desc = {}
            if name == "CMP":
                desc["predicate"] = "cmp" + a["predicate"].lstrip("s")
            elif name.startswith("VPU.V") or name in ("CAST", "BITCAST"):
                desc.update(scalar_result=True, arity=len(src), dtype=op.result.ty.name)
            p.emit(name, dst, *src, desc=desc)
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
    dispatch_grid: tuple[int, int, int] | None = None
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
        check_bits: bool = False,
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
        if self.dispatch_grid and g != (1, 1, 1):
            raise ValueError("Whole-tensor kernels require grid (1,)")
        if any(runtime_args[i] != value for i, value in self.scalars):
            raise ValueError("Static tile loop arguments changed. Recompile for the new dimensions.")

        sim = NPUSimulator().load_binary(self.binary).bind_inputs(*runtime_args)
        self.last_sim_stats = sim.run(grid=g, trace=trace, check_bits=check_bits)
        return self.last_sim_stats


def lower_tile_program(
    module: Module,
    hw: NPUMatMulHWConfig | NPUTargetConfig | None,
    *,
    tile=None,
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

    dispatch_grid = None
    tiled = tile_product(module, cfg, tile)
    if tiled:
        module, dispatch_grid = tiled
        artifacts["ttir_pass_trace"] = [
            *artifacts["ttir_pass_trace"], PassSnapshot("ttir.tile_product", module.dump())
        ]
    elif tile:
        raise ValueError("Explicit tile sizes require a standalone matrix product")
    fn = module.function
    length, block = None, 0
    if not any(isinstance(p.ty, TensorType) for p in fn.params):
        try:
            length = linear_length(module)
        except IndexedAccess:
            pass
        if length:
            block = next(op.operands[0].ty.numel for op in fn.body.ops if op.opcode in ("tt.load", "tt.store")
                         and isinstance(op.operands[0].ty, TensorType))
    normalize_memory(module)
    writes = ("tt.store_tile", "tt.block_store", "tt.index_store", "tt.index_atomic")
    outputs = sorted({op.operands[0].name[1:] for op in fn.body.ops if op.opcode in writes})
    if not outputs:
        raise ValueError("Expected at least one output store or atomic operation")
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
        length=length, block=block,
        shapes=buffer_shapes,
        dtypes={v.name[1:]: element(v.ty).elem_type.name for v in fn.params if isinstance(element(v.ty), PointerType)},
        scalars={names[idx]: value for idx, value in scalars},
    )
    if dispatch_grid:
        program.header["grid"] = dispatch_grid
    offsets = _encode(program, fn, plan["ops"])
    artifacts.pop("tile_launch", None)
    return CompiledTileProgram(
        module=module,
        dispatch_grid=dispatch_grid,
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
