"""Bridge from elementwise SSA to the native NPU dialect and VLIW emitter."""

from __future__ import annotations

import struct

from minitriton.ir.elementwise import operand_roles
from minitriton.npu.ir import BufferLifetime, NPUModule, NPUOp, VectorMemoryPlan, VLIWBundle, VMEMSlot
from minitriton.npu.mlir import compile_module
from minitriton.npu.sram import NPUSRAMConfig
from minitriton.npu.events import validate_dma


class VectorBuilder:
    """Serialize the importer boundary using MLIR generic operation syntax."""

    def __init__(self, block_size: int):
        self.tile = f"tensor<{block_size}xf32>"
        self.lines = []

    def _emit(self, expression):
        result = f"%v{len(self.lines)}"
        self.lines.append(f"  {result} = {expression}")
        return result

    def load(self, name, *, repeat=False, broadcast_row=False, other: float | None = None):
        attrs = [f'hbm = "{name}"']
        if repeat:
            attrs.append("repeat = 1 : i64")
        if broadcast_row:
            attrs.append("broadcast_row = 1 : i64")
        if other is not None and other != 0.0:
            bits = struct.pack(">f", float(other)).hex()
            attrs.append(f"other = 0x{bits} : f32")
        return self._emit(f'"npu.dma_load"() {{{", ".join(attrs)}}} : () -> {self.tile}')

    def compute(self, opcode, operands):
        args, types = [], []
        for arg in operands:
            if isinstance(arg, float):
                bits = struct.pack(">f", arg).hex()
                arg = self._emit(f"arith.constant 0x{bits} : f32")
                types.append("f32")
            else:
                types.append(self.tile)
            args.append(arg)
        return self._emit(f'"{opcode}"({", ".join(args)}) : ({", ".join(types)}) -> {self.tile}')

    def finish(self, name, value, *, scalar=False):
        extra = ", scalar = 1 : i64" if scalar else ""
        store = f'  "npu.dma_store"({value}) {{hbm = "{name}"{extra}}} : ({self.tile}) -> ()'
        return "\n".join(["func.func @vector() {", *self.lines, store, "  return", "}"])


def lower_vector_ir(body, target, block_size, name, params, length, reuse, origin, *, pattern=None):
    """Translate the final, verified SSA schedule into simulator operands."""
    validate_dma(target.dma_channels, target.dma_queue_depth)
    dims = (block_size, target.tile_elems, target.vpu_width, target.dma_bytes_per_cycle, target.vmem_size_bytes)
    if any(type(d) is not int or d <= 0 for d in dims):
        raise ValueError("NPU vector dimensions, capacity and bandwidth must be positive integers")
    if any(type(d) is not int or d < 0 for d in (target.dma_startup_cycles, target.vpu_op_latency,
                                               target.bank_conflict_penalty)):
        raise ValueError("NPU latency must be a nonnegative integer")
    if type(target.allow_spill) is not bool or type(reuse) is not bool or type(target.reorder_vpu) is not bool:
        raise ValueError("allow_spill, reuse_intermediate_buffers and reorder_vpu must be boolean")
    options = dict(block=block_size, width=target.tile_elems, capacity=target.vmem_size_bytes,
                   reuse=reuse, allow_spill=target.allow_spill, reorder_vpu=target.reorder_vpu)
    if type(target.bank_aware) is not bool:
        raise ValueError("bank_aware must be boolean")
    if target.sram is not None:
        if not isinstance(target.sram, NPUSRAMConfig):
            raise TypeError("Expected NPUSRAMConfig for sram")
        options.update(**target.sram.options(), bank_aware=target.bank_aware,
                       bank_conflict_penalty=target.bank_conflict_penalty, vpu_width=target.vpu_width)
    plan, trace = compile_module(
        body, options,
        (origin, "npu.sram_tiling", "npu.static_sram_alloc", "npu.dma_double_buffer_vliw"), pattern=pattern,
    )
    tiles = plan["tiles"]
    width = block_size // tiles
    bundles = []
    serial = plan["serial"]
    for step in range(1 + max(op.get("step", -1) for op in plan["ops"])):
        phase = "prologue" if step == 0 else "epilogue" if step >= tiles else "steady"
        if tiles == 1 and step == 1:
            phase = "compute"
        bundles.append(VLIWBundle(step_idx=step, phase="serial" if serial else phase))

    slots = {}

    def slot(node):
        offset = node["offset"]
        if offset not in slots:
            slots[offset] = VMEMSlot(f"vmem_{offset:04x}", width, offset_bytes=offset)
        return slots[offset].name

    buffers = tuple(
        BufferLifetime(op["op"], op["tile_index"], "hbm" if "hbm_offset" in op else "vmem",
                       op.get("offset", op.get("hbm_offset")), width * 4, op["live_begin"], op["live_end"])
        for op in plan["ops"] if "live_begin" in op
    )
    memory = VectorMemoryPlan(buffers, plan["peak_live_bytes"], plan["padding_bytes"], plan["spill_bytes"],
                              serial, plan["compact_inputs"])
    result = NPUModule(
        name, target, block_size, params, length, vliw_bundles=bundles,
        total_vmem_bytes=plan["bytes"], num_subtiles=tiles, double_buffered=tiles > 1 and not serial, memory_plan=memory,
        mlir_text=trace[-1].ir_text,
    )
    for node in plan["ops"]:
        opcode = node["op"]
        if opcode == "arith.constant":
            continue
        bundle = bundles[node["step"]]
        tile = node["tile_index"]
        attrs = dict(tile_idx=tile, tile_elems=width, slot_idx=0 if serial else tile % 2)
        sources = [plan["ops"][i] for i in node["inputs"]]
        if opcode in ("npu.dma_load", "npu.dma_store", "npu.spill", "npu.reload"):
            attrs["tile_offset"] = tile * width
            if node.get("repeat"):
                attrs["repeat"] = True
            if node.get("broadcast_row"):
                attrs["broadcast_row"] = True
            if "other" in node:
                attrs["other"] = float(node["other"])
            if node.get("scalar"):
                attrs.update(scalar=True, tile_elems=1)
            if opcode == "npu.spill":
                attrs["spill_offset"] = node["hbm_offset"]
            elif opcode == "npu.reload":
                attrs["spill_offset"] = sources[0]["hbm_offset"]
            else:
                attrs["hbm_param"] = node["hbm"]
                if node.get("reread"):
                    attrs["reread"] = True
            if opcode in ("npu.dma_load", "npu.reload"):
                attrs["vmem_dst"] = slot(node)
                unit = bundle.dma_loads
            else:
                attrs["vmem_src"] = slot(sources[0])
                unit = bundle.dma_stores
        else:
            unit = bundle.vpu_ops
            attrs["vmem_dst"] = slot(node)
            roles = operand_roles(opcode)
            for role, src in zip(roles, sources, strict=True):
                if src["op"] == "arith.constant":
                    attrs[f"imm_{role}"] = src["value"]
                else:
                    attrs[f"vmem_{role}"] = slot(src)
        op = NPUOp(opcode, attrs)
        unit.append(op)
        result.ops.append(op)
    result.vmem_slots = sorted(slots.values(), key=lambda s: s.offset_bytes)
    return result, trace
