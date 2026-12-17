"""Bridge from elementwise SSA to the native NPU dialect and VLIW emitter."""

from __future__ import annotations

import struct

from minitriton.npu.ir import NPUModule, NPUOp, VLIWBundle, VMEMSlot
from minitriton.npu.mlir import compile_module


class VectorBuilder:
    """Serialize the importer boundary using MLIR generic operation syntax."""

    def __init__(self, block_size: int):
        self.tile = f"tensor<{block_size}xf32>"
        self.lines = []

    def _emit(self, expression):
        result = f"%v{len(self.lines)}"
        self.lines.append(f"  {result} = {expression}")
        return result

    def load(self, name):
        return self._emit(f'"npu.dma_load"() {{hbm = "{name}"}} : () -> {self.tile}')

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

    def finish(self, name, value):
        store = f'  "npu.dma_store"({value}) {{hbm = "{name}"}} : ({self.tile}) -> ()'
        return "\n".join(["func.func @main() {", *self.lines, store, "  return", "}"])


def lower_vector_ir(body, target, block_size, name, params, length, reuse, origin, *, pattern=None):
    """Translate the final, verified SSA schedule into simulator operands."""
    if min(block_size, target.tile_elems, target.vpu_width, target.dma_bytes_per_cycle) <= 0:
        raise ValueError("NPU vector dimensions and bandwidth must be positive")
    plan, trace = compile_module(
        body, dict(block=block_size, width=target.tile_elems, capacity=target.vmem_size_bytes, reuse=reuse),
        (origin, "npu.sram_tiling", "npu.static_sram_alloc", "npu.dma_double_buffer_vliw"), pattern=pattern,
    )
    tiles = plan["tiles"]
    width = block_size // tiles
    bundles = []
    for step in range(tiles + 2):
        phase = "prologue" if step == 0 else "epilogue" if step >= tiles else "steady"
        if tiles == 1 and step == 1:
            phase = "compute"
        bundles.append(VLIWBundle(step_idx=step, phase=phase))

    slots = {}

    def slot(node):
        offset = node["offset"]
        if offset not in slots:
            slots[offset] = VMEMSlot(f"vmem_{offset:04x}", width, offset_bytes=offset)
        return slots[offset].name

    result = NPUModule(
        name, target, block_size, params, length, vliw_bundles=bundles,
        total_vmem_bytes=plan["bytes"], num_subtiles=tiles, double_buffered=tiles > 1,
        mlir_text=trace[-1].ir_text,
    )
    for node in plan["ops"]:
        opcode = node["op"]
        if opcode == "arith.constant":
            continue
        bundle = bundles[node["step"]]
        tile = node["tile_index"]
        attrs = dict(tile_idx=tile, tile_elems=width, slot_idx=tile % 2)
        sources = [plan["ops"][i] for i in node["inputs"]]
        if opcode in ("npu.dma_load", "npu.dma_store"):
            attrs.update(hbm_param=node["hbm"], tile_offset=tile * width)
            if opcode == "npu.dma_load":
                attrs["vmem_dst"] = slot(node)
                unit = bundle.dma_loads
            else:
                attrs["vmem_src"] = slot(sources[0])
                unit = bundle.dma_stores
        else:
            unit = bundle.vpu_ops
            attrs["vmem_dst"] = slot(node)
            roles = ("a", "b", "c") if opcode == "npu.vpu_fma" else ("lhs", "rhs")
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
