"""Layer 3 (NPU): TTIR -> NPU-IR lowering, SRAM tiling, liveness VMEM reuse, and VLIW DMA double-buffering.

Passes:
  1. `ttir.lower_to_npuir`        : TTIR block ops -> explicit HBM DMA + VPU ops (add/sub/mul/div/max/fma)
  2. `npu.sram_tiling`            : split BLOCK_SIZE into sub-tiles fitting on-chip VMEM
  3. `npu.static_sram_alloc`      : assign static 64B-aligned VMEM offsets with liveness-based intermediate buffer reuse
  4. `npu.dma_double_buffer_vliw` : 3-stage software pipelining into concurrent VLIW bundles + static hazard verification
"""

from __future__ import annotations

from dataclasses import replace

from minitriton.ir.elementwise import VPU_OPS
from minitriton.ir.ops import Module, Value
from minitriton.ir.types import PointerType, TensorType
from minitriton.npu.ir import NPUModule, NPUTargetConfig
from minitriton.npu.mlir.vector import VectorBuilder, lower_vector_ir
from minitriton.passes.pass_manager import PassSnapshot

def _trace_root_param_name(v: Value) -> str:
    """Walk `tt.addptr` / `tt.splat` back to the kernel's HBM pointer parameter name."""
    cur = v
    while cur.defining_op is not None:
        op = cur.defining_op
        if op.opcode in ("tt.splat", "tt.addptr"):
            cur = op.operands[0]
        else:
            break
    return cur.name.lstrip("%")


def _find_length_param(module: Module) -> str | None:
    """Find the scalar length bound parameter from `arith.cmpi slt, offsets, splat(n)`."""
    for op in module.function.body.ops:
        if op.opcode == "arith.cmpi":
            rhs = op.operands[1]
            if rhs.defining_op is not None and rhs.defining_op.opcode == "tt.splat":
                rhs = rhs.defining_op.operands[0]
            if rhs.defining_op is None:
                return rhs.name.lstrip("%")
    return None


def _const_float(v: Value) -> float | None:
    if v.defining_op is not None and v.defining_op.opcode == "arith.constant":
        return float(v.defining_op.attrs["value"])
    if v.defining_op is not None and v.defining_op.opcode == "tt.splat":
        return _const_float(v.defining_op.operands[0])
    return None


def verify_vliw_hazards(mod: NPUModule) -> None:
    """Static VLIW verifier: ensure no two concurrent units access overlapping VMEM byte ranges."""
    slots = mod.slot_map()

    def byte_range(slot_name: str) -> tuple[int, int]:
        s = slots[slot_name]
        return (s.offset_bytes, s.offset_bytes + s.size_bytes)

    def overlaps(r1: tuple[int, int], r2: tuple[int, int]) -> bool:
        return r1[0] < r2[1] and r2[0] < r1[1]

    for b in mod.vliw_bundles:
        ld_ranges = [byte_range(op.attrs["vmem_dst"]) for op in b.dma_loads]
        st_ranges = [byte_range(op.attrs["vmem_src"]) for op in b.dma_stores]
        vpu_ranges: list[tuple[int, int]] = []
        for op in b.vpu_ops:
            for k in ("vmem_dst", "vmem_cond", "vmem_lhs", "vmem_rhs", "vmem_a", "vmem_b", "vmem_c"):
                if k in op.attrs:
                    vpu_ranges.append(byte_range(op.attrs[k]))

        # Check all cross-unit pairs: DMA_LD vs VPU, DMA_LD vs DMA_ST, VPU vs DMA_ST
        for a_name, a_list, b_name, b_list in (
            ("DMA_LD", ld_ranges, "VPU", vpu_ranges),
            ("DMA_LD", ld_ranges, "DMA_ST", st_ranges),
            ("VPU", vpu_ranges, "DMA_ST", st_ranges),
        ):
            for r1 in a_list:
                for r2 in b_list:
                    if overlaps(r1, r2):
                        raise RuntimeError(
                            f"VLIW VMEM hazard in Bundle #{b.step_idx}: "
                            f"{a_name} {r1} overlaps {b_name} {r2}"
                        )


def _is_block_invariant(value: Value) -> bool:
    """Return True if every path from value to any tt.load passes through a block reduction."""
    seen: set[int] = set()

    def walk(v: Value) -> bool:
        if id(v) in seen:
            return True
        seen.add(id(v))
        op = v.defining_op
        if op is None:
            return not isinstance(v.ty, TensorType)
        if op.opcode in ("arith.constant", "tt.splat"):
            return True
        if op.opcode.startswith("tt.reduce_"):
            return True
        if op.opcode == "tt.load":
            return False
        if op.opcode in VPU_OPS:
            return all(walk(arg) for arg in op.operands)
        return False

    return walk(value)


def run_npu_pipeline(
    ttir: Module,
    target: NPUTargetConfig | None = None,
    *,
    reuse_intermediate_buffers: bool = True,
) -> tuple[NPUModule, list[PassSnapshot]]:
    """Run all Layer 3 NPU passes starting directly from hardware-agnostic TTIR."""
    cfg = target or NPUTargetConfig()
    fn = ttir.function
    rows = any(isinstance(p.ty, TensorType) for p in fn.params)
    params = [p.name.lstrip("%") for p in fn.params if isinstance(p.ty, (PointerType, TensorType))]
    if rows:
        shapes = {op.result.ty.shape for op in fn.body.ops if op.opcode == "tt.load"
                  and isinstance(op.result.ty, TensorType) and len(op.result.ty.shape) == 2}
        if len(shapes) != 1 or any(op.opcode in ("tt.trans", "tt.addptr") for op in fn.body.ops):
            raise ValueError("Use compile_torch for model graphs or load_tile/store_tile for custom kernels")
        shape = shapes.pop()
        width = shape[1]
        tile = min(cfg.tile_elems, width)
        while tile > 1 and width % tile:
            tile -= 1
        cfg = replace(cfg, tile_elems=tile)
    sizes = {op.result.ty.shape[-1] if rows else op.result.ty.numel for op in fn.body.ops
             if op.opcode == "tt.load" and op.result and isinstance(op.result.ty, TensorType)}
    if len(sizes) != 1:
        raise ValueError("Expected a single static vector width")
    block = sizes.pop()
    builder = VectorBuilder(block)
    values = {}
    output = None
    scalar = False

    def resolve(value):
        if id(value) in values:
            return values[id(value)]
        constant = _const_float(value)
        if constant is None:
            raise ValueError(f"Unsupported VPU operand {value}")
        return constant

    for op in fn.body.ops:
        if op.opcode == "tt.load":
            other = _const_float(op.operands[2]) if len(op.operands) >= 3 else None
            if rows and (len(op.operands) != 1 or op.result.ty.shape not in (shape, (width,))):
                raise ValueError("Expected an unmasked matrix or column bias load")
            repeat = rows and op.result.ty.shape == (width,)
            values[id(op.result)] = builder.load(_trace_root_param_name(op.operands[0]), other=other, repeat=repeat)
        elif rows and op.opcode == "tt.broadcast":
            values[id(op.result)] = resolve(op.operands[0])
        elif op.opcode in VPU_OPS and op.result and isinstance(op.result.ty, TensorType):
            values[id(op.result)] = builder.compute(VPU_OPS[op.opcode], map(resolve, op.operands))
        elif op.opcode == "tt.store":
            if output is not None:
                raise ValueError("Expected a single vector store. Use store_tile for multiple kernel outputs")
            ptr, val = op.operands[:2]
            if rows:
                scalar = ptr.ty.shape in ((shape[0],), (shape[0], 1)) and _is_block_invariant(val)
                if len(op.operands) != 2 or (not scalar and (ptr.ty.shape != shape or val.ty.shape != shape)):
                    raise ValueError("Expected an unmasked matrix store or one reduced value per row")
            else:
                scalar = isinstance(ptr.ty, PointerType) and isinstance(val.ty, TensorType)
            if scalar and not rows:
                if not _is_block_invariant(val):
                    raise ValueError("Scalar store requires a block reduction")
                addr = ptr.defining_op
                if addr:
                    pid = addr.operands[1].defining_op
                    if (addr.opcode != "tt.addptr" or addr.operands[0].defining_op or not pid
                            or pid.opcode != "tt.get_program_id" or pid.attrs["axis"] != "x"):
                        raise ValueError("Reduction output must use out + program_id(0)")
            output = (_trace_root_param_name(ptr), resolve(val))
    if output is None:
        raise ValueError("Expected a vector store")
    mod, trace = lower_vector_ir(
        builder.finish(*output, scalar=scalar), cfg, block, fn.name, params, _find_length_param(ttir),
        reuse_intermediate_buffers, "ttir.lower_to_npuir",
    )
    verify_vliw_hazards(mod)
    return mod, trace
