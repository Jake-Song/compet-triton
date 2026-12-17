"""Layer 3 (NPU): TTIR -> NPU-IR lowering, SRAM tiling, liveness VMEM reuse, and VLIW DMA double-buffering.

Passes:
  1. `ttir.lower_to_npuir`        : TTIR block ops -> explicit HBM DMA + VPU ops (add/sub/mul/div/max/fma)
  2. `npu.sram_tiling`            : split BLOCK_SIZE into sub-tiles fitting on-chip VMEM
  3. `npu.static_sram_alloc`      : assign static 64B-aligned VMEM offsets with liveness-based intermediate buffer reuse
  4. `npu.dma_double_buffer_vliw` : 3-stage software pipelining into concurrent VLIW bundles + static hazard verification
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from minitriton.ir.ops import Module, Value
from minitriton.ir.types import PointerType, TensorType
from minitriton.npu.ir import NPUModule, NPUOp, NPUTargetConfig, VLIWBundle, VMEMSlot
from minitriton.passes.pass_manager import PassSnapshot

_ARITH_TO_VPU = {
    "arith.addf": "npu.vpu_add",
    "arith.subf": "npu.vpu_sub",
    "arith.mulf": "npu.vpu_mul",
    "arith.divf": "npu.vpu_div",
    "arith.maximumf": "npu.vpu_max",
    "arith.fma": "npu.vpu_fma",
}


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


@dataclass
class _VPUComputeSpec:
    opcode: str
    dst_buf: str
    operands: dict[str, str | float]  # e.g. {"vmem_lhs": "vmem_x", "imm_rhs": 0.0}


@dataclass
class _ElementwiseKernelSpec:
    block_size: int
    hbm_params: list[str]
    length_param: str | None
    load_params: dict[int, tuple[str, str]]  # Value id -> (hbm_param_name, vmem_base_name)
    compute_ops: list[_VPUComputeSpec]
    store_spec: tuple[str, str]  # (hbm_param_name, src_vmem_buf)


def _extract_kernel_spec(ttir: Module) -> _ElementwiseKernelSpec:
    fn = ttir.function
    hbm_params = [p.name.lstrip("%") for p in fn.params if isinstance(p.ty, PointerType)]
    length_param = _find_length_param(ttir)

    block_size: int | None = None
    val_to_buf: dict[int, str] = {}
    load_params: dict[int, tuple[str, str]] = {}
    compute_ops: list[_VPUComputeSpec] = []
    store_spec: tuple[str, str] | None = None

    def resolve_operand(val: Value, role: str) -> tuple[str, str | float]:
        if id(val) in val_to_buf:
            return f"vmem_{role}", val_to_buf[id(val)]
        c = _const_float(val)
        if c is not None:
            return f"imm_{role}", c
        raise ValueError(f"Unsupported NPU VPU operand: {val}")

    for idx, op in enumerate(fn.body.ops):
        if op.opcode == "tt.load" and op.result is not None and isinstance(op.result.ty, TensorType):
            block_size = op.result.ty.numel
            hbm_name = _trace_root_param_name(op.operands[0])
            buf_name = f"vmem_{hbm_name.removesuffix('_ptr')}"
            val_to_buf[id(op.result)] = buf_name
            load_params[id(op.result)] = (hbm_name, buf_name)

        elif op.opcode in _ARITH_TO_VPU and op.result is not None and isinstance(op.result.ty, TensorType):
            block_size = op.result.ty.numel
            dst_buf = f"vmem_tmp{idx}"
            val_to_buf[id(op.result)] = dst_buf
            if op.opcode == "arith.fma":
                k0, v0 = resolve_operand(op.operands[0], "a")
                k1, v1 = resolve_operand(op.operands[1], "b")
                k2, v2 = resolve_operand(op.operands[2], "c")
                compute_ops.append(_VPUComputeSpec("npu.vpu_fma", dst_buf, {k0: v0, k1: v1, k2: v2}))
            else:
                k0, v0 = resolve_operand(op.operands[0], "lhs")
                k1, v1 = resolve_operand(op.operands[1], "rhs")
                compute_ops.append(_VPUComputeSpec(_ARITH_TO_VPU[op.opcode], dst_buf, {k0: v0, k1: v1}))

        elif op.opcode == "tt.store":
            hbm_name = _trace_root_param_name(op.operands[0])
            src_buf = val_to_buf[id(op.operands[1])]
            if compute_ops and compute_ops[-1].dst_buf == src_buf:
                compute_ops[-1].dst_buf = "vmem_out"
                src_buf = "vmem_out"
            store_spec = (hbm_name, src_buf)

    if block_size is None or store_spec is None:
        raise ValueError("Could not extract elementwise block load/compute/store pattern from TTIR")

    return _ElementwiseKernelSpec(
        block_size=block_size,
        hbm_params=hbm_params,
        length_param=length_param,
        load_params=load_params,
        compute_ops=compute_ops,
        store_spec=store_spec,
    )


def _pass_lower_ttir_to_npuir(ttir: Module, target: NPUTargetConfig) -> tuple[NPUModule, _ElementwiseKernelSpec]:
    """Pass 1: Lower hardware-agnostic TTIR block ops into un-tiled NPU DMA + VPU ops."""
    spec = _extract_kernel_spec(ttir)
    ops: list[NPUOp] = []
    seen_bufs: list[str] = []

    for hbm_name, buf_name in spec.load_params.values():
        ops.append(
            NPUOp(
                "npu.dma_load",
                {
                    "hbm_param": hbm_name,
                    "vmem_dst": buf_name,
                    "tile_idx": 0,
                    "tile_offset": 0,
                    "tile_elems": spec.block_size,
                    "slot_idx": 0,
                },
            )
        )
        if buf_name not in seen_bufs:
            seen_bufs.append(buf_name)

    for cspec in spec.compute_ops:
        attrs: dict[str, Any] = {
            "vmem_dst": cspec.dst_buf,
            **cspec.operands,
            "tile_idx": 0,
            "tile_elems": spec.block_size,
            "slot_idx": 0,
        }
        ops.append(NPUOp(cspec.opcode, attrs))
        if cspec.dst_buf not in seen_bufs:
            seen_bufs.append(cspec.dst_buf)

    out_hbm, out_buf = spec.store_spec
    ops.append(
        NPUOp(
            "npu.dma_store",
            {
                "hbm_param": out_hbm,
                "vmem_src": out_buf,
                "tile_idx": 0,
                "tile_offset": 0,
                "tile_elems": spec.block_size,
                "slot_idx": 0,
            },
        )
    )

    slots = [VMEMSlot(name=b, num_elems=spec.block_size) for b in seen_bufs]
    mod = NPUModule(
        kernel_name=ttir.function.name,
        target=target,
        block_size=spec.block_size,
        hbm_params=spec.hbm_params,
        length_param=spec.length_param,
        vmem_slots=slots,
        ops=ops,
        num_subtiles=1,
    )
    return mod, spec


def _pass_sram_tiling(mod: NPUModule, spec: _ElementwiseKernelSpec) -> NPUModule:
    """Pass 2: Split BLOCK_SIZE into sub-tiles sized for VPU SIMD width & on-chip VMEM."""
    tile_elems = min(mod.block_size, mod.target.tile_elems)
    if mod.block_size % tile_elems != 0:
        raise ValueError(f"block_size={mod.block_size} must be divisible by NPU tile_elems={tile_elems}")

    num_subtiles = mod.block_size // tile_elems
    tiled_ops: list[NPUOp] = []

    for t in range(num_subtiles):
        tile_off = t * tile_elems
        for hbm_name, buf_name in spec.load_params.values():
            tiled_ops.append(
                NPUOp(
                    "npu.dma_load",
                    {
                        "hbm_param": hbm_name,
                        "vmem_dst": buf_name,
                        "tile_idx": t,
                        "tile_offset": tile_off,
                        "tile_elems": tile_elems,
                        "slot_idx": 0,
                    },
                )
            )
        for cspec in spec.compute_ops:
            attrs: dict[str, Any] = {
                "vmem_dst": cspec.dst_buf,
                **cspec.operands,
                "tile_idx": t,
                "tile_elems": tile_elems,
                "slot_idx": 0,
            }
            tiled_ops.append(NPUOp(cspec.opcode, attrs))
        out_hbm, out_buf = spec.store_spec
        tiled_ops.append(
            NPUOp(
                "npu.dma_store",
                {
                    "hbm_param": out_hbm,
                    "vmem_src": out_buf,
                    "tile_idx": t,
                    "tile_offset": tile_off,
                    "tile_elems": tile_elems,
                    "slot_idx": 0,
                },
            )
        )

    mod.num_subtiles = num_subtiles
    mod.ops = tiled_ops
    mod.vmem_slots = [VMEMSlot(name=s.name, num_elems=tile_elems) for s in mod.vmem_slots]
    return mod


def _pass_static_sram_alloc(mod: NPUModule, *, reuse_intermediate_buffers: bool = True) -> NPUModule:
    """Pass 3: Statically allocate 64B-aligned ping-pong VMEM offsets with liveness buffer reuse.

    - DMA input/output buffers get 2 ping-pong slots (`_s0`, `_s1`) when `num_subtiles >= 2`
      so `DMA_LD`, `VPU`, and `DMA_ST` run concurrently on disjoint SRAM banks.
    - Pure intermediate VPU buffers (never touched by DMA) are only live during the VPU stage
      of a single bundle; with `reuse_intermediate_buffers=True`, single-use intermediate chains
      alias the tile's output slot in-place (saving 2x per intermediate tensor with zero hazards!).
    """
    double_buf = mod.num_subtiles >= 2
    n_slots = 2 if double_buf else 1
    tile_elems = mod.block_size // mod.num_subtiles

    dma_in_bufs = {op.attrs["vmem_dst"] for op in mod.ops if op.opcode == "npu.dma_load"}
    dma_out_bufs = {op.attrs["vmem_src"] for op in mod.ops if op.opcode == "npu.dma_store"}
    primary_out = next(iter(dma_out_bufs))

    # Identify pure intermediate VPU buffers
    base_names = [s.name for s in mod.vmem_slots]
    intermediate_bufs = [b for b in base_names if b not in dma_in_bufs and b not in dma_out_bufs]

    # Liveness reuse: if an intermediate buffer is produced and consumed sequentially within
    # the VPU chain before writing `primary_out`, alias it in-place onto `primary_out`!
    alias_map: dict[str, str] = {}
    if reuse_intermediate_buffers and intermediate_bufs:
        # Check whether each intermediate buffer is only read by the immediately following VPU op
        # (safe for in-place execution in the same tile's output slot).
        tile0_vpu = [op for op in mod.ops if op.unit == "VPU" and op.attrs["tile_idx"] == 0]
        for ibuf in intermediate_bufs:
            writers = [i for i, op in enumerate(tile0_vpu) if op.attrs.get("vmem_dst") == ibuf]
            readers = [
                i
                for i, op in enumerate(tile0_vpu)
                if any(op.attrs.get(k) == ibuf for k in ("vmem_lhs", "vmem_rhs", "vmem_a", "vmem_b", "vmem_c"))
            ]
            if len(writers) == 1 and readers and max(readers) == writers[0] + 1:
                alias_map[ibuf] = primary_out

    allocated_bases = [b for b in base_names if b not in alias_map]

    new_slots: list[VMEMSlot] = []
    cursor = 0
    align = 64

    for base in allocated_bases:
        # Pure unaliased intermediates only need 1 slot (only 1 tile executes in VPU per bundle)
        slots_for_buf = 1 if (reuse_intermediate_buffers and base in intermediate_bufs) else n_slots
        for slot_idx in range(slots_for_buf):
            slot_name = f"{base}_s{slot_idx}" if slots_for_buf > 1 else base
            aligned_off = ((cursor + align - 1) // align) * align
            slot = VMEMSlot(name=slot_name, num_elems=tile_elems, elem_bytes=4, offset_bytes=aligned_off)
            new_slots.append(slot)
            cursor = aligned_off + slot.size_bytes

    if cursor > mod.target.vmem_size_bytes:
        raise MemoryError(
            f"NPU VMEM overflow: kernel requires {cursor} bytes, "
            f"but target '{mod.target.name}' has only {mod.target.vmem_size_bytes} bytes VMEM"
        )

    slot_names_set = {s.name for s in new_slots}

    def map_buf(name: str, slot_idx: int) -> str:
        resolved = alias_map.get(name, name)
        cand = f"{resolved}_s{slot_idx}" if double_buf else resolved
        if cand in slot_names_set:
            return cand
        return resolved

    for op in mod.ops:
        t = int(op.attrs["tile_idx"])
        slot_idx = t % n_slots
        op.attrs["slot_idx"] = slot_idx
        for key in ("vmem_dst", "vmem_src", "vmem_lhs", "vmem_rhs", "vmem_a", "vmem_b", "vmem_c"):
            if key in op.attrs:
                op.attrs[key] = map_buf(op.attrs[key], slot_idx)

    mod.vmem_slots = new_slots
    mod.total_vmem_bytes = cursor
    mod.double_buffered = double_buf
    return mod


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
            for k in ("vmem_dst", "vmem_lhs", "vmem_rhs", "vmem_a", "vmem_b", "vmem_c"):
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


def _pass_dma_double_buffer_vliw(mod: NPUModule) -> NPUModule:
    """Pass 4: 3-stage software pipelining into static VLIW bundles + static hazard check."""
    n_tiles = mod.num_subtiles

    loads_by_tile: dict[int, list[NPUOp]] = {t: [] for t in range(n_tiles)}
    vpu_by_tile: dict[int, list[NPUOp]] = {t: [] for t in range(n_tiles)}
    stores_by_tile: dict[int, list[NPUOp]] = {t: [] for t in range(n_tiles)}

    for op in mod.ops:
        t = int(op.attrs["tile_idx"])
        if op.opcode == "npu.dma_load":
            loads_by_tile[t].append(op)
        elif op.opcode == "npu.dma_store":
            stores_by_tile[t].append(op)
        else:
            vpu_by_tile[t].append(op)

    bundles: list[VLIWBundle] = []
    if n_tiles == 1:
        bundles.append(VLIWBundle(step_idx=0, phase="prologue", dma_loads=loads_by_tile[0]))
        bundles.append(VLIWBundle(step_idx=1, phase="compute", vpu_ops=vpu_by_tile[0]))
        bundles.append(VLIWBundle(step_idx=2, phase="epilogue", dma_stores=stores_by_tile[0]))
    else:
        total_steps = n_tiles + 2
        for step in range(total_steps):
            if step == 0:
                phase = "prologue"
            elif step >= n_tiles:
                phase = "epilogue"
            else:
                phase = "steady"

            dma_ld = loads_by_tile[step] if step < n_tiles else []
            vpu = vpu_by_tile[step - 1] if 0 <= step - 1 < n_tiles else []
            dma_st = stores_by_tile[step - 2] if 0 <= step - 2 < n_tiles else []
            bundles.append(
                VLIWBundle(
                    step_idx=step,
                    phase=phase,
                    dma_loads=dma_ld,
                    vpu_ops=vpu,
                    dma_stores=dma_st,
                )
            )

    mod.vliw_bundles = bundles
    verify_vliw_hazards(mod)
    return mod


def run_npu_pipeline(
    ttir: Module,
    target: NPUTargetConfig | None = None,
    *,
    reuse_intermediate_buffers: bool = True,
) -> tuple[NPUModule, list[PassSnapshot]]:
    """Run all Layer 3 NPU passes starting directly from hardware-agnostic TTIR."""
    cfg = target or NPUTargetConfig()
    trace: list[PassSnapshot] = []

    mod, spec = _pass_lower_ttir_to_npuir(ttir, cfg)
    trace.append(PassSnapshot("ttir.lower_to_npuir", mod.dump()))

    mod = _pass_sram_tiling(mod, spec)
    trace.append(PassSnapshot("npu.sram_tiling", mod.dump()))

    mod = _pass_static_sram_alloc(mod, reuse_intermediate_buffers=reuse_intermediate_buffers)
    trace.append(PassSnapshot("npu.static_sram_alloc", mod.dump()))

    mod = _pass_dma_double_buffer_vliw(mod)
    trace.append(PassSnapshot("npu.dma_double_buffer_vliw", mod.dump()))

    return mod, trace
