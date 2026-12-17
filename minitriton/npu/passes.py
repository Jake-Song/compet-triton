"""Layer 3 (NPU): TTIR -> NPU-IR lowering, SRAM tiling, static VMEM allocation, and VLIW DMA double-buffering.

Unlike the GPU backend (which lowers TTIR -> TTGIR with `#ttg.blocked` warp/thread layouts),
the NPU backend skips TTGIR completely and runs 4 NPU-specific passes directly on TTIR:
  1. `ttir.lower_to_npuir`          : TTIR block ops -> explicit HBM DMA + VPU ops
  2. `npu.sram_tiling`              : split BLOCK_SIZE into sub-tiles fitting on-chip VMEM
  3. `npu.static_sram_alloc`        : assign static byte offsets in VMEM (ping-pong double buffers)
  4. `npu.dma_double_buffer_vliw`   : 3-stage software pipelining into concurrent VLIW bundles
"""

from __future__ import annotations

from dataclasses import dataclass

from minitriton.ir.ops import Module, Value
from minitriton.ir.types import PointerType, TensorType
from minitriton.npu.ir import NPUModule, NPUOp, NPUTargetConfig, VLIWBundle, VMEMSlot
from minitriton.passes.pass_manager import PassSnapshot

_ARITH_TO_VPU = {
    "arith.addf": "npu.vpu_add",
    "arith.subf": "npu.vpu_sub",
    "arith.mulf": "npu.vpu_mul",
    "arith.divf": "npu.vpu_div",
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


@dataclass
class _ElementwiseKernelSpec:
    block_size: int
    hbm_params: list[str]
    length_param: str | None
    load_params: dict[int, tuple[str, str]]  # Value id -> (hbm_param_name, vmem_base_name)
    compute_ops: list[tuple[str, str, str, str]]  # (vpu_opcode, dst_buf, lhs_buf, rhs_buf)
    store_spec: tuple[str, str]  # (hbm_param_name, src_vmem_buf)


def _extract_kernel_spec(ttir: Module) -> _ElementwiseKernelSpec:
    fn = ttir.function
    hbm_params = [p.name.lstrip("%") for p in fn.params if isinstance(p.ty, PointerType)]
    length_param = _find_length_param(ttir)

    block_size: int | None = None
    val_to_buf: dict[int, str] = {}
    load_params: dict[int, tuple[str, str]] = {}
    compute_ops: list[tuple[str, str, str, str]] = []
    store_spec: tuple[str, str] | None = None

    for idx, op in enumerate(fn.body.ops):
        if op.opcode == "tt.load" and op.result is not None and isinstance(op.result.ty, TensorType):
            block_size = op.result.ty.numel
            hbm_name = _trace_root_param_name(op.operands[0])
            buf_name = f"vmem_{hbm_name.removesuffix('_ptr')}"
            val_to_buf[id(op.result)] = buf_name
            load_params[id(op.result)] = (hbm_name, buf_name)

        elif op.opcode in _ARITH_TO_VPU and op.result is not None and isinstance(op.result.ty, TensorType):
            block_size = op.result.ty.numel
            lhs_buf = val_to_buf[id(op.operands[0])]
            rhs_buf = val_to_buf[id(op.operands[1])]
            dst_buf = f"vmem_tmp{idx}"
            val_to_buf[id(op.result)] = dst_buf
            compute_ops.append((_ARITH_TO_VPU[op.opcode], dst_buf, lhs_buf, rhs_buf))

        elif op.opcode == "tt.store":
            hbm_name = _trace_root_param_name(op.operands[0])
            src_buf = val_to_buf[id(op.operands[1])]
            # Rename final compute output buffer cleanly to `vmem_out`
            if compute_ops and compute_ops[-1][1] == src_buf:
                vpu_op, _, lhs_b, rhs_b = compute_ops[-1]
                compute_ops[-1] = (vpu_op, "vmem_out", lhs_b, rhs_b)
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

    for vpu_opc, dst_b, lhs_b, rhs_b in spec.compute_ops:
        ops.append(
            NPUOp(
                vpu_opc,
                {
                    "vmem_dst": dst_b,
                    "vmem_lhs": lhs_b,
                    "vmem_rhs": rhs_b,
                    "tile_idx": 0,
                    "tile_elems": spec.block_size,
                    "slot_idx": 0,
                },
            )
        )
        if dst_b not in seen_bufs:
            seen_bufs.append(dst_b)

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
        for vpu_opc, dst_b, lhs_b, rhs_b in spec.compute_ops:
            tiled_ops.append(
                NPUOp(
                    vpu_opc,
                    {
                        "vmem_dst": dst_b,
                        "vmem_lhs": lhs_b,
                        "vmem_rhs": rhs_b,
                        "tile_idx": t,
                        "tile_elems": tile_elems,
                        "slot_idx": 0,
                    },
                )
            )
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


def _pass_static_sram_alloc(mod: NPUModule) -> NPUModule:
    """Pass 3: Statically allocate non-overlapping ping-pong VMEM scratchpad addresses.

    When `num_subtiles >= 2`, allocates 2 ping-pong slots (`_s0`, `_s1`) per tensor
    so `DMA_LD`, `VPU`, and `DMA_ST` operate on disjoint SRAM buffers simultaneously
    with zero data hazards.
    """
    double_buf = mod.num_subtiles >= 2
    n_slots = 2 if double_buf else 1
    tile_elems = mod.block_size // mod.num_subtiles

    base_names = [s.name for s in mod.vmem_slots]
    new_slots: list[VMEMSlot] = []
    cursor = 0
    align = 64  # 64-byte SRAM bank / DMA alignment

    for base in base_names:
        for slot_idx in range(n_slots):
            slot_name = f"{base}_s{slot_idx}" if double_buf else base
            aligned_off = ((cursor + align - 1) // align) * align
            slot = VMEMSlot(name=slot_name, num_elems=tile_elems, elem_bytes=4, offset_bytes=aligned_off)
            new_slots.append(slot)
            cursor = aligned_off + slot.size_bytes

    if cursor > mod.target.vmem_size_bytes:
        raise MemoryError(
            f"NPU VMEM overflow: kernel requires {cursor} bytes, "
            f"but target '{mod.target.name}' has only {mod.target.vmem_size_bytes} bytes VMEM"
        )

    # Rewrite op buffer references to ping-pong slot names (`tile_idx % n_slots`)
    for op in mod.ops:
        t = int(op.attrs["tile_idx"])
        slot_idx = t % n_slots
        op.attrs["slot_idx"] = slot_idx
        if double_buf:
            for key in ("vmem_dst", "vmem_src", "vmem_lhs", "vmem_rhs"):
                if key in op.attrs:
                    op.attrs[key] = f"{op.attrs[key]}_s{slot_idx}"

    mod.vmem_slots = new_slots
    mod.total_vmem_bytes = cursor
    mod.double_buffered = double_buf
    return mod


def _pass_dma_double_buffer_vliw(mod: NPUModule) -> NPUModule:
    """Pass 4: 3-stage software pipelining into static VLIW bundles.

    Stage 0 (DMA_LD): load sub-tile `k`   into slot `k % 2`
    Stage 1 (VPU)   : compute  `k - 1`    on slot   `(k - 1) % 2`
    Stage 2 (DMA_ST): store    `k - 2`    from slot `(k - 2) % 2`

    Because `k % 2 != (k - 1) % 2`, `DMA_LD` writes inputs for tile `k` into slot A
    while `VPU` reads inputs & writes outputs for tile `k-1` in slot B and `DMA_ST`
    drains outputs for tile `k-2` from slot A -> zero hazards!
    """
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
    return mod


def run_npu_pipeline(
    ttir: Module,
    target: NPUTargetConfig | None = None,
) -> tuple[NPUModule, list[PassSnapshot]]:
    """Run all Layer 3 NPU passes starting directly from hardware-agnostic TTIR."""
    cfg = target or NPUTargetConfig()
    trace: list[PassSnapshot] = []

    mod, spec = _pass_lower_ttir_to_npuir(ttir, cfg)
    trace.append(PassSnapshot("ttir.lower_to_npuir", mod.dump()))

    mod = _pass_sram_tiling(mod, spec)
    trace.append(PassSnapshot("npu.sram_tiling", mod.dump()))

    mod = _pass_static_sram_alloc(mod)
    trace.append(PassSnapshot("npu.static_sram_alloc", mod.dump()))

    mod = _pass_dma_double_buffer_vliw(mod)
    trace.append(PassSnapshot("npu.dma_double_buffer_vliw", mod.dump()))

    return mod, trace
