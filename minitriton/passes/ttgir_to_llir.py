"""Layer 4: TTGIR -> Thread-level LLVM/NVVM IR (`LLIR`) lowering.

Analogous to `CUDABackend.make_llir` in Triton:
Lowers block-level tensor operations (`tensor<BLOCK_SIZE x T, #blocked>`) into
per-thread scalar and short-vector (`<4 x float>`) LLVM/NVVM instructions:
- `tt.get_program_id x` -> `nvvm.ctaid.x`
- `#ttg.blocked` index distribution -> `nvvm.tid.x` + chunk offsets
- `tt.load` / `tt.store` -> predicated scalar or vectorized `masked_load` / `masked_store`
- `arith.*` -> per-element scalar LLVM arithmetic instructions
"""

from __future__ import annotations

from dataclasses import dataclass

from minitriton.ir.llir import LLFunction, LLValue
from minitriton.ir.ops import Module, Value
from minitriton.ir.types import (
    BlockedLayout,
    IRType,
    PointerType,
    ScalarType,
    TensorType,
)


def _scalar_to_llvm_ty(ty: IRType) -> str:
    if isinstance(ty, PointerType):
        return "ptr addrspace(1)"
    if isinstance(ty, ScalarType):
        return {
            "i1": "i1",
            "i32": "i32",
            "i64": "i64",
            "f16": "half",
            "f32": "float",
            "f64": "double",
            "void": "void",
        }[ty.name]
    raise TypeError(f"Expected scalar/pointer type, got {ty}")


@dataclass
class _TensorLowering:
    """Per-thread values representing a 1D `#blocked` tensor.

    `chunks` has shape `[num_tiles][size_per_thread]`, where each inner list holds the
    contiguous elements processed by this thread in one vector tile.
    For tensor-of-pointers, `chunk_ptrs` holds one base pointer per tile (lane 0).
    """

    layout: BlockedLayout
    block_size: int
    chunks: list[list[LLValue]]
    chunk_ptrs: list[LLValue] | None = None


def lower_ttgir_to_llir(module: Module) -> LLFunction:
    """Layer 4 entry point: convert TTGIR Module into thread-level LLIR Function."""
    fn = module.function
    num_warps = int(module.attrs.get("ttg.num-warps", 4))
    tpw = int(module.attrs.get("ttg.threads-per-warp", 32))
    num_threads = num_warps * tpw

    llfn = LLFunction(name=fn.name, num_threads=num_threads)

    # Map TTGIR Value -> either scalar LLValue or _TensorLowering
    vmap: dict[int, LLValue | _TensorLowering] = {}

    for p in fn.params:
        ll_p = LLValue(name=p.name, ty=_scalar_to_llvm_ty(p.ty))
        llfn.params.append(ll_p)
        vmap[id(p)] = ll_p

    # Lazily cached hardware thread id (`nvvm.tid.x`)
    tid_val: LLValue | None = None

    def get_tid() -> LLValue:
        nonlocal tid_val
        if tid_val is None:
            tid_val = llfn.emit("nvvm.tid.x", [], "i32", hint="tid")
            assert tid_val is not None
        return tid_val

    def emit_const_i32(v: int) -> LLValue:
        res = llfn.emit("const", [], "i32", attrs={"value": int(v)}, hint="c")
        assert res is not None
        return res

    def emit_const_scalar(v: int | float, ty: ScalarType) -> LLValue:
        res = llfn.emit("const", [], _scalar_to_llvm_ty(ty), attrs={"value": v}, hint="c")
        assert res is not None
        return res

    def tile_geometry(ty: TensorType) -> tuple[BlockedLayout, int, int, int]:
        assert ty.layout is not None, f"TTGIR tensor missing layout: {ty.mlir_str()}"
        layout = ty.layout
        vec = layout.size_per_thread[0]
        tile_elems = layout.elements_per_cta_tile
        block_size = ty.numel
        n_tiles = max(1, block_size // tile_elems)
        return layout, vec, tile_elems, n_tiles

    for op in fn.body.ops:
        opc = op.opcode

        if opc == "tt.get_program_id":
            assert op.result is not None
            axis = op.attrs.get("axis", "x")
            if axis != "x":
                raise NotImplementedError(f"Only axis='x' supported currently, got {axis}")
            res = llfn.emit("nvvm.ctaid.x", [], "i32", hint="ctaid")
            assert res is not None
            vmap[id(op.result)] = res

        elif opc == "arith.constant":
            assert op.result is not None
            val = op.attrs["value"]
            if isinstance(op.result.ty, TensorType):
                layout, vec, _, n_tiles = tile_geometry(op.result.ty)
                assert isinstance(op.result.ty.elem_type, ScalarType)
                c = emit_const_scalar(val, op.result.ty.elem_type)
                vmap[id(op.result)] = _TensorLowering(
                    layout=layout,
                    block_size=op.result.ty.numel,
                    chunks=[[c for _ in range(vec)] for _ in range(n_tiles)],
                )
            else:
                assert isinstance(op.result.ty, ScalarType)
                vmap[id(op.result)] = emit_const_scalar(val, op.result.ty)

        elif opc == "tt.make_range":
            assert op.result is not None and isinstance(op.result.ty, TensorType)
            layout, vec, tile_elems, n_tiles = tile_geometry(op.result.ty)
            start = int(op.attrs["start"])
            tid = get_tid()

            # Thread's base index within the first tile: `tid * vec`
            if vec == 1:
                tid_scaled = tid
            else:
                c_vec = emit_const_i32(vec)
                tid_scaled = llfn.emit("mul", [tid, c_vec], "i32", hint="toff")
                assert tid_scaled is not None

            chunks: list[list[LLValue]] = []
            for t in range(n_tiles):
                tile_offset = start + t * tile_elems
                if tile_offset == 0:
                    base = tid_scaled
                else:
                    c_off = emit_const_i32(tile_offset)
                    base = llfn.emit("add", [tid_scaled, c_off], "i32", hint="rbase")
                    assert base is not None

                lanes: list[LLValue] = [base]
                for lane in range(1, vec):
                    c_lane = emit_const_i32(lane)
                    lv = llfn.emit("add", [base, c_lane], "i32", hint="rlane")
                    assert lv is not None
                    lanes.append(lv)
                chunks.append(lanes)

            vmap[id(op.result)] = _TensorLowering(
                layout=layout,
                block_size=op.result.ty.numel,
                chunks=chunks,
            )

        elif opc == "tt.splat":
            assert op.result is not None and isinstance(op.result.ty, TensorType)
            layout, vec, _, n_tiles = tile_geometry(op.result.ty)
            src = vmap[id(op.operands[0])]
            assert isinstance(src, LLValue)
            if isinstance(op.result.ty.elem_type, PointerType):
                vmap[id(op.result)] = _TensorLowering(
                    layout=layout,
                    block_size=op.result.ty.numel,
                    chunks=[[src for _ in range(vec)] for _ in range(n_tiles)],
                    chunk_ptrs=[src for _ in range(n_tiles)],
                )
            else:
                vmap[id(op.result)] = _TensorLowering(
                    layout=layout,
                    block_size=op.result.ty.numel,
                    chunks=[[src for _ in range(vec)] for _ in range(n_tiles)],
                )

        elif opc == "tt.addptr":
            assert op.result is not None
            ptr_in = vmap[id(op.operands[0])]
            off_in = vmap[id(op.operands[1])]

            if isinstance(op.result.ty, PointerType):
                assert isinstance(ptr_in, LLValue) and isinstance(off_in, LLValue)
                off64 = llfn.emit("sext", [off_in], "i64", hint="idx")
                assert off64 is not None
                gep = llfn.emit(
                    "gep",
                    [ptr_in, off64],
                    "ptr addrspace(1)",
                    attrs={"elem_ty": _scalar_to_llvm_ty(op.result.ty.elem_type)},
                    hint="ptr",
                )
                assert gep is not None
                vmap[id(op.result)] = gep
            else:
                assert isinstance(op.result.ty, TensorType)
                assert isinstance(op.result.ty.elem_type, PointerType)
                assert isinstance(ptr_in, _TensorLowering) and isinstance(off_in, _TensorLowering)
                assert ptr_in.chunk_ptrs is not None
                elem_llvm_ty = _scalar_to_llvm_ty(op.result.ty.elem_type.elem_type)
                new_chunk_ptrs: list[LLValue] = []
                for base_p, off_lanes in zip(ptr_in.chunk_ptrs, off_in.chunks):
                    off64 = llfn.emit("sext", [off_lanes[0]], "i64", hint="idx")
                    assert off64 is not None
                    gep = llfn.emit(
                        "gep",
                        [base_p, off64],
                        "ptr addrspace(1)",
                        attrs={"elem_ty": elem_llvm_ty},
                        hint="ptr",
                    )
                    assert gep is not None
                    new_chunk_ptrs.append(gep)
                vmap[id(op.result)] = _TensorLowering(
                    layout=ptr_in.layout,
                    block_size=ptr_in.block_size,
                    chunks=[[p] for p in new_chunk_ptrs],
                    chunk_ptrs=new_chunk_ptrs,
                )

        elif opc in (
            "arith.addi",
            "arith.subi",
            "arith.muli",
            "arith.shli",
            "arith.addf",
            "arith.subf",
            "arith.mulf",
            "arith.divf",
            "arith.maximumf",
        ):
            assert op.result is not None
            ll_op = {
                "arith.addi": "add",
                "arith.subi": "sub",
                "arith.muli": "mul",
                "arith.shli": "shl",
                "arith.addf": "fadd",
                "arith.subf": "fsub",
                "arith.mulf": "fmul",
                "arith.divf": "fdiv",
                "arith.maximumf": "fmax",
            }[opc]
            lhs = vmap[id(op.operands[0])]
            rhs = vmap[id(op.operands[1])]
            if isinstance(op.result.ty, TensorType):
                assert isinstance(lhs, _TensorLowering) and isinstance(rhs, _TensorLowering)
                elem_ll_ty = _scalar_to_llvm_ty(op.result.ty.elem_type)
                out_chunks: list[list[LLValue]] = []
                for l_lanes, r_lanes in zip(lhs.chunks, rhs.chunks):
                    out_lanes: list[LLValue] = []
                    for lv, rv in zip(l_lanes, r_lanes):
                        res = llfn.emit(ll_op, [lv, rv], elem_ll_ty, hint="v")
                        assert res is not None
                        out_lanes.append(res)
                    out_chunks.append(out_lanes)
                vmap[id(op.result)] = _TensorLowering(
                    layout=lhs.layout,
                    block_size=lhs.block_size,
                    chunks=out_chunks,
                )
            else:
                assert isinstance(lhs, LLValue) and isinstance(rhs, LLValue)
                res = llfn.emit(ll_op, [lhs, rhs], _scalar_to_llvm_ty(op.result.ty), hint="s")
                assert res is not None
                vmap[id(op.result)] = res

        elif opc == "arith.fma":
            assert op.result is not None
            a = vmap[id(op.operands[0])]
            b = vmap[id(op.operands[1])]
            c = vmap[id(op.operands[2])]
            if isinstance(op.result.ty, TensorType):
                assert (
                    isinstance(a, _TensorLowering)
                    and isinstance(b, _TensorLowering)
                    and isinstance(c, _TensorLowering)
                )
                elem_ll_ty = _scalar_to_llvm_ty(op.result.ty.elem_type)
                out_chunks = []
                for a_lanes, b_lanes, c_lanes in zip(a.chunks, b.chunks, c.chunks):
                    out_lanes = []
                    for av, bv, cv in zip(a_lanes, b_lanes, c_lanes):
                        res = llfn.emit("fma", [av, bv, cv], elem_ll_ty, hint="fma")
                        assert res is not None
                        out_lanes.append(res)
                    out_chunks.append(out_lanes)
                vmap[id(op.result)] = _TensorLowering(
                    layout=a.layout,
                    block_size=a.block_size,
                    chunks=out_chunks,
                )
            else:
                assert isinstance(a, LLValue) and isinstance(b, LLValue) and isinstance(c, LLValue)
                res = llfn.emit("fma", [a, b, c], _scalar_to_llvm_ty(op.result.ty), hint="fma")
                assert res is not None
                vmap[id(op.result)] = res

        elif opc == "arith.cmpi":
            assert op.result is not None
            pred = op.attrs["predicate"]
            lhs = vmap[id(op.operands[0])]
            rhs = vmap[id(op.operands[1])]
            if isinstance(op.result.ty, TensorType):
                assert isinstance(lhs, _TensorLowering) and isinstance(rhs, _TensorLowering)
                # When BLOCK_SIZE < num_threads, guard inactive threads (`tid < BLOCK_SIZE`)
                block_guard: LLValue | None = None
                if op.result.ty.numel < num_threads:
                    c_bs = emit_const_i32(op.result.ty.numel)
                    block_guard = llfn.emit("icmp", [get_tid(), c_bs], "i1", attrs={"predicate": "slt"}, hint="inblk")

                out_chunks = []
                for l_lanes, r_lanes in zip(lhs.chunks, rhs.chunks):
                    # CoalescePass guarantees lane 0 predicate is uniform across the vector chunk
                    p0 = llfn.emit("icmp", [l_lanes[0], r_lanes[0]], "i1", attrs={"predicate": pred}, hint="pred")
                    assert p0 is not None
                    if block_guard is not None:
                        p0 = llfn.emit("and", [p0, block_guard], "i1", hint="pred")
                        assert p0 is not None
                    out_chunks.append([p0 for _ in range(len(l_lanes))])
                vmap[id(op.result)] = _TensorLowering(
                    layout=lhs.layout,
                    block_size=lhs.block_size,
                    chunks=out_chunks,
                )
            else:
                assert isinstance(lhs, LLValue) and isinstance(rhs, LLValue)
                res = llfn.emit("icmp", [lhs, rhs], "i1", attrs={"predicate": pred}, hint="pred")
                assert res is not None
                vmap[id(op.result)] = res

        elif opc == "tt.load":
            assert op.result is not None and isinstance(op.result.ty, TensorType)
            assert isinstance(op.result.ty.elem_type, ScalarType)
            ptr_t = vmap[id(op.operands[0])]
            assert isinstance(ptr_t, _TensorLowering) and ptr_t.chunk_ptrs is not None
            mask_t = vmap[id(op.operands[1])] if len(op.operands) >= 2 else None

            vec = ptr_t.layout.size_per_thread[0]
            elem_ll_ty = _scalar_to_llvm_ty(op.result.ty.elem_type)
            elem_bytes = op.result.ty.elem_type.bytewidth
            align = elem_bytes * vec
            load_ty = elem_ll_ty if vec == 1 else f"<{vec} x {elem_ll_ty}>"

            default_val = 0.0
            if len(op.operands) >= 3 and op.operands[2].defining_op is not None:
                if op.operands[2].defining_op.opcode == "arith.constant":
                    default_val = float(op.operands[2].defining_op.attrs["value"])

            out_chunks = []
            for t_idx, ptr_v in enumerate(ptr_t.chunk_ptrs):
                load_ops = [ptr_v]
                if isinstance(mask_t, _TensorLowering):
                    load_ops.append(mask_t.chunks[t_idx][0])
                loaded = llfn.emit(
                    "masked_load",
                    load_ops,
                    load_ty,
                    attrs={"default": default_val, "align": align, "vec_width": vec},
                    hint="ld",
                )
                assert loaded is not None
                if vec == 1:
                    out_chunks.append([loaded])
                else:
                    lanes = []
                    for lane in range(vec):
                        ev = llfn.emit("extractelement", [loaded], elem_ll_ty, attrs={"lane": lane}, hint="el")
                        assert ev is not None
                        lanes.append(ev)
                    out_chunks.append(lanes)

            vmap[id(op.result)] = _TensorLowering(
                layout=ptr_t.layout,
                block_size=ptr_t.block_size,
                chunks=out_chunks,
            )

        elif opc == "tt.store":
            ptr_t = vmap[id(op.operands[0])]
            val_t = vmap[id(op.operands[1])]
            mask_t = vmap[id(op.operands[2])] if len(op.operands) >= 3 else None
            assert isinstance(ptr_t, _TensorLowering) and ptr_t.chunk_ptrs is not None
            assert isinstance(val_t, _TensorLowering)
            assert isinstance(op.operands[1].ty, TensorType)
            assert isinstance(op.operands[1].ty.elem_type, ScalarType)

            vec = ptr_t.layout.size_per_thread[0]
            elem_ll_ty = _scalar_to_llvm_ty(op.operands[1].ty.elem_type)
            elem_bytes = op.operands[1].ty.elem_type.bytewidth
            align = elem_bytes * vec

            for t_idx, (ptr_v, val_lanes) in enumerate(zip(ptr_t.chunk_ptrs, val_t.chunks)):
                if vec == 1:
                    store_val = val_lanes[0]
                else:
                    vec_ty = f"<{vec} x {elem_ll_ty}>"
                    pack = llfn.emit("undef", [], vec_ty, hint="vec")
                    assert pack is not None
                    for lane, lane_v in enumerate(val_lanes):
                        pack = llfn.emit("insertelement", [pack, lane_v], vec_ty, attrs={"lane": lane}, hint="vec")
                        assert pack is not None
                    store_val = pack

                store_ops = [ptr_v, store_val]
                if isinstance(mask_t, _TensorLowering):
                    store_ops.append(mask_t.chunks[t_idx][0])
                llfn.emit(
                    "masked_store",
                    store_ops,
                    None,
                    attrs={"align": align, "vec_width": vec},
                )

        elif opc == "tt.return":
            llfn.emit("ret", [], None)

        else:
            raise NotImplementedError(f"Unsupported TTGIR op in LLIR lowering: {opc}")

    return llfn
