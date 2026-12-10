"""Direct CompetIR -> PTX 8.0 (sm_75) lowering for Stage 1 (elementwise, reduction, loops)."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any

from ctriton.codegen.ptx_builder import PTXBuilder, PTXParam
from ctriton.ir.layouts import BlockedLayout
from ctriton.ir.ops import Block, Function, Op, Value
from ctriton.ir.types import (
    F16,
    F32,
    F64,
    I1,
    I8,
    I16,
    I32,
    I64,
    IRType,
    PointerType,
    ScalarType,
    TensorType,
)
from ctriton.target.sm75 import SM75, SM75Target


def _ptx_f32_hex(val: float) -> str:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"0f{bits:08x}"


def _ptx_f64_hex(val: float) -> str:
    bits = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
    return f"0d{bits:016x}"


def _ptx_f16_hex(val: float) -> str:
    bits = struct.unpack("<H", struct.pack("<e", float(val)))[0]
    return f"0x{bits:04x}"


def _param_ptx_type(ty: IRType) -> str:
    if isinstance(ty, PointerType):
        return "u64"
    if isinstance(ty, ScalarType):
        if ty == I1:
            return "u8"
        if ty == F16:
            return "b16"
        return ty.ptx_type
    raise TypeError(f"Unsupported kernel param type: {ty}")


def _reg_class(ty: IRType) -> str:
    if isinstance(ty, PointerType):
        return "b64"
    if isinstance(ty, ScalarType):
        return ty.ptx_reg_type
    if isinstance(ty, TensorType):
        return _reg_class(ty.elem_type)
    raise TypeError(f"Cannot get PTX reg class for {ty}")


def _ptx_mem_type(ty: ScalarType) -> str:
    """PTX ld/st element type (PTX requires .b16 for f16/bf16 scalar loads/stores)."""
    if ty in (F16, I16):
        return "b16"
    if ty == I8:
        return "b8"
    return ty.ptx_type


def _scalar_of(ty: IRType) -> ScalarType:
    if isinstance(ty, ScalarType):
        return ty
    if isinstance(ty, TensorType):
        assert isinstance(ty.elem_type, ScalarType)
        return ty.elem_type
    raise TypeError(f"Expected scalar or scalar-tensor type, got {ty}")


@dataclass
class LoweredPTX:
    ptx: str
    kernel_name: str
    param_types: list[str]
    block_dim: tuple[int, int, int]
    shared_mem_bytes: int


class PTXLowerer:
    """Lowers an optimized CompetIR Function (1D/Blocked + loops + reductions) directly to sm_75 PTX."""

    def __init__(self, fn: Function, target: SM75Target = SM75) -> None:
        self.fn = fn
        self.target = target
        self.num_warps = int(fn.attrs.get("num_warps", 4))
        self.num_threads = self.num_warps * target.warp_size
        self.block_size = int(fn.attrs.get("block_size", self.num_threads))
        self.vec_width = int(fn.attrs.get("vec_width", 1))
        self.maxnreg = fn.attrs.get("maxnreg")

        # Count reductions to assign race-free disjoint static smem slots
        self._reduce_count = sum(1 for op in fn.walk_ops() if op.opcode == "tt.reduce")
        self._reduce_idx = 0
        self._in_loop_depth = 0
        smem_per_reduce = ((self.num_warps * 4 + 15) // 16) * 16 if self.num_warps > 1 else 0
        self.static_smem = smem_per_reduce * max(1, self._reduce_count) if self._reduce_count > 0 else 0

        params = [
            PTXParam(name=f"p_{i}", ptx_type=_param_ptx_type(p.type))
            for i, p in enumerate(fn.params)
        ]
        self.ptx = PTXBuilder(
            kernel_name=fn.name,
            params=params,
            ptx_version=target.ptx_version,
            arch=target.arch,
            reqntid=(self.num_threads, 1, 1),
            maxnreg=self.maxnreg,
            static_smem_bytes=self.static_smem,
        )

        # Value -> either scalar register name (str) or list[str] of per-thread element registers
        self.val_map: dict[Value, str | list[str]] = {}
        # Cache pointer tensor vector info: Value -> (base_ptr_reg, offset_val, elem_bytes)
        self.ptr_origin: dict[Value, tuple[str, Value, int]] = {}
        # Special thread registers
        self.r_tid = self.ptx.new_reg("b32")
        self.r_lane = self.ptx.new_reg("b32")
        self.r_warp = self.ptx.new_reg("b32")
        self.p_lane0 = self.ptx.new_reg("pred")
        self._tid_initialized = False

    def lower(self) -> LoweredPTX:
        b = self.ptx
        # Load kernel parameters
        for i, p in enumerate(self.fn.params):
            rc = _reg_class(p.type)
            reg = b.new_reg(rc)
            ptype = _param_ptx_type(p.type)
            if p.type == I1:
                tmp = b.new_reg("b16")
                b.emit(f"ld.param.u8 {tmp}, [p_{i}];")
                b.emit(f"setp.ne.u16 {reg}, {tmp}, 0;")
            else:
                b.emit(f"ld.param.{ptype} {reg}, [p_{i}];")
            self.val_map[p] = reg

        # Initialize %tid.x (and lane/warp IDs if reductions exist)
        b.emit(f"mov.u32 {self.r_tid}, %tid.x;")
        if self._reduce_count > 0:
            b.emit(f"and.b32 {self.r_lane}, {self.r_tid}, 31;")
            b.emit(f"shr.u32 {self.r_warp}, {self.r_tid}, 5;")
            b.emit(f"setp.eq.u32 {self.p_lane0}, {self.r_lane}, 0;")

        self._lower_block(self.fn.body)

        param_types: list[str] = []
        for p in self.fn.params:
            if isinstance(p.type, PointerType):
                param_types.append("ptr")
            elif isinstance(p.type, ScalarType):
                param_types.append(p.type.ptx_type)
            else:
                raise TypeError(f"Unsupported param type {p.type}")

        return LoweredPTX(
            ptx=b.build(),
            kernel_name=self.fn.name,
            param_types=param_types,
            block_dim=(self.num_threads, 1, 1),
            shared_mem_bytes=0,  # static smem is already declared inside PTX
        )

    def _tensor_ept_and_vec(self, ty: TensorType) -> tuple[int, int]:
        n = ty.numel
        ept = max(1, n // self.num_threads) if n >= self.num_threads else 1
        if isinstance(ty.layout, BlockedLayout):
            vw = min(ty.layout.vec_width, ept)
        else:
            vw = min(self.vec_width, ept)
        vw = 1 << (vw.bit_length() - 1) if vw >= 1 else 1
        return ept, vw

    def _get_elem_regs(self, val: Value, target_ept: int | None = None) -> list[str]:
        mapped = self.val_map[val]
        if isinstance(mapped, list):
            return mapped
        n = target_ept if target_ept is not None else 1
        return [mapped] * n

    def _lower_block(self, block: Block) -> None:
        for op in block.ops:
            self._lower_op(op)

    def _lower_op(self, op: Op) -> None:
        code = op.opcode
        if code in ("tt.return", "scf.yield", "tt.reduce.return", "ub.poison"):
            if code == "ub.poison" and op.results:
                self._emit_const(op.result, 0)
            return

        if code == "arith.constant":
            self._emit_const(op.result, op.attrs["value"])
            return

        if code == "tt.get_program_id":
            axis = ["x", "y", "z"][int(op.attrs["axis"])]
            r = self.ptx.new_reg("b32")
            self.ptx.emit(f"mov.u32 {r}, %ctaid.{axis};")
            self.val_map[op.result] = r
            return

        if code == "tt.get_num_programs":
            axis = ["x", "y", "z"][int(op.attrs["axis"])]
            r = self.ptx.new_reg("b32")
            self.ptx.emit(f"mov.u32 {r}, %nctaid.{axis};")
            self.val_map[op.result] = r
            return

        if code == "tt.make_range":
            self._lower_make_range(op)
            return

        if code == "tt.splat":
            src = self.val_map[op.operands[0]]
            assert isinstance(src, str)
            ty = op.result.type
            assert isinstance(ty, TensorType)
            ept, _ = self._tensor_ept_and_vec(ty)
            # Zero-cost broadcast: share the same scalar register across all elements!
            self.val_map[op.result] = [src] * ept
            return

        if code == "tt.expand_dims" or code == "tt.broadcast" or code == "tt.reshape":
            src = self.val_map[op.operands[0]]
            ty = op.result.type
            if isinstance(ty, TensorType):
                ept, _ = self._tensor_ept_and_vec(ty)
                if isinstance(src, str):
                    self.val_map[op.result] = [src] * ept
                elif len(src) == ept:
                    self.val_map[op.result] = list(src)
                elif len(src) == 1:
                    self.val_map[op.result] = [src[0]] * ept
                else:
                    raise NotImplementedError(f"Unsupported shape change {op.operands[0].type} -> {ty}")
            else:
                self.val_map[op.result] = src
            return

        if code == "tt.addptr":
            self._lower_addptr(op)
            return

        if code == "tt.load":
            self._lower_load(op)
            return

        if code == "tt.store":
            self._lower_store(op)
            return

        if code == "tt.reduce":
            self._lower_reduce(op)
            return

        if code == "scf.for":
            self._lower_scf_for(op)
            return

        if code == "scf.if":
            self._lower_scf_if(op)
            return

        # Elementwise unary / binary / ternary ops
        self._lower_elementwise(op)

    def _emit_const(self, val: Value, cval: Any) -> None:
        ty = val.type
        scalar_ty = _scalar_of(ty) if isinstance(ty, (ScalarType, TensorType)) else I32
        reg = self._materialize_scalar_const(scalar_ty, cval)
        if isinstance(ty, TensorType):
            ept, _ = self._tensor_ept_and_vec(ty)
            # Share single constant register across all lanes!
            self.val_map[val] = [reg] * ept
        else:
            self.val_map[val] = reg

    def _materialize_scalar_const(self, ty: ScalarType, cval: Any) -> str:
        b = self.ptx
        if ty == I1:
            p = b.new_reg("pred")
            b.emit(f"setp.ne.u32 {p}, {1 if cval else 0}, 0;")
            return p
        if ty == F32:
            r = b.new_reg("f32")
            b.emit(f"mov.f32 {r}, {_ptx_f32_hex(float(cval))};")
            return r
        if ty == F64:
            r = b.new_reg("f64")
            b.emit(f"mov.f64 {r}, {_ptx_f64_hex(float(cval))};")
            return r
        if ty == F16:
            r = b.new_reg("b16")
            b.emit(f"mov.b16 {r}, {_ptx_f16_hex(float(cval))};")
            return r
        if ty == I64:
            r = b.new_reg("b64")
            b.emit(f"mov.s64 {r}, {int(cval)};")
            return r
        if ty in (I32, I16, I8):
            rc = ty.ptx_reg_type
            r = b.new_reg(rc)
            b.emit(f"mov.{ty.ptx_type} {r}, {int(cval)};")
            return r
        raise TypeError(f"Unsupported constant scalar type {ty}")

    def _lower_make_range(self, op: Op) -> None:
        b = self.ptx
        ty = op.result.type
        assert isinstance(ty, TensorType)
        start = int(op.attrs["start"])
        ept, vw = self._tensor_ept_and_vec(ty)
        num_groups = ept // vw
        stride_group = self.num_threads * vw

        # Coalesced blocked index mapping:
        #   elem(g, v) = start + (g * num_threads + tid) * vw + v
        # Adjacent threads own adjacent `vw`-element chunks -> 100% coalesced 128-bit accesses!
        r_tid_scaled = self.r_tid
        if vw > 1:
            r_tid_scaled = b.new_reg("b32")
            shift = vw.bit_length() - 1
            b.emit(f"shl.b32 {r_tid_scaled}, {self.r_tid}, {shift};")

        regs: list[str] = []
        for g in range(num_groups):
            g_off = start + g * stride_group
            if g_off == 0:
                r_base = r_tid_scaled
            else:
                r_base = b.new_reg("b32")
                b.emit(f"add.s32 {r_base}, {r_tid_scaled}, {g_off};")
            regs.append(r_base)
            for v in range(1, vw):
                rv = b.new_reg("b32")
                b.emit(f"add.s32 {rv}, {r_base}, {v};")
                regs.append(rv)

        self.val_map[op.result] = regs

    def _lower_addptr(self, op: Op) -> None:
        b = self.ptx
        ptr_val, off_val = op.operands[0], op.operands[1]
        res_ty = op.result.type

        # Scalar pointer arithmetic
        if isinstance(res_ty, PointerType):
            elem_bytes = res_ty.elem_type.bytewidth
            p_reg = self.val_map[ptr_val]
            o_reg = self.val_map[off_val]
            assert isinstance(p_reg, str) and isinstance(o_reg, str)
            off_ty = off_val.type
            dst = b.new_reg("b64")
            if off_ty == I32:
                byte_off = b.new_reg("b64")
                b.emit(f"mul.wide.s32 {byte_off}, {o_reg}, {elem_bytes};")
                b.emit(f"add.s64 {dst}, {p_reg}, {byte_off};")
            else:
                byte_off = b.new_reg("b64")
                b.emit(f"mul.lo.s64 {byte_off}, {o_reg}, {elem_bytes};")
                b.emit(f"add.s64 {dst}, {p_reg}, {byte_off};")
            self.val_map[op.result] = dst
            return

        # Tensor pointer arithmetic
        assert isinstance(res_ty, TensorType) and isinstance(res_ty.elem_type, PointerType)
        elem_bytes = res_ty.elem_type.elem_type.bytewidth
        ept, vw = self._tensor_ept_and_vec(res_ty)
        p_regs = self._get_elem_regs(ptr_val, ept)
        o_regs = self._get_elem_regs(off_val, ept)
        off_scalar_ty = _scalar_of(off_val.type)

        # Optimization: if pointer is contiguous across vector groups of size `vw`,
        # compute ONLY ONE 64-bit pointer per vector group (saves 4x address regs & ops)!
        ai = op.result.meta.get("axis_info")
        is_vec_contig = ai is not None and ai.contiguity >= vw and vw > 1

        out_regs: list[str] = [""] * ept
        num_groups = ept // vw
        for g in range(num_groups):
            base_idx = g * vw
            if is_vec_contig:
                # Compute pointer for lane 0 of this vector group only!
                p0 = p_regs[base_idx]
                o0 = o_regs[base_idx]
                dst0 = b.new_reg("b64")
                byte_off = b.new_reg("b64")
                if off_scalar_ty == I32:
                    b.emit(f"mul.wide.s32 {byte_off}, {o0}, {elem_bytes};")
                else:
                    b.emit(f"mul.lo.s64 {byte_off}, {o0}, {elem_bytes};")
                b.emit(f"add.s64 {dst0}, {p0}, {byte_off};")
                # Store base pointer at lane 0; subsequent lanes in group use [dst0 + v*elem_bytes]
                for v in range(vw):
                    out_regs[base_idx + v] = dst0
                # Record marker that this tensor uses group-base addressing
                op.result.meta["group_base_vw"] = vw
            else:
                for v in range(vw):
                    idx = base_idx + v
                    dst = b.new_reg("b64")
                    byte_off = b.new_reg("b64")
                    if off_scalar_ty == I32:
                        b.emit(f"mul.wide.s32 {byte_off}, {o_regs[idx]}, {elem_bytes};")
                    else:
                        b.emit(f"mul.lo.s64 {byte_off}, {o_regs[idx]}, {elem_bytes};")
                    b.emit(f"add.s64 {dst}, {p_regs[idx]}, {byte_off};")
                    out_regs[idx] = dst
        self.val_map[op.result] = out_regs

    def _cache_mod(self, op: Op, is_store: bool) -> str:
        c = op.attrs.get("cache")
        if not c:
            return ""
        if is_store and c in ("wb", "cg", "cs", "wt"):
            return f".{c}"
        if not is_store and c in ("ca", "cg", "cs", "lu", "cv"):
            return f".{c}"
        return ""

    def _lower_load(self, op: Op) -> None:
        b = self.ptx
        ptr_val = op.operands[0]
        mask_val = op.operands[1] if len(op.operands) >= 2 else None
        other_val = op.operands[2] if len(op.operands) >= 3 else None
        res_ty = op.result.type
        cmod = self._cache_mod(op, is_store=False)

        # Scalar load
        if isinstance(res_ty, ScalarType):
            dst = b.new_reg(res_ty.ptx_reg_type)
            p_reg = self.val_map[ptr_val]
            assert isinstance(p_reg, str)
            if other_val is not None:
                o_reg = self.val_map[other_val]
                assert isinstance(o_reg, str)
                b.emit(f"mov.{res_ty.ptx_reg_type} {dst}, {o_reg};")
            if mask_val is not None:
                m_reg = self.val_map[mask_val]
                assert isinstance(m_reg, str)
                b.emit_pred(m_reg, f"ld.global{cmod}.{_ptx_mem_type(res_ty)} {dst}, [{p_reg}];")
            else:
                b.emit(f"ld.global{cmod}.{_ptx_mem_type(res_ty)} {dst}, [{p_reg}];")
            self.val_map[op.result] = dst
            return

        # Tensor load
        assert isinstance(res_ty, TensorType) and isinstance(res_ty.elem_type, ScalarType)
        elem_ty = res_ty.elem_type
        elem_bytes = elem_ty.bytewidth
        ept, vw = self._tensor_ept_and_vec(res_ty)
        p_regs = self._get_elem_regs(ptr_val, ept)
        m_regs = self._get_elem_regs(mask_val, ept) if mask_val is not None else None
        o_regs = self._get_elem_regs(other_val, ept) if other_val is not None else None

        max_vec = min(vw, int(op.attrs.get("max_vec", 1)))
        mask_uniform_vec = min(max_vec, int(op.attrs.get("mask_uniform_vec", 1)))
        is_group_base = ptr_val.meta.get("group_base_vw", 1) >= vw and vw > 1

        # Also protect against block_size < num_threads
        p_tid_ok: str | None = None
        if res_ty.numel < self.num_threads:
            p_tid_ok = b.new_reg("pred")
            b.emit(f"setp.lt.u32 {p_tid_ok}, {self.r_tid}, {res_ty.numel};")

        dst_regs = [b.new_reg(elem_ty.ptx_reg_type) for _ in range(ept)]

        # Initialize dst with `other` (or 0 if masked without other)
        # Skip unconditional initialization when mask is uniform across vector chunks;
        # emit predicated @!p initialization only when needed!
        uniform_masked_load = max_vec > 1 and (m_regs is not None and mask_uniform_vec >= max_vec)
        if (m_regs is not None or p_tid_ok is not None) and not uniform_masked_load:
            for i in range(ept):
                if o_regs is not None:
                    b.emit(f"mov.{elem_ty.ptx_reg_type} {dst_regs[i]}, {o_regs[i]};")
                else:
                    if elem_ty == F32:
                        b.emit(f"mov.f32 {dst_regs[i]}, 0f00000000;")
                    elif elem_ty == F16:
                        b.emit(f"mov.b16 {dst_regs[i]}, 0x0000;")
                    elif elem_ty.bitwidth == 64:
                        b.emit(f"mov.b64 {dst_regs[i]}, 0;")
                    else:
                        b.emit(f"mov.b32 {dst_regs[i]}, 0;")

        # Emit loads in vector chunks of size `max_vec`
        num_chunks = ept // max_vec
        for c in range(num_chunks):
            base = c * max_vec
            addr_reg = p_regs[base]
            # Byte offset within a larger group_base if max_vec < vw
            intra_off = (base % vw) * elem_bytes if is_group_base else 0

            def _addr_expr(lane_delta: int) -> str:
                if is_group_base:
                    off = intra_off + lane_delta * elem_bytes
                    return f"[{addr_reg}+{off}]" if off != 0 else f"[{addr_reg}]"
                return f"[{p_regs[base + lane_delta]}]"

            if max_vec > 1 and (m_regs is None or mask_uniform_vec >= max_vec):
                # Uniformly masked (or unmasked) vectorized load!
                pred: str | None = None
                if m_regs is not None and p_tid_ok is not None:
                    pred = b.new_reg("pred")
                    b.emit(f"and.pred {pred}, {m_regs[base]}, {p_tid_ok};")
                elif m_regs is not None:
                    pred = m_regs[base]
                elif p_tid_ok is not None:
                    pred = p_tid_ok
                self._emit_vec_load(dst_regs[base : base + max_vec], elem_ty, _addr_expr(0), cmod, pred)
                if uniform_masked_load and pred is not None:
                    for k in range(max_vec):
                        if o_regs is not None:
                            b.emit_pred(pred, f"mov.{elem_ty.ptx_reg_type} {dst_regs[base + k]}, {o_regs[base + k]};", negate=True)
                        elif elem_ty == F32:
                            b.emit_pred(pred, f"mov.f32 {dst_regs[base + k]}, 0f00000000;", negate=True)
                        elif elem_ty == F16:
                            b.emit_pred(pred, f"mov.b16 {dst_regs[base + k]}, 0x0000;", negate=True)
                        elif elem_ty.bitwidth == 64:
                            b.emit_pred(pred, f"mov.b64 {dst_regs[base + k]}, 0;", negate=True)
                        else:
                            b.emit_pred(pred, f"mov.b32 {dst_regs[base + k]}, 0;", negate=True)
            elif max_vec > 1 and m_regs is not None:
                # Dynamic tail vectorization: check if all lanes in chunk are in-bounds!
                p_all = m_regs[base]
                for k in range(1, max_vec):
                    p_next = b.new_reg("pred")
                    b.emit(f"and.pred {p_next}, {p_all}, {m_regs[base + k]};")
                    p_all = p_next
                if p_tid_ok is not None:
                    p_next = b.new_reg("pred")
                    b.emit(f"and.pred {p_next}, {p_all}, {p_tid_ok};")
                    p_all = p_next

                lbl_tail = b.new_label("LD_TAIL")
                lbl_done = b.new_label("LD_DONE")
                b.emit_pred(p_all, f"bra {lbl_tail};", negate=True)
                self._emit_vec_load(dst_regs[base : base + max_vec], elem_ty, _addr_expr(0), cmod, None)
                b.emit(f"bra {lbl_done};")
                b.label(lbl_tail)
                for k in range(max_vec):
                    pk = m_regs[base + k]
                    if p_tid_ok is not None:
                        p_tmp = b.new_reg("pred")
                        b.emit(f"and.pred {p_tmp}, {pk}, {p_tid_ok};")
                        pk = p_tmp
                    b.emit_pred(pk, f"ld.global{cmod}.{_ptx_mem_type(elem_ty)} {dst_regs[base + k]}, {_addr_expr(k)};")
                b.label(lbl_done)
            else:
                # Scalar load
                for k in range(max_vec):
                    pk: str | None = m_regs[base + k] if m_regs is not None else None
                    if p_tid_ok is not None:
                        if pk is not None:
                            p_tmp = b.new_reg("pred")
                            b.emit(f"and.pred {p_tmp}, {pk}, {p_tid_ok};")
                            pk = p_tmp
                        else:
                            pk = p_tid_ok
                    if pk is not None:
                        b.emit_pred(pk, f"ld.global{cmod}.{_ptx_mem_type(elem_ty)} {dst_regs[base + k]}, {_addr_expr(k)};")
                    else:
                        b.emit(f"ld.global{cmod}.{_ptx_mem_type(elem_ty)} {dst_regs[base + k]}, {_addr_expr(k)};")

        self.val_map[op.result] = dst_regs

    def _emit_vec_load(
        self,
        dsts: list[str],
        elem_ty: ScalarType,
        addr: str,
        cmod: str,
        pred: str | None,
    ) -> None:
        b = self.ptx
        v = len(dsts)
        prefix = f"@{pred} " if pred is not None else ""
        if elem_ty == F32 and v in (2, 4):
            b.emit(f"{prefix}ld.global{cmod}.v{v}.f32 {{{', '.join(dsts)}}}, {addr};")
            return
        if elem_ty == I32 and v in (2, 4):
            b.emit(f"{prefix}ld.global{cmod}.v{v}.b32 {{{', '.join(dsts)}}}, {addr};")
            return
        if elem_ty in (F16, I16) and v in (2, 4, 8):
            n_b32 = v // 2
            tmps = [b.new_reg("b32") for _ in range(n_b32)]
            if n_b32 == 1:
                b.emit(f"{prefix}ld.global{cmod}.b32 {tmps[0]}, {addr};")
            else:
                b.emit(f"{prefix}ld.global{cmod}.v{n_b32}.b32 {{{', '.join(tmps)}}}, {addr};")
            for j in range(n_b32):
                b.emit(f"{prefix}mov.b32 {{{dsts[2*j]}, {dsts[2*j+1]}}}, {tmps[j]};")
            return
        # Fallback scalar
        for i, d in enumerate(dsts):
            off_addr = addr if i == 0 else addr[:-1] + f"+{i * elem_ty.bytewidth}]"
            b.emit(f"{prefix}ld.global{cmod}.{_ptx_mem_type(elem_ty)} {d}, {off_addr};")

    def _lower_store(self, op: Op) -> None:
        b = self.ptx
        ptr_val, data_val = op.operands[0], op.operands[1]
        mask_val = op.operands[2] if len(op.operands) >= 3 else None
        ptr_ty = ptr_val.type
        cmod = self._cache_mod(op, is_store=True)

        if isinstance(ptr_ty, PointerType):
            elem_ty = ptr_ty.elem_type
            p_reg = self.val_map[ptr_val]
            d_reg = self.val_map[data_val]
            assert isinstance(p_reg, str) and isinstance(d_reg, str)
            if mask_val is not None:
                m_reg = self.val_map[mask_val]
                assert isinstance(m_reg, str)
                b.emit_pred(m_reg, f"st.global{cmod}.{_ptx_mem_type(elem_ty)} [{p_reg}], {d_reg};")
            else:
                b.emit(f"st.global{cmod}.{_ptx_mem_type(elem_ty)} [{p_reg}], {d_reg};")
            return

        assert isinstance(ptr_ty, TensorType) and isinstance(ptr_ty.elem_type, PointerType)
        elem_ty = ptr_ty.elem_type.elem_type
        elem_bytes = elem_ty.bytewidth
        ept, vw = self._tensor_ept_and_vec(ptr_ty)
        p_regs = self._get_elem_regs(ptr_val, ept)
        d_regs = self._get_elem_regs(data_val, ept)
        m_regs = self._get_elem_regs(mask_val, ept) if mask_val is not None else None

        max_vec = min(vw, int(op.attrs.get("max_vec", 1)))
        mask_uniform_vec = min(max_vec, int(op.attrs.get("mask_uniform_vec", 1)))
        is_group_base = ptr_val.meta.get("group_base_vw", 1) >= vw and vw > 1

        p_tid_ok: str | None = None
        if ptr_ty.numel < self.num_threads:
            p_tid_ok = b.new_reg("pred")
            b.emit(f"setp.lt.u32 {p_tid_ok}, {self.r_tid}, {ptr_ty.numel};")

        num_chunks = ept // max_vec
        for c in range(num_chunks):
            base = c * max_vec
            addr_reg = p_regs[base]
            intra_off = (base % vw) * elem_bytes if is_group_base else 0

            def _addr_expr(lane_delta: int) -> str:
                if is_group_base:
                    off = intra_off + lane_delta * elem_bytes
                    return f"[{addr_reg}+{off}]" if off != 0 else f"[{addr_reg}]"
                return f"[{p_regs[base + lane_delta]}]"

            if max_vec > 1 and (m_regs is None or mask_uniform_vec >= max_vec):
                pred: str | None = None
                if m_regs is not None and p_tid_ok is not None:
                    pred = b.new_reg("pred")
                    b.emit(f"and.pred {pred}, {m_regs[base]}, {p_tid_ok};")
                elif m_regs is not None:
                    pred = m_regs[base]
                elif p_tid_ok is not None:
                    pred = p_tid_ok
                self._emit_vec_store(d_regs[base : base + max_vec], elem_ty, _addr_expr(0), cmod, pred)
            elif max_vec > 1 and m_regs is not None:
                p_all = m_regs[base]
                for k in range(1, max_vec):
                    p_next = b.new_reg("pred")
                    b.emit(f"and.pred {p_next}, {p_all}, {m_regs[base + k]};")
                    p_all = p_next
                if p_tid_ok is not None:
                    p_next = b.new_reg("pred")
                    b.emit(f"and.pred {p_next}, {p_all}, {p_tid_ok};")
                    p_all = p_next

                lbl_tail = b.new_label("ST_TAIL")
                lbl_done = b.new_label("ST_DONE")
                b.emit_pred(p_all, f"bra {lbl_tail};", negate=True)
                self._emit_vec_store(d_regs[base : base + max_vec], elem_ty, _addr_expr(0), cmod, None)
                b.emit(f"bra {lbl_done};")
                b.label(lbl_tail)
                for k in range(max_vec):
                    pk = m_regs[base + k]
                    if p_tid_ok is not None:
                        p_tmp = b.new_reg("pred")
                        b.emit(f"and.pred {p_tmp}, {pk}, {p_tid_ok};")
                        pk = p_tmp
                    b.emit_pred(pk, f"st.global{cmod}.{_ptx_mem_type(elem_ty)} {_addr_expr(k)}, {d_regs[base + k]};")
                b.label(lbl_done)
            else:
                for k in range(max_vec):
                    pk = m_regs[base + k] if m_regs is not None else None
                    if p_tid_ok is not None:
                        if pk is not None:
                            p_tmp = b.new_reg("pred")
                            b.emit(f"and.pred {p_tmp}, {pk}, {p_tid_ok};")
                            pk = p_tmp
                        else:
                            pk = p_tid_ok
                    if pk is not None:
                        b.emit_pred(pk, f"st.global{cmod}.{_ptx_mem_type(elem_ty)} {_addr_expr(k)}, {d_regs[base + k]};")
                    else:
                        b.emit(f"st.global{cmod}.{_ptx_mem_type(elem_ty)} {_addr_expr(k)}, {d_regs[base + k]};")

    def _emit_vec_store(
        self,
        srcs: list[str],
        elem_ty: ScalarType,
        addr: str,
        cmod: str,
        pred: str | None,
    ) -> None:
        b = self.ptx
        v = len(srcs)
        prefix = f"@{pred} " if pred is not None else ""
        if elem_ty == F32 and v in (2, 4):
            b.emit(f"{prefix}st.global{cmod}.v{v}.f32 {addr}, {{{', '.join(srcs)}}};")
            return
        if elem_ty == I32 and v in (2, 4):
            b.emit(f"{prefix}st.global{cmod}.v{v}.b32 {addr}, {{{', '.join(srcs)}}};")
            return
        if elem_ty in (F16, I16) and v in (2, 4, 8):
            n_b32 = v // 2
            tmps = [b.new_reg("b32") for _ in range(n_b32)]
            for j in range(n_b32):
                b.emit(f"{prefix}mov.b32 {tmps[j]}, {{{srcs[2*j]}, {srcs[2*j+1]}}};")
            if n_b32 == 1:
                b.emit(f"{prefix}st.global{cmod}.b32 {addr}, {tmps[0]};")
            else:
                b.emit(f"{prefix}st.global{cmod}.v{n_b32}.b32 {addr}, {{{', '.join(tmps)}}};")
            return
        for i, s in enumerate(srcs):
            off_addr = addr if i == 0 else addr[:-1] + f"+{i * elem_ty.bytewidth}]"
            b.emit(f"{prefix}st.global{cmod}.{_ptx_mem_type(elem_ty)} {off_addr}, {s};")

    def _emit_combine(self, combiner: str, ty: ScalarType, dst: str, a: str, c: str) -> None:
        b = self.ptx
        if combiner == "add":
            if ty.is_float:
                b.emit(f"add.{ty.ptx_type} {dst}, {a}, {c};")
            else:
                b.emit(f"add.{ty.ptx_type} {dst}, {a}, {c};")
        elif combiner == "max":
            b.emit(f"max.{ty.ptx_type} {dst}, {a}, {c};")
        elif combiner == "min":
            b.emit(f"min.{ty.ptx_type} {dst}, {a}, {c};")
        else:
            raise NotImplementedError(f"Unsupported reduction combiner: {combiner}")

    def _identity_for(self, combiner: str, ty: ScalarType) -> Any:
        if combiner == "add":
            return 0.0 if ty.is_float else 0
        if combiner == "max":
            return -math.inf if ty.is_float else -(1 << 31)
        if combiner == "min":
            return math.inf if ty.is_float else (1 << 31) - 1
        raise NotImplementedError(f"No identity for combiner {combiner}")

    def _lower_reduce(self, op: Op) -> None:
        b = self.ptx
        src_val = op.operands[0]
        src_ty = src_val.type
        assert isinstance(src_ty, TensorType) and isinstance(src_ty.elem_type, ScalarType)
        elem_ty = src_ty.elem_type
        assert elem_ty in (F32, I32), f"Stage 1 reduce currently supports f32/i32, got {elem_ty}"
        combiner = op.attrs.get("combiner", "add")
        strategy = op.attrs.get("reduce_strategy", "one_barrier_broadcast")

        ept, _ = self._tensor_ept_and_vec(src_ty)
        src_regs = self._get_elem_regs(src_val, ept)

        # 1. Thread-local tree/unrolled reduction
        acc = b.new_reg(elem_ty.ptx_reg_type)
        b.emit(f"mov.{elem_ty.ptx_reg_type} {acc}, {src_regs[0]};")
        for r in src_regs[1:]:
            self._emit_combine(combiner, elem_ty, acc, acc, r)

        # If block_size < num_threads, mask out inactive threads with reduction identity
        if src_ty.numel < self.num_threads:
            p_act = b.new_reg("pred")
            id_reg = self._materialize_scalar_const(elem_ty, self._identity_for(combiner, elem_ty))
            b.emit(f"setp.lt.u32 {p_act}, {self.r_tid}, {src_ty.numel};")
            b.emit(f"selp.{elem_ty.ptx_reg_type} {acc}, {acc}, {id_reg}, {p_act};")

        # 2. Intra-warp butterfly shuffle reduction (zero shared memory!)
        shfl_tmp = b.new_reg(elem_ty.ptx_reg_type)
        for offset in (16, 8, 4, 2, 1):
            if elem_ty == F32:
                r_in = b.new_reg("b32")
                r_out = b.new_reg("b32")
                b.emit(f"mov.b32 {r_in}, {acc};")
                b.emit(f"shfl.sync.bfly.b32 {r_out}, {r_in}, {offset}, 31, 0xffffffff;")
                b.emit(f"mov.b32 {shfl_tmp}, {r_out};")
            else:
                b.emit(f"shfl.sync.bfly.b32 {shfl_tmp}, {acc}, {offset}, 31, 0xffffffff;")
            self._emit_combine(combiner, elem_ty, acc, acc, shfl_tmp)

        # 3. Inter-warp reduction (if num_warps > 1)
        if self.num_warps > 1 and strategy != "warp_only":
            slot_bytes = ((self.num_warps * 4 + 15) // 16) * 16
            slot_off = self._reduce_idx * slot_bytes
            self._reduce_idx = (self._reduce_idx + 1) % max(1, self._reduce_count)

            # If inside a loop, ensure prior iteration reads completed before overwriting slot
            if self._in_loop_depth > 0:
                b.emit("bar.sync 0;")

            # Address = smem + slot_off + warp_id * 4
            r_smem_base = b.new_reg("b32")
            r_warp_off = b.new_reg("b32")
            r_addr = b.new_reg("b32")
            b.emit(f"mov.u32 {r_smem_base}, smem;")
            b.emit(f"shl.b32 {r_warp_off}, {self.r_warp}, 2;")
            b.emit(f"add.u32 {r_addr}, {r_smem_base}, {r_warp_off};")
            if slot_off > 0:
                b.emit(f"add.u32 {r_addr}, {r_addr}, {slot_off};")
            b.emit_pred(self.p_lane0, f"st.shared.{elem_ty.ptx_type} [{r_addr}], {acc};")
            b.emit("bar.sync 0;")

            # 1-barrier broadcast: every thread reads smem[slot_off + 4*w] (hardware broadcast, 0 bank conflict)
            b.emit(f"ld.shared.{elem_ty.ptx_type} {acc}, [smem+{slot_off}];")
            t_w = b.new_reg(elem_ty.ptx_reg_type)
            for w in range(1, self.num_warps):
                b.emit(f"ld.shared.{elem_ty.ptx_type} {t_w}, [smem+{slot_off + w * 4}];")
                self._emit_combine(combiner, elem_ty, acc, acc, t_w)

        self.val_map[op.result] = acc

    def _lower_scf_for(self, op: Op) -> None:
        b = self.ptx
        lb, ub, step = op.operands[0], op.operands[1], op.operands[2]
        iter_inits = op.operands[3:]
        body = op.regions[0].entry
        iv_val = body.args[0]
        iter_args = body.args[1:]

        iv_ty = _scalar_of(iv_val.type)
        r_iv = b.new_reg(iv_ty.ptx_reg_type)
        r_lb = self.val_map[lb]
        r_ub = self.val_map[ub]
        r_step = self.val_map[step]
        assert isinstance(r_lb, str) and isinstance(r_ub, str) and isinstance(r_step, str)
        b.emit(f"mov.{iv_ty.ptx_reg_type} {r_iv}, {r_lb};")
        self.val_map[iv_val] = r_iv

        # Allocate mutable registers for iter_args and copy initial values
        iter_regs: list[str | list[str]] = []
        for init_v, arg_v in zip(iter_inits, iter_args):
            init_mapped = self.val_map[init_v]
            if isinstance(init_mapped, list):
                rc = _reg_class(arg_v.type)
                copied = [b.new_reg(rc) for _ in init_mapped]
                for d, s in zip(copied, init_mapped):
                    b.emit(f"mov.{rc} {d}, {s};")
                self.val_map[arg_v] = copied
                iter_regs.append(copied)
            else:
                rc = _reg_class(arg_v.type)
                d = b.new_reg(rc)
                b.emit(f"mov.{rc} {d}, {init_mapped};")
                self.val_map[arg_v] = d
                iter_regs.append(d)

        lbl_head = b.new_label("FOR_HEAD")
        lbl_exit = b.new_label("FOR_EXIT")
        p_cond = b.new_reg("pred")
        b.label(lbl_head)
        b.emit(f"setp.lt.{iv_ty.ptx_type} {p_cond}, {r_iv}, {r_ub};")
        b.emit_pred(p_cond, f"bra {lbl_exit};", negate=True)

        self._in_loop_depth += 1
        self._lower_block(body)
        self._in_loop_depth -= 1

        # Copy scf.yield values back into iter_regs
        yield_op = body.ops[-1] if body.ops and body.ops[-1].opcode == "scf.yield" else None
        if yield_op is not None:
            for y_val, dst_slot, arg_v in zip(yield_op.operands, iter_regs, iter_args):
                y_mapped = self.val_map[y_val]
                rc = _reg_class(arg_v.type)
                if isinstance(dst_slot, list):
                    assert isinstance(y_mapped, list)
                    for d, s in zip(dst_slot, y_mapped):
                        if d != s:
                            b.emit(f"mov.{rc} {d}, {s};")
                else:
                    assert isinstance(y_mapped, str)
                    if dst_slot != y_mapped:
                        b.emit(f"mov.{rc} {dst_slot}, {y_mapped};")

        b.emit(f"add.{iv_ty.ptx_type} {r_iv}, {r_iv}, {r_step};")
        b.emit(f"bra {lbl_head};")
        b.label(lbl_exit)

        for res_v, slot in zip(op.results, iter_regs):
            self.val_map[res_v] = slot

    def _lower_scf_if(self, op: Op) -> None:
        b = self.ptx
        cond_reg = self.val_map[op.operands[0]]
        assert isinstance(cond_reg, str)
        lbl_else = b.new_label("IF_ELSE")
        lbl_end = b.new_label("IF_END")

        res_slots: list[str | list[str]] = []
        for rv in op.results:
            rc = _reg_class(rv.type)
            if isinstance(rv.type, TensorType):
                ept, _ = self._tensor_ept_and_vec(rv.type)
                res_slots.append([b.new_reg(rc) for _ in range(ept)])
            else:
                res_slots.append(b.new_reg(rc))

        has_else = len(op.regions) > 1
        b.emit_pred(cond_reg, f"bra {lbl_else if has_else else lbl_end};", negate=True)
        then_blk = op.regions[0].entry
        self._lower_block(then_blk)
        if then_blk.ops and then_blk.ops[-1].opcode == "scf.yield":
            self._copy_yield(then_blk.ops[-1], res_slots, op.results)
        if has_else:
            b.emit(f"bra {lbl_end};")
            b.label(lbl_else)
            else_blk = op.regions[1].entry
            self._lower_block(else_blk)
            if else_blk.ops and else_blk.ops[-1].opcode == "scf.yield":
                self._copy_yield(else_blk.ops[-1], res_slots, op.results)
        b.label(lbl_end)
        for rv, slot in zip(op.results, res_slots):
            self.val_map[rv] = slot

    def _copy_yield(self, yield_op: Op, dst_slots: list[str | list[str]], res_vals: list[Value]) -> None:
        b = self.ptx
        for yv, dst_slot, rv in zip(yield_op.operands, dst_slots, res_vals):
            ym = self.val_map[yv]
            rc = _reg_class(rv.type)
            if isinstance(dst_slot, list):
                assert isinstance(ym, list)
                for d, s in zip(dst_slot, ym):
                    b.emit(f"mov.{rc} {d}, {s};")
            else:
                assert isinstance(ym, str)
                b.emit(f"mov.{rc} {dst_slot}, {ym};")

    def _lower_elementwise(self, op: Op) -> None:
        res_val = op.result
        res_ty = res_val.type
        if isinstance(res_ty, TensorType):
            ept, vw = self._tensor_ept_and_vec(res_ty)
            opnd_lists = [self._get_elem_regs(o, ept) for o in op.operands]

            # Optimization: if comparison/mask has constancy >= vw (vector-uniform predicate!),
            # emit ONLY 1 setp per vector group instead of vw redundant setp instructions!
            ai = res_val.meta.get("axis_info")
            if op.opcode in ("arith.cmpi", "arith.cmpf") and ai is not None and ai.constancy >= vw and vw > 1:
                out_regs: list[str] = []
                for g in range(ept // vw):
                    base = g * vw
                    elem_opnds = [lst[base] for lst in opnd_lists]
                    p = self._emit_scalar_op(op, elem_opnds)
                    out_regs.extend([p] * vw)
                self.val_map[res_val] = out_regs
                return

            out_regs = []
            for i in range(ept):
                elem_opnds = [lst[i] for lst in opnd_lists]
                out_regs.append(self._emit_scalar_op(op, elem_opnds))
            self.val_map[res_val] = out_regs
        else:
            elem_opnds = [self.val_map[o] for o in op.operands]
            assert all(isinstance(x, str) for x in elem_opnds)
            self.val_map[res_val] = self._emit_scalar_op(op, elem_opnds)  # type: ignore[arg-type]

    def _emit_scalar_op(self, op: Op, args: list[str]) -> str:
        b = self.ptx
        code = op.opcode
        res_ty = _scalar_of(op.result.type)
        in0_ty = _scalar_of(op.operands[0].type) if op.operands else res_ty
        dst = b.new_reg(res_ty.ptx_reg_type)

        # Integer arithmetic
        if code == "arith.addi":
            b.emit(f"add.{res_ty.ptx_type} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.subi":
            b.emit(f"sub.{res_ty.ptx_type} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.muli":
            b.emit(f"mul.lo.{res_ty.ptx_type} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.divsi":
            b.emit(f"div.s{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.divui":
            b.emit(f"div.u{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.remsi":
            b.emit(f"rem.s{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.remui":
            b.emit(f"rem.u{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.shli":
            b.emit(f"shl.b{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.shrsi":
            b.emit(f"shr.s{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.shrui":
            b.emit(f"shr.u{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.andi":
            if res_ty == I1:
                b.emit(f"and.pred {dst}, {args[0]}, {args[1]};")
            else:
                b.emit(f"and.b{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.ori":
            if res_ty == I1:
                b.emit(f"or.pred {dst}, {args[0]}, {args[1]};")
            else:
                b.emit(f"or.b{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.xori":
            if res_ty == I1:
                b.emit(f"xor.pred {dst}, {args[0]}, {args[1]};")
            else:
                b.emit(f"xor.b{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.maxsi":
            b.emit(f"max.s{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.minsi":
            b.emit(f"min.s{res_ty.bitwidth} {dst}, {args[0]}, {args[1]};")

        # Floating point arithmetic
        elif code == "arith.addf":
            b.emit(f"add.{res_ty.ptx_type} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.subf":
            b.emit(f"sub.{res_ty.ptx_type} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.mulf":
            b.emit(f"mul.{res_ty.ptx_type} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.divf":
            if res_ty == F32:
                b.emit(f"div.rn.f32 {dst}, {args[0]}, {args[1]};")
            elif res_ty == F64:
                b.emit(f"div.rn.f64 {dst}, {args[0]}, {args[1]};")
            else:
                # f16 div via f32
                fa, fb, fc = b.new_reg("f32"), b.new_reg("f32"), b.new_reg("f32")
                b.emit(f"cvt.f32.f16 {fa}, {args[0]};")
                b.emit(f"cvt.f32.f16 {fb}, {args[1]};")
                b.emit(f"div.rn.f32 {fc}, {fa}, {fb};")
                b.emit(f"cvt.rn.f16.f32 {dst}, {fc};")
        elif code == "arith.negf":
            b.emit(f"neg.{res_ty.ptx_type} {dst}, {args[0]};")
        elif code in ("arith.maxnumf", "arith.maximumf"):
            b.emit(f"max.{res_ty.ptx_type} {dst}, {args[0]}, {args[1]};")
        elif code in ("arith.minnumf", "arith.minimumf"):
            b.emit(f"min.{res_ty.ptx_type} {dst}, {args[0]}, {args[1]};")

        # Fast math / SFU ops
        elif code == "math.fma":
            b.emit(f"fma.rn.{res_ty.ptx_type} {dst}, {args[0]}, {args[1]}, {args[2]};")
        elif code == "math.exp2":
            b.emit(f"ex2.approx.ftz.f32 {dst}, {args[0]};")
        elif code == "math.exp":
            tmp = b.new_reg("f32")
            b.emit(f"mul.f32 {tmp}, {args[0]}, {_ptx_f32_hex(1.4426950408889634)};")
            b.emit(f"ex2.approx.ftz.f32 {dst}, {tmp};")
        elif code == "math.log2":
            b.emit(f"lg2.approx.ftz.f32 {dst}, {args[0]};")
        elif code == "math.log":
            tmp = b.new_reg("f32")
            b.emit(f"lg2.approx.ftz.f32 {tmp}, {args[0]};")
            b.emit(f"mul.f32 {dst}, {tmp}, {_ptx_f32_hex(0.6931471805599453)};")
        elif code == "math.sqrt":
            b.emit(f"sqrt.rn.f32 {dst}, {args[0]};")
        elif code == "math.rsqrt":
            b.emit(f"rsqrt.approx.ftz.f32 {dst}, {args[0]};")
        elif code == "ctriton.rcp":
            b.emit(f"rcp.rn.f32 {dst}, {args[0]};")
        elif code == "math.absf":
            b.emit(f"abs.{res_ty.ptx_type} {dst}, {args[0]};")
        elif code == "math.tanh":
            b.emit(f"tanh.approx.f32 {dst}, {args[0]};")

        # Comparisons & select
        elif code == "arith.cmpi":
            pred = op.attrs["pred"]
            cmp_map = {
                "eq": ("eq", "s"),
                "ne": ("ne", "s"),
                "slt": ("lt", "s"),
                "sle": ("le", "s"),
                "sgt": ("gt", "s"),
                "sge": ("ge", "s"),
                "ult": ("lt", "u"),
                "ule": ("le", "u"),
                "ugt": ("gt", "u"),
                "uge": ("ge", "u"),
            }
            p_op, sign = cmp_map[pred]
            b.emit(f"setp.{p_op}.{sign}{in0_ty.bitwidth} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.cmpf":
            pred = op.attrs["pred"]
            fcmp_map = {
                "oeq": "eq", "ueq": "equ", "one": "ne", "une": "neu",
                "olt": "lt", "ult": "ltu", "ole": "le", "ule": "leu",
                "ogt": "gt", "ugt": "gtu", "oge": "ge", "uge": "geu",
            }
            b.emit(f"setp.{fcmp_map[pred]}.{in0_ty.ptx_type} {dst}, {args[0]}, {args[1]};")
        elif code == "arith.select":
            b.emit(f"selp.{res_ty.ptx_reg_type} {dst}, {args[1]}, {args[2]}, {args[0]};")

        # Type conversions
        elif code == "arith.extf":
            b.emit(f"cvt.{res_ty.ptx_type}.{in0_ty.ptx_type} {dst}, {args[0]};")
        elif code == "arith.truncf":
            b.emit(f"cvt.rn.{res_ty.ptx_type}.{in0_ty.ptx_type} {dst}, {args[0]};")
        elif code == "arith.sitofp":
            b.emit(f"cvt.rn.{res_ty.ptx_type}.s{in0_ty.bitwidth} {dst}, {args[0]};")
        elif code == "arith.uitofp":
            b.emit(f"cvt.rn.{res_ty.ptx_type}.u{in0_ty.bitwidth} {dst}, {args[0]};")
        elif code == "arith.fptosi":
            b.emit(f"cvt.rzi.s{res_ty.bitwidth}.{in0_ty.ptx_type} {dst}, {args[0]};")
        elif code == "arith.extsi":
            b.emit(f"cvt.s{res_ty.bitwidth}.s{in0_ty.bitwidth} {dst}, {args[0]};")
        elif code == "arith.extui":
            b.emit(f"cvt.u{res_ty.bitwidth}.u{in0_ty.bitwidth} {dst}, {args[0]};")
        elif code == "arith.trunci":
            b.emit(f"cvt.u{res_ty.bitwidth}.u{in0_ty.bitwidth} {dst}, {args[0]};")
        elif code == "arith.bitcast":
            b.emit(f"mov.b{res_ty.bitwidth} {dst}, {args[0]};")
        else:
            raise NotImplementedError(f"PTX lowering not implemented for op '{code}'")

        return dst


def lower_to_ptx(fn: Function, target: SM75Target = SM75) -> LoweredPTX:
    """Lower an optimized Stage 1 CompetIR function to PTX 8.0 for sm_75."""
    return PTXLowerer(fn, target=target).lower()
