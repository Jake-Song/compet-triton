"""Layer 3: TTIR -> TTGIR conversion and GPU layout optimization passes.

Mirrors `CUDABackend.make_ttgir` in real Triton:
1. `ConvertToTTGIRPass`:
   Attaches module attributes (`ttg.num-warps`, `ttg.target`, ...) and gives every
   `TensorType` an initial default `#ttg.blocked<{sizePerThread = [1], ...}>` layout.
   Existing `tt.*` and `arith.*` ops remain in place (MLIR multi-dialect design).
2. `CoalescePass`:
   Analyzes `tt.load` / `tt.store` contiguity and parameter divisibility to pick a
   coalesced vector width (`sizePerThread = [4]` for 128-bit `f32` loads/stores when
   aligned, or `[2]` / `[1]` otherwise), inserting `ttg.convert_layout` ops at boundaries.
3. `RemoveLayoutConversionsPass`:
   Propagates the coalesced `#blocked` layout across elementwise/address ops and
   eliminates redundant `ttg.convert_layout` conversions.
"""

from __future__ import annotations

import copy
from math import gcd

from minitriton.ir.ops import Module, Op, Value
from minitriton.ir.types import BlockedLayout, PointerType, ScalarType, TensorType
from minitriton.passes.pass_manager import Pass, PassManager
from minitriton.passes.ttir import CSEPass, DCEPass


def _max_pow2_divisor(n: int) -> int:
    if n <= 0:
        return 1
    p = 1
    while (n % (p * 2)) == 0:
        p *= 2
    return p


class ConvertToTTGIRPass(Pass):
    """Converts TTIR into initial TTGIR by attaching `#ttg.blocked` layouts."""

    name = "ttir.convert_to_ttgpuir"

    def __init__(
        self,
        target: str = "cuda:75",
        num_warps: int = 4,
        threads_per_warp: int = 32,
        num_ctas: int = 1,
    ) -> None:
        self.target = target
        self.num_warps = num_warps
        self.threads_per_warp = threads_per_warp
        self.num_ctas = num_ctas

    def run(self, module: Module) -> Module:
        module.attrs["ttg.num-ctas"] = self.num_ctas
        module.attrs["ttg.num-warps"] = self.num_warps
        module.attrs["ttg.target"] = self.target
        module.attrs["ttg.threads-per-warp"] = self.threads_per_warp

        default_layout = BlockedLayout(
            size_per_thread=(1,),
            threads_per_warp=(self.threads_per_warp,),
            warps_per_cta=(self.num_warps,),
            order=(0,),
        )

        for op in module.function.body.ops:
            if op.result is not None and isinstance(op.result.ty, TensorType):
                op.result.ty = op.result.ty.with_layout(default_layout)
        return module


class CoalescePass(Pass):
    """Selects vectorized `sizePerThread` on memory ops for coalesced 128-bit GPU access."""

    name = "ttgpuir.coalesce"

    def _compute_vec_width(self, module: Module, ptr_val: Value, mask_val: Value | None) -> int:
        assert isinstance(ptr_val.ty, TensorType)
        assert isinstance(ptr_val.ty.elem_type, PointerType)
        elem_bytes = ptr_val.ty.elem_type.elem_type.bytewidth
        block_size = ptr_val.ty.numel
        num_warps = int(module.attrs.get("ttg.num-warps", 4))
        tpw = int(module.attrs.get("ttg.threads-per-warp", 32))
        num_threads = num_warps * tpw

        # Maximum 128-bit (16-byte) transaction width on NVIDIA GPUs
        max_vec = max(1, 16 // elem_bytes)

        # Cannot vectorize more than elements available per thread
        if block_size < num_threads:
            return 1
        max_per_thread = _max_pow2_divisor(block_size // num_threads)
        vec = min(max_vec, max_per_thread)

        # Must respect pointer base divisibility & mask bound divisibility so
        # a single predicated vector load/store never crosses the tail boundary.
        divisibility = self._infer_ptr_divisibility(ptr_val)
        if mask_val is not None:
            mask_div = self._infer_mask_divisibility(mask_val)
            divisibility = gcd(divisibility, mask_div)

        vec = min(vec, _max_pow2_divisor(divisibility))
        return max(1, vec)

    def _infer_ptr_divisibility(self, ptr_val: Value) -> int:
        op = ptr_val.defining_op
        if op is None:
            return int(ptr_val.attrs.get("tt.divisibility", 1))
        if op.opcode == "tt.splat":
            return self._infer_ptr_divisibility(op.operands[0])
        if op.opcode == "tt.addptr":
            base_div = self._infer_ptr_divisibility(op.operands[0])
            off_div = self._infer_offset_contiguity_alignment(op.operands[1])
            return gcd(base_div, off_div)
        return 1

    def _infer_offset_contiguity_alignment(self, val: Value) -> int:
        """Return alignment of the start offset of a contiguous stride-1 range."""
        op = val.defining_op
        if op is None:
            return int(val.attrs.get("tt.divisibility", 1))
        if op.opcode == "tt.make_range":
            start = int(op.attrs["start"])
            end = int(op.attrs["end"])
            return _max_pow2_divisor(end - start) if start == 0 else _max_pow2_divisor(start)
        if op.opcode == "arith.constant":
            v = int(op.attrs["value"])
            return _max_pow2_divisor(v) if v != 0 else 16
        if op.opcode == "tt.splat":
            return self._infer_offset_contiguity_alignment(op.operands[0])
        if op.opcode == "arith.addi":
            return gcd(
                self._infer_offset_contiguity_alignment(op.operands[0]),
                self._infer_offset_contiguity_alignment(op.operands[1]),
            )
        if op.opcode == "arith.muli":
            # e.g., pid * BLOCK_SIZE -> divisible by BLOCK_SIZE
            d0 = self._infer_offset_contiguity_alignment(op.operands[0])
            d1 = self._infer_offset_contiguity_alignment(op.operands[1])
            return d0 * d1
        if op.opcode == "arith.shli":
            # e.g., strength-reduced pid << 10 -> divisible by 1024
            base_div = self._infer_offset_contiguity_alignment(op.operands[0])
            sh_op = op.operands[1].defining_op
            if sh_op is not None and sh_op.opcode == "arith.constant":
                return base_div * (1 << int(sh_op.attrs["value"]))
            return base_div
        return 1

    def _infer_mask_divisibility(self, mask_val: Value) -> int:
        """If mask is `offsets < n_elements`, return gcd(offsets_align, n_elements_divisibility)."""
        op = mask_val.defining_op
        if op is None or op.opcode != "arith.cmpi":
            return 1
        lhs_div = self._infer_offset_contiguity_alignment(op.operands[0])
        rhs_div = self._infer_offset_contiguity_alignment(op.operands[1])
        return gcd(lhs_div, rhs_div)

    def run(self, module: Module) -> Module:
        fn = module.function
        num_warps = int(module.attrs.get("ttg.num-warps", 4))
        tpw = int(module.attrs.get("ttg.threads-per-warp", 32))

        new_ops: list[Op] = []
        for op in fn.body.ops:
            if op.opcode == "tt.load" and op.result is not None and isinstance(op.result.ty, TensorType):
                ptr = op.operands[0]
                mask = op.operands[1] if len(op.operands) >= 2 else None
                vec = self._compute_vec_width(module, ptr, mask)
                target_layout = BlockedLayout((vec,), (tpw,), (num_warps,), (0,))
                old_layout = op.result.ty.layout
                if old_layout != target_layout:
                    # Insert `ttg.convert_layout` on operands before `tt.load`
                    new_operands: list[Value] = []
                    for arg in op.operands:
                        if isinstance(arg.ty, TensorType) and arg.ty.layout != target_layout:
                            conv_res = Value(
                                name=fn.next_ssa_name("cvt"),
                                ty=arg.ty.with_layout(target_layout),
                            )
                            conv_op = Op("ttg.convert_layout", [arg], conv_res)
                            conv_res.defining_op = conv_op
                            new_ops.append(conv_op)
                            new_operands.append(conv_res)
                        else:
                            new_operands.append(arg)
                    op.operands = new_operands

                    # Produce load in `target_layout`, then convert back to `old_layout`
                    orig_result = op.result
                    coalesced_val = Value(
                        name=fn.next_ssa_name("load_coal"),
                        ty=orig_result.ty.with_layout(target_layout),
                        defining_op=op,
                    )
                    op.result = coalesced_val
                    new_ops.append(op)

                    back_op = Op("ttg.convert_layout", [coalesced_val], orig_result)
                    orig_result.defining_op = back_op
                    new_ops.append(back_op)
                    continue

            elif op.opcode == "tt.store" and isinstance(op.operands[0].ty, TensorType):
                ptr = op.operands[0]
                mask = op.operands[2] if len(op.operands) >= 3 else None
                vec = self._compute_vec_width(module, ptr, mask)
                target_layout = BlockedLayout((vec,), (tpw,), (num_warps,), (0,))
                if ptr.ty.layout != target_layout:
                    new_operands = []
                    for arg in op.operands:
                        if isinstance(arg.ty, TensorType) and arg.ty.layout != target_layout:
                            conv_res = Value(
                                name=fn.next_ssa_name("cvt"),
                                ty=arg.ty.with_layout(target_layout),
                            )
                            conv_op = Op("ttg.convert_layout", [arg], conv_res)
                            conv_res.defining_op = conv_op
                            new_ops.append(conv_op)
                            new_operands.append(conv_res)
                        else:
                            new_operands.append(arg)
                    op.operands = new_operands

            new_ops.append(op)

        fn.body.ops = new_ops
        return module


class RemoveLayoutConversionsPass(Pass):
    """Propagates coalesced layouts through elementwise ops and removes redundant conversions."""

    name = "ttgpuir.remove_layout_conversions"

    _LAYOUT_AGNOSTIC_OPS = frozenset(
        {
            "arith.constant",
            "arith.addi",
            "arith.subi",
            "arith.muli",
            "arith.shli",
            "arith.addf",
            "arith.subf",
            "arith.mulf",
            "arith.divf",
            "arith.maximumf",
            "arith.fma",
            "arith.cmpi",
            "tt.make_range",
            "tt.splat",
            "tt.addptr",
        }
    )

    def run(self, module: Module) -> Module:
        ops = module.function.body.ops

        # Find the dominant coalesced layout requested by memory ops (`tt.load` / `tt.store`)
        mem_layouts: set[BlockedLayout] = set()
        for op in ops:
            if op.opcode == "tt.load" and op.result is not None and isinstance(op.result.ty, TensorType):
                if op.result.ty.layout is not None:
                    mem_layouts.add(op.result.ty.layout)
            elif op.opcode == "tt.store" and isinstance(op.operands[0].ty, TensorType):
                if op.operands[0].ty.layout is not None:
                    mem_layouts.add(op.operands[0].ty.layout)

        # If all memory ops agree on one target layout, propagate it cleanly across
        # layout-agnostic producers/consumers and bypass intermediate `ttg.convert_layout` ops.
        if len(mem_layouts) == 1:
            target_layout = next(iter(mem_layouts))
            for op in ops:
                if (
                    op.opcode in self._LAYOUT_AGNOSTIC_OPS or op.opcode == "ttg.convert_layout"
                ) and op.result is not None:
                    if isinstance(op.result.ty, TensorType):
                        op.result.ty = op.result.ty.with_layout(target_layout)

        # Eliminate identity `ttg.convert_layout` (src.ty == result.ty)
        kept: list[Op] = []
        for idx, op in enumerate(ops):
            if op.opcode == "ttg.convert_layout" and op.result is not None:
                src = op.operands[0]
                if src.ty == op.result.ty:
                    for later in ops[idx + 1 :]:
                        later.operands = [src if v is op.result else v for v in later.operands]
                    continue
            kept.append(op)

        module.function.body.ops = kept
        return module


def run_ttgir_pipeline(
    ttir: Module,
    *,
    target: str = "cuda:75",
    num_warps: int = 4,
    threads_per_warp: int = 32,
    num_ctas: int = 1,
) -> tuple[Module, PassManager]:
    """Run Layer 3 TTIR -> TTGIR conversion and GPU optimization passes."""
    mod = copy.deepcopy(ttir)
    pm = PassManager(
        [
            ConvertToTTGIRPass(
                target=target,
                num_warps=num_warps,
                threads_per_warp=threads_per_warp,
                num_ctas=num_ctas,
            ),
            CoalescePass(),
            RemoveLayoutConversionsPass(),
            CSEPass(),
            DCEPass(),
        ]
    )
    pm.run(mod)
    return mod, pm
