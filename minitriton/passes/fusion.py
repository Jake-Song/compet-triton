"""MLIR Producer-Consumer Kernel Fusion pass (analogous to IREE Flow / MLIR Linalg Fusion).

Fuses two elementwise TTIR kernels:
  Producer: computes `%val` and writes `tt.store %tmp_ptr_vec, %val, %mask`
  Consumer: reads `%loaded = tt.load %tmp_ptr_vec, %mask` and writes final output

Into a SINGLE fused TTIR kernel with ZERO intermediate HBM store/load, followed by
the standard MLIR optimization pipeline (Canonicalize -> HoistScalarAddPtr -> FMAFusion -> CSE -> DCE).
"""

from __future__ import annotations

import copy

from minitriton.ir.ops import Function, Module, Op, Value
from minitriton.passes.pass_manager import PassManager
from minitriton.passes.ttir import run_ttir_pipeline


def _root_param_name(val: Value) -> str:
    cur = val
    while cur.defining_op is not None:
        if cur.defining_op.opcode in ("tt.splat", "tt.addptr"):
            cur = cur.defining_op.operands[0]
        else:
            break
    return cur.name.lstrip("%")


def fuse_ttir_kernels(
    producer: Module,
    consumer: Module,
    *,
    intermediate_param: str,
    fused_name: str | None = None,
) -> tuple[Module, PassManager]:
    """Fuse `producer` -> `consumer` by eliminating the intermediate HBM buffer `intermediate_param`."""
    prod = copy.deepcopy(producer)
    cons = copy.deepcopy(consumer)

    p_fn = prod.function
    c_fn = cons.function
    inter = intermediate_param.lstrip("%")

    # 1. Locate producer's `tt.store` to `intermediate_param`
    prod_store_op: Op | None = None
    for op in p_fn.body.ops:
        if op.opcode == "tt.store" and _root_param_name(op.operands[0]) == inter:
            prod_store_op = op
            break
    if prod_store_op is None:
        raise ValueError(f"Producer '{p_fn.name}' does not store to '{inter}'")
    produced_value = prod_store_op.operands[1]

    # 2. Locate consumer's `tt.load` from `intermediate_param`
    cons_load_op: Op | None = None
    for op in c_fn.body.ops:
        if op.opcode == "tt.load" and _root_param_name(op.operands[0]) == inter:
            cons_load_op = op
            break
    if cons_load_op is None or cons_load_op.result is None:
        raise ValueError(f"Consumer '{c_fn.name}' does not load from '{inter}'")

    # 3. Build merged Function parameters (dropping intermediate_param, deduplicating shared params by name)
    fused_fn = Function(name=fused_name or f"{p_fn.name}_fused_{c_fn.name}")
    param_by_name: dict[str, Value] = {}
    val_map: dict[int, Value] = {}

    for p in p_fn.params:
        pname = p.name.lstrip("%")
        if pname == inter:
            continue
        new_p = Value(name=p.name, ty=p.ty, attrs=dict(p.attrs))
        fused_fn.params.append(new_p)
        param_by_name[pname] = new_p
        val_map[id(p)] = new_p

    for p in c_fn.params:
        pname = p.name.lstrip("%")
        if pname == inter:
            continue
        if pname in param_by_name:
            val_map[id(p)] = param_by_name[pname]
        else:
            new_p = Value(name=p.name, ty=p.ty, attrs=dict(p.attrs))
            fused_fn.params.append(new_p)
            param_by_name[pname] = new_p
            val_map[id(p)] = new_p

    # 4. Clone producer ops (excluding the intermediate store, dead ptr ops for `inter`, and tt.return)
    prod_skipped: set[int] = {id(p) for p in p_fn.params if p.name.lstrip("%") == inter}
    for op in p_fn.body.ops:
        if op is prod_store_op or op.opcode == "tt.return":
            continue
        if any(id(v) in prod_skipped for v in op.operands):
            if op.result is not None:
                prod_skipped.add(id(op.result))
            continue
        mapped_operands = [val_map[id(v)] for v in op.operands]
        new_op = fused_fn.add_op(
            op.opcode,
            mapped_operands,
            result_ty=op.result.ty if op.result is not None else None,
            attrs=dict(op.attrs),
        )
        if op.result is not None and new_op.result is not None:
            val_map[id(op.result)] = new_op.result

    # Wire consumer's `tt.load` result directly to producer's computed SSA value!
    val_map[id(cons_load_op.result)] = val_map[id(produced_value)]

    # 5. Clone consumer ops (skipping intermediate load and any dead pointer ops referencing `inter`)
    skipped_vals: set[int] = {id(p) for p in c_fn.params if p.name.lstrip("%") == inter}
    for op in c_fn.body.ops:
        if op is cons_load_op:
            continue
        if any(id(v) in skipped_vals for v in op.operands):
            if op.result is not None:
                skipped_vals.add(id(op.result))
            continue
        mapped_operands = [val_map[id(v)] for v in op.operands]
        new_op = fused_fn.add_op(
            op.opcode,
            mapped_operands,
            result_ty=op.result.ty if op.result is not None else None,
            attrs=dict(op.attrs),
        )
        if op.result is not None and new_op.result is not None:
            val_map[id(op.result)] = new_op.result

    raw_fused = Module(function=fused_fn)
    return run_ttir_pipeline(raw_fused)
