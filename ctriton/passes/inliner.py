"""CompetIR function inliner: inlines private Triton stdlib helper functions (tl.max, tl.sum, tl.zeros, etc.)."""

from __future__ import annotations

from ctriton.ir.ops import Block, Function, Module, Op, Region, Value


def _clone_block(
    src_block: Block,
    val_map: dict[Value, Value],
    host_fn: Function,
) -> list[Op]:
    """Deep-clone all ops in `src_block` using `val_map`, returning cloned ops (excluding final tt.return)."""
    cloned_ops: list[Op] = []
    for op in src_block.ops:
        if op.opcode == "tt.return":
            continue
        new_opnds = [val_map.get(o, o) for o in op.operands]
        new_rnames = [host_fn.fresh_name(f"%{r.name.lstrip('%')}_in") for r in op.results]
        new_regions: list[Region] = []
        for reg in op.regions:
            new_blocks: list[Block] = []
            for blk in reg.blocks:
                nb = Block()
                sub_map = dict(val_map)
                for a in blk.args:
                    na = nb.add_arg(host_fn.fresh_name(f"%{a.name.lstrip('%')}_in"), a.type)
                    na.meta.update(a.meta)
                    sub_map[a] = na
                for sub_op in _clone_block(blk, sub_map, host_fn):
                    nb.append(sub_op)
                new_blocks.append(nb)
            new_regions.append(Region(new_blocks))
        new_op = Op(
            opcode=op.opcode,
            operands=new_opnds,
            result_types=[r.type for r in op.results],
            result_names=new_rnames,
            attrs=dict(op.attrs),
            regions=new_regions,
        )
        for old_r, new_r in zip(op.results, new_op.results):
            new_r.meta.update(old_r.meta)
            val_map[old_r] = new_r
        cloned_ops.append(new_op)
    return cloned_ops


def _inline_block(block: Block, fn_map: dict[str, Function], host_fn: Function) -> bool:
    changed = False
    i = 0
    while i < len(block.ops):
        op = block.ops[i]
        # Recursively inline inside nested regions (e.g., scf.for)
        for reg in op.regions:
            for sub_blk in reg.blocks:
                if _inline_block(sub_blk, fn_map, host_fn):
                    changed = True
        if op.opcode == "tt.call":
            callee_name = op.attrs["callee"]
            if callee_name not in fn_map:
                raise KeyError(f"Inliner could not find callee '{callee_name}'")
            callee = fn_map[callee_name]
            val_map: dict[Value, Value] = {}
            for p, arg in zip(callee.params, op.operands):
                val_map[p] = arg
            inlined_ops = _clone_block(callee.body, val_map, host_fn)
            # Find tt.return operands
            ret_vals: list[Value] = []
            for cop in callee.body.ops:
                if cop.opcode == "tt.return":
                    ret_vals = [val_map.get(o, o) for o in cop.operands]
                    break
            # Insert cloned ops before call
            for iop in inlined_ops:
                block.insert_before(op, iop)
            for old_res, new_res in zip(op.results, ret_vals):
                old_res.replace_all_uses_with(new_res)
            op.erase()
            changed = True
            # Restart from first inserted op in case callee contained nested tt.call
            continue
        i += 1
    return changed


def inline_module(mod: Module) -> Module:
    """Inline all tt.call ops into public kernel function(s) and drop private helpers."""
    fn_map = {f.name: f for f in mod.functions}
    public_fns = [f for f in mod.functions if f.attrs.get("visibility", "public") == "public"]
    if not public_fns:
        public_fns = [mod.functions[0]]
    for fn in public_fns:
        while _inline_block(fn.body, fn_map, fn):
            pass
        # Re-classify tt.reduce combiners now that helper calls inside reduce bodies are inlined
        for op in fn.walk_ops():
            if op.opcode == "tt.reduce" and op.regions:
                for rop in op.regions[0].entry.ops:
                    if rop.opcode in ("arith.addf", "arith.addi"):
                        op.attrs["combiner"] = "add"
                        break
                    if rop.opcode in ("arith.maxnumf", "arith.maximumf", "arith.maxsi", "arith.maxui"):
                        op.attrs["combiner"] = "max"
                        break
                    if rop.opcode in ("arith.minnumf", "arith.minimumf", "arith.minsi", "arith.minui"):
                        op.attrs["combiner"] = "min"
                        break
    mod.functions = public_fns
    return mod
