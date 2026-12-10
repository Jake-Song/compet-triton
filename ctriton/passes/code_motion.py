"""Live-range shrinking code motion pass: sinks read-only tt.load ops past reductions to cut register pressure."""

from __future__ import annotations

from ctriton.ir.ops import Block, Function, Op, Value
from ctriton.passes.pipeline import Pass
from ctriton.target.sm75 import SM75Target


class CodeMotionPass(Pass):
    """Sinks pure tt.load (and its single-use address/cast chain) past tt.reduce to minimize live registers.

    In LayerNorm / RMSNorm, weights `w` and `bias` are often loaded at the top of the kernel
    before the mean/var reductions, even though they are only consumed in the epilogue.
    Sinking them past `tt.reduce` keeps them out of registers during the reduction, preventing
    Turing sm_75 from crossing its 64-register occupancy cliff.
    """

    name = "code_motion"

    def run(self, fn: Function, target: SM75Target) -> bool:
        if fn.attrs.get("has_dot"):
            return False
        return self._sink_loads_in_block(fn.body)

    def _sink_loads_in_block(self, block: Block) -> bool:
        ops = block.ops
        # Collect indices of memory-writing ops (stores / atomics) and reductions
        store_indices = [
            idx for idx, op in enumerate(ops)
            if op.opcode in ("tt.store", "tt.atomic_rmw") or op.regions
        ]
        reduce_indices = [idx for idx, op in enumerate(ops) if op.opcode == "tt.reduce"]
        if not reduce_indices:
            return False

        changed = False
        # Iteratively find tt.load ops that sit before a tt.reduce whose earliest use is after that reduce
        # (and with no intervening store/atomic)
        for _ in range(16):
            moved_one = False
            ops = block.ops
            op_to_idx = {op: idx for idx, op in enumerate(ops)}
            store_indices = [
                idx for idx, op in enumerate(ops)
                if op.opcode in ("tt.store", "tt.atomic_rmw", "scf.for", "scf.if")
            ]
            reduce_indices = [idx for idx, op in enumerate(ops) if op.opcode == "tt.reduce"]

            for op in list(ops):
                if op.opcode != "tt.load":
                    continue
                cur_idx = op_to_idx[op]
                res = op.result
                if not res.uses:
                    continue
                # Check if all uses are in this same block
                if any(u.parent_block is not block for u in res.uses):
                    continue
                first_use_idx = min(op_to_idx[u] for u in res.uses)

                # Must cross at least one tt.reduce to be worth sinking
                crossed_reduce = any(cur_idx < r_idx < first_use_idx for r_idx in reduce_indices)
                if not crossed_reduce:
                    continue

                # Must NOT cross any store/atomic/loop (preserve memory ordering)
                crossed_store = any(cur_idx < s_idx < first_use_idx for s_idx in store_indices)
                if crossed_store:
                    continue

                # Also sink single-use pure address-computation producers (addptr/splat) if possible
                chain: list[Op] = [op]
                ptr_op = op.operands[0].defining_op
                if (
                    ptr_op is not None
                    and ptr_op.parent_block is block
                    and ptr_op.opcode == "tt.addptr"
                    and len(ptr_op.result.uses) == 1
                ):
                    chain.insert(0, ptr_op)
                    base_op = ptr_op.operands[0].defining_op
                    if (
                        base_op is not None
                        and base_op.parent_block is block
                        and base_op.opcode == "tt.splat"
                        and len(base_op.result.uses) == 1
                    ):
                        chain.insert(0, base_op)

                anchor = ops[first_use_idx]
                for mop in chain:
                    block.ops.remove(mop)
                for mop in chain:
                    block.insert_before(anchor, mop)

                moved_one = True
                changed = True
                break

            if not moved_one:
                break

        return changed
