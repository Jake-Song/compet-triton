"""Layer 6 (NPU): Executable functional + cycle-model NPU simulator runtime.

Simulates an explicit TPU/NPU core executing the scheduled VLIW bundles:
- Allocates a real `bytearray` representing the on-chip VMEM SRAM scratchpad.
- Executes `DMA.LD.ASYNC`, `VPU.V*.F32`, and `DMA.ST.ASYNC` at their statically compiled
  VMEM byte offsets, verifying zero-overlap ping-pong double buffering.
- Tracks both unpipelined (sequential) and VLIW-pipelined cycle counts so learners can
  observe how DMA double-buffering hides HBM memory latency without GPU warp switching.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from minitriton.ir.elementwise import operand_roles
from minitriton.npu.events import EventEngine, NPUEvent, NPUResourceStats

if TYPE_CHECKING:
    from minitriton.npu.compiler import CompiledNPUKernel


def _sigmoid(x):
    magnitude = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0, magnitude) / (1.0 + magnitude)


_VPU = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide,
    "max": np.maximum, "min": np.minimum, "pow": np.power, "fma": lambda a, b, c: a * b + c,
    "cmplt": lambda a, b: np.where(a < b, 1.0, 0.0).astype(np.float32),
    "cmple": lambda a, b: np.where(a <= b, 1.0, 0.0).astype(np.float32),
    "cmpgt": lambda a, b: np.where(a > b, 1.0, 0.0).astype(np.float32),
    "cmpge": lambda a, b: np.where(a >= b, 1.0, 0.0).astype(np.float32),
    "cmpeq": lambda a, b: np.where(a == b, 1.0, 0.0).astype(np.float32),
    "cmpne": lambda a, b: np.where(a != b, 1.0, 0.0).astype(np.float32),
    "select": lambda c, a, b: np.where(c != 0.0, a, b),
    "abs": np.abs, "neg": np.negative, "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
    "rsqrt": lambda x: 1.0 / np.sqrt(x), "tanh": np.tanh, "sigmoid": _sigmoid,
    "reduce_sum": np.sum, "reduce_mean": np.mean, "reduce_max": np.max, "reduce_min": np.min,
}


@dataclass(frozen=True)
class NPUSimStats:
    blocks_executed: int
    vliw_cycles: int
    unpipelined_cycles: int
    dma_bytes_read: int
    dma_bytes_written: int
    vpu_vector_ops: int
    vmem_used_bytes: int
    vmem_capacity_bytes: int
    spill_storage_bytes: int = 0
    spill_bytes_written: int = 0
    spill_bytes_read: int = 0
    spill_cycles: int = 0
    input_reread_bytes: int = 0
    bank_read_stall_cycles: int = 0
    bank_write_stall_cycles: int = 0
    dma_queue_stall_cycles: int = 0
    resource_stats: tuple[NPUResourceStats, ...] = ()
    timeline: tuple[NPUEvent, ...] = field(default=(), repr=False, compare=False)

    @property
    def pipeline_speedup(self) -> float:
        return self.unpipelined_cycles / max(1, self.vliw_cycles)


class NPURuntime:
    """Execute the compiled vector kernel on a simulated HBM + VMEM + DMA + VPU core."""

    @staticmethod
    def _to_host_f32(arg: Any) -> tuple[np.ndarray, Any | None]:
        """Return a writable host float32 numpy view/copy plus optional original torch tensor."""
        if hasattr(arg, "detach") and hasattr(arg, "cpu") and hasattr(arg, "numpy"):
            return arg.detach().cpu().numpy().astype(np.float32, copy=True), arg
        if isinstance(arg, np.ndarray):
            return arg, None
        raise TypeError(f"Unsupported HBM tensor argument: {type(arg)}")

    def execute(
        self,
        compiled: CompiledNPUKernel,
        grid: tuple[int, int, int],
        runtime_args: list[Any],
        *,
        trace: bool = False,
    ) -> NPUSimStats:
        module = compiled.ir
        slots = module.slot_map()
        target = module.target
        vmem_cap = target.vmem_size_bytes
        vpu_width = target.vpu_width
        dma_bw = target.dma_bytes_per_cycle
        dma_startup = target.dma_startup_cycles
        vpu_lat = target.vpu_op_latency
        sram = target.sram
        penalty = target.bank_conflict_penalty
        bank_read = bank_write = 0

        # Bind HBM tensors and scalar args by parameter name
        arg_map = dict(zip(compiled.runtime_param_names, runtime_args, strict=True))
        hbm: dict[str, np.ndarray] = {}
        torch_outputs: dict[str, Any] = {}
        written_params = {
            op.attrs["hbm_param"]
            for bundle in module.vliw_bundles for op in bundle.dma_stores
            if "hbm_param" in op.attrs
        }

        for pname in module.hbm_params:
            arr, orig_torch = self._to_host_f32(arg_map[pname])
            hbm[pname] = arr
            if orig_torch is not None and pname in written_params:
                torch_outputs[pname] = orig_torch

        length_param = module.length_param
        n_elements = int(arg_map[length_param]) if length_param is not None else None

        # Allocate actual on-chip VMEM scratchpad memory (`bytearray`)
        vmem = bytearray(vmem_cap)
        scratch = bytearray(module.memory_plan.spill_bytes if module.memory_plan else 0)
        spill_read = spill_written = spill_cycles = reread = 0

        def transfer_region(op, block_base):
            n = op["tile_elems"]
            if op.get("scalar") or op.get("broadcast_row"):
                row = block_base // module.block_size
                return hbm[op["hbm_param"]][row:row + 1]
            start = (0 if op.get("repeat") else block_base) + op["tile_offset"]
            valid = n if n_elements is None else max(0, min(n, n_elements - start))
            if "spill_offset" in op:
                offset = op["spill_offset"]
                if offset < 0 or offset + 4 * n > len(scratch) or offset % 4:
                    raise MemoryError("HBM spill buffer out of bounds")
                return np.frombuffer(scratch, dtype=np.float32, count=valid, offset=offset)
            return hbm[op["hbm_param"]][start:start + valid]

        def vmem_view(offset: int, n: int) -> np.ndarray:
            end = offset + n * 4
            if offset < 0 or end > vmem_cap:
                raise MemoryError(f"VMEM out-of-bounds access: [{offset}, {end}) > {vmem_cap}")
            return np.frombuffer(vmem, dtype=np.float32, count=n, offset=offset)

        engine = EventEngine(trace=trace, dma_channels=target.dma_channels,
                             dma_queue_depth=target.dma_queue_depth)
        dma_bytes_read = 0
        dma_bytes_written = 0
        vpu_vector_ops = 0

        num_blocks = int(grid[0]) * int(grid[1]) * int(grid[2])

        for pid in range(num_blocks):
            block_base = pid * module.block_size

            for bundle in module.vliw_bundles:
                # All units issue from the same cursor. The engine serializes
                # operations on each unit and the barrier retires the bundle.
                step = bundle.step_idx

                # Snapshot reads/writes within a VLIW bundle (in hardware, all units read
                # their disjoint ping-pong VMEM slots concurrently before SYNC.BARRIER).
                # 1. Execute VPU ops on current slot
                for op in bundle.vpu_ops:
                    vop = op.attrs
                    n = vop["tile_elems"]
                    dst_offset = slots[vop["vmem_dst"]].offset_bytes
                    dst = vmem_view(dst_offset, n)
                    opc = op.opcode
                    sources = []

                    def read_arg(role: str) -> np.ndarray:
                        if f"imm_{role}" in vop:
                            return np.full(n, float(vop[f"imm_{role}"]), dtype=np.float32)
                        offset = slots[vop[f"vmem_{role}"]].offset_bytes
                        sources.append(offset)
                        return vmem_view(offset, n).copy()

                    name = opc.removeprefix("npu.vpu_")
                    args = [read_arg(role) for role in operand_roles(opc)]
                    # Invalid tail lanes do not participate in a block reduction.
                    reduce = name.startswith("reduce_")
                    if reduce and n_elements is not None:
                        args[0] = args[0][:max(0, n_elements - block_base)]
                    with np.errstate(all="ignore"):
                        dst[:] = 0 if reduce and not len(args[0]) else _VPU[name](*args)
                    n_vec_insts = math.ceil(n / vpu_width)
                    if reduce:
                        n_vec_insts += (min(n, vpu_width) - 1).bit_length()
                    vpu_vector_ops += n_vec_insts
                    stalls = 0
                    if sram:
                        read = penalty * sram.contiguous(sources, n, width=vpu_width)
                        write = penalty * sram.contiguous([dst_offset], n, write=True, width=vpu_width)
                        bank_read += read
                        bank_write += write
                        stalls = read + write
                    engine.issue(0, "VPU", opc, vpu_lat + n_vec_insts + stalls, asynchronous=True,
                                 block=pid, bundle=step, bank_stall_cycles=stalls)

                # 2. Store to the output or a private HBM spill slot.
                for op in bundle.dma_stores:
                    st = op.attrs
                    src_offset = slots[st["vmem_src"]].offset_bytes
                    region = transfer_region(st, block_base)
                    if len(region):
                        region[:] = vmem_view(src_offset, len(region))
                        nbytes = len(region) * 4
                        cycles = dma_startup + math.ceil(nbytes / dma_bw)
                        dma_bytes_written += nbytes
                        stalls = penalty * sram.contiguous([src_offset], len(region)) if sram else 0
                        bank_read += stalls
                        cycles += stalls
                        engine.issue(0, "DMA_ST", op.opcode, cycles, asynchronous=True,
                                     block=pid, bundle=step, nbytes=nbytes, bank_stall_cycles=stalls)
                        if "spill_offset" in st:
                            spill_written += nbytes
                            spill_cycles += cycles

                # 3. Read an input or restore a spilled value, masking the tail.
                for op in bundle.dma_loads:
                    ld = op.attrs
                    dst_offset = slots[ld["vmem_dst"]].offset_bytes
                    region = transfer_region(ld, block_base)
                    dst = vmem_view(dst_offset, ld["tile_elems"])
                    dst.fill(float(ld.get("other", 0.0)))
                    if len(region):
                        if ld.get("broadcast_row"):
                            dst[:] = region[0]
                        else:
                            dst[:len(region)] = region
                        nbytes = len(region) * 4
                        cycles = dma_startup + math.ceil(nbytes / dma_bw)
                        dma_bytes_read += nbytes
                        stalls = (penalty * sram.contiguous([dst_offset], len(region), write=True)
                                  if sram else 0)
                        bank_write += stalls
                        cycles += stalls
                        opcode = "npu.reread" if ld.get("reread") else op.opcode
                        engine.load(0, opcode, cycles, block=pid, bundle=step,
                                    nbytes=nbytes, bank_stall_cycles=stalls)
                        if "spill_offset" in ld:
                            spill_read += nbytes
                            spill_cycles += cycles
                        if ld.get("reread"):
                            reread += nbytes

                engine.barrier((0,))

        # Copy results back into original PyTorch tensors (CPU or CUDA) if applicable
        for pname, orig_torch in torch_outputs.items():
            import torch

            orig_torch.copy_(torch.from_numpy(hbm[pname]).to(device=orig_torch.device, dtype=orig_torch.dtype))

        resources = engine.resource_stats
        return NPUSimStats(
            blocks_executed=num_blocks,
            vliw_cycles=engine.core_cycles[0],
            unpipelined_cycles=sum(unit.busy_cycles for unit in resources if unit.resource != "CTRL"),
            dma_queue_stall_cycles=engine.queue_stalls,
            dma_bytes_read=dma_bytes_read,
            dma_bytes_written=dma_bytes_written,
            vpu_vector_ops=vpu_vector_ops,
            vmem_used_bytes=module.total_vmem_bytes,
            vmem_capacity_bytes=vmem_cap,
            spill_storage_bytes=len(scratch),
            spill_bytes_written=spill_written,
            spill_bytes_read=spill_read,
            spill_cycles=spill_cycles,
            input_reread_bytes=reread,
            bank_read_stall_cycles=bank_read,
            bank_write_stall_cycles=bank_write,
            resource_stats=resources,
            timeline=engine.timeline,
        )
