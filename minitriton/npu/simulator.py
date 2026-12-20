"""Layer 6 (NPU): Executable functional + cycle-model NPU simulator runtime.

Simulates an explicit TPU/NPU core executing the compiled VLIW binary:
- Allocates a real `bytearray` representing the on-chip VMEM SRAM scratchpad.
- Executes `DMA.LD.ASYNC`, `VPU.V*.F32`, and `DMA.ST.ASYNC` at their statically compiled
  VMEM byte offsets, verifying zero-overlap ping-pong double buffering.
- Tracks both unpipelined (sequential) and VLIW-pipelined cycle counts so learners can
  observe how DMA double-buffering hides HBM memory latency without GPU warp switching.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from minitriton.npu.codegen import _BINARY_MAGIC
from minitriton.npu.events import EventEngine, NPUEvent, NPUResourceStats
from minitriton.npu.sram import NPUSRAMConfig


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
    """Executes compiled MiniTriton NPU binaries on a simulated HBM + VMEM + DMA + VPU core."""

    @staticmethod
    def _decode_binary(binary: bytes) -> dict[str, Any]:
        if not binary.startswith(_BINARY_MAGIC):
            raise ValueError("Invalid MiniTriton NPU binary header")
        return json.loads(binary[len(_BINARY_MAGIC) :].decode("utf-8"))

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
        binary: bytes,
        grid: tuple[int, int, int],
        param_names: list[str],
        runtime_args: list[Any],
        *,
        trace: bool = False,
    ) -> NPUSimStats:
        prog = self._decode_binary(binary)
        target = prog["target"]
        block_size = int(prog["block_size"])
        vmem_cap = int(target["vmem_size_bytes"])
        vpu_width = int(target["vpu_width"])
        dma_bw = int(target["dma_bytes_per_cycle"])
        dma_startup = int(target["dma_startup_cycles"])
        vpu_lat = int(target["vpu_op_latency"])
        sram = NPUSRAMConfig(**target["sram"]) if target.get("sram") else None
        penalty = target.get("bank_conflict_penalty", 1)
        bank_read = bank_write = 0

        # Bind HBM tensors and scalar args by parameter name
        arg_map = dict(zip(param_names, runtime_args))
        hbm: dict[str, np.ndarray] = {}
        torch_outputs: dict[str, Any] = {}
        written_params: set[str] = set()

        for b in prog["bundles"]:
            for st in b["dma_stores"]:
                if "hbm_param" in st:
                    written_params.add(st["hbm_param"])

        for pname in prog["hbm_params"]:
            arr, orig_torch = self._to_host_f32(arg_map[pname])
            hbm[pname] = arr
            if orig_torch is not None and pname in written_params:
                torch_outputs[pname] = orig_torch

        length_param = prog["length_param"]
        n_elements = int(arg_map[length_param]) if length_param is not None else None

        # Allocate actual on-chip VMEM scratchpad memory (`bytearray`)
        vmem = bytearray(vmem_cap)
        scratch = bytearray(prog.get("spill_bytes", 0))
        spill_read = spill_written = spill_cycles = reread = 0

        def transfer_region(op, block_base):
            n = op["tile_elems"]
            start = block_base + op["tile_offset"]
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

        engine = EventEngine(trace=trace, dma_channels=target.get("dma_channels", 1),
                             dma_queue_depth=target.get("dma_queue_depth", 0))
        dma_bytes_read = 0
        dma_bytes_written = 0
        vpu_vector_ops = 0

        num_blocks = int(grid[0]) * int(grid[1]) * int(grid[2])

        for pid in range(num_blocks):
            block_base = pid * block_size

            for bundle in prog["bundles"]:
                # All units issue from the same cursor. The engine serializes
                # operations on each unit and the barrier retires the bundle.
                step = bundle["step"]

                # Snapshot reads/writes within a VLIW bundle (in hardware, all units read
                # their disjoint ping-pong VMEM slots concurrently before SYNC.BARRIER).
                # 1. Execute VPU ops on current slot
                for vop in bundle["vpu_ops"]:
                    n = int(vop["tile_elems"])
                    dst = vmem_view(int(vop["dst_offset"]), n)
                    opc = vop["opcode"]

                    def read_arg(role: str) -> np.ndarray:
                        if f"imm_{role}" in vop:
                            return np.full(n, float(vop[f"imm_{role}"]), dtype=np.float32)
                        return vmem_view(int(vop[f"{role}_offset"]), n).copy()

                    if opc == "npu.vpu_fma":
                        dst[:] = read_arg("a") * read_arg("b") + read_arg("c")
                    elif opc == "npu.vpu_add":
                        dst[:] = read_arg("lhs") + read_arg("rhs")
                    elif opc == "npu.vpu_sub":
                        dst[:] = read_arg("lhs") - read_arg("rhs")
                    elif opc == "npu.vpu_mul":
                        dst[:] = read_arg("lhs") * read_arg("rhs")
                    elif opc == "npu.vpu_div":
                        dst[:] = read_arg("lhs") / read_arg("rhs")
                    elif opc == "npu.vpu_max":
                        dst[:] = np.maximum(read_arg("lhs"), read_arg("rhs"))
                    else:
                        raise NotImplementedError(f"Unsupported VPU op: {opc}")
                    n_vec_insts = math.ceil(n / vpu_width)
                    vpu_vector_ops += n_vec_insts
                    stalls = 0
                    if sram:
                        sources = [offset for key, offset in vop.items()
                                   if key.endswith("_offset") and key != "dst_offset"]
                        read = penalty * sram.contiguous(sources, n, width=vpu_width)
                        write = penalty * sram.contiguous([vop["dst_offset"]], n, write=True, width=vpu_width)
                        bank_read += read
                        bank_write += write
                        stalls = read + write
                    engine.issue(0, "VPU", opc, vpu_lat + n_vec_insts + stalls, asynchronous=True,
                                 block=pid, bundle=step, bank_stall_cycles=stalls)

                # 2. Store to the output or a private HBM spill slot.
                for st in bundle["dma_stores"]:
                    region = transfer_region(st, block_base)
                    if len(region):
                        region[:] = vmem_view(st["vmem_offset"], len(region))
                        nbytes = len(region) * 4
                        cycles = dma_startup + math.ceil(nbytes / dma_bw)
                        dma_bytes_written += nbytes
                        stalls = penalty * sram.contiguous([st["vmem_offset"]], len(region)) if sram else 0
                        bank_read += stalls
                        cycles += stalls
                        opcode = "npu.spill" if "spill_offset" in st else "npu.dma_store"
                        engine.issue(0, "DMA_ST", opcode, cycles, asynchronous=True,
                                     block=pid, bundle=step, nbytes=nbytes, bank_stall_cycles=stalls)
                        if "spill_offset" in st:
                            spill_written += nbytes
                            spill_cycles += cycles

                # 3. Read an input or restore a spilled value, masking the tail.
                for ld in bundle["dma_loads"]:
                    region = transfer_region(ld, block_base)
                    dst = vmem_view(ld["vmem_offset"], ld["tile_elems"])
                    dst.fill(0.0)
                    if len(region):
                        dst[:len(region)] = region
                        nbytes = len(region) * 4
                        cycles = dma_startup + math.ceil(nbytes / dma_bw)
                        dma_bytes_read += nbytes
                        stalls = (penalty * sram.contiguous([ld["vmem_offset"]], len(region), write=True)
                                  if sram else 0)
                        bank_write += stalls
                        cycles += stalls
                        opcode = "npu.reload" if "spill_offset" in ld else "npu.dma_load"
                        if ld.get("reread"):
                            opcode = "npu.reread"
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
            vmem_used_bytes=int(prog["total_vmem_bytes"]),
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
