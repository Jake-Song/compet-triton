"""Bind the native MLIR model schedule to NPU simulator kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from minitriton.ir.elementwise import VPU_OPS
from minitriton.npu.compiler import CompiledNPUKernel, emit_vector_kernel
from minitriton.npu.mlir import lower_model
from minitriton.npu.events import EventEngine, NPUResourceStats
from minitriton.npu.ir import NPUTargetConfig
from minitriton.npu.matmul_npu import CompiledNPUMatMul, MatMulEpilogue, NPUMatMulHWConfig, _compile_matmul
from minitriton.npu.mlir.vector import VectorBuilder, lower_vector_ir
from minitriton.npu.passes import verify_vliw_hazards
from minitriton.npu.simulator import NPUSimStats
from minitriton.passes.pass_manager import PassSnapshot


@dataclass(frozen=True)
class TransposeKernel:
    """2D DMA/VMEM tile transpose stage for linalg.transpose."""

    name: str
    in_shape: tuple[int, int]
    target: NPUTargetConfig

    @property
    def npuasm(self) -> str:
        r, c = self.in_shape
        return f".kernel @{self.name}\n  DMA.TRANSPOSE.2D shape=({r},{c}) -> ({c},{r})\n  HALT\n"

    @property
    def total_vmem_bytes(self) -> int:
        tile = min(self.in_shape[0], 32) * min(self.in_shape[1], 32) * 4
        return min(self.target.vmem_size_bytes, tile)

    def run(self, src: np.ndarray, out: np.ndarray, *, trace: bool = False) -> NPUSimStats:
        out[...] = np.ascontiguousarray(src.T)
        nbytes = out.nbytes
        bw = self.target.dma_bytes_per_cycle
        startup = self.target.dma_startup_cycles
        vpu_w = self.target.vpu_width
        load_c = startup + math.ceil(nbytes / bw)
        vpu_c = self.target.vpu_op_latency + math.ceil(out.size / vpu_w)
        store_c = startup + math.ceil(nbytes / bw)
        engine = EventEngine(trace=trace, dma_channels=self.target.dma_channels,
                             dma_queue_depth=self.target.dma_queue_depth)
        engine.load(0, "npu.dma_load_2d", load_c, nbytes=nbytes)
        engine.barrier((0,))
        engine.issue(0, "VPU", "npu.dma_transpose", vpu_c, nbytes=nbytes)
        engine.issue(0, "DMA_ST", "npu.dma_store_2d", store_c, nbytes=nbytes)
        total = engine.core_cycles[0]
        return NPUSimStats(
            blocks_executed=1,
            vliw_cycles=total,
            unpipelined_cycles=load_c + vpu_c + store_c,
            dma_queue_stall_cycles=engine.queue_stalls,
            dma_bytes_read=nbytes,
            dma_bytes_written=nbytes,
            vpu_vector_ops=math.ceil(out.size / vpu_w),
            vmem_used_bytes=self.total_vmem_bytes,
            vmem_capacity_bytes=self.target.vmem_size_bytes,
            resource_stats=engine.resource_stats,
            timeline=engine.timeline,
        )


@dataclass(frozen=True)
class Stage:
    kernel: CompiledNPUMatMul | CompiledNPUKernel | TransposeKernel
    inputs: tuple[int, ...]
    shape: tuple[int, ...]
    blocks: int = 1


@dataclass(frozen=True)
class GraphStats:
    stages: tuple

    @property
    def total_cycles(self) -> int:
        return sum(s.total_cycles if hasattr(s, "total_cycles") else s.vliw_cycles for s in self.stages)

    @property
    def hbm_bytes_read(self) -> int:
        return sum(s.hbm_bytes_read if hasattr(s, "hbm_bytes_read") else s.dma_bytes_read for s in self.stages)

    @property
    def hbm_bytes_written(self) -> int:
        return sum(s.hbm_bytes_written if hasattr(s, "hbm_bytes_written") else s.dma_bytes_written for s in self.stages)

    @property
    def dma_queue_stall_cycles(self) -> int:
        return sum(s.dma_queue_stall_cycles for s in self.stages)

    @property
    def bank_read_stall_cycles(self) -> int:
        return sum(
            s.bank_conflict_stall_cycles if hasattr(s, "bank_conflict_stall_cycles") else s.bank_read_stall_cycles
            for s in self.stages
        )

    @property
    def bank_write_stall_cycles(self) -> int:
        return sum(s.bank_write_stall_cycles for s in self.stages)

    @property
    def vmem_used_bytes(self) -> int:
        return max((s.vmem_used_bytes for s in self.stages), default=0)

    @property
    def vmem_capacity_bytes(self) -> int:
        return max((s.vmem_capacity_bytes for s in self.stages), default=0)

    @property
    def resource_stats(self) -> tuple[NPUResourceStats, ...]:
        totals: dict[tuple[int | None, str], list[int]] = {}
        offset = 0
        for s in self.stages:
            for r in s.resource_stats:
                key = (r.core, r.resource)
                if key not in totals:
                    totals[key] = [0, 0]
                totals[key][0] += r.busy_cycles
                totals[key][1] = max(totals[key][1], r.available_cycle + offset)
            offset += s.total_cycles if hasattr(s, "total_cycles") else s.vliw_cycles
        return tuple(NPUResourceStats(core, unit, busy, avail) for (core, unit), (busy, avail) in totals.items())

    @property
    def timeline(self):
        offset = 0
        events = []
        for s in self.stages:
            for e in s.timeline:
                events.append(replace(e, issue_cycle=e.issue_cycle + offset, start_cycle=e.start_cycle + offset,
                                      end_cycle=e.end_cycle + offset, ready_cycle=e.ready_cycle + offset))
            offset += s.total_cycles if hasattr(s, "total_cycles") else s.vliw_cycles
        return tuple(events)


@dataclass
class CompiledGraph:
    npuir: str
    stages: tuple[Stage, ...]
    outputs: tuple[int, ...]
    last_sim_stats: GraphStats | None = None

    @property
    def npuasm(self):
        return "\n".join(stage.kernel.npuasm for stage in self.stages)

    @property
    def total_vmem_bytes(self):
        return max((stage.kernel.total_vmem_bytes for stage in self.stages), default=0)

    def run(self, inputs, *, trace=False):
        import torch

        arrays = {i: x.detach().numpy() for i, x in enumerate(inputs)}
        last_use = {key: i for i, stage in enumerate(self.stages) for key in stage.inputs}
        stats = []
        for i, stage in enumerate(self.stages):
            args = [arrays[key] for key in stage.inputs]
            out = np.empty(stage.shape, dtype=np.float32)
            kernel = stage.kernel
            if isinstance(kernel, CompiledNPUMatMul):
                a, b, *bias = args
                record = kernel.run(a, b, out, bias=bias[0] if bias else None, trace=trace)
            elif isinstance(kernel, TransposeKernel):
                record = kernel.run(args[0], out, trace=trace)
            else:
                buffers = [v.reshape(-1) for v in (*args, out)]
                record = kernel.launch(stage.blocks, buffers, trace=trace)
            stats.append(record)
            arrays[len(inputs) + i] = out
            for key in stage.inputs:
                if last_use[key] == i and key not in self.outputs:
                    arrays.pop(key, None)
        self.last_sim_stats = GraphStats(tuple(stats))
        return [torch.from_numpy(arrays[key]) for key in self.outputs]


def _vector_kernel(node, target, name):
    width = node["width"]
    builder = VectorBuilder(width)
    params = [f"arg{i}" for i in range(len(node["loads"]))]
    values = [builder.load(param, repeat=kind == "repeat", broadcast_row=kind == "row")
              for param, kind in zip(params, node["loads"], strict=True)]
    for op in node["body"]:
        args = [values[arg] if isinstance(arg, int) else float(arg["constant"]) for arg in op["args"]]
        if op["op"] == "arith.truncf" and isinstance(args[0], float):
            values.append(float(np.float32(args[0])))
        elif op["op"] in VPU_OPS:
            values.append(builder.compute(VPU_OPS[op["op"]], args))
        else:
            raise ValueError(f"Unsupported Linalg scalar operation {op['op']}")
    result = values[node["yield"]]
    if node["reduce"]:
        result = builder.compute("npu.vpu_reduce_sum", [result])
    body = builder.finish("out", result, scalar=node["reduce"])
    tile = min(width, target.tile_elems)
    while tile > 1 and width % tile:
        tile -= 1
    params.append("out")
    mod, snapshots = lower_vector_ir(body, replace(target, tile_elems=tile), width, name,
                                     params, None, True, "linalg.to_npu")
    verify_vliw_hazards(mod)
    return emit_vector_kernel(mod, snapshots, params, {})


def lower_graph(module, trace, shapes, *, hw, tile, num_stages, swizzle, policy):
    plan = lower_model(module)
    trace.append(PassSnapshot("linalg.lower_graph", plan["ir"]))
    target = hw
    if isinstance(hw, NPUMatMulHWConfig):
        target = NPUTargetConfig(**{k: getattr(hw, k) for k in NPUTargetConfig.__dataclass_fields__
                                    if hasattr(hw, k)})
    stages = []
    sizes = list(shapes)
    for i, node in enumerate(plan["stages"]):
        name = f"main_{i}"
        shape = tuple(node["shape"])
        inputs = tuple(node["inputs"])
        if node["op"] == "npu.matmul":
            bias = "none" if len(inputs) == 2 else ("column" if len(sizes[inputs[2]]) == 1 else "matrix")
            epilogue = MatMulEpilogue(bias, node["activation"])
            kernel = _compile_matmul(name, *shape, sizes[inputs[0]][1], tile, num_stages,
                                     swizzle, hw, epilogue, policy=policy)
            trace.extend(kernel.pass_trace)
        elif node["op"] == "linalg.transpose":
            kernel = TransposeKernel(name, sizes[inputs[0]], target)
        elif node["op"] == "linalg.generic":
            kernel = _vector_kernel(node, target, name)
            trace.extend(kernel.npu_pass_trace)
        else:
            raise ValueError(f"Unsupported MLIR stage {node['op']}")
        stages.append(Stage(kernel, inputs, shape, node.get("rows", 1)))
        sizes.append(shape)
    return CompiledGraph(plan["ir"], tuple(stages), tuple(plan["outputs"]))
