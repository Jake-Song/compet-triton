"""Bind the native MLIR model schedule to NPU simulator kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mininpu import Binary, NPUSimulator, Program, disassemble
from mininpu.stats import GraphStats
from minitriton.conversion.tile_program import CompiledTileProgram
from minitriton.ir.elementwise import VPU_OPS
from minitriton.npu.codegen import machine
from minitriton.npu.compiler import CompiledNPUKernel, emit_vector_kernel
from minitriton.npu.ir import NPUTargetConfig
from minitriton.npu.matmul_npu import (
    CompiledNPUMatMul,
    MatMulEpilogue,
    _compile_matmul,
)
from minitriton.npu.mlir import lower_model
from minitriton.npu.mlir.vector import VectorBuilder, lower_vector_ir
from minitriton.npu.passes import verify_vliw_hazards
from minitriton.passes.pass_manager import PassSnapshot


@dataclass(frozen=True)
class TransposeKernel:
    """2D DMA/VMEM tile transpose stage for linalg.transpose."""

    name: str
    in_shape: tuple[int, int]
    target: NPUTargetConfig

    @property
    def total_vmem_bytes(self):
        return 8 * self.side**2

    @property
    def side(self):
        size = min(32, math.isqrt(self.target.hardware.core.vmem.size_bytes // 8))
        if size == 0:
            raise MemoryError("VMEM overflow in transpose")
        return size

    @property
    def binary(self):
        p = machine(
            self.name,
            self.target,
            ["in", "out"],
            ["out"],
            self.total_vmem_bytes,
            "vector",
            shapes={"in": self.in_shape, "out": self.in_shape[::-1]},
        )
        rows, cols = self.in_shape
        for r in range(0, rows, self.side):
            for c in range(0, cols, self.side):
                shape = (min(self.side, rows - r), min(self.side, cols - c))
                offset = self.total_vmem_bytes // 2
                p.emit("DMA.LD.2D", 0, desc=dict(binding="in", origin=(r, c), shape=shape))
                p.emit("TRANSPOSE", offset, 0, desc=dict(shape=shape[::-1], inputs=[shape], arity=1))
                p.emit("DMA.ST.2D", offset, desc=dict(binding="out", origin=(c, r), shape=shape[::-1]))
        p.emit("HALT")
        return p.encode()

    @property
    def npuasm(self):
        return disassemble(self.binary)


@dataclass(frozen=True)
class Stage:
    kernel: CompiledNPUMatMul | CompiledNPUKernel | CompiledTileProgram | TransposeKernel
    inputs: tuple[int, ...]
    shape: tuple[int, ...]
    blocks: int | tuple[int, ...] = 1


def _link(stages, inputs, outputs, views=()):
    entries = []
    header = dict(name="main", args=list(range(len(inputs))), shapes=inputs, entries=entries, outputs=outputs)
    if views:
        header["views"] = views
    image = Program(header)
    for stage in stages:
        part = Program.decode(stage.kernel.binary)
        h = part.header
        args = [k for k in h["args"] if k not in h["outputs"]]
        entries.append(
            dict(
                start=len(image.code),
                size=len(part.code),
                program=h,
                grid=stage.blocks,
                inputs=dict(zip(args, stage.inputs, strict=True)),
                shape=stage.shape,
            )
        )
        image.code.extend(part.code)
    image.emit("HALT")
    return image.encode()


@dataclass
class CompiledGraph:
    npuir: str
    stages: tuple[Stage, ...]
    outputs: tuple[int, ...]
    binary: Binary
    last_sim_stats: GraphStats | None = None

    @property
    def npuasm(self):
        return disassemble(self.binary)

    @property
    def total_vmem_bytes(self):
        return max((stage.kernel.total_vmem_bytes for stage in self.stages), default=0)

    def run(self, inputs, *, trace=None, check_bits=None, simulation=None):
        import torch

        sim = NPUSimulator().load_binary(self.binary).bind_inputs(*inputs)
        self.last_sim_stats = sim.run(trace=trace, check_bits=check_bits, simulation=simulation)
        return [torch.from_numpy(sim.read_output(key)) for key in self.outputs]


def _vector_kernel(node, target, name):
    width = node["width"]
    builder = VectorBuilder(width)
    params = [f"arg{i}" for i in range(len(node["loads"]))]
    values = [
        builder.load(param, repeat=kind in ("repeat", "scalar"), broadcast_row=kind in ("row", "scalar"))
        for param, kind in zip(params, node["loads"], strict=True)
    ]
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
        result = builder.compute("npu.vpu_reduce_" + node["reduction"], [result])
    body = builder.finish("out", result, scalar=node["reduce"])
    tile = min(width, target.policy.tile_elems)
    while tile > 1 and width % tile:
        tile -= 1
    params.append("out")
    mod, snapshots = lower_vector_ir(
        body, target.with_policy(tile_elems=tile), width, name, params, None, True, "linalg.to_npu"
    )
    verify_vliw_hazards(mod)
    return emit_vector_kernel(mod, snapshots, params, {})


def lower_graph(module, trace, shapes, *, hw, tile, num_stages, swizzle, policy, dsl_inputs=None):
    plan = lower_model(module)
    trace.append(PassSnapshot("linalg.lower_graph", plan["ir"]))
    if dsl_inputs is not None:
        from minitriton.conversion.linalg_to_dsl import compile_dsl_graph
        return compile_dsl_graph(plan, trace, shapes, dsl_inputs, hw, tile, num_stages, swizzle, policy)
    stages = []
    sizes = dict(enumerate(shapes))
    sizes.update({-i: tuple(view["shape"]) for i, view in enumerate(plan["views"], 1)})
    for i, node in enumerate(plan["stages"]):
        name = f"main_{i}"
        shape = tuple(node["shape"])
        inputs = tuple(node["inputs"])
        if node["op"] == "npu.matmul":
            bias = "none" if len(inputs) == 2 else ("column" if len(sizes[inputs[2]]) == 1 else "matrix")
            epilogue = MatMulEpilogue(bias, node["activation"])
            kernel = _compile_matmul(
                name, *shape, sizes[inputs[0]][1], tile, num_stages, swizzle, hw, epilogue, policy=policy
            )
            trace.extend(kernel.pass_trace)
        elif node["op"] == "linalg.transpose":
            kernel = TransposeKernel(name, sizes[inputs[0]], hw)
        elif node["op"] == "linalg.generic":
            kernel = _vector_kernel(node, hw, name)
            trace.extend(kernel.npu_pass_trace)
        else:
            raise ValueError(f"Unsupported MLIR stage {node['op']}")
        stages.append(Stage(kernel, inputs, shape, node.get("rows", 1)))
        sizes[len(shapes) + i] = shape
    return CompiledGraph(
        plan["ir"], tuple(stages), tuple(plan["outputs"]), _link(stages, shapes, plan["outputs"], plan["views"])
    )
