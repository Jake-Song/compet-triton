"""Partition static TTIR at MXU/transpose boundaries. Fuse each VPU expression into a single SSA kernel."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from minitriton.conversion.tiles import TileLaunch
from minitriton.conversion.ttir_to_matmul import MatrixOptions, validate_matrix_buffer
from minitriton.ir.elementwise import VPU_OPS
from minitriton.ir.ops import Module, Value
from minitriton.ir.types import F32, PointerType, TensorType, dot_type
from minitriton.npu.events import EventEngine, NPUResourceStats
from minitriton.npu.ir import NPUTargetConfig
from minitriton.npu.matmul_npu import CompiledNPUMatMul, MatMulEpilogue, NPUMatMulHWConfig
from minitriton.npu.mlir.vector import VectorBuilder, lower_vector_ir
from minitriton.npu.passes import verify_vliw_hazards
from minitriton.npu.simulator import NPURuntime, NPUSimStats
from minitriton.passes.pass_manager import PassSnapshot


@dataclass(frozen=True)
class TransposeKernel:
    """2D DMA/VMEM tile transpose stage for tt.trans inside multi-stage graphs."""

    name: str
    in_shape: tuple[int, int]
    out_shape: tuple[int, int]
    target: NPUTargetConfig

    @property
    def npuir(self) -> str:
        r, c = self.in_shape
        return (
            f"func.func @{self.name}(%in: tensor<{r}x{c}xf32>) -> tensor<{c}x{r}xf32> {{\n"
            f'  %out = "npu.dma_transpose"(%in) : (tensor<{r}x{c}xf32>) -> tensor<{c}x{r}xf32>\n'
            f"  return %out : tensor<{c}x{r}xf32>\n"
            f"}}"
        )

    @property
    def npuasm(self) -> str:
        r, c = self.in_shape
        return f".kernel @{self.name}\n  DMA.TRANSPOSE.2D shape=({r},{c}) -> ({c},{r})\n  HALT\n"

    @property
    def npu_pass_trace(self) -> list[PassSnapshot]:
        return [PassSnapshot("ttir.lower_transpose", self.npuir)]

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
    kernel: Any
    inputs: tuple[str, ...]
    output: str
    shape: tuple[int, ...]
    blocks: int = 1
    has_bias: bool = False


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
    name: str
    stages: tuple[Stage, ...]
    runtime_param_names: list[str]
    shapes: dict[str, tuple[int, ...]]
    outputs: tuple[tuple[str, str], ...]
    constexprs: dict
    raw_ttir: str
    ttir: str
    ttir_pass_trace: list[PassSnapshot]
    python_source: str
    python_ast: str
    tile_launch: TileLaunch | None = None
    last_sim_stats: GraphStats | None = None

    @property
    def output(self) -> str:
        return self.outputs[-1][1]

    @property
    def npu_pass_trace(self):
        return [p for s in self.stages for p in
                (s.kernel.pass_trace if isinstance(s.kernel, CompiledNPUMatMul) else s.kernel.npu_pass_trace)]

    @property
    def npuasm(self):
        return "\n".join(s.kernel.npuasm for s in self.stages)

    @property
    def npuir(self):
        return "\n".join(s.kernel.npuir for s in self.stages)

    @property
    def total_vmem_bytes(self):
        return max(s.kernel.total_vmem_bytes for s in self.stages)

    def launch(self, grid, runtime_args, sync=True, *, trace=False):
        if self.tile_launch:
            self.tile_launch.validate(grid, runtime_args)
        elif grid not in (1, (1,), (1, 1), (1, 1, 1)):
            raise ValueError("Whole-tensor programs require grid (1,)")
        args = dict(zip(self.runtime_param_names, runtime_args, strict=True))
        arrays = {}
        for key, shape in self.shapes.items():
            arg = args[key]
            validate_matrix_buffer(arg)
            if tuple(arg.shape) != shape:
                raise ValueError(f"Expected static shape {shape} for {key}")
            arrays[key] = NPURuntime._to_host_f32(arg)[0]

        # Each stage owns a disjoint output until its last consumer or final copy.
        output_keys = {stage_key for stage_key, _ in self.outputs}
        last_use = {key: i for i, s in enumerate(self.stages) for key in s.inputs}
        stats = []
        for i, stage in enumerate(self.stages):
            out = np.empty(stage.shape, dtype=np.float32)
            inputs = [arrays[key] for key in stage.inputs]
            if isinstance(stage.kernel, CompiledNPUMatMul):
                if stage.has_bias:
                    stats.append(stage.kernel.run(inputs[0], inputs[1], out, bias=inputs[2], trace=trace))
                else:
                    stats.append(stage.kernel.run(inputs[0], inputs[1], out, trace=trace))
            elif isinstance(stage.kernel, TransposeKernel):
                stats.append(stage.kernel.run(inputs[0], out, trace=trace))
            else:
                buffers = [v.reshape(-1) for v in (*inputs, out)]
                stats.append(stage.kernel.launch(stage.blocks, buffers, trace=trace))
            arrays[stage.output] = out
            for key in stage.inputs:
                if last_use[key] == i and key not in output_keys:
                    arrays.pop(key, None)

        for stage_key, dest_name in self.outputs:
            result = arrays[stage_key]
            dest = args[dest_name]
            if isinstance(dest, np.ndarray):
                dest[...] = result
            else:
                import torch
                dest.copy_(torch.from_numpy(result).to(device=dest.device))
        self.last_sim_stats = GraphStats(tuple(stats))
        return self.last_sim_stats


def _vector_target(hw, width):
    if isinstance(hw, NPUMatMulHWConfig):
        hw = NPUTargetConfig(**{k: getattr(hw, k) for k in NPUTargetConfig.__dataclass_fields__
                                if hasattr(hw, k)})
    tile = min(width, hw.tile_elems)
    while tile > 1 and width % tile:
        tile -= 1
    return replace(hw, tile_elems=tile)


def _is_row_invariant(value: Value) -> bool:
    """Return True if every path from value to any 2D source crosses a row reduction."""
    seen: set[int] = set()

    def walk(v: Value) -> bool:
        if id(v) in seen:
            return True
        seen.add(id(v))
        op = v.defining_op
        if op is None:
            return not isinstance(v.ty, TensorType)
        if op.opcode in ("arith.constant", "tt.splat"):
            return True
        if op.opcode.startswith("tt.reduce_"):
            return True
        if op.opcode in ("tt.load", "tt.dot", "tt.trans", "tt.broadcast"):
            return False
        if op.opcode in VPU_OPS:
            return all(walk(arg) for arg in op.operands)
        return False

    return walk(value)


def lower_graph(module: Module, hw, options: MatrixOptions, reuse: bool, **artifacts):
    from minitriton.npu.compiler import emit_vector_kernel

    fn = module.function
    stores = [op for op in fn.body.ops if op.opcode == "tt.store"]
    if not stores or any(len(s.operands) != 2 for s in stores):
        raise ValueError("Expected unmasked output store(s)")
    params = {id(p): p.name.lstrip("%") for p in fn.params}
    uses: dict[int, int] = {}
    for op in fn.body.ops:
        for operand in op.operands:
            uses[id(operand)] = uses.get(id(operand), 0) + 1

    shapes = {}
    stages = []
    materialized = {}
    can_matmul = isinstance(hw, NPUMatMulHWConfig)

    def buffer(ptr, shape):
        if id(ptr) not in params or ptr.ty != TensorType(shape, PointerType(F32)):
            raise ValueError(f"Expected a whole FP32 buffer of shape {shape} without offsets")
        key = params[id(ptr)]
        shapes[key] = shape
        return key

    def match_fused_dot(value: Value):
        """Recognize single-use dot [+ bias] [+ relu] so MLPs avoid extra HBM round-trips."""
        if not can_matmul:
            return None
        activation = "none"
        cur = value
        op = cur.defining_op
        if op and op.opcode == "arith.maximumf":
            lhs, rhs = op.operands
            l_op, r_op = lhs.defining_op, rhs.defining_op
            if r_op and r_op.opcode == "arith.constant" and r_op.attrs["value"] == 0:
                inner = lhs
            elif l_op and l_op.opcode == "arith.constant" and l_op.attrs["value"] == 0:
                inner = rhs
            else:
                return None
            if uses.get(id(inner), 0) != 1:
                return None
            activation = "relu"
            cur = inner
            op = cur.defining_op

        bias = None
        bias_mode = "none"
        if op and op.opcode == "arith.addf":
            lhs, rhs = op.operands
            if lhs.defining_op and lhs.defining_op.opcode == "tt.dot" and uses.get(id(lhs), 0) == 1:
                dot_val, bias_cand = lhs, rhs
            elif rhs.defining_op and rhs.defining_op.opcode == "tt.dot" and uses.get(id(rhs), 0) == 1:
                dot_val, bias_cand = rhs, lhs
            else:
                return None
            # Bias must be a direct loaded 2D matrix or broadcast 1D column vector.
            b_op = bias_cand.defining_op
            if (b_op and b_op.opcode == "tt.broadcast"
                    and b_op.operands[0].ty == TensorType((dot_val.ty.shape[1],), F32)
                    and b_op.operands[0].defining_op and b_op.operands[0].defining_op.opcode == "tt.load"):
                bias = b_op.operands[0]
                bias_mode = "column"
            elif (isinstance(bias_cand.ty, TensorType) and bias_cand.ty.shape == dot_val.ty.shape
                  and b_op and b_op.opcode == "tt.load"):
                bias = bias_cand
                bias_mode = "matrix"
            else:
                return None
            cur = dot_val
            op = cur.defining_op

        if not op or op.opcode != "tt.dot" or len(op.operands) != 2:
            return None
        if bias is None and activation == "none":
            return None
        return op.operands[0], op.operands[1], bias, bias_mode, activation

    def produce(value: Value, *, row_scalar_dest: bool = False):
        cache_key = (id(value), row_scalar_dest)
        if cache_key in materialized:
            return materialized[cache_key]
        op = value.defining_op
        if not op or not isinstance(value.ty, TensorType) or value.ty.elem_type != F32:
            raise ValueError("Expected FP32 tensor dataflow")
        shape = value.ty.shape
        if op.opcode == "tt.load":
            if len(op.operands) != 1:
                raise ValueError("Expected an unmasked load")
            return buffer(op.operands[0], shape)

        fused = None if row_scalar_dest else match_fused_dot(value)
        if fused is not None:
            a, b, bias_val, bias_mode, activation = fused
            if dot_type(a.ty, b.ty) != value.ty:
                raise ValueError("Invalid dot result")
            deps = [produce(a), produce(b)]
            if bias_val is not None:
                deps.append(produce(bias_val))
            name = f"{fn.name}_{len(stages)}"
            kernel = options.compile(name, (*shape, a.ty.shape[1]), hw, MatMulEpilogue(bias_mode, activation))
            key = f"%stage{len(stages)}"
            stages.append(Stage(kernel, tuple(deps), key, shape, blocks=1, has_bias=bias_val is not None))
            materialized[cache_key] = key
            return key

        if op.opcode == "tt.dot":
            a, b = op.operands
            if dot_type(a.ty, b.ty) != value.ty:
                raise ValueError("Invalid dot result")
            dependencies = (produce(a), produce(b))
            name = f"{fn.name}_{len(stages)}"
            kernel = options.compile(name, (*shape, a.ty.shape[1]), hw)
            blocks = 1
            has_bias = False
        elif op.opcode == "tt.trans":
            src = op.operands[0]
            if not isinstance(src.ty, TensorType) or len(src.ty.shape) != 2:
                raise ValueError("tt.trans requires a rank-2 tensor")
            dependencies = (produce(src),)
            name = f"{fn.name}_{len(stages)}"
            kernel = TransposeKernel(name, src.ty.shape, shape, _vector_target(hw, max(1, shape[1])))
            blocks = 1
            has_bias = False
        else:
            if len(shape) not in (1, 2) or min(shape) <= 0:
                raise ValueError("Expected nonempty rank-1 or rank-2 pointwise tensors")
            blocks, width = (1, shape[0]) if len(shape) == 1 else shape
            builder = VectorBuilder(width)
            loads, local = {}, {}

            def select(v):
                if id(v) in local:
                    return local[id(v)]
                src = v.defining_op
                if not src:
                    raise ValueError("Expected a loaded tensor or a compile-time constant")
                if src.opcode == "arith.constant":
                    return float(src.attrs["value"])
                if v.ty != value.ty:
                    raise ValueError("Expected identical pointwise tensor shapes")
                if src.opcode in ("tt.dot", "tt.load", "tt.trans", "tt.broadcast") or (
                    v is not value and match_fused_dot(v) is not None
                ):
                    repeat = False
                    broadcast_row = False
                    parent = v
                    if src.opcode == "tt.broadcast":
                        parent = src.operands[0]
                        if parent.ty == TensorType((width,), F32):
                            repeat = True
                        elif len(shape) == 2 and parent.ty == TensorType((blocks, 1), F32):
                            broadcast_row = True
                        else:
                            raise ValueError("Unsupported broadcast shape in pointwise stage")
                    key = produce(parent)
                    load_key = (key, repeat, broadcast_row)
                    if load_key not in loads:
                        loads[load_key] = builder.load(
                            f"arg{len(loads)}", repeat=repeat, broadcast_row=broadcast_row,
                        )
                    result = loads[load_key]
                elif src.opcode in VPU_OPS:
                    result = builder.compute(VPU_OPS[src.opcode], map(select, src.operands))
                else:
                    raise ValueError(f"Unsupported pointwise operation {src.opcode}")
                local[id(v)] = result
                return result

            result = select(value)
            dependencies = tuple(k for k, _, _ in loads)
            names = [f"arg{i}" for i in range(len(loads))] + ["out"]
            scalar = len(shape) == 2 and row_scalar_dest and _is_row_invariant(value)
            if scalar:
                shape = (blocks,)
            body = builder.finish("out", result, scalar=scalar)
            name = f"{fn.name}_{len(stages)}"
            mod, trace = lower_vector_ir(body, _vector_target(hw, width), width, name, names, None,
                                         reuse, "ttir.lower_to_npuir")
            verify_vliw_hazards(mod)
            kernel = emit_vector_kernel(mod, trace, names, {})
            has_bias = False
        key = f"%stage{len(stages)}"
        stages.append(Stage(kernel, dependencies, key, shape, blocks, has_bias=has_bias))
        materialized[cache_key] = key
        return key

    outputs = []
    for store in stores:
        dest, root = store.operands
        row_scalar = (
            isinstance(root.ty, TensorType) and len(root.ty.shape) == 2
            and isinstance(dest.ty, TensorType) and dest.ty == TensorType((root.ty.shape[0],), PointerType(F32))
        )
        stage_key = produce(root, row_scalar_dest=row_scalar)
        expected_shape = (root.ty.shape[0],) if row_scalar and _is_row_invariant(root) else root.ty.shape
        out_name = buffer(dest, expected_shape)
        outputs.append((stage_key, out_name))

    if not stages:
        # Pure copy (e.g., store(out, load(x))) — lower as a single identity VPU/DMA stage.
        raise ValueError("Expected at least one computation stage")
    return CompiledGraph(fn.name, tuple(stages), list(params.values()), shapes, tuple(outputs), **artifacts)
