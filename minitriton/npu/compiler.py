"""Compile MiniTriton TTIR and emit scheduled NPU kernels."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

from minitriton.conversion.tile_program import CompiledTileProgram, lower_tile_program
from minitriton.conversion.tiles import is_canonical_gemm_tile, lift_tiles
from minitriton.conversion.ttir_to_matmul import CompiledDSLMatMul, MatrixOptions, lower_dot
from minitriton.conversion.ttir_graph import CompiledGraph, lower_graph
from minitriton.frontend.ast_to_ttir import ParamSpec, parse_python_to_raw_ttir
from minitriton.ir.ops import Module
from minitriton.ir.types import TensorType
from minitriton.npu.codegen import emit_npu_assembly
from minitriton.npu.ir import NPUModule, NPUTargetConfig, VectorMemoryPlan
from minitriton.npu.matmul_npu import NPUMatMulHWConfig
from minitriton.npu.passes import run_npu_pipeline
from minitriton.npu.simulator import NPURuntime, NPUSimStats
from minitriton.passes.pass_manager import PassSnapshot
from minitriton.passes.ttir import run_ttir_pipeline


@dataclass
class CompiledNPUKernel:
    """A scheduled vector module and its frontend and compilation artifacts."""

    ir: NPUModule
    runtime_param_names: list[str]
    constexprs: dict[str, Any]

    # MiniTriton DSL source and IR, empty for PyTorch.
    python_source: str
    python_ast: str
    raw_ttir: str
    ttir: str
    ttir_pass_trace: list[PassSnapshot]

    # Artifacts shared by both NPU frontends.
    npu_pass_trace: list[PassSnapshot]
    npuasm: str
    last_sim_stats: NPUSimStats | None = None

    @property
    def name(self) -> str:
        return self.ir.kernel_name

    @property
    def target(self) -> NPUTargetConfig:
        return self.ir.target

    @property
    def npuir(self) -> str:
        return self.ir.dump()

    @property
    def total_vmem_bytes(self) -> int:
        return self.ir.total_vmem_bytes

    @property
    def num_bundles(self) -> int:
        return len(self.ir.vliw_bundles)

    @property
    def double_buffered(self) -> bool:
        return self.ir.double_buffered

    @property
    def memory_plan(self) -> VectorMemoryPlan | None:
        return self.ir.memory_plan

    def launch(self, grid: tuple[int, ...] | int, runtime_args: list[Any], sync: bool = True,
               *, trace: bool = False) -> NPUSimStats:
        """Execute VLIW bundles. Set trace=True to retain per-instruction resource timings."""
        if isinstance(grid, int):
            g = (grid, 1, 1)
        elif len(grid) == 1:
            g = (int(grid[0]), 1, 1)
        elif len(grid) == 2:
            g = (int(grid[0]), int(grid[1]), 1)
        else:
            g = (int(grid[0]), int(grid[1]), int(grid[2]))

        stats = NPURuntime().execute(self, g, runtime_args, trace=trace)
        self.last_sim_stats = stats
        return stats


def emit_vector_kernel(
    module: NPUModule,
    snapshots: list[PassSnapshot],
    runtime_param_names: list[str],
    constexprs: dict[str, Any],
    *,
    python_source: str = "",
    python_ast: str = "",
    raw_ttir: str = "",
    ttir: str = "",
    ttir_pass_trace: list[PassSnapshot] | None = None,
) -> CompiledNPUKernel:
    """Package the verified NPU schedule identically for both frontends."""
    return CompiledNPUKernel(
        ir=module,
        runtime_param_names=runtime_param_names,
        constexprs=dict(constexprs),
        python_source=python_source,
        python_ast=python_ast,
        raw_ttir=raw_ttir,
        ttir=ttir,
        ttir_pass_trace=ttir_pass_trace or [],
        npu_pass_trace=snapshots,
        npuasm=emit_npu_assembly(module),
    )


DSLTarget = NPUTargetConfig | NPUMatMulHWConfig | None
DSLKernel = CompiledNPUKernel | CompiledDSLMatMul | CompiledGraph | CompiledTileProgram


def _lower_ttir(module: Module, npu_config: DSLTarget, reuse: bool, options: MatrixOptions, **artifacts) -> DSLKernel:
    if any(op.opcode in ("tt.load_tile", "tt.store_tile") for op in module.function.body.ops):
        if not is_canonical_gemm_tile(module):
            if options != MatrixOptions():
                raise ValueError("Whole-matrix scheduling options apply only to whole-matrix or canonical tiled GEMM")
            return lower_tile_program(module, npu_config, **artifacts)
        module, launch = lift_tiles(module)
        if options.tile is not None and options.tile != launch.tile:
            raise ValueError("Explicit tile shape conflicts with compile tile")
        options = replace(options, tile=launch.tile)
        artifacts["tile_launch"] = launch
        artifacts["ttir_pass_trace"].append(PassSnapshot("ttir.lift_tiles", module.dump()))
    if any(op.opcode == "tt.dot" for op in module.function.body.ops):
        if npu_config is not None and not isinstance(npu_config, NPUMatMulHWConfig):
            raise TypeError("dot requires NPUMatMulHWConfig")
        hw = npu_config or NPUMatMulHWConfig()
        fused = lower_dot(module, hw, options, **artifacts)
        if fused is not None:
            return fused
        return lower_graph(module, hw, options, reuse, **artifacts)
    if options != MatrixOptions():
        raise ValueError("Matrix scheduling options require a dot operation")
    if npu_config is not None and not isinstance(npu_config, NPUTargetConfig):
        raise TypeError("Vector kernels require NPUTargetConfig")
    if any(isinstance(p.ty, TensorType) for p in module.function.params):
        return lower_graph(module, npu_config or NPUTargetConfig(), options, reuse, **artifacts)
    mod, trace = run_npu_pipeline(module, target=npu_config, reuse_intermediate_buffers=reuse)
    return emit_vector_kernel(mod, trace, [p.name.lstrip("%") for p in module.function.params], **artifacts)


def compile_npu_ttir_module(
    ttir_mod: Module,
    *,
    npu_config: DSLTarget = None,
    options: MatrixOptions = MatrixOptions(),
    reuse_intermediate_buffers: bool = True,
) -> DSLKernel:
    """Compile an already-optimized TTIR module directly to NPU."""
    ttir_str = ttir_mod.dump()
    return _lower_ttir(
        ttir_mod, npu_config, reuse_intermediate_buffers, options, constexprs={},
        python_source="", python_ast="", raw_ttir=ttir_str, ttir=ttir_str, ttir_pass_trace=[],
    )


def compile_npu_kernel(
    fn: Callable[..., Any],
    runtime_params: list[ParamSpec],
    constexprs: dict[str, Any],
    *,
    npu_config: DSLTarget = None,
    options: MatrixOptions = MatrixOptions(),
    reuse_intermediate_buffers: bool = True,
) -> DSLKernel:
    """Compile a MiniTriton DSL kernel through TTIR and the native NPU passes."""
    fe = parse_python_to_raw_ttir(fn, runtime_params, constexprs)
    ttir, pm = run_ttir_pipeline(fe.raw_ttir_module)
    return _lower_ttir(
        ttir, npu_config, reuse_intermediate_buffers, options, constexprs=dict(constexprs),
        python_source=fe.python_source, python_ast=fe.ast_dump,
        raw_ttir=fe.raw_ttir_module.dump(), ttir=ttir.dump(), ttir_pass_trace=list(pm.history),
    )
