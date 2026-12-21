"""NPU vector compilation and shared kernel emission."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from minitriton.frontend.ast_to_ttir import ParamSpec, parse_python_to_raw_ttir
from minitriton.npu.codegen import emit_npu_assembly
from minitriton.npu.ir import NPUModule, NPUTargetConfig, VectorMemoryPlan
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


def compile_npu_ttir_module(
    ttir_mod: Any,
    *,
    npu_config: NPUTargetConfig | None = None,
    reuse_intermediate_buffers: bool = True,
) -> CompiledNPUKernel:
    """Compile an already-optimized TTIR Module (e.g., after Kernel Fusion) directly to NPU."""
    cfg = npu_config or NPUTargetConfig()
    ttir_str = ttir_mod.dump()
    npu_mod, npu_trace = run_npu_pipeline(
        ttir_mod,
        target=cfg,
        reuse_intermediate_buffers=reuse_intermediate_buffers,
    )
    return emit_vector_kernel(
        npu_mod, npu_trace, [p.name.lstrip("%") for p in ttir_mod.function.params], {},
        raw_ttir=ttir_str, ttir=ttir_str,
    )


def compile_npu_kernel(
    fn: Callable[..., Any],
    runtime_params: list[ParamSpec],
    constexprs: dict[str, Any],
    *,
    npu_config: NPUTargetConfig | None = None,
    reuse_intermediate_buffers: bool = True,
) -> CompiledNPUKernel:
    """Compile a MiniTriton DSL kernel through TTIR and the native NPU passes."""
    fe = parse_python_to_raw_ttir(fn, runtime_params, constexprs)
    raw_ttir = fe.raw_ttir_module.dump()
    ttir, pm = run_ttir_pipeline(fe.raw_ttir_module)
    mod, trace = run_npu_pipeline(
        ttir, target=npu_config, reuse_intermediate_buffers=reuse_intermediate_buffers,
    )
    return emit_vector_kernel(
        mod, trace, [p.name for p in runtime_params], constexprs,
        python_source=fe.python_source, python_ast=fe.ast_dump,
        raw_ttir=raw_ttir, ttir=ttir.dump(), ttir_pass_trace=list(pm.history),
    )
