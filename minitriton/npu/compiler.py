"""NPU backend compiler orchestrator (diverging from Triton pipeline right after TTIR)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from minitriton.frontend.ast_to_ttir import ParamSpec, parse_python_to_raw_ttir
from minitriton.npu.codegen import emit_npu_assembly_and_binary
from minitriton.npu.ir import NPUTargetConfig, VectorMemoryPlan
from minitriton.npu.passes import run_npu_pipeline
from minitriton.npu.simulator import NPURuntime, NPUSimStats
from minitriton.passes.pass_manager import PassSnapshot
from minitriton.passes.ttir import run_ttir_pipeline


@dataclass
class CompiledNPUKernel:
    """Holds artifacts from every NPU compilation layer (AST -> TTIR -> NPU-IR -> VLIW -> Binary)."""

    name: str
    target: NPUTargetConfig
    runtime_param_names: list[str]
    constexprs: dict[str, Any]

    # Shared frontend layers (identical to GPU!)
    python_source: str
    python_ast: str
    raw_ttir: str
    ttir: str
    ttir_pass_trace: list[PassSnapshot]

    # NPU-specific layers (replaces TTGIR -> LLIR -> PTX -> CUBIN -> SASS)
    npuir: str
    npu_pass_trace: list[PassSnapshot]
    npuasm: str
    binary: bytes
    total_vmem_bytes: int
    num_bundles: int
    double_buffered: bool
    last_sim_stats: NPUSimStats | None = None
    memory_plan: VectorMemoryPlan | None = None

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

        stats = NPURuntime().execute(self.binary, g, self.runtime_param_names, runtime_args, trace=trace)
        self.last_sim_stats = stats
        return stats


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
    art = emit_npu_assembly_and_binary(npu_mod)
    return CompiledNPUKernel(
        name=ttir_mod.function.name,
        target=cfg,
        runtime_param_names=[p.name.lstrip("%") for p in ttir_mod.function.params],
        constexprs={},
        python_source="",
        python_ast="",
        raw_ttir=ttir_str,
        ttir=ttir_str,
        ttir_pass_trace=[],
        npuir=npu_mod.dump(),
        npu_pass_trace=npu_trace,
        npuasm=art.npuasm,
        binary=art.binary,
        total_vmem_bytes=art.total_vmem_bytes,
        num_bundles=art.num_bundles,
        double_buffered=npu_mod.double_buffered,
        memory_plan=npu_mod.memory_plan,
    )


def compile_npu_kernel(
    fn: Callable[..., Any],
    runtime_params: list[ParamSpec],
    constexprs: dict[str, Any],
    *,
    npu_config: NPUTargetConfig | None = None,
    reuse_intermediate_buffers: bool = True,
) -> CompiledNPUKernel:
    """Compile a `@mt.jit` kernel to the NPU target (sharing Layers 0-2 with GPU, diverging after TTIR)."""
    cfg = npu_config or NPUTargetConfig()

    # Layer 1: Python AST -> Raw TTIR (shared with GPU!)
    fe = parse_python_to_raw_ttir(fn, runtime_params, constexprs)
    raw_ttir_str = fe.raw_ttir_module.dump()

    # Layer 2: Hardware-agnostic TTIR passes (shared with GPU!)
    ttir_mod, ttir_pm = run_ttir_pipeline(fe.raw_ttir_module)
    ttir_str = ttir_mod.dump()

    # Layer 3 (NPU): TTIR -> NPU-IR (SRAM Tiling -> Static VMEM Alloc -> DMA Double-Buffer VLIW)
    npu_mod, npu_trace = run_npu_pipeline(
        ttir_mod,
        target=cfg,
        reuse_intermediate_buffers=reuse_intermediate_buffers,
    )
    npuir_str = npu_mod.dump()

    # Layer 4 & 5 (NPU): VLIW Schedule -> `.npuasm` Assembly + Binary (`bytes`)
    art = emit_npu_assembly_and_binary(npu_mod)

    return CompiledNPUKernel(
        name=fn.__name__,
        target=cfg,
        runtime_param_names=[p.name for p in runtime_params],
        constexprs=dict(constexprs),
        python_source=fe.python_source,
        python_ast=fe.ast_dump,
        raw_ttir=raw_ttir_str,
        ttir=ttir_str,
        ttir_pass_trace=list(ttir_pm.history),
        npuir=npuir_str,
        npu_pass_trace=npu_trace,
        npuasm=art.npuasm,
        binary=art.binary,
        total_vmem_bytes=art.total_vmem_bytes,
        num_bundles=art.num_bundles,
        double_buffered=npu_mod.double_buffered,
        memory_plan=npu_mod.memory_plan,
    )
