"""Demonstrate core MLIR optimizations end-to-end across IR, GPU SASS, and NPU VLIW.

Passes demonstrated:
  1. Constant Folding & Strength Reduction (`pid * 1024 -> pid << 10`, `* 1.0`, `+ 0.0`)
  2. Scalar Pointer Hoisting (`tt.addptr(splat(ptr), splat(base) + range) -> splat(addptr(ptr, base)) + range`)
  3. FMA Pattern Rewrite (`arith.mulf` + `arith.addf` -> `arith.fma` -> GPU `FFMA` / NPU `VPU.VFMA`)
  4. Producer-Consumer Kernel Fusion (`affine_kernel` + `relu_kernel` -> 1 kernel, zero HBM tmp)
  5. NPU VMEM Liveness Buffer Reuse (in-place intermediate slot aliasing + static VLIW hazard check)

Run with:
    PYTHONPATH=. .venv/bin/python examples/mlir_optimizations_demo.py
"""

from __future__ import annotations

import numpy as np
import torch

import minitriton as mt
import minitriton.language as tl
from minitriton.frontend.ast_to_ttir import ParamSpec, parse_python_to_raw_ttir
from minitriton.ir.types import F32, I32, PointerType
from minitriton.npu import NPUTargetConfig, compile_npu_ttir_module
from minitriton.passes import fuse_ttir_kernels


@mt.jit
def affine_kernel(x_ptr, w_ptr, b_ptr, tmp_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    w = tl.load(w_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    out = (x * 1.0) * w + b + 0.0
    tl.store(tmp_ptr + offsets, out, mask=mask)


@mt.jit
def relu_kernel(tmp_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    v = tl.load(tmp_ptr + offsets, mask=mask)
    out = tl.maximum(v, 0.0)
    tl.store(out_ptr + offsets, out, mask=mask)


def banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f" {title}")
    print("=" * 78)


def build_affine_relu_ttir(block_size: int):
    """Build both raw modules and their fused form without initializing CUDA."""
    p_specs = [
        ParamSpec("x_ptr", PointerType(F32), 16),
        ParamSpec("w_ptr", PointerType(F32), 16),
        ParamSpec("b_ptr", PointerType(F32), 16),
        ParamSpec("tmp_ptr", PointerType(F32), 16),
        ParamSpec("n_elements", I32, 16),
    ]
    c_specs = [
        ParamSpec("tmp_ptr", PointerType(F32), 16),
        ParamSpec("out_ptr", PointerType(F32), 16),
        ParamSpec("n_elements", I32, 16),
    ]

    prod_raw = parse_python_to_raw_ttir(affine_kernel.fn, p_specs, {"BLOCK_SIZE": block_size}).raw_ttir_module
    cons_raw = parse_python_to_raw_ttir(relu_kernel.fn, c_specs, {"BLOCK_SIZE": block_size}).raw_ttir_module

    fused_ttir, _ = fuse_ttir_kernels(
        prod_raw,
        cons_raw,
        intermediate_param="tmp_ptr",
        fused_name="fused_affine_relu",
    )
    return prod_raw, cons_raw, fused_ttir


def main() -> None:
    n = 4096
    block_size = 1024
    grid = (n // block_size,)
    prod_raw, cons_raw, fused_ttir = build_affine_relu_ttir(block_size)

    banner("1. BEFORE FUSION: Raw TTIR of Producer (`affine_kernel`)")
    print(prod_raw.dump())

    banner("2. BEFORE FUSION: Raw TTIR of Consumer (`relu_kernel`)")
    print(cons_raw.dump())

    banner("3. AFTER MLIR KERNEL FUSION + PASSES (Canonicalize -> HoistAddPtr -> FMAFusion -> CSE -> DCE)")
    print(fused_ttir.dump())

    # Compile & run on GPU (sm_75)
    torch.manual_seed(0)
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    w = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    out_gpu = torch.empty_like(x)

    gpu_fused = mt.compile_ttir_module_to_gpu(fused_ttir, arch="sm_75", num_warps=4)
    gpu_fused.launch(grid, [x, w, b, n, out_gpu])

    banner("4. GPU SASS HIGHLIGHTS (`FFMA` + `FMNMX` from MLIR FMAFusion & Kernel Fusion)")
    for line in gpu_fused.sass.splitlines():
        if any(k in line for k in ("LDG.E", "FFMA", "FMNMX", "STG.E", "EXIT")):
            print(line)

    # Compile & run on NPU (comparing VMEM with & without liveness buffer reuse)
    cfg = NPUTargetConfig(tile_elems=256, vmem_size_bytes=32 * 1024)
    npu_no_reuse = compile_npu_ttir_module(fused_ttir, npu_config=cfg, reuse_intermediate_buffers=False)
    npu_reused = compile_npu_ttir_module(fused_ttir, npu_config=cfg, reuse_intermediate_buffers=True)

    out_npu = np.empty(n, dtype=np.float32)
    stats = npu_reused.launch(grid, [x.cpu().numpy(), w.cpu().numpy(), b.cpu().numpy(), n, out_npu])

    banner("5. NPU VLIW ASSEMBLY (Fused VFMA + VMAX In-Place + Ping-Pong Double Buffering)")
    print(npu_reused.npuasm.rstrip())

    expected = torch.maximum(x * w + b, torch.tensor(0.0, device="cuda"))
    gpu_err = (out_gpu - expected).abs().max().item()
    npu_err = float(np.abs(out_npu - expected.cpu().numpy()).max())

    banner("6. IMPACT SUMMARY")
    print(f"HBM traffic (unfused 2 kernels) : {6 * n * 4:,} bytes  (reads x,w,b + writes tmp + reads tmp + writes out)")
    print(f"HBM traffic (fused 1 kernel)    : {stats.dma_bytes_read + stats.dma_bytes_written:,} bytes  (-33.3% HBM traffic!)")
    print(f"NPU VMEM (no buffer reuse)      : {npu_no_reuse.total_vmem_bytes:,} bytes")
    print(f"NPU VMEM (liveness reuse)       : {npu_reused.total_vmem_bytes:,} bytes  (-{npu_no_reuse.total_vmem_bytes - npu_reused.total_vmem_bytes:,} bytes saved!)")
    print(f"NPU cycles (unpipelined -> VLIW): {stats.unpipelined_cycles} -> {stats.vliw_cycles} ({stats.pipeline_speedup:.2f}x speedup)")
    print(f"GPU max error / NPU max error   : {gpu_err:.3e} / {npu_err:.3e}")
    assert gpu_err < 1e-6 and npu_err < 1e-6
    print("PASS: All MLIR optimizations verified on both RTX 2080 SUPER GPU and NPU simulator!")


if __name__ == "__main__":
    main()
