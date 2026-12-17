"""MLIR FileCheck IR unit tests & GPU/NPU end-to-end verification for core MLIR optimizations."""

from __future__ import annotations

import numpy as np
import torch

import minitriton as mt
import minitriton.language as tl
from minitriton.frontend.ast_to_ttir import ParamSpec, parse_python_to_raw_ttir
from minitriton.ir.types import F32, I32, PointerType
from minitriton.npu import NPUTargetConfig, compile_npu_ttir_module
from minitriton.passes import fuse_ttir_kernels
from minitriton.testing import filecheck


@mt.jit
def affine_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    tmp_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    w = tl.load(w_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    # Deliberately include redundant identity ops (+ 0.0, * 1.0) to test Canonicalize + FMAFusion!
    prod = (x * 1.0) * w
    out = prod + b + 0.0
    tl.store(tmp_ptr + offsets, out, mask=mask)


@mt.jit
def relu_kernel(
    tmp_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    v = tl.load(tmp_ptr + offsets, mask=mask)
    out = tl.maximum(v, 0.0)
    tl.store(out_ptr + offsets, out, mask=mask)


@mt.jit
def algebraic_and_cse_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    # Commutative CSE (`x + y` and `y + x`), strength reduction (`* 2.0`), identity (`- 0.0`, `/ 1.0`)
    a = (x + y) - 0.0
    b = (y + x) / 1.0
    out = a + b * 2.0
    tl.store(out_ptr + offsets, out, mask=mask)


def test_filecheck_canonicalize_strength_reduction_ptr_hoist_and_fma() -> None:
    n = 4096
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    w = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)

    compiled = affine_kernel[(4,)](x, w, b, out, n, BLOCK_SIZE=1024, target="cuda")

    # 1. FileCheck on optimized TTIR:
    #    - `pid * 1024` strength-reduced to `arith.shli %pid, %c10`
    #    - scalar pointer bases hoisted (`tt.addptr %x_ptr, %base : !tt.ptr<f32>, i32`)
    #    - `* 1.0` and `+ 0.0` eliminated
    #    - `mulf` + `addf` fused into `arith.fma`
    filecheck(
        compiled.ttir,
        """
        // CHECK-LABEL: tt.func public @affine_kernel
        // CHECK: [[PID:%.*]] = tt.get_program_id x : i32
        // CHECK: [[SH:%.*]] = arith.constant 10 : i32
        // CHECK: [[BASE:%.*]] = arith.shli [[PID]], [[SH]] : i32
        // CHECK: tt.addptr %x_ptr, [[BASE]] : !tt.ptr<f32>, i32
        // CHECK: [[X:%.*]] = tt.load
        // CHECK: tt.addptr %w_ptr, [[BASE]] : !tt.ptr<f32>, i32
        // CHECK: [[W:%.*]] = tt.load
        // CHECK: tt.addptr %b_ptr, [[BASE]] : !tt.ptr<f32>, i32
        // CHECK: [[B:%.*]] = tt.load
        // CHECK-NOT: arith.mulf
        // CHECK-NOT: arith.addf
        // CHECK: arith.fma [[X]], [[W]], [[B]] : tensor<1024xf32>
        """,
    )

    # 2. Verify hardware PTX (`fma.rn.f32`) & real sm_75 SASS (`FFMA`) + GPU accuracy
    assert "fma.rn.f32" in compiled.ptx
    assert "FFMA" in compiled.sass
    torch.testing.assert_close(out, x * w + b, atol=1e-6, rtol=1e-6)


def test_filecheck_commutative_cse_and_strength_reduction() -> None:
    n = 2048
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)

    compiled = algebraic_and_cse_kernel[(2,)](x, y, out, n, BLOCK_SIZE=1024, target="cuda")

    # `x + y` and `y + x` collapse to ONE `arith.addf`; `b * 2.0` becomes `addf(b, b)` (zero `mulf`, `subf`, `divf`!)
    filecheck(
        compiled.ttir,
        """
        // CHECK-LABEL: tt.func public @algebraic_and_cse_kernel
        // CHECK: [[X:%.*]] = tt.load
        // CHECK: [[Y:%.*]] = tt.load
        // CHECK-NOT: arith.subf
        // CHECK-NOT: arith.divf
        // CHECK-NOT: arith.mulf
        // CHECK: [[SUM:%.*]] = arith.addf [[X]], [[Y]] : tensor<1024xf32>
        // CHECK: [[DBL:%.*]] = arith.addf [[SUM]], [[SUM]] : tensor<1024xf32>
        // CHECK: arith.addf [[SUM]], [[DBL]] : tensor<1024xf32>
        """,
    )

    expected = (x + y) + 2.0 * (y + x)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


def test_producer_consumer_kernel_fusion_gpu_and_npu_with_vmem_reuse() -> None:
    n = 4096
    block_size = 1024
    grid = (n // block_size,)

    # Build raw TTIR for Producer (`affine_kernel`) and Consumer (`relu_kernel`)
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
    prod_ttir = parse_python_to_raw_ttir(affine_kernel.fn, p_specs, {"BLOCK_SIZE": block_size}).raw_ttir_module
    cons_ttir = parse_python_to_raw_ttir(relu_kernel.fn, c_specs, {"BLOCK_SIZE": block_size}).raw_ttir_module

    # Fuse `affine_kernel` -> `relu_kernel`, eliminating HBM `tmp_ptr` completely!
    fused_ttir, _ = fuse_ttir_kernels(
        prod_ttir,
        cons_ttir,
        intermediate_param="tmp_ptr",
        fused_name="fused_affine_relu",
    )

    # 1. FileCheck the fused TTIR:
    #    - `%tmp_ptr` vanished from params and body
    #    - only ONE `tt.get_program_id` and ONE `tt.make_range` remain (CSE across merged kernels)
    #    - `arith.fma` feeds directly into `arith.maximumf` (ReLU)
    filecheck(
        fused_ttir.dump(),
        """
        // CHECK-LABEL: tt.func public @fused_affine_relu(%x_ptr: !tt.ptr<f32> {{.*}}, %w_ptr: !tt.ptr<f32> {{.*}}, %b_ptr: !tt.ptr<f32> {{.*}}, %n_elements: i32 {{.*}}, %out_ptr: !tt.ptr<f32> {{.*}})
        // CHECK-NOT: tmp_ptr
        // CHECK: tt.get_program_id x : i32
        // CHECK-NOT: tt.get_program_id
        // CHECK: [[FMA:%.*]] = arith.fma {{.*}} : tensor<1024xf32>
        // CHECK: [[RELU:%.*]] = arith.maximumf [[FMA]], {{.*}} : tensor<1024xf32>
        // CHECK: tt.store {{.*}}, [[RELU]], {{.*}}
        """,
    )

    # 2. Compile & execute the fused kernel on REAL NVIDIA GPU (RTX 2080 SUPER sm_75)
    torch.manual_seed(0)
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    w = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    out_gpu = torch.empty_like(x)

    gpu_fused = mt.compile_ttir_module_to_gpu(fused_ttir, arch="sm_75", num_warps=4)
    gpu_fused.launch(grid, [x, w, b, n, out_gpu])
    assert "FFMA" in gpu_fused.sass
    assert "FMNMX" in gpu_fused.sass
    expected = torch.maximum(x * w + b, torch.tensor(0.0, device="cuda"))
    torch.testing.assert_close(out_gpu, expected, atol=1e-6, rtol=1e-6)

    # 3. Compile & execute the SAME fused TTIR on NPU with & without VMEM liveness buffer reuse
    cfg = NPUTargetConfig(tile_elems=256, vmem_size_bytes=32 * 1024)
    npu_no_reuse = compile_npu_ttir_module(fused_ttir, npu_config=cfg, reuse_intermediate_buffers=False)
    npu_reused = compile_npu_ttir_module(fused_ttir, npu_config=cfg, reuse_intermediate_buffers=True)

    # Liveness buffer reuse eliminates the intermediate ping-pong VMEM slots (saves 2048B)!
    assert npu_reused.total_vmem_bytes < npu_no_reuse.total_vmem_bytes
    assert npu_no_reuse.total_vmem_bytes - npu_reused.total_vmem_bytes == 2048

    # FileCheck NPU assembly: fused VFMA + VMAX executing in-place in output slot
    filecheck(
        npu_reused.npuasm,
        r"""
        // CHECK: .kernel @fused_affine_relu
        // CHECK: VPU.VFMA.F32.W128  [[OUT:vmem\[0x[0-9a-f]+\]]], {{.*}}, {{.*}}, {{.*}}, len=256 ;
        // CHECK: VPU.VMAX.F32.W128  [[OUT]], [[OUT]], #0.0, len=256 ;
        """,
    )

    out_npu = np.empty(n, dtype=np.float32)
    stats = npu_reused.launch(grid, [x.cpu().numpy(), w.cpu().numpy(), b.cpu().numpy(), n, out_npu])
    np.testing.assert_allclose(out_npu, expected.cpu().numpy(), atol=1e-6, rtol=1e-6)
    # Zero intermediate HBM traffic: reads only x, w, b (3*n*4B) and writes only out (1*n*4B)
    assert stats.dma_bytes_read == 3 * n * 4
    assert stats.dma_bytes_written == n * 4
    assert stats.vliw_cycles < stats.unpipelined_cycles
