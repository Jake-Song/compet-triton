"""End-to-end 2D MatMul demo: Tiling + XOR Swizzling + Multi-Buffering + DMA Pipelining.

Compares 4 progressive MLIR optimization configurations on BOTH:
  - Real NVIDIA GPU (RTX 2080 SUPER sm_75, CUDA Events timing + CUBIN/SASS stats)
  - Virtual NPU MXU Simulator (SRAM bank conflicts + multi-stage DMA overlap + MXU utilization)

Run with:
    PYTHONPATH=. .venv/bin/python examples/matmul_tiling_swizzle_pipeline.py
"""

from __future__ import annotations

import numpy as np
import torch

import minitriton as mt


def banner(title: str) -> None:
    print("\n" + "=" * 86)
    print(f" {title}")
    print("=" * 86)


def benchmark_gpu_us(compiled: mt.CompiledGPUMatMul, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> float:
    # Warmup
    for _ in range(5):
        compiled.run(a, b, c)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    iters = 30
    start.record()
    for _ in range(iters):
        compiled.run(a, b, c)
    end.record()
    torch.cuda.synchronize()
    return (start.elapsed_time(end) * 1000.0) / iters


def main() -> None:
    # 1. Print all 4 MLIR pass snapshots for Triple-Buffered + Swizzled MatMul
    _, trace = mt.run_matmul_mlir_pipeline(
        m=256,
        n=256,
        k=256,
        block_m=32,
        block_n=32,
        block_k=16,
        swizzle=True,
        num_stages=3,
    )
    banner("PART 1: MLIR Pass-by-Pass Evolution (Tiling -> Swizzle -> MultiBuffer -> DMA Pipeline)")
    for snap in trace:
        print(f"\n--- after [{snap.pass_name}] ---")
        print(snap.ir_text)

    # 2. Progressive comparison on REAL RTX 2080 SUPER (M=512, N=512, K=512)
    banner("PART 2: Real GPU (sm_75 RTX 2080 SUPER) — 512x512x512 MatMul")
    torch.manual_seed(0)
    m_g, n_g, k_g = 512, 512, 512
    a_g = torch.randn(m_g, k_g, device="cuda", dtype=torch.float32)
    b_g = torch.randn(k_g, n_g, device="cuda", dtype=torch.float32)
    ref_g = torch.matmul(a_g, b_g)

    configs = [
        ("1. Tiling only (S=1, no swizzle)", 1, False),
        ("2. + XOR Swizzle (S=1, swizzle)", 1, True),
        ("3. + Double Buffer (S=2, swizzle)", 2, True),
        ("4. + Triple Buffer (S=3, swizzle)", 3, True),
    ]

    print(f"{'Configuration':<36} | {'SMEM':>7} | {'Regs':>4} | {'Bank(A/B)':>9} | {'Time(us)':>9} | {'MaxErr':>9}")
    print("-" * 86)
    for label, stages, swz in configs:
        c_g = torch.empty(m_g, n_g, device="cuda", dtype=torch.float32)
        gk = mt.compile_gpu_matmul(m_g, n_g, k_g, num_stages=stages, swizzle=swz, arch="sm_75")
        us = benchmark_gpu_us(gk, a_g, b_g, c_g)
        err = (c_g - ref_g).abs().max().item()
        assert err < 1e-3, f"GPU mismatch: {err}"
        bank_s = f"{gk.ir.bank_conflicts_a_after}w/{gk.ir.bank_conflicts_b_after}w"
        print(
            f"{label:<36} | {gk.ptxas_stats.smem_bytes:>6}B | {gk.ptxas_stats.registers:>4} | "
            f"{bank_s:>9} | {us:>8.1f}  | {err:>9.2e}"
        )

    # 3. Progressive comparison on NPU MXU Simulator (M=64, N=64, K=160 -> 10 K-tiles)
    banner("PART 3: NPU MXU Simulator — 64x64x160 MatMul (HBM Startup=100cyc, MXU=64cyc/tile)")
    rng = np.random.default_rng(0)
    m_n, n_n, k_n = 64, 64, 160
    a_n = rng.standard_normal((m_n, k_n)).astype(np.float32)
    b_n = rng.standard_normal((k_n, n_n)).astype(np.float32)
    ref_n = a_n @ b_n

    hw = mt.NPUMatMulHWConfig(
        vmem_size_bytes=64 * 1024,
        mxu_dim=16,
        dma_startup_cycles=100,
        dma_bytes_per_cycle=64,
        bank_conflict_penalty=4,
    )

    print(
        f"{'Configuration':<36} | {'VMEM':>7} | {'BankStall':>9} | {'DMAWait':>8} | {'Cycles':>7} | {'MXU%':>6} | {'Speedup':>7}"
    )
    print("-" * 86)
    base_cycles: int | None = None
    last_npu: mt.CompiledNPUMatMul | None = None
    for label, stages, swz in configs:
        c_n = np.empty((m_n, n_n), dtype=np.float32)
        nk = mt.compile_npu_matmul(m_n, n_n, k_n, num_stages=stages, swizzle=swz, hw=hw)
        st = nk.run(a_n, b_n, c_n)
        err = float(np.abs(c_n - ref_n).max())
        assert err < 1e-4, f"NPU mismatch: {err}"
        if base_cycles is None:
            base_cycles = st.total_cycles
        speedup = base_cycles / st.total_cycles
        last_npu = nk
        print(
            f"{label:<36} | {st.vmem_used_bytes:>6}B | {st.bank_conflict_stall_cycles:>9} | "
            f"{st.dma_wait_stall_cycles:>8} | {st.total_cycles:>7} | {st.mxu_utilization * 100:>5.1f}% | {speedup:>6.2f}x"
        )

    assert last_npu is not None
    banner("PART 4: Generated NPU Triple-Buffered Swizzled VLIW Assembly (.npuasm)")
    print(last_npu.npuasm.rstrip())


if __name__ == "__main__":
    main()
