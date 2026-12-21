"""Compare NPU matrix tiling, swizzling and DMA buffering."""

import numpy as np

import minitriton as mt


def banner(title: str) -> None:
    print("\n" + "=" * 86)
    print(f" {title}")
    print("=" * 86)


def main() -> None:
    kernel = mt.compile_npu_matmul(64, 64, 160, num_stages=3, swizzle=True)
    banner("PART 1. Native NPU MLIR passes")
    for snap in kernel.pass_trace:
        print(snap.pass_name)
        print(snap.ir_text)

    configs = [
        ("1. Tiling only (S=1, no swizzle)", 1, False),
        ("2. + XOR Swizzle (S=1, swizzle)", 1, True),
        ("3. + Double Buffer (S=2, swizzle)", 2, True),
        ("4. + Triple Buffer (S=3, swizzle)", 3, True),
    ]

    banner("PART 2. NPU MXU Simulator — 64x64x160 MatMul (HBM Startup=100cyc, MXU=64cyc/tile)")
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
    banner("PART 3. Generated NPU Triple-Buffered Swizzled Assembly (.npuasm)")
    print(last_npu.npuasm.rstrip())


if __name__ == "__main__":
    main()
