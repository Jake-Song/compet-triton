"""Trace a 2x2 array, then compare the same tiled GEMM on both dataflows."""

from collections import Counter
from pathlib import Path

import numpy as np

import minitriton as mt


def trace_small(flow):
    hw = mt.NPUMatMulHWConfig(mxu_dim=2, pe_dataflow=flow)
    kernel = mt.compile_npu_matmul(
        2, 2, 2, hw=hw, block_m=2, block_n=2, block_k=2, num_stages=1, swizzle=False,
    )
    a = np.array([[1, 2], [3, 4]], dtype="f")
    b, out, updates = a + 4, np.empty_like(a), []
    kernel.run(a, b, out, on_pe_update=updates.append)
    np.testing.assert_array_equal(out, a @ b)
    counts = Counter(u.cycle for u in updates if not u.preload)
    print(flow, "MACs per cycle", [counts[t] for t in range(max(counts) + 1)])
    for u in updates:
        if u.row == u.col == 0:
            action = (f"load B[{u.k},{u.n}] = {u.b:g}" if u.preload else
                      f"{u.partial_in:g} + {u.a:g} * {u.b:g} = {u.partial_out:g}")
            print(f"  t={u.cycle}  PE(0,0)  {action}")
    print("  C =", out.tolist())


def compare(directory):
    m, n, k = 35, 21, 49
    rng = np.random.default_rng(42)
    a, b = [rng.standard_normal(shape, dtype=np.float32) for shape in ((m, k), (k, n))]
    out = np.empty((m, n), dtype=np.float32)
    print(f"\nM={m} N={n} K={k}   tile=32x32x16   array=8x8")
    print(f"{'dataflow':20} {'MXU':>6} {'wave':>6} {'load B':>6} {'PE use':>8} {'interval':>9} {'cycle':>7}")
    for flow in ("throughput", "output_stationary", "weight_stationary"):
        hw = mt.NPUMatMulHWConfig(mxu_dim=8, pe_dataflow=flow)
        kernel = mt.compile_npu_matmul(
            m, n, k, hw=hw, block_m=32, block_n=32, block_k=16, num_stages=2,
            swizzle=True, cost_model=True, tail_policy="shrink",
        )
        estimate = kernel.run(a, b, out, simulation=mt.NPUSimulationOptions(sram_access_model="interval"))
        assert kernel.estimated_cost.total_cycles == estimate.total_cycles
        s = kernel.run(a, b, out, trace=True)
        np.testing.assert_allclose(out, a @ b, rtol=1e-5, atol=1e-5)
        use = "—" if s.pe_utilization is None else f"{s.pe_utilization:.1%}"
        print(f"{flow:20} {s.mxu_compute_cycles:6} {s.pe_wavefront_cycles:6} "
              f"{s.pe_preload_cycles:6} {use:>8} {estimate.total_cycles:9} {s.total_cycles:7}")
        if s.pe_utilization is not None:
            mt.write_npu_timeline(kernel, directory / f"pe_{flow}.html")
    print("PE timelines in", directory)


if __name__ == "__main__":
    trace_small("output_stationary")
    trace_small("weight_stationary")
    compare(Path("build/npu"))
