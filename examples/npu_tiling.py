"""Compare L3 policies using NumPy and the local NPU simulator."""

import numpy as np

import minitriton as mt


def compare(shape, cases):
    m, n, k = shape
    rng = np.random.default_rng(42)
    a = rng.standard_normal((m, k), dtype=np.float32)
    b = rng.standard_normal((k, n), dtype=np.float32)
    expected = a @ b
    print(f"\nM={m} N={n} K={k}    BM=32 BN=32 BK=16")
    print("policy          cycles   valid MAC   HBM read   split   reduce   core finish cycles")
    for name, hw, options in cases:
        kernel = mt.compile_npu_matmul(
            m, n, k, block_m=32, block_n=32, block_k=16, hw=hw,
            **{"tail_policy": "shrink", **options},
        )
        out = np.full_like(expected, np.nan)
        stats = kernel.run(a, b, out)
        np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4)
        print(f"{name:<16}{stats.total_cycles:6}   {stats.useful_mac_ratio:9.1%}   "
              f"{stats.hbm_bytes_read:8}   {stats.split_k:5}   {stats.reduction_cycles:6}   "
              f"{stats.core_cycles}")
        if kernel.autotune_results:
            print(f"  {len(kernel.autotune_results)} trials in {kernel.autotune_seconds:.3f} s, "
                  f"stages={stats.num_stages}, XOR={stats.swizzled}")


if __name__ == "__main__":
    single = mt.NPUMatMulHWConfig()
    shared = mt.NPUMatMulHWConfig(shared_sram_bytes=96 * 1024)
    dual = mt.NPUMatMulHWConfig(num_cores=2)
    quad = mt.NPUMatMulHWConfig(num_cores=4)
    compare((128, 40, 128), [
        ("pad", single, dict(tail_policy="pad")),
        ("shrink", single, {}),
        ("shared SRAM", shared, {}),
        ("cyclic", dual, dict(load_balance=False)),
        ("balanced", dual, {}),
    ])
    compare((32, 32, 512), [
        ("no split", quad, dict(split_k=1)),
        ("split 4", quad, dict(split_k=4)),
        ("autotune", quad, dict(autotune=True)),
    ])
