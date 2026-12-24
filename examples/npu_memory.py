"""Run vector liveness and matrix input promotion on the local NPU simulator."""

import numpy as np

import minitriton as mt


@mt.jit
def branches(x, out, n, BLOCK_SIZE: mt.constexpr):
    i = mt.program_id(0) * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    v = mt.load(x + i, mask=i < n)
    base = v + 1.0
    left = base + 2.0
    right = base - 3.0
    joined = left + right
    mt.store(out + i, joined + base, mask=i < n)


def vector_demo():
    x = np.random.default_rng(1).standard_normal(1003, dtype=np.float32)
    base = x + 1
    expected = ((base + 2) + (base - 3)) + base
    print("VMEM cap  used  live  HBM scratch   spill write/read   cycles")
    for capacity in (8192, 2560, 1536, 1024):
        hw = mt.NPUTargetConfig(tile_elems=128, vmem_size_bytes=capacity, allow_spill=True)
        out = np.full_like(x, np.nan)
        kernel = branches[(2,)](x, out, len(x), BLOCK_SIZE=512, target="npu", npu_config=hw)
        np.testing.assert_array_equal(out, expected)
        plan, stats = kernel.memory_plan, kernel.last_sim_stats
        print(f"{capacity:8} {kernel.total_vmem_bytes:5} {plan.peak_live_bytes:5} "
              f"{plan.spill_bytes:12} {stats.spill_bytes_written:10}/{stats.spill_bytes_read:<7} "
              f"{stats.vliw_cycles:7}")


def matrix_demo():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((32, 256), dtype=np.float32)
    b = rng.standard_normal((256, 256), dtype=np.float32)
    expected = a @ b
    interval = mt.NPUSimulationOptions(sram_access_model="interval")
    print("\nHBM B/cycle    input policy    HBM read  interval     cycle")
    layout = mt.NPUSRAMConfig(read_ports=2, write_ports=2)
    for bandwidth in (16, 128):
        hw = mt.NPUHardwareSpec(
            core=mt.NPUCoreConfig(vmem=mt.VMEMConfig(layout=layout)),
            shared_sram=mt.SharedSRAMConfig(size_bytes=32768),
            fabric=mt.NPUFabricConfig(hbm=mt.HBMConfig(bytes_per_cycle=bandwidth)),
        )
        kernel = mt.compile_npu_matmul(32, 256, 256, hw=hw, memory_policy="auto")
        for cost in kernel.cost_candidates:
            selected = cost.memory_policy == kernel.grid.memory_policy
            candidate = kernel if selected else mt.compile_npu_matmul(
                32, 256, 256, hw=hw, memory_policy=cost.memory_policy
            )
            out = np.full_like(expected, np.nan)
            estimate = candidate.run(a, b, out, simulation=interval)
            assert estimate.total_cycles == cost.total_cycles
            stats = candidate.run(a, b, out)
            np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-4)
            assert stats.hbm_bytes_read == cost.hbm_bytes_read
            marker = "*" if selected else " "
            print(f"{bandwidth:11}    {marker}{stats.memory_policy:12} {stats.hbm_bytes_read:10} "
                  f"{estimate.total_cycles:9} {stats.total_cycles:9}")


if __name__ == "__main__":
    vector_demo()
    matrix_demo()
