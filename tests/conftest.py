"""Workloads shared across hardware and profiler tests."""

import pytest


@pytest.fixture
def output_pipeline():
    """Keep the overlap counter and output-slot tests on the same workload."""
    import minitriton as mt

    def compile_kernel(stages, cap=65536):
        hw = mt.NPUMatMulHWConfig(vpu_width=4, dma_bytes_per_cycle=128, vmem_size_bytes=cap,
                                  sram=mt.NPUSRAMConfig(read_ports=2, write_ports=2),
                                  fabric=mt.NPUFabricConfig(hbm_bytes_per_cycle=256))
        return mt.compile_npu_matmul(32, 256, 16, hw=hw, num_stages=1, output_stages=stages,
                                     epilogue=mt.MatMulEpilogue(activation="relu"))

    return compile_kernel
