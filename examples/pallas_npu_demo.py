"""Compare Pallas TPU interpreter results with the MiniTriton NPU simulator."""

import jax
import numpy as np

import minitriton as mt
from examples import pallas_npu as pallas
from examples.pallas_tpu_benchmark import check


def compare_simulator():
    from examples.mlir_optimizations_demo import build_affine_relu_ttir
    from examples.vector_add_gpu_vs_npu import add_kernel

    rng = np.random.default_rng(0)
    n = 4096
    x, w, bias = rng.standard_normal((3, n), dtype=np.float32)
    out = np.empty_like(x)
    add_kernel[(4,)](x, w, out, n, BLOCK_SIZE=1024, target="npu")
    check("Vector add", pallas.vector_add(x, w), out)
    _, _, fused = build_affine_relu_ttir(1024)
    for reuse in (False, True):
        compiled = mt.compile_npu_ttir_module(fused, reuse_intermediate_buffers=reuse)
        compiled.launch((4,), [x, w, bias, n, out])
        result = pallas.affine_relu(x, w, bias, reuse_intermediate_buffers=reuse)
        check(f"Affine + ReLU reuse={reuse}", result, out)
        print(f"  MiniTriton VMEM={compiled.total_vmem_bytes} B")

    a = rng.standard_normal((64, 160), dtype=np.float32)
    b = rng.standard_normal((160, 64), dtype=np.float32)
    c = np.empty((64, 64), np.float32)
    for stages, swizzle in [(1, False), (1, True), (2, True), (3, True)]:
        options = dict(num_stages=stages, swizzle=swizzle)
        compiled = mt.compile_npu_matmul(64, 64, 160, **options)
        stats = compiled.run(a, b, c)
        result = pallas.matmul(a, b, **options)
        check(f"Matmul S={stages} XOR={swizzle}", result, c)
        print(f"  MiniTriton VMEM={stats.vmem_used_bytes} B, simulated cycles={stats.total_cycles}")


if __name__ == "__main__":
    print("JAX", jax.__version__, jax.devices())
    print("Pallas TPU interpreter vs MiniTriton NPU simulator")
    compare_simulator()
