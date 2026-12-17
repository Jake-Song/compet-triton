"""Native TPU benchmark. Run from the project root with python -m examples.pallas_tpu_benchmark."""

from functools import partial
from time import perf_counter_ns

import jax
import jax.numpy as jnp
import numpy as np

if __package__:
    from . import pallas_npu as pallas
else:
    import pallas_npu as pallas


def check(label, result, expected):
    actual = np.asarray(result)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
    print(f"{label:30} max_abs_error={np.max(np.abs(actual - expected)):.3e}", flush=True)


def benchmark_tpu():
    if jax.default_backend() != "tpu":
        raise RuntimeError("This benchmark requires a TPU runtime")
    rng = np.random.default_rng(0)
    failures = []

    def measure(label, fn, args, reference):
        try:
            inputs = jax.block_until_ready(tuple(jax.device_put(x) for x in args))
            run = jax.jit(fn).lower(*inputs).compile()
            check(label, run(*inputs), reference)
            for _ in range(3):
                run(*inputs).block_until_ready()
            times = []
            for _ in range(20):
                start = perf_counter_ns()
                run(*inputs).block_until_ready()
                times.append((perf_counter_ns() - start) / 1000)
            print(f"  median={np.median(times):.1f} us, p90={np.percentile(times, 90):.1f} us", flush=True)
        except Exception as exc:
            failures.append(label)
            print(f"FAILED {label} {type(exc).__name__} {str(exc)[:1200]}", flush=True)

    x, w, bias = rng.standard_normal((3, 65536), dtype=np.float32)
    measure("Vector add", partial(pallas.vector_add, interpret=False), (x, w), x + w)
    for reuse in (False, True):
        fn = partial(pallas.affine_relu, interpret=False, reuse_intermediate_buffers=reuse)
        measure(f"Affine + ReLU reuse={reuse}", fn, (x, w, bias), np.maximum(x * w + bias, 0))

    a, b = rng.standard_normal((2, 1024, 1024), dtype=np.float32)
    reference = a @ b
    measure("JAX dot HIGHEST", partial(jnp.dot, precision=jax.lax.Precision.HIGHEST), (a, b), reference)
    for swizzle in (False, True):
        for stages in (1, 2, 3):
            fn = partial(
                pallas.matmul, block_m=128, block_n=128, block_k=128,
                vmem_size_bytes=2**20,
                num_stages=stages, swizzle=swizzle, interpret=False,
            )
            measure(f"Matmul S={stages} XOR={swizzle}", fn, (a, b), reference)

    # Correctness only. Exercise partial tiles and a prologue longer than K.
    for m, n, k in [(77, 53, 85), (257, 259, 517)]:
        lhs = a[:m, :k]
        rhs = b[:k, :n]
        result = pallas.matmul(
            lhs, rhs, block_m=128, block_n=128, block_k=128,
            vmem_size_bytes=2**20, num_stages=3, swizzle=True, interpret=False,
        )
        check(f"Tail M={m} N={n} K={k}", result, lhs @ rhs)
    if failures:
        raise RuntimeError(f"Failed cases: {failures}")


if __name__ == "__main__":
    print("JAX", jax.__version__, jax.devices(), jax.devices()[0].device_kind, flush=True)
    print("Device memory", jax.devices()[0].memory_stats(), flush=True)
    benchmark_tpu()
