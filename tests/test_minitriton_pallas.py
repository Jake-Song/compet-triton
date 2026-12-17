"""Pallas TPU interpreter checks. No accelerator or CUDA driver required."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import minitriton as mt
from examples import pallas_npu as pallas


@pytest.mark.parametrize("stages,swizzle", [(1, False), (1, True), (2, True), (3, True)])
def test_matmul_ring_vs_simulator(stages, swizzle):
    rng = np.random.default_rng(17)
    # Six K tiles exercise wraparound. All three axes have an incomplete tile.
    a = rng.standard_normal((77, 85), dtype=np.float32)
    b = rng.standard_normal((85, 53), dtype=np.float32)
    c = np.empty((77, 53), np.float32)
    options = dict(num_stages=stages, swizzle=swizzle)
    compiled = mt.compile_npu_matmul(77, 53, 85, **options)
    compiled.run(a, b, c)
    out = pallas.matmul(a, b, vmem_size_bytes=compiled.total_vmem_bytes, **options)
    np.testing.assert_allclose(out, c, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(out, a @ b, atol=1e-4, rtol=1e-4)


def test_short_prologue():
    a = np.arange(35, dtype=np.float32).reshape(5, 7)
    np.testing.assert_array_equal(pallas.matmul(a, a.T, num_stages=3), a @ a.T)


def test_swizzle_matches_npu_layout():
    tile = np.arange(32 * 16, dtype=np.float32).reshape(32, 16)
    encoded = pallas._xor_tile(tile)
    layout = mt.SwizzleEncoding()
    expected = np.empty_like(tile)
    for r, c in np.ndindex(tile.shape):
        expected[r, layout.swizzle_col(r, c)] = tile[r, c]
    np.testing.assert_array_equal(encoded, expected)
    np.testing.assert_array_equal(pallas._xor_tile(encoded), tile)


@pytest.mark.parametrize("n,block,tile", [(17, 64, 64), (1003, 512, 128), (4096, 1024, 256)])
def test_vector_add(n, block, tile):
    x, y = np.random.default_rng(12).standard_normal((2, n), dtype=np.float32)
    np.testing.assert_array_equal(pallas.vector_add(x, y, block_size=block, tile_elems=tile), x + y)


def test_affine_relu_reuse():
    x, w, b = np.random.default_rng(0).standard_normal((3, 1057), dtype=np.float32)
    for reuse, required in [(True, 8192), (False, 10240)]:
        result = pallas.affine_relu(
            x, w, b, reuse_intermediate_buffers=reuse, vmem_size_bytes=required
        )
        np.testing.assert_allclose(result, np.maximum(x * w + b, 0), atol=1e-6, rtol=1e-6)
        with pytest.raises(MemoryError, match=f"requires {required}"):
            pallas.affine_relu(
                x, w, b, reuse_intermediate_buffers=reuse,
                vmem_size_bytes=required - 1,
            )


def test_invalid_settings():
    a = np.ones((32, 32), np.float32)
    with pytest.raises(MemoryError, match="requires 16384"):
        pallas.matmul(a, a, num_stages=3, vmem_size_bytes=10240)
    with pytest.raises(ValueError, match="num_stages"):
        pallas.matmul(a, a, num_stages=0)
    with pytest.raises(ValueError, match="XOR"):
        pallas.matmul(a, a, block_k=12)
    with pytest.raises(ValueError, match="divisible"):
        pallas.vector_add(a[0], a[1], block_size=300)


def test_native_matmul_lowering():
    """Check native Pallas lowering without claiming TPU compilation or execution."""
    shape = jax.ShapeDtypeStruct((1024, 1024), np.float32)
    device = jax.sharding.AbstractDevice("TPU v5 lite", 1, "tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("x",), abstract_device=device)

    def run(a, b):
        return pallas.matmul(
            a, b, block_m=128, block_n=128, block_k=128, num_stages=3,
            vmem_size_bytes=2**20, interpret=False,
        )

    with jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(run).trace(shape, shape).lower(lowering_platforms=("tpu",))
    assert "stablehlo.custom_call @tpu_custom_call" in lowered.as_text()
