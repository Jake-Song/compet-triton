"""Advanced DSL access and batched MXU programs."""

import numpy as np
import pytest

import minitriton as mt
from mininpu import NPUSimulator, assemble


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32])
def test_atomic_histogram_returns_old_values_across_cores(dtype):
    @mt.jit
    def hist(ids, counts, prior, n):
        i = mt.program_id(0)*8 + mt.arange(0, 8)
        j = mt.load(ids+i, mask=i<n, other=-1)
        old = mt.atomic_add(counts+j, 1, mask=i<n)
        mt.store(prior+i, old, mask=i<n)

    ids = np.array([1, 1, 0, 2, 1, 2, 2, 0, 0, 1, 2, 2, 2], np.int32)
    counts = np.zeros(3, dtype=dtype)
    prior = np.empty_like(ids, dtype=dtype)
    ref = counts.copy()
    old = []
    for j in ids:
        old.append(ref[j])
        ref[j] += 1
    k = hist[2](ids, counts, prior, ids.size, npu_config=mt.NPUMatMulHWConfig(num_cores=2), trace=True)
    np.testing.assert_array_equal(prior, old)
    np.testing.assert_array_equal(counts, ref)
    assert "ATOMIC.ADD" in k.npuasm
    stats = k.last_sim_stats
    assert stats.hbm_bytes_read == ids.nbytes + prior.nbytes
    assert stats.hbm_bytes_written == 2*prior.nbytes


def test_atomics_cas_and_integer_bitwise():
    @mt.jit
    def atomics(x, old):
        i = mt.arange(0, 4)
        mt.atomic_min(x+i, 7)
        mt.atomic_max(x+i, 2)
        mt.atomic_or(x+i, 8)
        mt.atomic_and(x+i, 14)
        mt.atomic_xor(x+i, 4)
        observed = mt.atomic_cas(x+i, 14, 23)
        mt.store(old+i, observed)
        mt.atomic_xchg(x+i, 22, mask=i==0)

    x = np.array([1, 3, 5, 11], dtype=np.int32)
    old = np.empty_like(x)
    ref = ((np.clip(x, 2, 7) | 8) & 14) ^ 4
    k = atomics[1](x, old)
    np.testing.assert_array_equal(old, ref)
    ref[ref == 14] = 23
    ref[0] = 22
    np.testing.assert_array_equal(x, ref)
    assert assemble(k.npuasm) == k.binary


@mt.jit
def batch_kernel(a, b, out):
    mt.store(out, mt.bmm(a, b))


@pytest.mark.parametrize("flow", ["throughput", "output_stationary", "weight_stationary"])
def test_batch_gemm_uses_pe_array_and_binary(flow):
    rng = np.random.default_rng(100)
    a = rng.standard_normal((3, 5, 7), dtype=np.float32)
    b = rng.standard_normal((3, 7, 4), dtype=np.float32)
    out = np.zeros((3, 5, 4), np.float32)
    config = mt.NPUMatMulHWConfig(pe_dataflow=flow, mxu_dim=4)
    k = batch_kernel[1](a, b, out, npu_config=config, trace=True)
    np.testing.assert_allclose(out, a @ b, atol=2e-6)
    assert k.last_sim_stats.executed_macs == 3*5*4*7
    assert "MXU.BATCH" in k.npuasm
    sim = NPUSimulator().load_binary(assemble(k.npuasm)).bind_inputs(a=a, b=b)
    sim.run()
    np.testing.assert_array_equal(sim.read_output(), out)


def test_broadcast_batch_axes_and_fused_activation():
    @mt.jit
    def kernel(a, b, out):
        mt.store(out, mt.relu(mt.load(a) @ mt.load(b)))

    rng = np.random.default_rng(102)
    a = rng.standard_normal((2, 1, 4, 8)).astype(np.float16)
    b = rng.standard_normal((1, 3, 8, 5)).astype(np.float16)
    out = np.empty((2, 3, 4, 5), np.float32)
    kernel[1](a, b, out)
    np.testing.assert_allclose(out, np.maximum(a.astype(np.float32) @ b.astype(np.float32), 0), atol=2e-6)


def test_block_ptr_advance_boundary_and_grid():
    @mt.jit
    def kernel(x, out, m, n):
        p = mt.program_id(0)
        q = mt.program_id(1)
        desc = mt.make_block_ptr(base=x, shape=(m, n), strides=(n, 1), offsets=(0, 0),
                                 block_shape=(3, 4), order=(1, 0))
        block = mt.advance(desc, (p*3, q*4))
        value = mt.load(block, boundary_check=(0, 1), padding_option="zero")
        dest = mt.make_block_ptr(out, (m, n), (1, m), (p*3, q*4), (3, 4), (0, 1))
        mt.store(dest, value+1.0, boundary_check=(0, 1))

    x = np.arange(35, dtype=np.float32).reshape((5, 7))
    out = np.empty_like(x.T, order="C")
    k = kernel[2, 2](x, out, *x.shape)
    np.testing.assert_array_equal(out, x.T+1)
    assert "DMA.LD.BLOCK" in k.npuasm and "DMA.ST.BLOCK" in k.npuasm
    assert k.last_sim_stats.hbm_bytes_read == x.nbytes
    assert k.last_sim_stats.hbm_bytes_written == out.nbytes


def test_num_programs_and_negative_strides():
    @mt.jit
    def kernel(x, out):
        j = mt.program_id(0)
        n = mt.num_programs(0)
        read = mt.make_block_ptr(x+7, (8,), (-1,), (j*4,), (4,), (0,))
        write = mt.make_block_ptr(out, (8,), (1,), ((n-j-1)*4,), (4,), (0,))
        mt.store(write, mt.load(read))

    x = np.arange(8, dtype=np.float32)
    out = np.zeros_like(x)
    kernel[2](x, out)
    np.testing.assert_array_equal(out, [3, 2, 1, 0, 7, 6, 5, 4])


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_large_batched_product_tiles_k_and_edges(dtype):
    rng = np.random.default_rng(37)
    a = rng.standard_normal((3, 35, 69)).astype(dtype)
    b = rng.standard_normal((3, 69, 53)).astype(dtype)
    out = np.empty((3, 35, 53), np.float32)
    hw = mt.NPUMatMulHWConfig(vmem_size_bytes=8192, num_cores=3)
    k = batch_kernel[1](a, b, out, npu_config=hw)
    assert k.dispatch_grid[2] == 3 and k.total_vmem_bytes <= hw.vmem_size_bytes
    assert "LOOP" in k.npuasm
    assert k.last_sim_stats.programs_executed == np.prod(k.dispatch_grid)
    np.testing.assert_allclose(out, a.astype(np.float32) @ b.astype(np.float32), atol=1e-5, rtol=1e-5)
    sim = NPUSimulator().load_binary(k.binary).bind_inputs(a=a, b=b)
    sim.run()
    np.testing.assert_array_equal(sim.read_output(), out)


def test_manual_batched_tile_shape_and_broadcast():
    @mt.jit
    def kernel(a, b, out):
        mt.store(out, mt.matmul(a, b))

    rng = np.random.default_rng(31)
    a = rng.standard_normal((2, 1, 5, 9), dtype=np.float32)
    b = rng.standard_normal((3, 9, 7), dtype=np.float32)
    out = np.empty((2, 3, 5, 7), np.float32)
    k = kernel[1](a, b, out, tile=(4, 4, 4))
    assert k.dispatch_grid == (2, 2, 6)
    np.testing.assert_allclose(out, a @ b, atol=2e-6)


@pytest.mark.parametrize("left", [False, True])
def test_matmul_after_layout_transform(left):
    @mt.jit
    def kernel(a, b, out, LEFT: mt.constexpr):
        if LEFT:
            z = mt.trans(a) @ mt.load(b)
        else:
            z = mt.dot(a, mt.load(b).permute(1, 0))
        mt.store(out, z)

    a = np.arange(15, dtype=np.float32).reshape(3, 5)
    b = np.arange(20, dtype=np.float32).reshape(5, 4)
    out = np.empty((3, 4), np.float32)
    k = kernel[1](a.T.copy() if left else a, b if left else b.T.copy(), out, left)
    np.testing.assert_allclose(out, a @ b)
    assert "MXU.MATMUL" in k.npuasm
