"""FP32 Pallas counterparts of the MiniTriton NPU kernels.

The default TPU interpreter models HBM, VMEM, DMA and semaphores on the CPU.
No MiniTriton compiler passes or simulator calls are involved in execution.
"""

from __future__ import annotations

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu



_HBM = pl.BlockSpec(memory_space=pltpu.HBM)
_DMA = pltpu.SemaphoreType.DMA


def _check_vmem(needed: int, capacity: int) -> None:
    if needed > capacity:
        raise MemoryError(f"NPU VMEM overflow: requires {needed} bytes, capacity {capacity} bytes")


def _pad(x, *blocks):
    return jnp.pad(x, [(0, -dim % block) for dim, block in zip(x.shape, blocks, strict=True)])


def _pipeline(steps, stages, copies, compute):
    """Keep up to stages - 1 future loads outstanding, with one semaphore per slot."""
    def issue(t):
        for copy in copies(t, t % stages):
            copy.start()

    for t in range(min(stages - 1, steps)):
        issue(t)

    def step(t, _):
        future = t + stages - 1

        @pl.when(future < steps)
        def prefetch():
            issue(future)

        slot = t % stages
        for copy in copies(t, slot):
            copy.wait()
        compute(t, slot)

    lax.fori_loop(0, steps, step, None)


def _xor_tile(tile):
    """MiniTriton SwizzleEncoding(vec=1, per_phase=1) is its own inverse."""
    rows, cols = tile.shape
    phase = jnp.arange(rows)[:, None] % min(16, cols)
    return jnp.take_along_axis(tile, jnp.arange(cols)[None, :] ^ phase, axis=1)


def matmul(
    a, b, *, block_m=32, block_n=32, block_k=16, num_stages=2, swizzle=True,
    vmem_size_bytes=64 * 1024, interpret=True,
) -> jax.Array:
    """One program per output tile. Stream K tiles through two VMEM rings."""
    a, b = jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0] or not a.size or not b.size:
        raise ValueError("expected nonempty matrices A[M,K], B[K,N]")
    m = a.shape[0]
    n = b.shape[1]
    bm, bn, bk, s = block_m, block_n, block_k, num_stages
    if min(bm, bn, bk, s) < 1:
        raise ValueError("block dimensions and num_stages must be positive")
    # XOR must keep every column within its phase group, including the last group.
    if swizzle and any(c % 16 and c & (c - 1) for c in (bk, bn)):
        raise ValueError("XOR requires block_k and block_n to be powers of two or multiples of 16")
    _check_vmem(4 * (s * (bm * bk + bk * bn) + bm * bn), vmem_size_bytes)
    a, b = _pad(a, bm, bk), _pad(b, bk, bn)
    steps = a.shape[1] // bk

    def kernel(a_ref, b_ref, c_ref, a_ring, b_ring, a_sem, b_sem):
        rows = pl.ds(pl.program_id(0) * bm, bm)
        cols = pl.ds(pl.program_id(1) * bn, bn)

        def copies(t, slot):
            ks = pl.ds(t * bk, bk)
            return (
                pltpu.make_async_copy(a_ref.at[rows, ks], a_ring.at[slot], a_sem.at[slot]),
                pltpu.make_async_copy(b_ref.at[ks, cols], b_ring.at[slot], b_sem.at[slot]),
            )

        def compute(t, slot):
            if swizzle:
                # DMA delivers linear data. Model the virtual NPU layout explicitly
                # in the same slots, then decode logical operands for the dot.
                a_ring[slot] = _xor_tile(a_ring[slot])
                b_ring[slot] = _xor_tile(b_ring[slot])
                lhs, rhs = _xor_tile(a_ring[slot]), _xor_tile(b_ring[slot])
            else:
                lhs, rhs = a_ring[slot], b_ring[slot]
            c_ref[...] += jnp.dot(lhs, rhs, precision=lax.Precision.HIGHEST)

        c_ref[...] = jnp.zeros((bm, bn), jnp.float32)
        _pipeline(steps, s, copies, compute)

    out = pl.pallas_call(
        kernel,
        name="npu_matmul",
        grid=(a.shape[0] // bm, b.shape[1] // bn),
        in_specs=[_HBM, _HBM],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j: (i, j)),
        out_shape=jax.ShapeDtypeStruct((a.shape[0], b.shape[1]), jnp.float32),
        scratch_shapes=(
            pltpu.VMEM((s, bm, bk), jnp.float32), pltpu.VMEM((s, bk, bn), jnp.float32),
            _DMA((s,)), _DMA((s,)),
        ),
        interpret=pltpu.InterpretParams(detect_races=True) if interpret else False,
    )(a, b)
    return out[:m, :n]


def vector_add(x, y, *, block_size=1024, tile_elems=256, vmem_size_bytes=32 * 1024, interpret=True):
    """Tile one block per program and ping-pong input and output DMA."""
    return _vector((x, y), block_size, tile_elems, vmem_size_bytes, interpret, affine=False, reuse=True)


def affine_relu(
    x, w, b, *, block_size=1024, tile_elems=256, vmem_size_bytes=32 * 1024,
    reuse_intermediate_buffers=True, interpret=True,
):
    """Fuse max(x * w + b, 0) without an intermediate HBM tensor."""
    return _vector((x, w, b), block_size, tile_elems, vmem_size_bytes, interpret, affine=True, reuse=reuse_intermediate_buffers)


def _vector(inputs, block_size, tile_elems, vmem_size_bytes, interpret, *, affine, reuse):
    tile = min(tile_elems, block_size)
    if tile <= 0 or block_size % tile:
        raise ValueError("block_size must be positive and divisible by tile_elems")
    arrays = tuple(jnp.asarray(x, jnp.float32) for x in inputs)
    n = arrays[0].size
    if not n or any(x.shape != (n,) for x in arrays):
        raise ValueError("expected nonempty vectors of equal length")
    steps = block_size // tile
    s = min(steps, 2)
    # The model aligns each VMEM slot start to 64 bytes.
    num_slots = (len(inputs) + 1 + int(affine and not reuse)) * s
    stride = (4 * tile + 63) // 64 * 64
    _check_vmem((num_slots - 1) * stride + 4 * tile, vmem_size_bytes)
    arrays = tuple(_pad(x, block_size) for x in arrays)

    def kernel(refs, out, rings, dst, load_sems, store_sem, *scratch):
        base = pl.program_id(0) * block_size

        def copies(t, slot):
            region = pl.ds(base + t * tile, tile)
            return tuple(
                pltpu.make_async_copy(src.at[region], ring.at[slot], sem.at[slot])
                for src, ring, sem in zip(refs, rings, load_sems, strict=True)
            )

        def store(t):
            slot = t % s
            region = pl.ds(base + t * tile, tile)
            return pltpu.make_async_copy(dst.at[slot], out.at[region], store_sem.at[slot])

        def compute(t, slot):
            # The old output DMA must finish before its slot can be overwritten.
            @pl.when(t >= s)
            def wait_store():
                store(t - s).wait()

            if affine:
                x, w, b = rings
                tmp = dst if reuse else scratch[0]
                tmp[slot] = x[slot] * w[slot] + b[slot]
                dst[slot] = jnp.maximum(tmp[slot], 0.0)
            else:
                x, y = rings
                dst[slot] = x[slot] + y[slot]
            store(t).start()

        _pipeline(steps, s, copies, compute)
        for t in range(steps - s, steps):
            store(t).wait()

    ring = pltpu.VMEM((s, tile), jnp.float32)
    sem = _DMA((s,))
    scratch = ((ring,) * len(inputs), ring, (sem,) * len(inputs), sem)
    if affine and not reuse:
        scratch += (ring,)
    result = pl.pallas_call(
        kernel,
        name="npu_affine_relu" if affine else "npu_vector_add",
        grid=(arrays[0].size // block_size,),
        in_specs=[(_HBM,) * len(inputs)],
        out_specs=_HBM,
        out_shape=jax.ShapeDtypeStruct(arrays[0].shape, jnp.float32),
        scratch_shapes=scratch,
        interpret=pltpu.InterpretParams(detect_races=True) if interpret else False,
    )(arrays)
    return result[:n]
