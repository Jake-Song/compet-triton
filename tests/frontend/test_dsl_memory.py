"""Regression tests for pointer expressions that used to become linear DMA."""

import numpy as np
import pytest

import minitriton as mt
from mininpu import NPUSimulator, assemble, disassemble


@mt.jit
def addressing(X, O, n, MODE: mt.constexpr, BLOCK: mt.constexpr):
    i = mt.program_id(0) * BLOCK + mt.arange(0, BLOCK)
    src = i
    dst = i
    read = i < n
    write = i < n
    if MODE == 1:
        src = 2 * i
    if MODE == 2:
        src = i + 1
    if MODE == 3:
        src = 7 - i
    if MODE == 4:
        dst = 2 * i
    if MODE == 5:
        dst = i + 1
    if MODE == 6:
        read = i >= n
    if MODE == 7:
        read = i < 4
    if MODE == 8:
        write = i < 4
    if MODE == 9:
        read = i % 2 == 0
    if MODE == 10:
        write = i % 2 == 0
    a = mt.load(X + src, mask=read, other=-3.0)
    mt.store(O + dst, a, mask=write)


@pytest.mark.parametrize("mode", range(11))
def test_preserve_individual_addresses_and_masks(mode):
    x = np.arange(16, dtype=np.float32)
    out = np.full_like(x, -1234)
    ref = out.copy()
    i = np.arange(8)
    read = {6: i >= 8, 7: i < 4, 9: i % 2 == 0}.get(mode, i < 8)
    write = {8: i < 4, 10: i % 2 == 0}.get(mode, i < 8)
    src = {1: 2*i, 2: i+1, 3: 7-i}.get(mode, i)
    dst = {4: 2*i, 5: i+1}.get(mode, i)
    ref[dst[write]] = np.where(read, x[src], -3)[write]
    kernel = addressing[1](x, out, 8, mode, 8, trace=True)
    np.testing.assert_array_equal(out, ref)
    if not mode:
        assert isinstance(kernel, mt.CompiledNPUKernel)
        return
    assert "DMA.GATHER" in kernel.npuasm or "DMA.SCATTER" in kernel.npuasm
    out.fill(-1234)
    binary = assemble(disassemble(kernel.binary))
    assert binary == kernel.binary
    sim = NPUSimulator().load_binary(binary).bind_inputs(x, out, 8)
    sim.run()
    np.testing.assert_array_equal(out, ref)


@mt.jit
def indirect(X, Idx, O, n, READ: mt.constexpr):
    i = mt.program_id(0) * 8 + mt.arange(0, 8)
    idx = mt.load(Idx + i, mask=i < n, other=-1)
    if READ:
        v = mt.load(X + idx, mask=i < n)
        mt.store(O + i, v, mask=i < n)
    else:
        v = mt.load(X + i, mask=i < n)
        mt.store(O + idx, v, mask=i < n)


@pytest.mark.parametrize("read", [True, False])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_indirect_load_store(read, dtype):
    x = np.arange(13, dtype=np.float32)
    idx = np.arange(12, -1, -1, dtype=dtype)
    out = np.full_like(x, -1)
    indirect[2](x, idx, out, len(x), read)
    np.testing.assert_array_equal(out, x[::-1])


def test_fp64_never_silently_loses_precision():
    x = np.full(8, 2**24, dtype=np.float64)
    with pytest.raises(TypeError, match="float64|FP64"):
        addressing[1](x, x.copy(), 8, 0, 8)


@pytest.mark.parametrize("n", [1, 8, 9, 13])
def test_canonical_mask_preserves_tail_and_bytes(n):
    x = np.arange(n, dtype=np.float32)
    out = np.full(16, -4, dtype=np.float32)
    kernel = addressing[(n + 7) // 8](x, out, n, 0, 8)
    np.testing.assert_array_equal(out[:n], x)
    np.testing.assert_array_equal(out[n:], -4)
    assert kernel.last_sim_stats.dma_bytes_read == n * 4
    assert kernel.last_sim_stats.dma_bytes_written == n * 4


@mt.jit
def lookup(table, ids, out):
    rows = mt.embedding(table, mt.load(ids))
    mt.store(out, rows)


def test_embedding_fetches_only_selected_rows():
    table = np.arange(1024*7, dtype=np.float32).reshape(1024, 7)
    ids = np.array([[7, 0, 1], [1023, 3, 7]], np.int32)
    out = np.empty((*ids.shape, 7), np.float32)
    k = lookup[1](table, ids, out, trace=True)
    np.testing.assert_array_equal(out, table[ids])
    assert k.last_sim_stats.hbm_bytes_read == ids.nbytes + out.nbytes
    assert k.total_vmem_bytes < table.nbytes
    assert "npu.dma_gather" in k.npuir


@pytest.mark.parametrize("local", [False, True])
def test_gather_scatter_axis_and_flat(local):
    @mt.jit
    def access(x, ids, out, dest, LOCAL: mt.constexpr):
        idx = mt.load(ids)
        if LOCAL:
            data = mt.load(x)
            values = mt.gather(data, idx, axis=-1)
            mt.store(dest, mt.scatter(mt.load(dest), idx, values, axis=1))
        else:
            values = mt.gather(x, idx, axis=1)
            mt.scatter(dest, idx, values, axis=-1)
        mt.store(out, values)

    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    ids = np.array([[1, 0], [3, 3], [1, 2]], np.int64)
    out = np.empty_like(ids, dtype=np.float32)
    dest = np.full_like(x, -1)
    ref = dest.copy()
    access[1](x, ids, out, dest, local)
    values = np.take_along_axis(x, ids, axis=1)
    np.testing.assert_array_equal(out, values)
    np.put_along_axis(ref, ids, values, axis=1)
    np.testing.assert_array_equal(dest, ref)


def test_gather_mask_precedes_address_validation():
    @mt.jit
    def masked(x, ids, out):
        i = mt.arange(0, 8)
        j = mt.load(ids + i)
        value = mt.gather(x, j, mask=j >= 0, other=11.0)
        mt.scatter(out, i, value)

    ids = np.array([0, -1, 2, -1, 3, 2, 2, 1], np.int32)
    table = np.arange(4, dtype=np.float32)
    out = np.empty(8, np.float32)
    masked[1](table, ids, out)
    np.testing.assert_array_equal(out, np.where(ids >= 0, table[ids], 11))
    ids[-1] = 4
    with pytest.raises(IndexError, match="HBM index"):
        masked[1](table, ids, out)


def test_indexed_address_dtype_and_large_id():
    x = np.arange(8, dtype=np.float32)
    with pytest.raises(TypeError, match="integer"):
        indirect.compile(x, x, x, 8, True)
    indices = np.full(8, 2**32 + 3, np.int64)
    with pytest.raises(IndexError, match="4294967299"):
        indirect[1](x, indices, x.copy(), 8, True)


def test_dynamic_stride_with_distinct_masks():
    @mt.jit
    def strides(x, out, n, stride):
        i = mt.program_id(0) * 8 + mt.arange(0, 8)
        v = mt.load(x + stride * i, mask=i < n, other=-1.0)
        mt.store(out + i, v, mask=i < 15)

    for stride in (2, 3):
        x = np.arange(40, dtype=np.float32)
        out = np.full(16, 17.0, np.float32)
        strides[2](x, out, 13, stride)
        np.testing.assert_array_equal(out[:13], x[:13*stride:stride])
        np.testing.assert_array_equal(out[13:15], -1)
        assert out[15] == 17


def test_unmasked_linear_oob_and_negative_length_are_diagnosed():
    x = np.arange(7, dtype=np.float32)
    out = np.full(8, -2.0, dtype=np.float32)
    with pytest.raises(IndexError, match="HBM"):
        addressing[1](x, out, 8, 0, 8)
    np.testing.assert_equal(out, -2)
    with pytest.raises(ValueError, match="length"):
        addressing[1](x, out, -1, 0, 8)


def test_reject_non_boolean_mask():
    @mt.jit
    def kernel(x, out):
        i = mt.arange(0, 8)
        a = mt.load(x+i)
        mt.store(out+i, a, mask=a)

    x = np.arange(8, dtype=np.float32)
    with pytest.raises(TypeError, match="boolean"):
        kernel.compile(x, x)


def test_grid_and_address_on_flattened_matrix():
    @mt.jit
    def kernel(x, out):
        row = mt.program_id(0)
        j = mt.arange(0, 8)
        a = mt.load(x + row*8 + j)
        mt.store(out + row, mt.sum(a))

    x = np.arange(24, dtype=np.float32).reshape(3, 8)
    out = np.zeros(3, np.float32)
    kernel[3](x, out)
    np.testing.assert_equal(out, x.sum(axis=1))


def test_strided_host_views_and_composed_masks():
    @mt.jit
    def kernel(x, out, n):
        i = mt.program_id(0) * 8 + mt.arange(0, 8)
        enabled = (1 <= i < n and i % 2 == 0) or i == 0
        a = mt.load(pointer=x + i, mask=enabled, other=-3.0)
        mt.store(pointer=out + i, value=a, mask=i < n)

    x = np.arange(39, dtype=np.float32)[::-3]
    base = np.full(26, 12, np.float32)
    out = base[1::2]
    kernel[2](x, out, x.size)
    np.testing.assert_equal(out, np.where(np.arange(x.size) % 2 == 0, x, -3))
    np.testing.assert_equal(base[::2], 12)


def test_scalar_register_float_math_and_boolean_mask():
    @mt.jit
    def kernel(x, out):
        i = mt.program_id()
        a = mt.load(x + i, mask=True)
        dead = mt.load(x + (100 + i), mask=False, other=1.0)
        mt.store(out + i, (a + dead) / 2.0)

    x = np.arange(7, dtype=np.float32)
    out = np.zeros_like(x)
    kernel[7](x, out)
    np.testing.assert_equal(out, (x + 1) / 2)


@pytest.mark.parametrize("case, error", [
    (1, "keyword"), (2, "Incompatible tensor shapes"), (3, "numeric"), (4, "mask"), (5, "keyword"),
])
def test_invalid_memory_arguments_are_compile_errors(case, error):
    @mt.jit
    def kernel(x, out, CASE: mt.constexpr):
        i = mt.arange(0, 8)
        if CASE == 1:
            i = i + mt.program_id(ax=0)
        if CASE == 2:
            v = mt.load(x+i, mask=i<7, other=mt.full((2, 4), 1.0))
        if CASE == 3:
            mt.store(out+i, "untyped")
        if CASE == 4:
            v = mt.load(x+i, other=1.0)
        if CASE == 5:
            v = mt.load(x+i, msk=i<8)

    x = np.arange(8, dtype=np.float32)
    with pytest.raises((ValueError, TypeError), match=error):
        kernel.compile(x, x, case)


def test_fractional_offset_not_truncated_even_with_integer_lhs():
    @mt.jit
    def kernel(x, out):
        i = mt.arange(0, 8)
        mt.store(out+i, mt.load(x + i * 0.5))

    x = np.arange(8, dtype=np.float32)
    with pytest.raises(TypeError, match="integer"):
        kernel.compile(x, x)


@pytest.mark.parametrize("local", [False, True])
def test_kv_cache_scatter_then_read_in_different_order(local):
    @mt.jit
    def kernel(cache, row_ids, update, query, out, LOCAL: mt.constexpr):
        positions = mt.load(row_ids)
        columns = mt.arange(0, 8)
        dst = positions[:, None] * 8 + columns[None, :]
        mt.scatter(cache, dst, mt.load(update), mask=positions[:, None] >= 0)
        if LOCAL:
            selected = mt.index_select(mt.load(cache), 0, mt.load(query))
        else:
            selected = mt.index_select(cache, 0, mt.load(query))
        mt.store(out, selected)

    cache = np.full((17, 8), -1.0, np.float16)
    ids = np.array([16, -1, 7, 0], np.int64)
    update = np.arange(32, dtype=np.float16).reshape(4, 8)
    query = np.array([7, 8, 16, 0, 7], np.int32)
    out = np.empty((5, 8), np.float16)
    expected = cache.copy()
    expected[ids[ids >= 0]] = update[ids >= 0]
    kernel[1](cache, ids, update, query, out, local)
    np.testing.assert_array_equal(cache, expected)
    np.testing.assert_array_equal(out, expected[query])


@pytest.mark.parametrize("field, reason", [
    ("dtype", "typed HBM"), ("index", "memory index"), ("mask", "memory mask"),
    ("count", "operand count"), ("shape", "operand shape"),
])
def test_isa_rejects_invalid_indexed_access_descriptors(field, reason):
    from mininpu.isa import Program

    x = np.arange(16, dtype=np.float32)
    program = Program.decode(addressing.compile(x, np.zeros_like(x), 8, 1, 8).binary)
    desc = next(i.desc for i in program.code if i.op == "DMA.GATHER")
    if field == "dtype":
        desc["dtype"] = "i64"
    elif field == "index":
        desc["input_types"][0] = "f32"
    elif field == "mask":
        desc["input_types"][1] = "i32"
    elif field == "count":
        desc["masked"] = False
    else:
        desc["inputs"][0] = [-1]
    with pytest.raises(ValueError, match=reason):
        program.encode()


def test_ttir_can_be_recompiled_without_mutating_the_caller():
    from minitriton.frontend import ParamSpec, parse_python_to_raw_ttir
    from minitriton.ir.types import F32, I32, PointerType
    from minitriton.passes.ttir import run_ttir_pipeline

    specs = [ParamSpec("X", PointerType(F32)), ParamSpec("O", PointerType(F32)), ParamSpec("n", I32)]
    raw = parse_python_to_raw_ttir(addressing.fn, specs, {"MODE": 1, "BLOCK": 8}).raw_ttir_module
    optimized, _ = run_ttir_pipeline(raw)
    original = optimized.dump()
    binary = mt.compile_npu_ttir_module(optimized).binary
    assert optimized.dump() == original
    assert mt.compile_npu_ttir_module(optimized).binary == binary
    sim = mt.NPUSimulator().load_binary(binary).bind_inputs(X=np.arange(16, dtype=np.float32), n=8,
                                                           O=np.empty(8, np.float32))
    sim.run()
    np.testing.assert_equal(sim.read_output(), np.arange(0, 16, 2))


def test_axis_indexing_vector_buffer_and_runtime_boolean():
    @mt.jit
    def kernel(x, out, enabled):
        i = mt.arange(0, 4)
        a = mt.gather(x, 7-i, axis=0, mask=enabled, other=42.0)
        mt.store(out, a)

    x = np.arange(8, dtype=np.float32)
    out = np.empty(4, np.float32)
    kernel[1](x, out, True)
    np.testing.assert_array_equal(out, x[:3:-1])
    kernel[1](x, out, False)
    np.testing.assert_array_equal(out, 42)
