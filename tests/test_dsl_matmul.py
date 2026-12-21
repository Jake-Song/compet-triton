"""Whole-matrix DSL lowering and the shared native MXU schedule."""

import numpy as np
import pytest

import minitriton as mt
import minitriton.language as tl


@mt.jit
def matmul(a, b, out):
    tl.store(out, tl.dot(tl.load(a), tl.load(b)))


@mt.jit
def projection(out, bias, b, a):
    acc = mt.dot(a, b)
    mt.store(out, mt.maximum(acc + mt.load(bias), 0.0))


def inputs(m=35, n=21, k=49):
    rng = np.random.default_rng(27)
    a = rng.standard_normal((m, k), dtype=np.float32)
    b = rng.standard_normal((k, n), dtype=np.float32)
    return a, b, np.empty((m, n), np.float32)


@pytest.mark.parametrize("shape", [(35, 21, 49), (1, 1, 1), (64, 64, 32)])
def test_dsl_dot_native_passes(shape):
    a, b, out = inputs(*shape)
    kernel = matmul[(1,)](a, b, out)
    assert isinstance(kernel, mt.CompiledNPUMatMul)
    assert "tt.dot" in kernel.raw_ttir and "tt.dot" in kernel.ttir
    assert [p.pass_name for p in kernel.npu_pass_trace] == [
        "npu.matmul", "npu.tile", "npu.layout", "npu.allocate", "npu.pipeline",
    ]
    assert '"npu.matmul"' in kernel.pass_trace[0].ir_text
    assert '"npu.mxu_matmul"' in kernel.npuir
    assert kernel.last_sim_stats.mxu_tiles > 0
    np.testing.assert_allclose(out, a @ b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("matrix_bias", [False, True])
def test_dsl_projection_binds_ssa_arguments_and_runs_epilogue_once(matrix_bias):
    a, b, out = inputs()
    bias = np.ones(out.shape if matrix_bias else b.shape[1], np.float32)
    hw = mt.NPUMatMulHWConfig(num_cores=2)
    kernel = projection[1](out, bias, b, a, npu_config=hw)
    assert kernel.hw == hw
    assert kernel.epilogue == mt.MatMulEpilogue("matrix" if matrix_bias else "column", "relu")
    assert kernel.last_stats.epilogue_cycles > 0
    assert all(kernel.last_stats.core_tile_counts)
    np.testing.assert_allclose(out, np.maximum(a @ b + bias, 0), atol=1e-4, rtol=1e-4)


def test_dsl_dot_cache_and_relaunch():
    a, b, out = inputs()
    kernel = matmul.compile(a, b, out)
    assert matmul.compile(a.copy(), b.copy(), out) is kernel
    assert matmul.compile(*inputs(k=50)) is not kernel
    assert matmul.compile(a, b, out, npu_config=mt.NPUMatMulHWConfig(num_cores=2)) is not kernel
    stats = kernel.launch(1, [-a, b, out], trace=True)
    assert stats.timeline
    np.testing.assert_allclose(out, -a @ b, atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="static shapes"):
        kernel.launch(1, list(inputs(k=50)))
    with pytest.raises(ValueError, match="grid"):
        matmul[2](a, b, out)


def test_dot_overlapping_output_preserves_later_input_tiles():
    a, b, _ = inputs(65, 65, 65)
    expected = a @ b
    matmul[1](a, b, a)
    np.testing.assert_allclose(a, expected, atol=1e-4, rtol=1e-4)


def test_dsl_dot_rejects_invalid_operands():
    a, b, out = inputs()
    with pytest.raises(ValueError, match="matching K"):
        matmul.compile(a, b[1:], out)
    with pytest.raises(ValueError, match="shape"):
        matmul.compile(a, b, out[1:])
    with pytest.raises(ValueError, match="contiguous"):
        matmul.compile(a.T, b, out)
    with pytest.raises(TypeError, match="FP32"):
        matmul.compile(a.astype(np.float16), b, out)
    with pytest.raises(ValueError, match="rank-2"):
        matmul.compile(a[0], b, out)
    with pytest.raises(TypeError, match="NPUMatMulHWConfig"):
        matmul.compile(a, b, out, npu_config=mt.NPUTargetConfig())


def test_dsl_dot_does_not_ignore_unsupported_operations():
    @mt.jit
    def shifted(a, b, out):
        tl.store(out, tl.dot(tl.load(a + 1), tl.load(b)))

    @mt.jit
    def scaled(a, b, out):
        tl.store(out, tl.dot(a, b) * 3.0)

    with pytest.raises(ValueError, match="without offsets"):
        shifted.compile(*inputs())
    with pytest.raises(ValueError, match="load_tile"):
        scaled.compile(*inputs())

    @mt.jit
    def scaled_tile(a, b, out):
        x = mt.load_tile(a, (0, 0), (16, 16))
        w = mt.load_tile(b, (0, 0), (16, 16))
        mt.store_tile(out, (0, 0), mt.dot(x, w) * 3.0)

    a, b, out = inputs(16, 16, 16)
    kernel = scaled_tile[1](a, b, out)
    assert "npu.mxu_tile_matmul" in kernel.npuir and "npu.vpu_mul" in kernel.npuir
    np.testing.assert_allclose(out, (a @ b) * 3.0, atol=1e-4, rtol=1e-4)


def test_standalone_ttir_reaches_the_same_matrix_backend():
    from minitriton.frontend import ParamSpec, parse_python_to_raw_ttir
    from minitriton.ir.types import F32, PointerType, TensorType
    from minitriton.passes.ttir import run_ttir_pipeline

    args = inputs()
    specs = [ParamSpec(name, TensorType(arg.shape, PointerType(F32)))
             for name, arg in zip(("a", "b", "out"), args)]
    raw = parse_python_to_raw_ttir(matmul.fn, specs, {}).raw_ttir_module
    ttir, _ = run_ttir_pipeline(raw)
    kernel = mt.compile_npu_ttir_module(ttir)
    assert kernel.npu_pass_trace == matmul.compile(*args).npu_pass_trace
    kernel.launch(1, list(args))
    np.testing.assert_allclose(args[2], args[0] @ args[1], atol=1e-4, rtol=1e-4)
