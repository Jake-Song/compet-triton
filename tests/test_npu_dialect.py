"""Native MLIR round trips, invalid programs and simulator integration."""

import numpy as np
import pytest

import minitriton as mt
from minitriton.npu.mlir import verify_npu_ir


def test_matmul_snapshots_and_ring_wraparound():
    kernel = mt.compile_npu_matmul(35, 21, 85, num_stages=3)
    stages = {s.pass_name: s.ir_text for s in kernel.pass_trace}
    for source in stages.values():
        assert verify_npu_ir(source).strip() == source.strip()
    assert '"npu.matmul"' in stages["npu.matmul"]
    assert "tile = array<i64: 32, 32, 16>" in stages["npu.tile"]
    assert "phase_a = 16" in stages["npu.layout"]
    assert "memref<3x32x16xf32>" in stages["npu.allocate"]
    assert "!npu.token" in kernel.npuir
    assert kernel.npuir == kernel.ir.dump() == stages["npu.pipeline"]
    assert kernel.npuir.count('"npu.wait"') == kernel.npuir.count('"npu.mxu_matmul"') == 6
    assert '"npu.matmul"' not in kernel.npuir
    loads = [s for s in kernel.schedule if s.opcode == "npu.dma_load_2d"]
    assert [s.slot for s in loads] == [0, 1, 2, 0, 1, 2]
    assert kernel.total_vmem_bytes == 16384 + 64


@pytest.mark.parametrize("before,after,error", [
    ("!npu.token", "index", "type|token"),
    ("npu.mxu_matmul", "npu.unregistered_op", "unregistered|unknown|custom op"),
    ("slot = 0", "slot = 1", "slot mismatch"),
    ("offset = 6208", "offset = 0", "overlapping VMEM"),
    ("phase = 16", "phase = 3", "XOR phase"),
    ("npu.capacity = 65536", "npu.capacity = 12288", "exceeds VMEM"),
])
def test_dialect_rejects_invalid_matrix_ir(before, after, error):
    source = mt.compile_npu_matmul(77, 53, 85, num_stages=3).npuir
    assert before in source
    with pytest.raises(ValueError, match=error):
        verify_npu_ir(source.replace(before, after, 1))


def test_reject_overwrite_before_mxu_consumes_tile():
    lines = mt.compile_npu_matmul(77, 53, 85, num_stages=3).npuir.splitlines()
    issue = next(i for i, line in enumerate(lines) if "kTile = 3" in line)
    consume = next(i for i, line in enumerate(lines) if '"npu.mxu_matmul"' in line)
    lines.insert(consume, lines.pop(issue))
    with pytest.raises(ValueError, match="reuse of a live slot"):
        verify_npu_ir("\n".join(lines))


def test_reject_incompatible_matmul_operands():
    source = mt.compile_npu_matmul(35, 21, 49).pass_trace[0].ir_text
    with pytest.raises(ValueError, match="expected static"):
        verify_npu_ir(source.replace("49x21xf32", "48x21xf32"))


@mt.jit
def affine(x, y, bias, out, n, BLOCK_SIZE: mt.constexpr):
    idx = mt.program_id(0) * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    mask = idx < n
    a = mt.load(x + idx, mask=mask)
    b = mt.load(y + idx, mask=mask)
    c = mt.load(bias + idx, mask=mask)
    mt.store(out + idx, mt.maximum(a * b + c, 0.0), mask=mask)


def test_vector_native_schedule_and_immediate():
    rng = np.random.default_rng(42)
    x, y, b = rng.standard_normal((3, 1003), dtype=np.float32)
    out = np.empty_like(x)
    kernel = affine[(1,)](x, y, b, out, len(x), BLOCK_SIZE=1024, target="npu")
    np.testing.assert_allclose(out, np.maximum(x * y + b, 0.0), atol=1e-6)
    for snap in kernel.npu_pass_trace:
        assert verify_npu_ir(snap.ir_text).strip() == snap.ir_text.strip()
    assert kernel.npuir.count('"npu.vpu_fma"') == 4
    assert kernel.npuir.count('"npu.vpu_max"') == 4
    assert kernel.total_vmem_bytes == 4 * 2 * 256 * 4 + 7 * 64
    with pytest.raises(ValueError, match="pipeline step"):
        verify_npu_ir(kernel.npuir.replace("step = 0", "step = 1", 1))
    with pytest.raises(ValueError, match="misaligned"):
        verify_npu_ir(kernel.npuir.replace("offset = 0", "offset = 1", 1))


def test_vector_reuse_is_decided_in_mlir():
    from minitriton.frontend.ast_to_ttir import ParamSpec
    from minitriton.ir.types import F32, I32, PointerType

    params = [ParamSpec(name, PointerType(F32), None) for name in ("x", "y", "bias", "out")]
    params.append(ParamSpec("n", I32, None))
    inputs = np.random.default_rng(123).standard_normal((3, 1003), dtype=np.float32)
    x, y, b = inputs
    for reuse, expected_bytes in [(True, 8192 + 7 * 64), (False, 10240)]:
        kernel = mt.compile_npu_kernel(
            affine.fn, params, {"BLOCK_SIZE": 1024}, reuse_intermediate_buffers=reuse,
        )
        assert kernel.total_vmem_bytes == expected_bytes
        assert f"npu.bytes = {expected_bytes} : i64" in kernel.npuir
        out = np.empty_like(x)
        kernel.launch(1, [x, y, b, out, len(x)])
        np.testing.assert_allclose(out, np.maximum(x * y + b, 0.0), atol=1e-6)


def test_cli_and_in_process_compiler_share_the_same_dialect():
    from pathlib import Path
    import subprocess

    source = mt.compile_npu_matmul(17, 31, 23).npuir
    driver = Path(__file__).resolve().parents[1] / "build/npu/npu-opt"
    result = subprocess.run([driver], input=source, text=True, capture_output=True, check=True)
    assert result.stdout == verify_npu_ir(source)
