import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from ctriton import compile_triton_kernel
from ctriton.runtime.launcher import TritonKernel


@triton.jit
def fill(out, value, BLOCK: tl.constexpr):
    tl.store(out + tl.arange(0, BLOCK), value)


def test_default_backend_matches_triton(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    out = torch.empty(128, dtype=torch.int32)
    result = compile_triton_kernel(fill, out, 7, BLOCK=128)

    source = ASTSource(
        fill,
        signature={"out": "*i32", "value": "i32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 128},
        attrs={(0,): [["tt.divisibility", 16]], (1,): []},
    )
    reference = triton.compile(source, target=GPUTarget("cuda", 75, 32))

    assert isinstance(result.kernel, TritonKernel)
    assert result.kernel.compiled.hash == reference.hash
    for stage in ("ttir", "ttgir", "llir", "ptx", "cubin"):
        assert result.kernel.asm[stage] == reference.asm[stage]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5),
    reason="requires an sm_75 GPU",
)
def test_default_backend_launches_kernel():
    out = torch.empty(128, device="cuda", dtype=torch.int32)
    result = compile_triton_kernel(fill, out, 7, BLOCK=128)
    result.kernel[(1,)](out, 7, 128)
    torch.testing.assert_close(out, torch.full_like(out, 7))
