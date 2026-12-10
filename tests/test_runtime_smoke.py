"""Phase 0 smoke test: verify SM75Target, ptxas assembly, and CUDA Driver execution on RTX 2080 SUPER."""

import torch

from ctriton.codegen.ptxas import assemble_ptx
from ctriton.runtime.launcher import CompiledKernel
from ctriton.target.sm75 import SM75


SIMPLE_VEC_ADD_PTX = """
.version 8.0
.target sm_75
.address_size 64

.visible .entry smoke_vec_add(
    .param .u64 ptr_a,
    .param .u64 ptr_b,
    .param .u64 ptr_c,
    .param .u32 n_elements
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [ptr_a];
    ld.param.u64 %rd2, [ptr_b];
    ld.param.u64 %rd3, [ptr_c];
    ld.param.u32 %r1, [n_elements];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;

    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    mul.wide.u32 %rd4, %r5, 4;
    add.s64 %rd5, %rd1, %rd4;
    add.s64 %rd6, %rd2, %rd4;
    add.s64 %rd7, %rd3, %rd4;

    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    add.f32 %f3, %f1, %f2;
    st.global.f32 [%rd7], %f3;

DONE:
    ret;
}
"""


def test_sm75_occupancy_model() -> None:
    # 128 threads/block (4 warps), 32 regs/thread -> 8 blocks/SM (32 warps/SM = 100%)
    assert SM75.max_active_blocks(128, 32, 0) == 8
    assert SM75.occupancy(128, 32, 0) == 1.0
    # 256 threads/block (8 warps), 64 regs/thread -> 4 blocks/SM (32 warps/SM = 100%)
    assert SM75.max_active_blocks(256, 64, 0) == 4
    # 256 threads/block (8 warps), 96 regs/thread -> 2 blocks/SM (50%)
    assert SM75.max_active_blocks(256, 96, 0) == 2
    assert SM75.occupancy(256, 96, 0) == 0.5
    # 48KB smem -> 1 block/SM (since 64KB/SM total)
    assert SM75.max_active_blocks(256, 64, 49152) == 1


def test_ptxas_and_cuda_driver_execution() -> None:
    assert torch.cuda.is_available()
    compiled = assemble_ptx(SIMPLE_VEC_ADD_PTX, "smoke_vec_add", target=SM75)
    assert len(compiled.cubin) > 0
    assert compiled.stats.registers > 0
    assert compiled.stats.spill_stores == 0

    kernel = CompiledKernel(
        compiled=compiled,
        param_types=["ptr", "ptr", "ptr", "u32"],
        block_dim=(256, 1, 1),
    )

    n = 100_003
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    c = torch.empty_like(a)

    grid = ((n + 255) // 256,)
    kernel[grid](a, b, c, n)
    torch.cuda.synchronize()

    torch.testing.assert_close(c, a + b)
