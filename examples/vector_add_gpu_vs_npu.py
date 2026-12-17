"""Compare GPU (SIMT/Warp) vs NPU (SRAM/DMA/VLIW) lowering from the exact same Triton kernel.

Run with:
    PYTHONPATH=. .venv/bin/python examples/vector_add_gpu_vs_npu.py
"""

from __future__ import annotations

import torch

import minitriton as mt
import minitriton.language as tl


@mt.jit
def add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f" {title}")
    print("=" * 78)


def main() -> None:
    torch.manual_seed(0)
    size = 4096
    x = torch.rand(size, device="cuda", dtype=torch.float32)
    y = torch.rand(size, device="cuda", dtype=torch.float32)
    out_gpu = torch.empty_like(x)
    out_npu = torch.empty_like(x)

    grid = lambda meta: (cdiv(size, meta["BLOCK_SIZE"]),)

    # 1) Compile & run on NVIDIA GPU (RTX 2080 SUPER sm_75)
    gpu_compiled = add_kernel[grid](x, y, out_gpu, size, BLOCK_SIZE=1024, num_warps=4, target="cuda")

    # 2) Compile & run the EXACT SAME kernel on Virtual NPU (SRAM + DMA Double Buffering + VLIW)
    npu_compiled = add_kernel[grid](x, y, out_npu, size, BLOCK_SIZE=1024, target="npu")

    banner("SHARED LAYER 2: Hardware-Agnostic TTIR (Identical for GPU and NPU!)")
    assert gpu_compiled.ttir == npu_compiled.ttir
    print(gpu_compiled.ttir)

    banner("GPU PATH — LAYER 3: TTGIR (SIMT: #ttg.blocked, Warps, Threads, Coalesce)")
    print(gpu_compiled.ttgir)

    banner("NPU PATH — LAYER 3: NPU-IR Pass Trace (NO Warps! SRAM Tiling -> VMEM Alloc -> VLIW Double Buffer)")
    for snap in npu_compiled.npu_pass_trace:
        print(f"--- after [{snap.pass_name}] ---")
        print(snap.ir_text)

    banner("NPU PATH — LAYER 4/5: VLIW Assembly (.npuasm)")
    print(npu_compiled.npuasm.rstrip())

    banner("VERIFICATION & NPU CYCLE-MODEL STATS")
    expected = x + y
    gpu_err = (out_gpu - expected).abs().max().item()
    npu_err = (out_npu - expected).abs().max().item()
    stats = npu_compiled.last_sim_stats
    assert stats is not None

    print(f"GPU max error          : {gpu_err:.3e} (sm_75, {gpu_compiled.ptxas_stats.registers} regs, {len(gpu_compiled.cubin)}B CUBIN)")
    print(f"NPU max error          : {npu_err:.3e} ({npu_compiled.target.name}, {len(npu_compiled.binary)}B binary)")
    print(f"NPU VMEM used          : {stats.vmem_used_bytes} / {stats.vmem_capacity_bytes} bytes (ping-pong double-buffered={npu_compiled.double_buffered})")
    print(f"NPU unpipelined cycles : {stats.unpipelined_cycles}")
    print(f"NPU VLIW cycles        : {stats.vliw_cycles}  ({stats.pipeline_speedup:.2f}x latency hiding via DMA double-buffering)")
    print(f"NPU DMA read / write   : {stats.dma_bytes_read} B / {stats.dma_bytes_written} B")
    print(f"NPU VPU SIMD insts     : {stats.vpu_vector_ops} (width={npu_compiled.target.vpu_width}xf32)")

    assert gpu_err == 0.0
    assert npu_err == 0.0
    print("\nPASS: Same Triton kernel produces bit-exact results on both GPU and NPU!")


if __name__ == "__main__":
    main()
