"""End-to-end Vector Add example demonstrating every MiniTriton compiler layer (AST -> SASS).

Run with:
    .venv/bin/python examples/vector_add.py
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


def print_banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f" {title}")
    print("=" * 78)


def main() -> None:
    torch.manual_seed(0)
    size = 98432  # divisible by 16 -> triggers 128-bit vectorized loads/stores (sizePerThread=[4])
    x = torch.rand(size, device="cuda", dtype=torch.float32)
    y = torch.rand(size, device="cuda", dtype=torch.float32)
    output = torch.empty_like(x)

    grid = lambda meta: (cdiv(size, meta["BLOCK_SIZE"]),)
    compiled = add_kernel[grid](x, y, output, size, BLOCK_SIZE=1024, num_warps=4)

    expected = x + y
    max_diff = (output - expected).abs().max().item()

    print_banner("LAYER 0: Python Kernel Source")
    print(compiled.python_source.rstrip())

    print_banner("LAYER 0b: Python AST (first 25 lines)")
    ast_lines = compiled.python_ast.splitlines()
    print("\n".join(ast_lines[:25]))
    if len(ast_lines) > 25:
        print(f"... ({len(ast_lines) - 25} more AST lines)")

    print_banner("LAYER 1: Raw TTIR (Python AST -> TTIR)")
    print(compiled.raw_ttir)

    print_banner("LAYER 2: Optimized TTIR (make_ttir: Canonicalize -> CSE -> DCE)")
    print(compiled.ttir)

    print_banner("LAYER 3: TTGIR Pass-by-Pass Trace (ConvertToTTGIR -> Coalesce -> RemoveLayoutConversions)")
    for snap in compiled.ttgir_pass_trace:
        print(f"--- after [{snap.pass_name}] ---")
        print(snap.ir_text)

    print_banner("LAYER 4: Thread-Level LLIR (TTGIR -> LLVM/NVVM IR)")
    print(compiled.llir)

    print_banner("LAYER 5: NVPTX Assembly (LLIR -> PTX)")
    print(compiled.ptx.rstrip())

    print_banner("LAYER 6: CUBIN Assembly Stats (PTX -> ptxas -> CUBIN)")
    print(f"CUBIN size : {len(compiled.cubin)} bytes ({compiled.arch})")
    print(f"Registers  : {compiled.ptxas_stats.registers}")
    print(f"Shared mem : {compiled.ptxas_stats.smem_bytes} bytes")
    print(f"Const mem  : {compiled.ptxas_stats.cmem0_bytes} bytes")

    print_banner("LAYER 7: Disassembled GPU SASS (CUBIN -> nvdisasm -> SASS)")
    print(compiled.sass.rstrip())

    print_banner("LAYER 8: GPU Execution Verification")
    print(f"n_elements = {size}, max |minitriton - torch| = {max_diff:.3e}")
    assert max_diff == 0.0, f"Mismatch! max_diff={max_diff}"
    print("PASS: GPU output matches PyTorch exactly.")


if __name__ == "__main__":
    main()
