"""Run vector addition through the MiniTriton DSL and NPU simulator."""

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


def main() -> None:
    torch.manual_seed(0)
    size = 1003
    x, y = torch.rand(size), torch.rand(size)
    out = torch.empty_like(x)
    grid = (cdiv(size, 512),)
    kernel = add_kernel[grid](x, y, out, size, BLOCK_SIZE=512)
    torch.testing.assert_close(out, x + y)
    print(kernel.ttir)
    print(kernel.npuir)
    print(kernel.npuasm)
    print(kernel.last_sim_stats)


if __name__ == "__main__":
    main()
