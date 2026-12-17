"""Run with python -m examples.npu_frontends after installing the frontends extra."""

import torch
import triton
import triton.language as tl

import minitriton as mt


class Projection(torch.nn.Module):
    def forward(self, x, w, bias):
        return torch.relu(x @ w + bias)


@triton.jit
def projection_kernel(
    a, b, bias, out,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    row = tl.program_id(0) * BM
    col = tl.program_id(1) * BN
    acc = tl.zeros((BM, BN), tl.float32)
    for t in range(0, K, BK):
        pa = tl.make_block_ptr(a, (M, K), (K, 1), (row, t), (BM, BK), (1, 0))
        pb = tl.make_block_ptr(b, (K, N), (N, 1), (t, col), (BK, BN), (1, 0))
        x = tl.load(pa, boundary_check=(0, 1), padding_option="zero")
        w = tl.load(pb, boundary_check=(0, 1), padding_option="zero")
        acc = tl.dot(x, w, acc, input_precision="ieee")
    pd = tl.make_block_ptr(bias, (N,), (1,), (col,), (BN,), (0,))
    d = tl.load(pd, boundary_check=(0,), padding_option="zero")
    y = tl.maximum(acc + d[None, :], 0.0, propagate_nan=tl.PropagateNan.ALL)
    pc = tl.make_block_ptr(out, (M, N), (N, 1), (row, col), (BM, BN), (1, 0))
    tl.store(pc, y, boundary_check=(0, 1))


def main():
    torch.manual_seed(42)
    inputs = torch.randn(77, 85), torch.randn(85, 53), torch.randn(53)
    model = Projection()
    graph = mt.compile_torch(model, *inputs)
    kernel = mt.compile_triton(projection_kernel, *inputs)
    expected = model(*inputs)
    for source, program in (("PyTorch", graph), ("Triton", kernel)):
        actual = program(*inputs)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        print(source, "→", " → ".join(s.pass_name for s in program.pass_trace))
        print(f"  max abs error {(actual - expected).abs().max().item():.3e}")
    assert graph.linalg == kernel.linalg
    assert graph.npuir == kernel.npuir
    assert graph.npuasm == kernel.npuasm
    print(graph.linalg)
    print(graph.npuir)
    print(graph.npuasm)


if __name__ == "__main__":
    main()
