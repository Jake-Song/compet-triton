"""Run with python -m examples.npu_frontends after installing the frontends extra."""

import torch

import minitriton as mt


class Projection(torch.nn.Module):
    def forward(self, x, w, bias):
        return torch.relu(x @ w + bias)


class Add(torch.nn.Module):
    def forward(self, x, y):
        return x + y


@mt.jit
def add(x, y, out, n, BLOCK_SIZE: mt.constexpr):
    i = mt.program_id(0) * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    a = mt.load(x + i, mask=i < n)
    b = mt.load(y + i, mask=i < n)
    mt.store(out + i, a + b, mask=i < n)


def main():
    torch.manual_seed(42)
    inputs = torch.randn(77, 85), torch.randn(85, 53), torch.randn(53)
    model = Projection()
    graph = mt.compile_torch(model, *inputs)
    torch.testing.assert_close(graph(*inputs), model(*inputs), atol=1e-4, rtol=1e-4)
    print("PyTorch →", " → ".join(s.pass_name for s in graph.pass_trace))
    print(graph.linalg)
    print(graph.npuir)
    print(graph.npuasm)

    # Both vector frontends share the NPU passes and VLIW emitter.
    x, y = torch.randn(1003), torch.randn(1003)
    vector = mt.compile_torch(Add(), x, y, tile=(512,))
    out = torch.empty_like(x)
    kernel = add[(2,)](x, y, out, x.numel(), BLOCK_SIZE=512)
    torch.testing.assert_close(vector(x, y), x + y)
    torch.testing.assert_close(out, x + y)
    assert vector.kernel.memory_plan == kernel.memory_plan
    print("MiniTriton →", " → ".join(s.pass_name for s in kernel.npu_pass_trace))
    print(kernel.npuasm)


if __name__ == "__main__":
    main()
