"""Compile a small causal decoder block and inspect its generated MiniTriton DSL."""

import torch
from torch import nn
from torch.nn import functional as F

import minitriton as mt


class DecoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(16)
        self.q = nn.Linear(16, 16, bias=False)
        self.k = nn.Linear(16, 8, bias=False)
        self.v = nn.Linear(16, 8, bias=False)
        self.out = nn.Linear(16, 16, bias=False)
        self.ffn_norm = nn.RMSNorm(16)
        self.gate = nn.Linear(16, 32, bias=False)
        self.up = nn.Linear(16, 32, bias=False)
        self.down = nn.Linear(32, 16, bias=False)

    def forward(self, x):
        batch, tokens, _ = x.shape
        h = self.norm(x)
        q = self.q(h).view(batch, tokens, 4, 4).transpose(1, 2)
        k = self.k(h).view(batch, tokens, 2, 4).transpose(1, 2)
        v = self.v(h).view(batch, tokens, 2, 4).transpose(1, 2)
        context = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        residual = x + self.out(context.transpose(1, 2).reshape(batch, tokens, 16))
        h = self.ffn_norm(residual)
        return residual + self.down(F.silu(self.gate(h)) * self.up(h))


@torch.no_grad()
def main():
    torch.manual_seed(37)
    model = DecoderBlock().eval()
    backend = mt.DSLBackend(output_dir="build/npu/dsl")
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    for tokens in (5, 1):
        x = torch.randn(2, tokens, 16)
        out = compiled(x)
        torch.testing.assert_close(out, model(x), atol=1e-4, rtol=1e-4)
        program = backend.programs[-1]
        print(f"{tuple(out.shape)}  {len(program.kernel.stages)} kernels  {backend.paths[-1]}")


if __name__ == "__main__":
    main()
