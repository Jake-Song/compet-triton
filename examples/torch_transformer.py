"""Compile token IDs through a causal decoder and inspect the generated MiniTriton DSL."""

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


def token_decoder():
    return nn.Sequential(
        nn.Embedding(64, 16),
        DecoderBlock(),
        nn.RMSNorm(16),
        nn.Linear(16, 64, bias=False),
    )


@torch.no_grad()
def main():
    torch.manual_seed(37)
    model = token_decoder().bfloat16().eval()
    backend = mt.DSLBackend(output_dir="build/npu/dsl")
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    for tokens in (5, 1):
        ids = torch.randint(64, (2, tokens))
        out = compiled(ids)
        expected = model(ids)
        torch.testing.assert_close(out, expected, atol=0.02, rtol=0.02)
        program = backend.programs[-1]
        error = (out - expected).abs().max().item()
        print(f"{ids.dtype} -> {out.dtype} {tuple(out.shape)}  max error {error:.6g}  "
              f"{len(program.kernel.stages)} kernels  {backend.paths[-1]}")


if __name__ == "__main__":
    main()
