"""Compile single-head FP32 attention, save its binary and replay it on MiniNPU."""

from pathlib import Path

import numpy as np

import minitriton as mt
from mininpu import NPUSimulator, Program, assemble


@mt.jit
def flash_attention_tiled(Q, K, V, Out, M, N, D, BM: mt.constexpr, BN: mt.constexpr, SCALE: mt.constexpr,
                          NEG_INF: mt.constexpr = -float("inf")):
    pid_m = mt.program_id(0)
    q = mt.load_tile(Q, (pid_m * BM, 0), (BM, D))
    m_i = mt.full((BM, 1), NEG_INF)
    l_i = mt.zeros((BM, 1))
    acc = mt.zeros((BM, D))
    for j in range(0, N, BN):
        k = mt.load_tile(K, (j, 0), (BN, D))
        v = mt.load_tile(V, (j, 0), (BN, D))
        s = mt.dot(q, mt.trans(k)) * SCALE
        # Zero-filled keys still have a finite logit. Exclude them before
        # both the row maximum and the online softmax denominator.
        if j + BN > N:
            valid = mt.arange(0, BN) < N - j
            s = mt.where(valid, s, NEG_INF)
        m_new = mt.maximum(m_i, mt.max(s, axis=1, keepdims=True))
        p = mt.exp(s - m_new)
        alpha = mt.exp(m_i - m_new)
        l_i = l_i * alpha + mt.sum(p, axis=1, keepdims=True)
        acc = acc * alpha + mt.dot(p, v)
        m_i = m_new
    mt.store_tile(Out, (pid_m * BM, 0), acc / l_i)


def main():
    directory = Path("build/npu/replay")
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    m, n, d = 17, 49, 32
    q, k, v = (rng.standard_normal((rows, d), dtype=np.float32) for rows in (m, n, n))
    out = np.empty_like(q)
    kernel = flash_attention_tiled.compile(q, k, v, out, m, n, d, BM=16, BN=16, SCALE=d**-0.5)
    kernel.binary.save(directory / "attention.npubin")
    (directory / "attention.npuasm").write_text(kernel.npuasm)
    np.savez(directory / "inputs.npz", Q=q, K=k, V=v)
    assert assemble(kernel.npuasm) == kernel.binary
    sim = NPUSimulator().load_binary(directory / "attention.npubin")
    stats = sim.bind_inputs(Q=q, K=k, V=v).run(grid=2, trace=True)
    logits = (q @ k.T) * d**-0.5
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    expected = (weights / weights.sum(axis=1, keepdims=True)) @ v
    np.testing.assert_allclose(sim.read_output(), expected, atol=1e-4, rtol=1e-4)
    print(
        directory,
        len(Program.decode(kernel.binary).code),
        "instructions",
        len(sim.history),
        "executed",
        stats.total_cycles,
        "virtual cycles",
    )


if __name__ == "__main__":
    main()
