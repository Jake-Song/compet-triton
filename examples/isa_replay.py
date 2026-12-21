"""Build a small reproducible image and inputs for python -m mininpu."""

from pathlib import Path

import numpy as np

from examples.flash_attention import flash_attention_tiled
from mininpu import NPUSimulator, Program, assemble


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
