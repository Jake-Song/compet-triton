"""Route tokens to two experts per position and replay the compiled NPU binary."""

import math

import numpy as np

import minitriton as mt


@mt.jit
def route(table, ids, weights, scores, experts, counts, K: mt.constexpr):
    # Fetch selected rows only. The embedding and projection weights reside in FP16.
    rows = mt.embedding(table, mt.load(ids)).to(mt.float32)
    projection = mt.load(weights).to(mt.float32).permute(0, 2, 1)
    logits = mt.bmm(mt.rmsnorm(rows), projection)
    values, indices = mt.topk(mt.gelu(logits, approximate="none"), K)
    mt.store(scores, values)
    mt.store(experts, indices)
    mt.atomic_add(counts + indices, 1)


def main():
    rng = np.random.default_rng(71)
    batch, seq, width, n_experts, k = 2, 5, 16, 8, 2
    table = rng.standard_normal((4096, width)).astype(np.float16)
    ids = rng.integers(0, len(table), (batch, seq), dtype=np.int32)
    weights = rng.standard_normal((batch, n_experts, width)).astype(np.float16)
    scores = np.empty((batch, seq, k), np.float32)
    experts = np.empty_like(scores, np.int32)
    counts = np.zeros(n_experts, np.int32)
    kernel = route[1](table, ids, weights, scores, experts, counts, k)

    rows = table[ids].astype(np.float32)
    normed = rows / np.sqrt(np.mean(rows * rows, axis=-1, keepdims=True) + 1e-5)
    logits = normed @ weights.astype(np.float32).swapaxes(1, 2)
    activated = 0.5 * logits * (1 + np.vectorize(math.erf)(logits / math.sqrt(2)))
    expected = np.argsort(-activated, axis=-1, kind="stable")[..., :k]
    np.testing.assert_array_equal(experts, expected)
    np.testing.assert_array_equal(counts, np.bincount(expected.ravel(), minlength=n_experts))
    np.testing.assert_allclose(scores, np.take_along_axis(activated, expected, -1), atol=2e-6, rtol=1e-5)

    sim = mt.NPUSimulator().load_binary(kernel.binary).bind_inputs(table=table, ids=ids, weights=weights)
    stats = sim.run()
    for name, reference in (("scores", scores), ("experts", experts), ("counts", counts)):
        np.testing.assert_array_equal(sim.read_output(name), reference)
    print(f"{ids.size} tokens, top-{k} expert counts {counts.tolist()}")
    print(f"VMEM {kernel.total_vmem_bytes} B, HBM reads {stats.hbm_bytes_read} B, {stats.executed_macs} MACs")
    print("NumPy reference and binary replay passed")


if __name__ == "__main__":
    main()
