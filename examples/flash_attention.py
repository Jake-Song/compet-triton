"""Single-head, non-causal FP32 attention using online softmax over K/V tiles."""

import minitriton as mt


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
