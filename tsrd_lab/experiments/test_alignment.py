#!/usr/bin/env python3
"""
Alignment unit test for count and neural predictors.

The synthetic sequence is deterministic: z[t] = (z[t-1] + 1) mod B.  With
ctx_len > order, the old TorchGPT code would start predictions at ctx_len; this
test requires targets == z[order:] and checks every row P[j] against z[order+j].
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from tsrd.estimators import CountEstimator


def _cycle(n, B):
    return (np.arange(n, dtype=np.int64) % B)


def _check(name, P, targets, expected, min_prob):
    if not np.array_equal(targets, expected):
        raise AssertionError(
            f"{name}: targets are not z[order:] "
            f"(got first {targets[:8]}, expected {expected[:8]})"
        )
    pred = P.argmax(axis=1)
    if not np.array_equal(pred, expected):
        i = int(np.flatnonzero(pred != expected)[0])
        raise AssertionError(
            f"{name}: P[{i}] predicts {pred[i]} but target is {expected[i]}"
        )
    probs = P[np.arange(len(expected)), expected]
    if float(probs.min()) < min_prob:
        i = int(np.argmin(probs))
        raise AssertionError(
            f"{name}: P[{i}] target prob {probs[i]:.3f} < {min_prob:.3f}"
        )
    print(f"[PASS] {name}: {len(expected)} aligned rows, min target prob={probs.min():.3f}")


def test_count_alignment(B=8, order=1):
    train = _cycle(4096, B)
    eval_ids = _cycle(40, B)
    est = CountEstimator(B, order=order, alpha=1e-6).fit(train)
    P, targets = est.predict_proba(eval_ids)
    _check("count", P, targets, eval_ids[order:], min_prob=0.99)


def test_neural_alignment(B=8, order=1, ctx_len=4):
    import pytest
    torch = pytest.importorskip("torch")
    from tsrd.model_torch import TorchGPT, TorchLSTM, TorchSelectiveSSM

    torch.set_num_threads(1)
    train = _cycle(1024, B)
    eval_ids = _cycle(40, B)
    expected = eval_ids[order:]
    common = dict(ctx_len=ctx_len, dropout=0.0, lr=3e-3, batch_size=64,
                  steps=900, seed=123, weight_decay=0.0, warmup=20)
    specs = [
        ("gpt", TorchGPT,
         dict(B=B, d_model=32, n_layers=2, n_heads=4, **common)),
        ("lstm", TorchLSTM,
         dict(B=B, d_model=32, hidden_size=48, n_layers=2, **common)),
        ("ssm", TorchSelectiveSSM,
         dict(B=B, d_model=32, d_state=4, n_layers=2, **common)),
    ]
    for name, cls, kwargs in specs:
        model = cls(**kwargs).fit(train)
        P, targets = model.predict_proba(eval_ids, order=order)
        _check(name, P, targets, expected, min_prob=0.55)


if __name__ == "__main__":
    test_count_alignment()
    test_neural_alignment()
    print("ALL ALIGNMENT TESTS PASSED")
