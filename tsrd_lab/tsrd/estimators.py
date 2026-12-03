"""
Count-based conditional-frequency estimator.

This is (a) the Layer-1 "model" (no neural net needed to test the lemmas), and
(b) the UPPER edge of the sandwich protocol — the achiever of the statistical
optimum that Lemma 1's bound is written against. The trained transformer should
fall between this and the minimax lower bound (theory.minimax_lower_bound).

Order-k context -> categorical over next token, with add-alpha (Laplace) smoothing.
Sparse contexts (pi(z) tiny) are handled by backing off to the marginal, which is
exactly the regularization discussed under Lemma 1 ("visible contexts").
"""
from __future__ import annotations
import numpy as np
from collections import defaultdict


class CountEstimator:
    def __init__(self, B, order=1, alpha=1.0, backoff=True):
        self.B = B
        self.order = order
        self.alpha = alpha
        self.backoff = backoff
        self.table = defaultdict(lambda: np.zeros(B))
        self.marginal = np.zeros(B)
        self._fitted = False

    def _ctx_key(self, window):
        return tuple(int(w) for w in window)

    def fit(self, token_ids):
        k = self.order
        z = np.asarray(token_ids, np.int64)
        self.marginal = np.bincount(z, minlength=self.B).astype(float)
        for t in range(k, len(z)):
            self.table[self._ctx_key(z[t - k:t])][z[t]] += 1.0
        self._fitted = True
        return self

    def predict_proba_one(self, window):
        k = self.order
        key = self._ctx_key(window[-k:]) if k > 0 else tuple()
        counts = self.table.get(key)
        if counts is None or counts.sum() == 0:
            base = self.marginal
            return (base + self.alpha) / (base.sum() + self.alpha * self.B)
        smoothed = counts + self.alpha
        if self.backoff:
            # shrink toward marginal when context is rarely seen
            n_ctx = counts.sum()
            lam = n_ctx / (n_ctx + self.alpha * self.B)
            marg = (self.marginal + self.alpha) / (self.marginal.sum() + self.alpha * self.B)
            p = lam * (counts / max(n_ctx, 1e-9)) + (1 - lam) * marg
            return p / p.sum()
        return smoothed / smoothed.sum()

    def predict_proba(self, token_ids):
        """Return (N, B) matrix of one-step predictive distributions and the
        aligned targets/contexts for evaluation."""
        k = self.order
        z = np.asarray(token_ids, np.int64)
        rows, targets = [], []
        for t in range(k, len(z)):
            rows.append(self.predict_proba_one(z[t - k:t]))
            targets.append(z[t])
        return np.array(rows), np.array(targets)

    def n_visited_contexts(self):
        return len(self.table)
