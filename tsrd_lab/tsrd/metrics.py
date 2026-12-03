"""
Evaluation metrics. All exact / numerically exact in 1-D.

W1 (Wasserstein-1) is the paper's risk metric. In 1-D,
   W1(P,Q) = ∫ |F_P(t) - F_Q(t)| dt.
We support:
  - discrete forecast  vs  analytic continuous truth  -> numerical integration on a grid
  - discrete forecast  vs  discrete truth              -> exact via merged support

CRPS is what Chronos-style papers report; the paper shows CRPS excess <= W1 risk,
so reporting both lets readers see the translation. For a discrete predictive
distribution with support {v_i}, probs {p_i}, and observation y:
   CRPS = sum_i p_i |v_i - y|  -  0.5 sum_{i,j} p_i p_j |v_i - v_j|     (energy form, exact)

Token utilization  U = exp(H(Z)) / B   (the utilization sign-flip): the sign of its correlation
with error flips at B* — the diagnostic the theory predicts.
"""
from __future__ import annotations
import numpy as np
from ._compat import _trapz


# --------------------------------------------------------------------------- #
#  W1
# --------------------------------------------------------------------------- #
def w1_discrete_vs_analytic(centers, probs, conditional, grid=None, pad=8.0, n_grid=4000):
    """W1 between a categorical forecast (centers,probs) and a continuous law
    exposing .cdf(grid)."""
    centers = np.asarray(centers, float)
    probs = np.asarray(probs, float)
    if grid is None:
        lo = min(centers.min(), conditional.mean - pad * getattr(conditional, "std",
                  getattr(conditional, "scale", 1.0)))
        hi = max(centers.max(), conditional.mean + pad * getattr(conditional, "std",
                  getattr(conditional, "scale", 1.0)))
        grid = np.linspace(lo, hi, n_grid)
    order = np.argsort(centers)
    c, p = centers[order], probs[order]
    # forecast CDF (step function) evaluated on grid
    cum = np.cumsum(p)
    idx = np.searchsorted(c, grid, side="right")
    F_fore = np.where(idx > 0, cum[np.clip(idx - 1, 0, len(cum) - 1)], 0.0)
    F_true = conditional.cdf(grid)
    return _trapz(np.abs(F_fore - F_true), grid)


def representation_floor(centers, conditional):
    """Valid lower bound on W1(any forecast supported on `centers`, conditional).

    = the fixed-support W1 projection floor inf_p W1(conditional, sum_j p_j δ_{c_j}),
    achieved by the nearest-center (Voronoi) pushforward of `conditional` onto the
    centers: each unit of mass goes to its nearest center (cell boundaries are the
    midpoints between adjacent centers; the two tail cells extend to ∓∞). Any
    categorical forecast on the SAME centers has W1 >= this, because its mass vector
    is one feasible assignment and nearest-center transport is W1-optimal in 1-D.
    Exact and tail-inclusive (reuses the same W1 routines as the scorer)."""
    c = np.sort(np.asarray(centers, float))
    if len(c) == 1:
        masses = np.array([1.0])
    else:
        mids = 0.5 * (c[:-1] + c[1:])
        F = np.asarray(conditional.cdf(mids), float)          # cdf at the B-1 interior midpoints
        masses = np.diff(np.concatenate([[0.0], F, [1.0]]))    # Voronoi cell masses, tails -> edge centers
        masses = np.clip(masses, 0.0, None)
        s = masses.sum()
        masses = masses / s if s > 0 else np.full(len(c), 1.0 / len(c))
    if conditional.is_continuous:
        return w1_discrete_vs_analytic(c, masses, conditional)
    return w1_discrete_vs_discrete(c, masses, conditional.support, conditional.probs)


def w1_discrete_vs_discrete(centers_p, probs_p, centers_q, probs_q):
    """Exact W1 between two categorical laws."""
    support = np.union1d(centers_p, centers_q)

    def cdf_on(support, c, p):
        order = np.argsort(c)
        c, p = c[order], p[order]
        cum = np.cumsum(p)
        idx = np.searchsorted(c, support, side="right")
        return np.where(idx > 0, cum[np.clip(idx - 1, 0, len(cum) - 1)], 0.0)

    Fp = cdf_on(support, np.asarray(centers_p, float), np.asarray(probs_p, float))
    Fq = cdf_on(support, np.asarray(centers_q, float), np.asarray(probs_q, float))
    dx = np.diff(support)
    # |F_p - F_q| integrated over the real line (piecewise constant between support pts)
    return np.sum(np.abs(Fp[:-1] - Fq[:-1]) * dx)


# --------------------------------------------------------------------------- #
#  CRPS (discrete forecast, exact energy form)
# --------------------------------------------------------------------------- #
def crps_discrete(centers, probs, y):
    centers = np.asarray(centers, float)
    probs = np.asarray(probs, float)
    term1 = np.sum(probs * np.abs(centers - y))
    diff = np.abs(centers[:, None] - centers[None, :])
    term2 = 0.5 * probs @ diff @ probs
    return term1 - term2


def crps_mean(centers, prob_matrix, ys):
    """Average CRPS over a batch. prob_matrix: (N, B), ys: (N,)."""
    centers = np.asarray(centers, float)
    diff = np.abs(centers[:, None] - centers[None, :])
    self_term = 0.5 * np.einsum("nb,bc,nc->n", prob_matrix, diff, prob_matrix)
    point_term = (prob_matrix * np.abs(centers[None, :] - ys[:, None])).sum(1)
    return float(np.mean(point_term - self_term))


# --------------------------------------------------------------------------- #
#  Token utilization
# --------------------------------------------------------------------------- #
def token_utilization(token_ids, B):
    counts = np.bincount(token_ids, minlength=B).astype(float)
    p = counts / counts.sum()
    nz = p[p > 0]
    H = -np.sum(nz * np.log(nz))
    return float(np.exp(H) / B)


def empirical_entropy(token_ids, B):
    counts = np.bincount(token_ids, minlength=B).astype(float)
    p = counts / counts.sum()
    nz = p[p > 0]
    return float(-np.sum(nz * np.log(nz)))


# --------------------------------------------------------------------------- #
#  Estimation-error metrics and occupancy reports
# --------------------------------------------------------------------------- #
def est_w1_vs_analytic_transition(estimated_transition, analytic_transition,
                                  pi, centers):
    """pi-weighted row-wise W1 between estimated and analytic token transitions."""
    estimate = np.asarray(estimated_transition, dtype=float)
    truth = np.asarray(analytic_transition, dtype=float)
    weights = np.asarray(pi, dtype=float)
    support = np.asarray(centers, dtype=float)
    if estimate.shape != truth.shape or estimate.ndim != 2:
        raise ValueError("estimated and analytic transitions must be equal 2-D shapes")
    if estimate.shape != (len(weights), len(support)):
        raise ValueError("pi and centers do not match the transition shape")
    if np.any(estimate < 0) or np.any(truth < 0):
        raise ValueError("transition probabilities must be non-negative")
    if np.any(estimate.sum(axis=1) <= 0) or np.any(truth.sum(axis=1) <= 0):
        raise ValueError("each transition row must have positive mass")
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("pi must have non-negative entries and positive mass")
    estimate = estimate / estimate.sum(axis=1, keepdims=True)
    truth = truth / truth.sum(axis=1, keepdims=True)
    weights = weights / weights.sum()
    row_w1 = np.array([
        w1_discrete_vs_discrete(support, qhat, support, q)
        for qhat, q in zip(estimate, truth)
    ])
    return float(np.dot(weights, row_w1))


def same_sample_psi_plugin(tokens):
    """Downward-biased same-sample plugin retained only as a diagnostic."""
    values = np.asarray(tokens)
    if len(values) == 0:
        raise ValueError("tokens must be non-empty")
    if values.ndim == 1:
        _, counts = np.unique(values, return_counts=True)
    else:
        _, counts = np.unique(values, axis=0, return_counts=True)
    estimate = np.sum((counts / len(values)) / np.sqrt(counts + 1.0))
    return {"value": float(estimate), "label": "diagnostic_only",
            "bias": "downward_unseen_contexts_omitted", "target_n": len(values)}


def cross_fit_psi_report(tokens, K=5):
    """Report the conservative (K-1)/K-sample occupancy complexity estimate."""
    from .theory import cross_fit_psi_hat
    n = len(tokens)
    value = cross_fit_psi_hat(tokens, K=K)
    return {
        "value": value,
        "label": f"conservative_{K - 1}/{K}n_cross_fit",
        "target_n": n * (K - 1) // K,
        "K": int(K),
    }
