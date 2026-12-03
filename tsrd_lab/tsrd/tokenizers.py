"""
Tokenizers: continuous value  <->  discrete token id.

Three scalar binners that the theory directly contrasts (Theorem S11 / Corollary S12):
  - UniformBinner        : edges evenly spaced on [-R, R]        (lambda ~ 1)
  - QuantileBinner       : edges at equal-mass quantiles of f    (lambda ~ f)
  - CompandingBinner     : edges so point-density ~ sqrt(f)      (lambda ~ sqrt f)  <-- Theorem S11 optimum

Plus two "per-value cost" representations for the budget-allocation analysis:
  - DigitTokenizer       : LLMTime-style fixed-precision digit string, cost c = #digit tokens
  - PatchMeanTokenizer   : w values -> 1 token via mean + scalar bin (stub for VQ), cost c = 1/w

Every tokenizer exposes:
  .B               : vocabulary size (number of distinct tokens), where meaningful
  .fit(x)          : calibrate from a sample (sets edges / scale)
  .encode(x)       : array of values -> array of int token ids
  .decode(ids)     : int token ids -> representative real values (dequantization)
  .centers         : (B,) array of bin representative values (for W1/CRPS support)
  .cost_per_value  : c, tokens spent per observation (1 for binners, d for digits, 1/w for patches)
"""
from __future__ import annotations
import numpy as np
from scipy import stats


# --------------------------------------------------------------------------- #
#  Scaling — Chronos uses mean-abs; we expose robust alternatives (sec. 6 recipe)
# --------------------------------------------------------------------------- #
def fit_scale(x, method="meanabs"):
    if method == "meanabs":
        s = np.mean(np.abs(x)) + 1e-8
    elif method == "std":
        s = np.std(x) + 1e-8
    elif method == "iqr":
        q75, q25 = np.percentile(x, [75, 25])
        s = (q75 - q25) / 1.349 + 1e-8     # robust std proxy
    else:
        raise ValueError(method)
    return s


# --------------------------------------------------------------------------- #
#  Base scalar binner
# --------------------------------------------------------------------------- #
class _ScalarBinner:
    """B tokens. edges has length B+1; tokens 0..B-1. Outer bins act as clip to +-R."""
    def __init__(self, B=256, R=None, scale_method="meanabs"):
        self.B = B
        self.R = R
        self.scale_method = scale_method
        self.edges = None
        self.centers = None
        self.scale = 1.0
        self.cost_per_value = 1

    def _set_R(self, x_scaled):
        if self.R is None:
            # default working range: cover the bulk; truncation experiments override R
            self.R = np.quantile(np.abs(x_scaled), 0.999) + 1e-6

    def _finalize(self, edges):
        self.edges = edges
        self.centers = 0.5 * (edges[:-1] + edges[1:])
        # outer bin centers pulled to +-R (they represent the clipped tails)
        self.centers[0] = edges[1] - 0.5 * (edges[2] - edges[1])
        self.centers[-1] = edges[-2] + 0.5 * (edges[-2] - edges[-3])

    def encode(self, x):
        xs = x / self.scale
        ids = np.digitize(xs, self.edges[1:-1])   # 0..B-1
        return np.clip(ids, 0, self.B - 1).astype(np.int64)

    def decode(self, ids):
        return self.centers[ids] * self.scale

    def predictive_quantization_error(self):
        """Quantization term proxy (Lemma S5): half the (scaled) bin width, area-weighted is done in theory.py."""
        widths = np.diff(self.edges)
        return 0.5 * widths.mean()


class UniformBinner(_ScalarBinner):
    def fit(self, x):
        self.scale = fit_scale(x, self.scale_method)
        xs = x / self.scale
        self._set_R(xs)
        edges = np.linspace(-self.R, self.R, self.B + 1)
        self._finalize(edges)
        return self


class QuantileBinner(_ScalarBinner):
    """Edges at equal-mass quantiles of the (scaled) marginal -> lambda ~ f."""
    def fit(self, x):
        self.scale = fit_scale(x, self.scale_method)
        xs = x / self.scale
        self._set_R(xs)
        xs_clip = np.clip(xs, -self.R, self.R)
        qs = np.linspace(0, 1, self.B + 1)
        edges = np.quantile(xs_clip, qs)
        edges[0], edges[-1] = -self.R, self.R
        edges = np.maximum.accumulate(edges + 1e-9 * np.arange(len(edges)))
        self._finalize(edges)
        return self


class CompandingBinner(_ScalarBinner):
    """
    Theorem S11 optimum: point density lambda*(x) ∝ sqrt(f(x)).
    Implementation: build companding CDF W(x) = ∫ sqrt(f) / ∫ sqrt(f) on a grid,
    place edges at W^{-1}(j/B).  Needs a density estimate of the SCALED marginal.
    """
    def __init__(self, B=256, R=None, scale_method="iqr", n_grid=4000):
        super().__init__(B, R, scale_method)
        self.n_grid = n_grid

    def fit(self, x, pdf_scaled=None):
        self.scale = fit_scale(x, self.scale_method)
        xs = x / self.scale
        self._set_R(xs)
        grid = np.linspace(-self.R, self.R, self.n_grid)
        if pdf_scaled is None:
            kde = stats.gaussian_kde(xs[:: max(1, len(xs) // 5000)])
            dens = kde(grid)
        else:
            dens = np.asarray(pdf_scaled(grid), float)
        dens = np.clip(dens, 1e-12, None)
        w = np.sqrt(dens)                       # <-- the sqrt(f) companding law
        W = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(grid))])
        W /= W[-1]
        targets = np.linspace(0, 1, self.B + 1)
        edges = np.interp(targets, W, grid)
        edges[0], edges[-1] = -self.R, self.R
        edges = np.maximum.accumulate(edges + 1e-9 * np.arange(len(edges)))
        self._finalize(edges)
        return self


class PowerCompandingBinner(_ScalarBinner):
    """
    ESTIMATION-AWARE companding: point density lambda(x) ∝ f(x)^alpha.

    This is the family that interpolates the three standard binners and lets us
    search for the estimation-aware optimum (refinement of Theorem S11):
        alpha = 0    -> uniform   (lambda const)
        alpha = 1/2  -> sqrt(f)   (W1-quantization-optimal, classic Theorem S11)
        alpha = 1    -> quantile  (equal mass per bin)

    Theory (see theory.optimal_alpha): the QUANTIZATION-optimal alpha is 1/2 for
    the W1 metric, but at finite n the ESTIMATION term penalizes binnings that
    create many hard-to-estimate cells. The risk-minimizing alpha*(n) therefore
    differs from 1/2 at small n and is conjectured to converge to 1/2 as n -> inf.
    This binner is the experimental handle for that prediction.
    """
    def __init__(self, alpha=0.5, B=256, R=None, scale_method="iqr", n_grid=4000):
        super().__init__(B, R, scale_method)
        self.alpha = float(alpha)
        self.n_grid = n_grid

    def fit(self, x, pdf_scaled=None):
        self.scale = fit_scale(x, self.scale_method)
        xs = x / self.scale
        self._set_R(xs)
        grid = np.linspace(-self.R, self.R, self.n_grid)
        if pdf_scaled is None:
            kde = stats.gaussian_kde(xs[:: max(1, len(xs) // 5000)])
            dens = kde(grid)
        else:
            dens = np.asarray(pdf_scaled(grid), float)
        dens = np.clip(dens, 1e-12, None)
        if self.alpha == 0.0:
            w = np.ones_like(dens)                 # uniform
        else:
            w = dens ** self.alpha                 # <-- f^alpha companding law
        W = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(grid))])
        W /= W[-1]
        targets = np.linspace(0, 1, self.B + 1)
        edges = np.interp(targets, W, grid)
        edges[0], edges[-1] = -self.R, self.R
        edges = np.maximum.accumulate(edges + 1e-9 * np.arange(len(edges)))
        self._finalize(edges)
        return self


# --------------------------------------------------------------------------- #
#  Per-value-cost representations for the budget-allocation analysis
# --------------------------------------------------------------------------- #
class DigitTokenizer:
    """
    LLMTime-style fixed-precision base-10 digit encoding of the scaled value.
    Each value -> `n_digits` digit tokens (+ sign token).  cost_per_value = n_digits(+1).
    Vocabulary is small (10 digits + sign + sep) but the SEQUENCE is longer.

    For the count-estimator path we expose a single 'effective' token per value by
    mapping to a fine grid of 10^n_digits cells; for the transformer path you would
    emit the digit stream. Here we model the precision/length tradeoff: finer
    digits -> smaller per-value distortion delta(c) ~ 10^{-n_digits}, larger cost c.
    """
    def __init__(self, n_digits=3, int_part=1, scale_method="meanabs"):
        self.n_digits = n_digits
        self.int_part = int_part
        self.scale_method = scale_method
        self.cost_per_value = n_digits + 1            # +1 sign/sep token
        self.B = 10
        self.scale = 1.0
        self._levels = 10 ** n_digits

    def fit(self, x):
        self.scale = fit_scale(x, self.scale_method)
        # working range in scaled space ~ +- 10^int_part
        self.R = 10 ** self.int_part
        return self

    @property
    def delta(self):
        """per-value quantization step in scaled units (drives the distortion term of the budget analysis)."""
        return 2 * self.R / self._levels

    def encode_effective(self, x):
        xs = np.clip(x / self.scale, -self.R, self.R)
        q = np.round((xs + self.R) / (2 * self.R) * (self._levels - 1)).astype(np.int64)
        return np.clip(q, 0, self._levels - 1)

    def decode_effective(self, q):
        xs = q / (self._levels - 1) * (2 * self.R) - self.R
        return xs * self.scale


class PatchMeanTokenizer:
    """
    Compress w consecutive values into ONE token (cost_per_value = 1/w).
    Reference 'coarse-and-long' representation for the budget analysis. Here the patch summary is
    the mean, scalar-binned into B tokens (placeholder for a learned VQ codebook,
    cf. TOTEM). Per-value distortion delta is larger (within-patch variation lost).
    """
    def __init__(self, w=4, B=256, R=None, scale_method="meanabs"):
        self.w = w
        self.binner = UniformBinner(B=B, R=R, scale_method=scale_method)
        self.cost_per_value = 1.0 / w
        self.B = B

    def fit(self, x):
        xp = self._patch_means(x)
        self.binner.fit(xp)
        self.scale = self.binner.scale
        return self

    def _patch_means(self, x):
        n = (len(x) // self.w) * self.w
        return x[:n].reshape(-1, self.w).mean(axis=1)

    def encode(self, x):
        return self.binner.encode(self._patch_means(x))

    def decode(self, ids):
        return self.binner.decode(ids)

    @property
    def centers(self):
        return self.binner.centers


# --------------------------------------------------------------------------- #
#  Registry
# --------------------------------------------------------------------------- #
def build_tokenizer(spec: dict):
    spec = dict(spec)
    kind = spec.pop("kind")
    table = {
        "uniform": UniformBinner,
        "quantile": QuantileBinner,
        "companding": CompandingBinner,
        "power_companding": PowerCompandingBinner,
        "digit": DigitTokenizer,
        "patch_mean": PatchMeanTokenizer,
    }
    if kind not in table:
        raise ValueError(f"unknown tokenizer kind: {kind}")
    return table[kind](**spec)
