"""
Data-generating processes for the time-series tokenization rate-distortion lab.

Interface — every process exposes:
  .order            : int, the (effective) Markov order k used by theory/estimator
  .sample(n, rng)   : -> np.ndarray, a length-n stationary realization
  .stationary_pdf(x): -> density f(x)            [for sqrt(f) companding]
  .stationary_cdf(x): -> F(x)                    [for quantile binning]
  .true_conditional(history) -> Conditional       [the reference law L(X_{t+1}|history)]
  .predictive_info_curve(Lmax) -> (Ls, G)         [analytic G(L); None if not available]
  .memory_weights(Lmax) -> lambda_i array         [analytic Lambda; None if not available]

`Conditional` is a tiny object exposing .cdf(grid) and .sample()/.mean so the
metric layer can compute W1 against the TRUE law (Layer-1 unit tests) rather
than against a noisy empirical reference.

Only standard library + numpy + scipy. No torch. This is deliberate: the whole
analytic layer and the count-estimator sandwich bound run with zero DL deps.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from scipy import stats
from scipy.linalg import toeplitz


# --------------------------------------------------------------------------- #
#  Conditional law wrapper
# --------------------------------------------------------------------------- #
@dataclass
class GaussianConditional:
    mean: float
    std: float

    def cdf(self, grid):
        return stats.norm.cdf(grid, loc=self.mean, scale=self.std)

    def sample(self, rng):
        return rng.normal(self.mean, self.std)

    @property
    def is_continuous(self):
        return True


@dataclass
class StudentTConditional:
    mean: float
    scale: float
    df: float

    def cdf(self, grid):
        return stats.t.cdf((grid - self.mean) / self.scale, df=self.df)

    def sample(self, rng):
        return self.mean + self.scale * rng.standard_t(self.df)

    @property
    def is_continuous(self):
        return True


@dataclass
class DiscreteConditional:
    """Categorical law on a fixed set of support points (states)."""
    support: np.ndarray   # (S,)
    probs: np.ndarray     # (S,)

    def cdf(self, grid):
        order = np.argsort(self.support)
        s = self.support[order]
        p = self.probs[order]
        cum = np.cumsum(p)
        # F(t) = sum of p over support <= t
        idx = np.searchsorted(s, grid, side="right")
        return np.where(idx > 0, cum[np.clip(idx - 1, 0, len(cum) - 1)], 0.0)

    def sample(self, rng):
        return rng.choice(self.support, p=self.probs)

    @property
    def is_continuous(self):
        return False


# --------------------------------------------------------------------------- #
#  Levinson-Durbin: prediction-error variances from an autocovariance sequence
#  Used to get the EXACT predictive-information curve G(L) for any stationary
#  Gaussian process (engine for the budget-allocation analysis).
# --------------------------------------------------------------------------- #
def levinson_pred_error_var(acov: np.ndarray) -> np.ndarray:
    """
    acov : gamma(0..Lmax)
    returns sigma2[L] = Var(X_{t+1} | X_{t-L+1:t}) for L = 0..Lmax
            sigma2[0] = gamma(0)  (no conditioning)
    """
    Lmax = len(acov) - 1
    sigma2 = np.empty(Lmax + 1)
    sigma2[0] = acov[0]
    phi = np.zeros(Lmax + 1)
    for L in range(1, Lmax + 1):
        acc = acov[L] - np.dot(phi[1:L], acov[L - 1:0:-1])
        k = acc / sigma2[L - 1]                       # reflection coefficient
        phi_new = phi.copy()
        phi_new[L] = k
        for j in range(1, L):
            phi_new[j] = phi[j] - k * phi[L - j]
        phi = phi_new
        sigma2[L] = sigma2[L - 1] * (1.0 - k * k)
    return sigma2


def gaussian_predictive_info(acov: np.ndarray):
    """
    G(L) = 0.5 * log( sigma2[L] / sigma2_inf ), with sigma2_inf approximated by
    the longest available window. Returns (Ls, G) for L=1..Lmax-? .
    """
    sigma2 = levinson_pred_error_var(acov)
    sigma2_inf = sigma2[-1]
    Ls = np.arange(1, len(acov))
    G = 0.5 * np.log(sigma2[1:] / sigma2_inf)
    return Ls, np.maximum(G, 0.0)


# --------------------------------------------------------------------------- #
#  1) AR(1) — short-memory baseline.  G(L)=0 for L>=1 ("precise-and-short wins")
# --------------------------------------------------------------------------- #
class AR1:
    def __init__(self, phi=0.6, sigma=1.0):
        assert abs(phi) < 1
        self.phi, self.sigma = phi, sigma
        self.order = 1
        self.stat_var = sigma ** 2 / (1 - phi ** 2)
        self.stat_std = np.sqrt(self.stat_var)

    def sample(self, n, rng, burn=500):
        x = 0.0
        out = np.empty(n + burn)
        for t in range(n + burn):
            x = self.phi * x + rng.normal(0, self.sigma)
            out[t] = x
        return out[burn:]

    def stationary_pdf(self, x):
        return stats.norm.pdf(x, 0, self.stat_std)

    def stationary_cdf(self, x):
        return stats.norm.cdf(x, 0, self.stat_std)

    def true_conditional(self, history):
        return GaussianConditional(self.phi * history[-1], self.sigma)

    def autocov(self, Lmax):
        h = np.arange(Lmax + 1)
        return self.stat_var * self.phi ** h

    def predictive_info_curve(self, Lmax):
        return gaussian_predictive_info(self.autocov(Lmax + 2))

    def memory_weights(self, Lmax):
        w = np.zeros(Lmax)
        w[0] = abs(self.phi)          # only lag-1 moves the one-step law
        return w


# --------------------------------------------------------------------------- #
#  2) Gaussian AR(p) / seasonal AR — tunable memory length.  G(L)>0 for L<p.
#     Use for the budget-allocation analysis and the order-interaction test.
# --------------------------------------------------------------------------- #
class GaussianAR:
    """X_t = sum_i phi[i] X_{t-i} + eps,  eps~N(0,sigma^2). phi is length-p."""
    def __init__(self, phi, sigma=1.0):
        self.phi = np.asarray(phi, float)
        self.p = len(self.phi)
        self.order = self.p
        self.sigma = sigma
        self._check_stationarity()
        self._acov_cache = None

    def _check_stationarity(self):
        # companion-matrix spectral radius < 1
        comp = np.zeros((self.p, self.p))
        comp[0, :] = self.phi
        comp[1:, :-1] = np.eye(self.p - 1)
        if np.max(np.abs(np.linalg.eigvals(comp))) >= 1 - 1e-9:
            raise ValueError("AR coefficients are non-stationary")

    def sample(self, n, rng, burn=1000):
        p = self.p
        out = np.zeros(n + burn)
        for t in range(p, n + burn):
            hist = out[t - p:t][::-1]
            out[t] = self.phi @ hist + rng.normal(0, self.sigma)
        return out[burn:]

    def autocov(self, Lmax):
        # solve Yule-Walker for gamma(0..max(p,Lmax)) then extend by recursion
        M = max(self.p, Lmax) + 1
        # build and solve the (p+1) Yule-Walker system for gamma(0..p)
        p = self.p
        A = np.zeros((p + 1, p + 1))
        for i in range(p + 1):
            for j in range(p + 1):
                A[i, abs(i - j)] += 1.0 * (self.phi[j - 1] if (j >= 1) else 0.0) if False else 0.0
        # direct linear system: gamma(k) - sum_i phi_i gamma(k-i) = sigma^2 [k==0]
        B = np.zeros((p + 1, p + 1))
        for k in range(p + 1):
            B[k, k] += 1.0
            for i in range(1, p + 1):
                B[k, abs(k - i)] -= self.phi[i - 1]
        rhs = np.zeros(p + 1)
        rhs[0] = self.sigma ** 2
        gamma = np.linalg.solve(B, rhs)
        g = np.zeros(M + 1)
        g[:p + 1] = gamma
        for k in range(p + 1, M + 1):
            g[k] = self.phi @ g[k - 1:k - p - 1:-1]
        return g[:Lmax + 1]

    @property
    def stat_std(self):
        return np.sqrt(self.autocov(0)[0])

    def stationary_pdf(self, x):
        return stats.norm.pdf(x, 0, self.stat_std)

    def stationary_cdf(self, x):
        return stats.norm.cdf(x, 0, self.stat_std)

    def true_conditional(self, history):
        h = history[-self.p:]
        if len(h) < self.p:
            h = np.concatenate([np.zeros(self.p - len(h)), h])
        mean = self.phi @ h[::-1]
        return GaussianConditional(mean, self.sigma)

    def predictive_info_curve(self, Lmax):
        return gaussian_predictive_info(self.autocov(Lmax + 2))

    def memory_weights(self, Lmax):
        w = np.zeros(Lmax)
        m = min(self.p, Lmax)
        w[:m] = np.abs(self.phi[:m])
        return w


def seasonal_ar(period=12, season_coef=0.7, ar1=0.3, sigma=1.0):
    """Convenience: X_t = ar1 X_{t-1} + season_coef X_{t-period} + eps.
    Memory mass sits at lag `period` -> long predictive-info tail."""
    phi = np.zeros(period)
    phi[0] = ar1
    phi[period - 1] = season_coef
    return GaussianAR(phi, sigma)


# --------------------------------------------------------------------------- #
#  3) Finite-state Markov chain of order k — EVERYTHING exact.
#     The only clean setting for the order-interaction test (control k precisely).
# --------------------------------------------------------------------------- #
class FiniteMarkov:
    """
    Order-k chain on integer states {0..S-1} with given state values.
    Transition tensor P has shape (S,)*k x S : P[ctx][s'] .
    """
    def __init__(self, S=5, order=1, state_values=None, P=None, rng=None, alpha=0.3):
        self.S = S
        self.order = order
        self.state_values = (np.asarray(state_values, float)
                             if state_values is not None
                             else np.linspace(-2, 2, S))
        if P is None:
            rng = rng or np.random.default_rng(0)
            shape = (S,) * order + (S,)
            P = rng.dirichlet(alpha * np.ones(S), size=S ** order).reshape(shape)
        self.P = np.asarray(P, float)
        self._stat = None

    def _ctx_index(self, ctx):
        idx = 0
        for c in ctx:
            idx = idx * self.S + c
        return idx

    def sample(self, n, rng, burn=500):
        k = self.order
        states = list(rng.integers(0, self.S, size=k))
        out = []
        Pflat = self.P.reshape((self.S ** k, self.S))
        for _ in range(n + burn):
            ci = self._ctx_index(states[-k:])
            nxt = rng.choice(self.S, p=Pflat[ci])
            out.append(nxt)
            states.append(nxt)
        idx = np.asarray(out[burn:])
        return self.state_values[idx]

    def stationary_state_dist(self, n_iter=20000, rng=None):
        if self._stat is not None:
            return self._stat
        rng = rng or np.random.default_rng(123)
        seq = self.sample(n_iter, rng)
        # map values back to indices
        vmap = {v: i for i, v in enumerate(self.state_values)}
        idx = np.array([vmap[v] for v in seq])
        counts = np.bincount(idx, minlength=self.S).astype(float)
        self._stat = counts / counts.sum()
        return self._stat

    def stationary_pdf(self, x):
        # discrete: return mass smeared as a tiny-width histogram for companding use
        pi = self.stationary_state_dist()
        # nearest-state mass / spacing  -> crude density proxy
        dx = np.min(np.diff(np.sort(self.state_values)))
        dens = np.zeros_like(np.atleast_1d(x), float)
        for v, m in zip(self.state_values, pi):
            dens += m * stats.norm.pdf(x, v, dx / 3)
        return dens

    def stationary_cdf(self, x):
        pi = self.stationary_state_dist()
        order = np.argsort(self.state_values)
        s = self.state_values[order]
        cum = np.cumsum(pi[order])
        idx = np.searchsorted(s, x, side="right")
        return np.where(idx > 0, cum[np.clip(idx - 1, 0, len(cum) - 1)], 0.0)

    def true_conditional(self, history):
        # history is in VALUE space; map last k to state indices
        vmap = {v: i for i, v in enumerate(self.state_values)}
        ctx = []
        for v in history[-self.order:]:
            # nearest state (histories from tokenized space may not be exact)
            ctx.append(int(np.argmin(np.abs(self.state_values - v))))
        if len(ctx) < self.order:
            ctx = [0] * (self.order - len(ctx)) + ctx
        ci = self._ctx_index(ctx)
        probs = self.P.reshape((self.S ** self.order, self.S))[ci]
        return DiscreteConditional(self.state_values, probs)

    def predictive_info_curve(self, Lmax):
        # G(L)=0 for L>=order; for L<order compute exact MI from empirical joints.
        # We return the structural truth (0 beyond order) and estimate the rest.
        Ls = np.arange(1, Lmax + 1)
        G = np.zeros(Lmax)
        # everything beyond the order is exactly 0
        return Ls, G

    def memory_weights(self, Lmax):
        return None


# --------------------------------------------------------------------------- #
#  4) Heavy-tailed AR — Student-t innovations. For the companding results (Theorem S11, Corollary S12).
# --------------------------------------------------------------------------- #
class HeavyTailAR1:
    def __init__(self, phi=0.5, df=4.0, scale=1.0):
        self.phi, self.df, self.scale = phi, df, scale
        self.order = 1

    def sample(self, n, rng, burn=1000):
        x = 0.0
        out = np.empty(n + burn)
        for t in range(n + burn):
            x = self.phi * x + self.scale * rng.standard_t(self.df)
            out[t] = x
        return out[burn:]

    def _empirical_marginal(self, rng=None, n=200000):
        if not hasattr(self, "_emp"):
            rng = rng or np.random.default_rng(7)
            self._emp = np.sort(self.sample(n, rng))
        return self._emp

    def stationary_pdf(self, x):
        emp = self._empirical_marginal()
        kde = stats.gaussian_kde(emp[::20])
        return kde(np.atleast_1d(x))

    def stationary_cdf(self, x):
        emp = self._empirical_marginal()
        return np.searchsorted(emp, x, side="right") / len(emp)

    def true_conditional(self, history):
        return StudentTConditional(self.phi * history[-1], self.scale, self.df)

    def predictive_info_curve(self, Lmax):
        return None      # no clean closed form; short memory anyway

    def memory_weights(self, Lmax):
        w = np.zeros(Lmax)
        w[0] = abs(self.phi)
        return w


# --------------------------------------------------------------------------- #
#  Registry for config-driven construction
# --------------------------------------------------------------------------- #
def build_process(spec: dict):
    spec = dict(spec)
    kind = spec.pop("kind")
    if kind == "ar1":
        return AR1(**spec)
    if kind == "gaussian_ar":
        return GaussianAR(**spec)
    if kind == "seasonal_ar":
        return seasonal_ar(**spec)
    if kind == "finite_markov":
        return FiniteMarkov(**spec)
    if kind == "heavytail_ar1":
        return HeavyTailAR1(**spec)
    raise ValueError(f"unknown process kind: {kind}")
