"""
Theory layer: the predictions of the rate-distortion theorem system, made
computable so experiments can check them numerically.

Implements:
  - quantization_distortion (Lemma S5)     : area-weighted half-bin-width + tail
  - estimation_term (Lemma 1)               : R * sqrt(B^{k+1}/n) scaling
  - optimal_vocab (early form of Corollary 6): B* ∝ n^{1/(k+3)}
  - optimal_truncation (Corollary S10)     : P(|X|>R*) = 1/B  rule
  - companding_density (Theorem S11)       : lambda*(x) ∝ sqrt(f(x))
  - minimax_lower_bound (Propositions 4-5): lower bound for comparison
  - fit_scaling_exponent                   : regress log B* vs log n, return slope
"""
from __future__ import annotations
import inspect
import numpy as np
from ._compat import _trapz
from scipy import stats, optimize


# --------------------------------------------------------------------------- #
#  Error decomposition terms (building blocks of Theorem 2)
# --------------------------------------------------------------------------- #
def quantization_distortion(tokenizer, marginal_pdf_scaled, R=None, n_grid=4000):
    """
    Area-weighted quantization term (Lemma S5): E|X - d(q(X))| in SCALED units =
        sum_bins ∫_bin |x - center| f(x) dx   +   tail beyond +-R.
    Returns distortion in *scaled* units (multiply by tokenizer.scale for raw).
    """
    edges = tokenizer.edges
    centers = tokenizer.centers
    R = R or tokenizer.R
    grid = np.linspace(-R, R, n_grid)
    f = np.clip(marginal_pdf_scaled(grid), 1e-12, None)
    f = f / _trapz(f, grid)                      # renormalize on [-R,R]
    # assign grid points to bins
    ids = np.clip(np.digitize(grid, edges[1:-1]), 0, len(centers) - 1)
    integrand = np.abs(grid - centers[ids]) * f
    interior = _trapz(integrand, grid)
    tail = 2 * _trapz(np.clip(np.linspace(R, R + 10, 500) - R, 0, None) *
                        marginal_pdf_scaled(np.linspace(R, R + 10, 500)),
                        np.linspace(R, R + 10, 500))
    return interior + tail


def estimation_term(B, n, k, R=1.0, c_mix=1.0):
    """Lemma 1 upper-bound scaling: c_mix * R * sqrt(B^{k+1}/n).

    The B-exponent here is (k+1)/2 (= 1 for k=1), i.e. D_est ~ B^beta * n^{-1/2}
    with beta = 1. A direct measurement agrees in the well-sampled regime:
    scoring the count forecast against the population token-transition table
    gives beta ~ 1.0 (1.1-1.3 at the finest resolved bins), gamma ~ -0.5, and a
    floor of about 1.0. At finite n the effective beta over a broad grid is
    smaller (~0.84), because the local slope is below 1 at small B; this is why
    the finite-n slope of B*(n) exceeds 0.25 (see predicted_scaling_exponent).
    The same measurement rules out beta ~ 0.5, so the exponent is not (k+2)/2."""
    return c_mix * R * np.sqrt(B ** (k + 1) / n)


def minimax_lower_bound(B, n, k, R=1.0, const=0.1):
    """Lemma 1 lower bound (Assouad/Fano): ~ R * sqrt(B^{k+1}/n)."""
    return const * R * np.sqrt(B ** (k + 1) / n)


# --------------------------------------------------------------------------- #
#  Optimal vocabulary scaling law (early form of Corollary 6)
# --------------------------------------------------------------------------- #
def total_risk_upper(B, n, k, R=1.0, C1=2.0, C2=1.0):
    """g(B) = C1 * R/B  +  C2 * R * sqrt(B^{k+1}/n).  (uniform-bin, fixed R)"""
    return C1 * R / B + C2 * R * np.sqrt(B ** (k + 1) / n)


def optimal_vocab(n, k, R=1.0, C1=2.0, C2=1.0, Bmax=1 << 16):
    """Minimize g(B) over B; closed-form scaling is B* ∝ n^{1/(k+3)}."""
    grid = np.unique(np.round(np.geomspace(4, Bmax, 400)).astype(int))
    vals = [total_risk_upper(B, n, k, R, C1, C2) for B in grid]
    return int(grid[int(np.argmin(vals))])


def predicted_scaling_exponent(k):
    """Early form of Corollary 6: d log B* / d log n = 1/(k+3)  (the ASYMPTOTIC exponent).

    This is s = 1/(2(a+beta)) with the n->inf floor exponent a=1 and estimation
    exponent beta=1 (k=1 -> 0.25). A direct measurement of beta verified a~1 and
    asymptotic beta~1 directly, so 0.25 is the asymptotic law. BUT the finite-n
    sweep measures a larger effective slope (~0.325; continuous-interpolated ~0.296)
    because at the small B* operating points the LOCAL beta(B) < 1 (it rises from
    ~0.5 at the smallest bins to ~1 at larger bins). The local-slope-at-B* falls
    from ~0.30 (n=2000) toward ~0.24 (n=512000) as B* grows -> the measured slope
    converges DOWN to 0.25. Treat 0.25 as asymptotic and the finite-n overshoot as
    a preasymptotic correction."""
    return 1.0 / (k + 3)


# --------------------------------------------------------------------------- #
#  Corollary S10: optimal truncation — P(|X| > R*) = 1/B
# --------------------------------------------------------------------------- #
def optimal_truncation_gaussian(B, sigma=1.0):
    """For N(0,sigma^2): R* = sigma * Phi^{-1}(1 - 1/(2B))."""
    return sigma * stats.norm.ppf(1 - 1.0 / (2 * B))


def optimal_truncation_from_tail(B, tail_prob_fn, R_hi=50.0):
    """Solve tail_prob_fn(R) = 1/B for general marginals.
    tail_prob_fn(R) := P(|X| > R)."""
    target = 1.0 / B
    f = lambda R: tail_prob_fn(R) - target
    try:
        return optimize.brentq(f, 1e-3, R_hi)
    except ValueError:
        return R_hi


# --------------------------------------------------------------------------- #
#  Theorem S11: optimal companding density lambda*(x) ∝ sqrt(f(x))
# --------------------------------------------------------------------------- #
def companding_density(pdf_fn, grid):
    f = np.clip(pdf_fn(grid), 1e-12, None)
    lam = np.sqrt(f)
    return lam / _trapz(lam, grid)


def companding_optimal_distortion(pdf_fn, R, B, n_grid=4000):
    """Theorem S11: D* = (∫ sqrt f)^2 / (4B) on [-R,R]."""
    grid = np.linspace(-R, R, n_grid)
    f = np.clip(pdf_fn(grid), 1e-12, None)
    integral = _trapz(np.sqrt(f), grid)
    return integral ** 2 / (4 * B)


# --------------------------------------------------------------------------- #
#  Refinement of Theorem S11: estimation-aware companding  lambda(x) ∝ f(x)^alpha
#  ---------------------------------------------------------------------------
#  Classic Theorem S11: the W1-quantization-optimal density is sqrt(f) (alpha=1/2) in the
#  high-resolution / light-tail limit. But at finite B and finite n TWO corrections
#  appear, and this module makes both computable:
#
#    (1) THE OBJECT MATTERS (corrected). The QUANTIZATION DISTORTION
#        D_q=E|X-Xhat| (Panter-Dite; computed by quantization_distortion) is
#        minimized by sqrt(f) (alpha=1/2) at FINITE B too -- Theorem S11 holds, not only
#        asymptotically (verified Gaussian + t(3,5), B=64..256, midpoint+centroid).
#        The DIFFERENT, weaker quantity W1(P,Q)=int|F_P-F_Q| (quantization_w1_floor
#        / quantization_optimal_alpha below) is instead minimized near QUANTILE
#        (alpha~1) at practical B. The earlier "alpha_q~0.45 Gaussian@B=64" note was
#        WRONG -- it conflated these two objects.
#
#    (2) ESTIMATION pull at finite n: coarser binnings have fewer hard-to-estimate
#        cells, so small n pulls the optimum DOWN (toward uniform, alpha < alpha_q).
#
#  Risk(alpha) = D_quant(alpha)  +  D_est(alpha; m = n / B^k),  D_quant exact (W1
#  floor via edges), D_est by Monte Carlo. The estimation-aware optimum is
#         alpha*(n) = argmin Risk(alpha).
#  VERIFIED PREDICTION (CPU): alpha*(n) increases MONOTONICALLY in n and converges
#  to the finite-B quantization optimum alpha_q; at small n it sits BELOW alpha_q.
#  This recovers classic Theorem S11 (alpha_q=1/2) as the light-tail/high-resolution case AND
#  explains why sqrt(f) (alpha=1/2) underperforms uniform at small n with heavy tails
#  (there the small-n optimum is alpha < 1/2). Proving the alpha*(n) -> alpha_q rate
#  (its exponent in n) is the open theoretical work this harness is meant to inform.
# --------------------------------------------------------------------------- #
def power_companding_density(pdf_fn, grid, alpha):
    """lambda_alpha(x) ∝ f(x)^alpha, normalized on the grid (alpha=0 -> uniform)."""
    f = np.clip(pdf_fn(grid), 1e-12, None)
    w = np.ones_like(f) if alpha == 0.0 else f ** alpha
    return w / _trapz(w, grid)


def power_companding_quantization(pdf_fn, R, B, alpha, n_grid=4000):
    """
    High-resolution W1 quantization distortion of an f^alpha binning (midpoint
    reconstruction):  D_q(alpha) ≈ (1/(4B)) (∫ f^alpha)(∫ f^{1-alpha}) on [-R,R].
    For Gaussian f this is ∝ [alpha(1-alpha)]^{-1/2}, minimized exactly at alpha=1/2
    (a clean analytic consistency check — recovers classic Theorem S11).
    """
    grid = np.linspace(-R, R, n_grid)
    f = np.clip(pdf_fn(grid), 1e-12, None)
    Za = _trapz(np.ones_like(f) if alpha == 0.0 else f ** alpha, grid)
    Zb = _trapz(f ** (1.0 - alpha), grid)
    return Za * Zb / (4.0 * B)


def power_companding_edges(pdf_fn, R, B, alpha, n_grid=4000):
    """Build the f^alpha bin edges + centers on [-R, R] (scaled units)."""
    grid = np.linspace(-R, R, n_grid)
    f = np.clip(pdf_fn(grid), 1e-12, None)
    w = np.ones_like(f) if alpha == 0.0 else f ** alpha
    W = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(grid))])
    W /= W[-1]
    edges = np.interp(np.linspace(0, 1, B + 1), W, grid)
    edges[0], edges[-1] = -R, R
    edges = np.maximum.accumulate(edges + 1e-12 * np.arange(len(edges)))
    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers


def bin_masses_from_cdf(edges, cdf_fn):
    """True probability mass in each bin from the marginal CDF (renormalized on R)."""
    F = cdf_fn(edges)
    q = np.diff(F)
    q = np.clip(q, 1e-15, None)
    return q / q.sum()


def quantization_w1_floor(cdf_fn, centers, masses, R, n_grid=4000):
    """
    EXACT W1 between the continuous marginal (via cdf_fn) and its quantized,
    dequantized-to-centers version. This is the quantization term as the harness
    measures it (consistent with metrics.w1). Returns scaled-unit W1.
    """
    grid = np.linspace(-R, R, n_grid)
    F_true = cdf_fn(grid)
    order = np.argsort(centers)
    c, p = np.asarray(centers)[order], np.asarray(masses)[order]
    cum = np.cumsum(p)
    idx = np.searchsorted(c, grid, side="right")
    F_q = np.where(idx > 0, cum[np.clip(idx - 1, 0, len(cum) - 1)], 0.0)
    return _trapz(np.abs(F_true - F_q), grid)


def estimation_cost_mc(centers, masses, m, n_draws=200, rng=None):
    """
    Monte Carlo E[ W1( dequant(Multinomial(m, q)/m), dequant(q) ) ].
    Captures the geometric amplification of estimation error: misplaced mass in a
    far-out / sparse bin is W1-expensive. m = effective per-context sample budget.
    """
    from .metrics import w1_discrete_vs_discrete
    rng = rng or np.random.default_rng(0)
    m = max(1, int(round(m)))
    c = np.asarray(centers, float)
    q = np.asarray(masses, float)
    q = q / q.sum()
    errs = np.empty(n_draws)
    for d in range(n_draws):
        counts = rng.multinomial(m, q)
        qhat = counts / counts.sum()
        errs[d] = w1_discrete_vs_discrete(c, qhat, c, q)
    return float(errs.mean())


def risk_model_alpha(pdf_fn, cdf_fn, R, B, n, k, alpha,
                     n_draws=200, n_grid=4000, rng=None):
    """
    Estimation-aware risk model at a single alpha:
        D_quant (exact W1 floor)  +  D_est (MC, m = n / B^k).
    All in SCALED units. Returns dict with the components.
    """
    edges, centers = power_companding_edges(pdf_fn, R, B, alpha, n_grid)
    masses = bin_masses_from_cdf(edges, cdf_fn)
    d_quant = quantization_w1_floor(cdf_fn, centers, masses, R, n_grid)
    m = n / (B ** k)
    d_est = estimation_cost_mc(centers, masses, m, n_draws, rng)
    return dict(alpha=alpha, m_per_context=m,
                d_quant=d_quant, d_est=d_est, risk=d_quant + d_est)


def optimal_alpha(pdf_fn, cdf_fn, R, B, n, k,
                  alphas=None, n_draws=200, n_grid=2000, rng=None):
    """
    Scan alpha, return (alpha_star, full_curve_DataFrame-like dict-list).
    alpha_star = argmin of the estimation-aware risk model.
    """
    if alphas is None:
        alphas = np.linspace(0.0, 1.0, 11)
    rng = rng or np.random.default_rng(0)
    curve = [risk_model_alpha(pdf_fn, cdf_fn, R, B, n, k, a,
                              n_draws=n_draws, n_grid=n_grid, rng=rng)
             for a in alphas]
    risks = [c["risk"] for c in curve]
    astar = float(alphas[int(np.argmin(risks))])
    return astar, curve


def quantization_optimal_alpha(pdf_fn, cdf_fn, R, B, alphas=None, n_grid=4000):
    """
    argmin over alpha of the EXACT W1(P,Q)=int|F_P-F_Q| floor (no estimation): the
    marginal-to-discrete Wasserstein optimum.

    NOTE (corrected): this is NOT Theorem S11's sqrt(f) optimum. Theorem S11 optimizes
    the QUANTIZATION DISTORTION D_q=E|X-Xhat| (see quantization_distortion), minimized
    at alpha=1/2 (sqrt f) at finite B. The W1(P,Q) floor computed HERE is instead
    minimized near alpha~1 (QUANTILE / mass-balanced) at practical B (64..256, verified
    to B=65536) for Gaussian AND heavy tails. Earlier "~0.45 Gaussian@B=64" numbers
    were WRONG (object confusion).
    """
    if alphas is None:
        alphas = np.linspace(0.0, 1.0, 41)
    floor = []
    for a in alphas:
        edges, centers = power_companding_edges(pdf_fn, R, B, a, n_grid)
        masses = bin_masses_from_cdf(edges, cdf_fn)
        floor.append(quantization_w1_floor(cdf_fn, centers, masses, R, n_grid))
    return float(alphas[int(np.argmin(floor))])


def predicted_alpha_limit(metric="w1"):
    """
    ASYMPTOTIC (high-resolution, light-tail) quantization-optimal exponent:
        1/2 for W1 (r=1),  1/3 for MSE (r=2, classic Zador/Panter-Dite).
    NOTE: at finite B with heavy tails the true limit is LARGER — use
    quantization_optimal_alpha() to compute the actual finite-B reference that
    alpha*(n) converges to.
    """
    return 0.5 if metric == "w1" else 1.0 / 3.0


# --------------------------------------------------------------------------- #
#  Fit the empirical scaling exponent from a sweep
# --------------------------------------------------------------------------- #
def fit_scaling_exponent(ns, B_stars):
    """Regress log B* on log n; slope should ≈ 1/(k+3). Returns (slope, intercept, r2)."""
    ns = np.asarray(ns, float)
    bs = np.asarray(B_stars, float)
    x, y = np.log(ns), np.log(bs)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    slope, intercept = coef
    yhat = A @ coef
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
    r2 = 1 - ss_res / ss_tot
    return float(slope), float(intercept), float(r2)


def utilization_error_correlation(utils, errors):
    """Utilization sign-flip: sign should flip across B*. Returns Pearson r."""
    utils = np.asarray(utils, float)
    errors = np.asarray(errors, float)
    if len(utils) < 3:
        return np.nan
    return float(np.corrcoef(utils, errors)[0, 1])


# --------------------------------------------------------------------------- #
#  Occupancy functionals and analytic transition oracles
# --------------------------------------------------------------------------- #
def _as_probability_vector(pi, *, name="pi"):
    p = np.asarray(pi, dtype=float)
    if p.ndim != 1 or len(p) == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if np.any(~np.isfinite(p)) or np.any(p < 0):
        raise ValueError(f"{name} must contain finite non-negative values")
    total = p.sum()
    if total <= 0:
        raise ValueError(f"{name} must have positive total mass")
    p = p / total
    return p


def _binomial_expectation(n, p, fn, tail_mass=1e-12):
    """Numerically exact finite binomial sum with an explicit tail error budget."""
    n = int(n)
    p = float(p)
    if n < 0 or not 0.0 <= p <= 1.0:
        raise ValueError("n must be non-negative and p must lie in [0, 1]")
    if p == 0.0:
        return float(np.asarray(fn(np.array([0], dtype=int)))[0])
    if p == 1.0:
        return float(np.asarray(fn(np.array([n], dtype=int)))[0])

    lo = int(max(0, stats.binom.ppf(tail_mass / 2.0, n, p)))
    hi = int(min(n, stats.binom.ppf(1.0 - tail_mass / 2.0, n, p)))
    ks = np.arange(lo, hi + 1, dtype=int)
    weights = stats.binom.pmf(ks, n, p)
    return float(np.dot(weights, np.asarray(fn(ks), dtype=float)))


def psi_n_functional(pi, n, method="exact", tail_mass=1e-12):
    """Occupancy functional Psi_n(pi) = sum_z pi_z E[(N_z+1)^(-1/2)].

    ``exact`` evaluates the finite binomial sum (up to ``tail_mass`` absolute
    truncation error per context). ``asymptotic`` uses the second-order delta
    approximation and is intended only when every relevant n*pi_z is large.
    ``both`` returns both implementations and their relative discrepancy.
    """
    p = _as_probability_vector(pi)
    n = int(n)
    if n < 0:
        raise ValueError("n must be non-negative")

    def exact_value():
        cache = {}
        terms = np.empty_like(p)
        for i, prob in enumerate(p):
            key = float(prob)
            if key not in cache:
                cache[key] = _binomial_expectation(
                    n, key, lambda counts: 1.0 / np.sqrt(counts + 1.0), tail_mass
                )
            terms[i] = cache[key]
        return float(np.dot(p, terms))

    def asymptotic_value():
        mu = n * p
        var = n * p * (1.0 - p)
        terms = (mu + 1.0) ** -0.5 + 0.375 * var * (mu + 1.0) ** -2.5
        return float(np.dot(p, terms))

    if method == "exact":
        return exact_value()
    if method in {"asymptotic", "approx"}:
        return asymptotic_value()
    if method == "both":
        exact = exact_value()
        approx = asymptotic_value()
        return {
            "exact": exact,
            "asymptotic": approx,
            "relative_error": abs(approx - exact) / max(exact, np.finfo(float).tiny),
        }
    raise ValueError("method must be 'exact', 'asymptotic', or 'both'")


def k_half_analytic(pi):
    """K_{1/2}(pi) = (sum_z sqrt(pi_z))^2."""
    p = _as_probability_vector(pi)
    return float(np.square(np.sqrt(p).sum()))


def phi_n_functional(pi, p_table, n, grid, tail_mass=1e-12):
    """Adaptive CDF-variance functional Phi_n used in the estimation-error analysis."""
    p = _as_probability_vector(pi)
    table = np.asarray(p_table, dtype=float)
    support = np.asarray(grid, dtype=float)
    if table.shape != (len(p), len(support)):
        raise ValueError("p_table must have shape (len(pi), len(grid))")
    if np.any(table < 0) or not np.allclose(table.sum(axis=1), 1.0, atol=1e-12):
        raise ValueError("each p_table row must be a probability vector")
    if np.any(np.diff(support) <= 0):
        raise ValueError("grid must be strictly increasing")

    cdfs = np.cumsum(table, axis=1)[:, :-1]
    gaps = np.diff(support)
    a_z = (np.sqrt(np.clip(cdfs * (1.0 - cdfs), 0.0, None)) * gaps).sum(axis=1)
    cache = {}
    inv_root = np.empty_like(p)
    for z, prob in enumerate(p):
        key = float(prob)
        if key not in cache:
            cache[key] = _binomial_expectation(
                int(n), prob, lambda counts: 1.0 / np.sqrt(counts + 1.0), tail_mass
            )
        inv_root[z] = cache[key]
    return float(np.dot(p, a_z * inv_root))


def _expected_abs_smoothed_binomial(counts, prob, alpha0=1.0, prior_prob=0.5):
    """E|p_hat-p| conditional on counts, evaluated through binomial CDFs."""
    counts = np.asarray(counts, dtype=int)
    prob = float(prob)
    target = (counts + alpha0) * prob - alpha0 * prior_prob
    cutoff = np.floor(target).astype(int)
    cdf = stats.binom.cdf(cutoff, counts, prob)
    truncated_first = np.zeros_like(target, dtype=float)
    positive = counts > 0
    truncated_first[positive] = (
        counts[positive]
        * prob
        * stats.binom.cdf(cutoff[positive] - 1, counts[positive] - 1, prob)
    )
    expected_abs_count = (
        counts * prob - target + 2.0 * (target * cdf - truncated_first)
    )
    return np.maximum(expected_abs_count, 0.0) / (counts + alpha0)


def rho_exact(pi, p_table, n, grid, alpha0=1.0, tail_mass=1e-12,
              return_components=False):
    """Exact Bernoulli ratio est-W1 / (R * Psi_n).

    The exact finite-sum implementation is deliberately restricted to the
    two-point output construction used by the analytic check (p11). General multinomial absolute
    CDF moments do not reduce to a one-dimensional binomial sum.
    """
    p = _as_probability_vector(pi)
    table = np.asarray(p_table, dtype=float)
    support = np.asarray(grid, dtype=float)
    if table.shape != (len(p), 2) or support.shape != (2,):
        raise ValueError("rho_exact is defined here for the two-point outputs")
    if np.any(table < 0) or not np.allclose(table.sum(axis=1), 1.0, atol=1e-12):
        raise ValueError("each p_table row must sum to one")
    if not support[0] < support[1]:
        raise ValueError("grid must contain two increasing support points")
    if alpha0 <= 0:
        raise ValueError("alpha0 must be positive")

    gap = float(support[1] - support[0])
    radius = gap / 2.0
    cache = {}
    row_risks = np.empty(len(p), dtype=float)
    for z, (context_prob, output_prob) in enumerate(zip(p, table[:, 1])):
        key = (float(context_prob), float(output_prob))
        if key not in cache:
            cache[key] = gap * _binomial_expectation(
                int(n), context_prob,
                lambda counts: _expected_abs_smoothed_binomial(
                    counts, output_prob, alpha0=alpha0, prior_prob=0.5
                ),
                tail_mass=tail_mass,
            )
        row_risks[z] = cache[key]
    est_w1 = float(np.dot(p, row_risks))
    psi = psi_n_functional(p, int(n), method="exact", tail_mass=tail_mass)
    ratio = est_w1 / (radius * psi)
    if return_components:
        return {"rho": ratio, "est_w1": est_w1, "psi_n": psi,
                "row_risks": row_risks, "R": radius}
    return float(ratio)


def rho_mc_tolerance(pi, p_table, n, grid, seeds=30, family_size=900,
                     family_alpha=0.05, alpha0=1.0, tail_mass=1e-12):
    """Bonferroni-normal MC tolerance for the rho estimate.

    The per-row first and second moments are exact binomial finite sums. Context
    rows need not be independent: Cauchy-Schwarz gives a valid variance bound
    for their weighted sum. The final multiplier is the preregistered Gaussian
    Monte Carlo approximation across independent seeds, with a Bonferroni family
    correction; this is an implementation tolerance, not a theorem confidence
    interval for data.
    """
    p = _as_probability_vector(pi)
    table = np.asarray(p_table, dtype=float)
    support = np.asarray(grid, dtype=float)
    if table.shape != (len(p), 2) or support.shape != (2,):
        raise ValueError("rho_mc_tolerance is defined for the two-point outputs")
    if seeds <= 0 or family_size <= 0 or not 0.0 < family_alpha < 1.0:
        raise ValueError("invalid seeds, family_size, or family_alpha")
    gap = float(support[1] - support[0])
    radius = gap / 2.0
    means = np.empty(len(p), dtype=float)
    variances = np.empty(len(p), dtype=float)
    cache = {}
    for z, (context_prob, output_prob) in enumerate(zip(p, table[:, 1])):
        key = (float(context_prob), float(output_prob))
        if key not in cache:
            mean = gap * _binomial_expectation(
                int(n), context_prob,
                lambda counts: _expected_abs_smoothed_binomial(
                    counts, output_prob, alpha0=alpha0, prior_prob=0.5
                ), tail_mass=tail_mass,
            )

            def conditional_second(counts):
                counts = np.asarray(counts, dtype=float)
                variance = counts * output_prob * (1.0 - output_prob)
                bias_count = alpha0 * (0.5 - output_prob)
                return gap ** 2 * (variance + bias_count ** 2) / (counts + alpha0) ** 2

            second = _binomial_expectation(
                int(n), context_prob, conditional_second, tail_mass=tail_mass
            )
            cache[key] = (mean, max(0.0, second - mean ** 2))
        means[z], variances[z] = cache[key]

    per_seed_variance_bound = float(np.square(np.dot(p, np.sqrt(variances))))
    z_value = float(stats.norm.ppf(1.0 - family_alpha / (2.0 * family_size)))
    risk_tolerance = z_value * np.sqrt(per_seed_variance_bound / seeds)
    psi = psi_n_functional(p, int(n), method="exact", tail_mass=tail_mass)
    return {
        "rho_tolerance": float(risk_tolerance / (radius * psi)),
        "risk_tolerance": float(risk_tolerance),
        "per_seed_variance_bound": per_seed_variance_bound,
        "seeds": int(seeds),
        "family_size": int(family_size),
        "family_alpha": float(family_alpha),
        "z_value": z_value,
    }


def _validate_token_edges(edges, *, name):
    arr = np.asarray(edges, dtype=float)
    if arr.ndim != 1 or len(arr) < 3 or np.any(np.diff(arr) <= 0):
        raise ValueError(f"{name} must be a strictly increasing one-dimensional array")
    return arr


def analytic_token_transition_ar1(input_edges, output_edges=None, phi=0.6,
                                  sigma=1.0, quadrature_order=64,
                                  return_diagnostics=False):
    """AR(1) token transition by one-dimensional Gauss-Legendre integration."""
    if abs(phi) >= 1 or sigma <= 0:
        raise ValueError("AR(1) requires |phi| < 1 and sigma > 0")
    in_edges = _validate_token_edges(input_edges, name="input_edges")
    out_edges = _validate_token_edges(
        input_edges if output_edges is None else output_edges, name="output_edges"
    )
    stationary_std = sigma / np.sqrt(1.0 - phi ** 2)
    in_cdf = stats.norm.cdf(in_edges, scale=stationary_std)
    pi = np.diff(in_cdf)
    nodes, weights = np.polynomial.legendre.leggauss(int(quadrature_order))
    transition = np.empty((len(pi), len(out_edges) - 1), dtype=float)

    for a, (u_lo, u_hi) in enumerate(zip(in_cdf[:-1], in_cdf[1:])):
        u = 0.5 * (u_hi - u_lo) * nodes + 0.5 * (u_hi + u_lo)
        x = stats.norm.ppf(u, scale=stationary_std)
        upper = stats.norm.cdf(
            (out_edges[1:, None] - phi * x[None, :]) / sigma
        )
        lower = stats.norm.cdf(
            (out_edges[:-1, None] - phi * x[None, :]) / sigma
        )
        transition[a] = 0.5 * (upper - lower) @ weights

    raw_row_error = np.abs(transition.sum(axis=1) - 1.0)
    transition = np.clip(transition, 0.0, None)
    transition /= transition.sum(axis=1, keepdims=True)
    pi /= pi.sum()
    if return_diagnostics:
        return pi, transition, {
            "raw_max_row_sum_error": float(raw_row_error.max()),
            "quadrature_order": int(quadrature_order),
        }
    return pi, transition


def _ar2_stationary_covariance(phi, sigma):
    phi = np.asarray(phi, dtype=float)
    if phi.shape != (2,) or sigma <= 0:
        raise ValueError("phi must have length two and sigma must be positive")
    companion = np.array([[phi[0], phi[1]], [1.0, 0.0]])
    if np.max(np.abs(np.linalg.eigvals(companion))) >= 1.0:
        raise ValueError("AR(2) coefficients are not stationary")
    system = np.array([
        [1.0, -phi[0], -phi[1]],
        [-phi[0], 1.0 - phi[1], 0.0],
        [-phi[1], -phi[0], 1.0],
    ])
    gamma = np.linalg.solve(system, np.array([sigma ** 2, 0.0, 0.0]))
    return np.array([
        [gamma[0], gamma[1], gamma[2]],
        [gamma[1], gamma[0], gamma[1]],
        [gamma[2], gamma[1], gamma[0]],
    ])


_MVN_CDF_ACCEPTS_RNG = "rng" in inspect.signature(stats.multivariate_normal.cdf).parameters


def _multivariate_normal_cdf(x, *, covariance, rng=None, lower_limit=None,
                              maxpts=None, abseps=1e-5, releps=1e-5):
    kwargs = {
        "mean": np.zeros(len(covariance)), "cov": covariance,
        "maxpts": maxpts, "abseps": abseps, "releps": releps,
    }
    if lower_limit is not None:
        kwargs["lower_limit"] = lower_limit
    if _MVN_CDF_ACCEPTS_RNG:
        kwargs["rng"] = rng
    return stats.multivariate_normal.cdf(x, **kwargs)


def _gaussian_rectangle_probability(lower, upper, covariance, rng=None,
                                    maxpts=200000, abseps=1e-10, releps=1e-10):
    value = _multivariate_normal_cdf(
        np.asarray(upper, dtype=float), covariance=covariance, rng=rng,
        lower_limit=np.asarray(lower, dtype=float), maxpts=maxpts,
        abseps=abseps, releps=releps,
    )
    return float(np.clip(value, 0.0, 1.0))


def _gaussian_cdf_grid_joint(input_edges, output_edges, covariance, rng=None,
                             maxpts=30000, abseps=1e-5, releps=1e-5,
                             chunk_size=10000):
    """Evaluate shared Gaussian CDF corners once, then finite-difference cells."""
    shape = (len(input_edges), len(input_edges), len(output_edges))
    total = int(np.prod(shape))
    cdf_values = np.zeros(total, dtype=float)
    for start in range(0, total, int(chunk_size)):
        stop = min(total, start + int(chunk_size))
        flat = np.arange(start, stop)
        i, j, k = np.unravel_index(flat, shape)
        points = np.column_stack([
            input_edges[i], input_edges[j], output_edges[k]
        ])
        valid = ~np.any(np.isneginf(points), axis=1)
        if np.any(valid):
            cdf_values[start:stop][valid] = _multivariate_normal_cdf(
                points[valid], covariance=covariance, rng=rng,
                maxpts=maxpts, abseps=abseps, releps=releps,
            )
    cdf_grid = cdf_values.reshape(shape)
    raw_joint = np.diff(np.diff(np.diff(cdf_grid, axis=0), axis=1), axis=2)
    negative_mass = float(-np.minimum(raw_joint, 0.0).sum())
    joint = np.clip(raw_joint, 0.0, None)
    raw_total = float(joint.sum())
    if raw_total <= 0:
        raise RuntimeError("Gaussian CDF grid produced zero joint mass")
    joint /= raw_total
    return joint, {
        "cdf_corner_count": total,
        "cdf_grid_raw_total": raw_total,
        "cdf_grid_negative_mass": negative_mass,
        "cdf_abseps": float(abseps),
        "cdf_releps": float(releps),
        "cdf_chunk_size": int(chunk_size),
    }


def analytic_token_transition_ar2(input_edges, output_edges=None, phi=(0.4, 0.2),
                                  sigma=1.0, qmc_samples=0, rng=None,
                                  return_diagnostics=False, method="rectangle",
                                  cdf_maxpts=30000, cdf_abseps=1e-5,
                                  cdf_releps=1e-5, cdf_chunk_size=10000):
    """AR(2) transition from trivariate Gaussian rectangle probabilities.

    When ``qmc_samples`` is positive, a Sobol estimate is returned only in the
    diagnostics as an independent numerical cross-check; it never replaces the
    analytic rectangle table.
    """
    in_edges = _validate_token_edges(input_edges, name="input_edges")
    out_edges = _validate_token_edges(
        input_edges if output_edges is None else output_edges, name="output_edges"
    )
    covariance = _ar2_stationary_covariance(phi, sigma)
    vin = len(in_edges) - 1
    vout = len(out_edges) - 1
    diagnostics = {"method": method, "covariance": covariance}
    if method == "cdf_grid":
        joint, grid_diagnostics = _gaussian_cdf_grid_joint(
            in_edges, out_edges, covariance, rng=rng, maxpts=cdf_maxpts,
            abseps=cdf_abseps, releps=cdf_releps, chunk_size=cdf_chunk_size,
        )
        diagnostics.update(grid_diagnostics)
        context_mass = joint.sum(axis=2)
    elif method == "rectangle":
        context_covariance = covariance[:2, :2]
        context_mass = np.zeros((vin, vin), dtype=float)
        joint = np.zeros((vin, vin, vout), dtype=float)
        for a1 in range(vin):
            for a2 in range(vin):
                lower2 = [in_edges[a1], in_edges[a2]]
                upper2 = [in_edges[a1 + 1], in_edges[a2 + 1]]
                context_mass[a1, a2] = _gaussian_rectangle_probability(
                    lower2, upper2, context_covariance, rng=rng
                )
                for b in range(vout):
                    lower3 = lower2 + [out_edges[b]]
                    upper3 = upper2 + [out_edges[b + 1]]
                    joint[a1, a2, b] = _gaussian_rectangle_probability(
                        lower3, upper3, covariance, rng=rng
                    )
    else:
        raise ValueError("method must be 'rectangle' or 'cdf_grid'")

    raw_row_mass = joint.sum(axis=2)
    transition = np.divide(
        joint, raw_row_mass[:, :, None],
        out=np.full_like(joint, 1.0 / vout), where=raw_row_mass[:, :, None] > 0,
    )
    pi = context_mass.reshape(-1)
    pi /= pi.sum()
    transition = transition.reshape(vin * vin, vout)
    diagnostics.update({
        "raw_max_row_sum_error": float(np.max(np.abs(transition.sum(axis=1) - 1.0))),
        "rectangle_context_mismatch": float(np.max(np.abs(raw_row_mass - context_mass))),
    })

    if qmc_samples:
        from scipy.stats import qmc
        power = int(np.ceil(np.log2(int(qmc_samples))))
        sampler = qmc.Sobol(d=3, scramble=True, seed=rng)
        uniforms = np.clip(sampler.random_base2(power), 1e-12, 1.0 - 1e-12)
        standard = stats.norm.ppf(uniforms)
        samples = standard @ np.linalg.cholesky(covariance).T
        a1 = np.clip(np.digitize(samples[:, 0], in_edges[1:-1]), 0, vin - 1)
        a2 = np.clip(np.digitize(samples[:, 1], in_edges[1:-1]), 0, vin - 1)
        b = np.clip(np.digitize(samples[:, 2], out_edges[1:-1]), 0, vout - 1)
        flat = (a1 * vin + a2) * vout + b
        qmc_joint = np.bincount(flat, minlength=vin * vin * vout).reshape(
            vin * vin, vout
        ).astype(float)
        qmc_context = qmc_joint.sum(axis=1)
        qmc_transition = np.divide(
            qmc_joint, qmc_context[:, None], out=np.full_like(qmc_joint, 1.0 / vout),
            where=qmc_context[:, None] > 0,
        )
        qmc_pi = qmc_context / qmc_context.sum()
        diagnostics.update({
            "qmc_samples": len(samples),
            "qmc_pi": qmc_pi,
            "qmc_transition": qmc_transition,
            "qmc_weighted_tv": float(
                np.sum(pi * 0.5 * np.abs(qmc_transition - transition).sum(axis=1))
            ),
        })
    if return_diagnostics:
        return pi, transition, diagnostics
    return pi, transition


def multinomial_sufficient_sim(pi, p_table, n, rng, alpha0=1.0):
    """Draw the exact sufficient statistics for iid context-target pairs."""
    p = _as_probability_vector(pi)
    table = np.asarray(p_table, dtype=float)
    if table.ndim != 2 or table.shape[0] != len(p):
        raise ValueError("p_table must have one row per context")
    if np.any(table < 0) or not np.allclose(table.sum(axis=1), 1.0, atol=1e-12):
        raise ValueError("each p_table row must sum to one")
    if alpha0 <= 0:
        raise ValueError("alpha0 must be positive")
    context_counts = rng.multinomial(int(n), p)
    joint_counts = np.vstack([
        rng.multinomial(int(count), row) for count, row in zip(context_counts, table)
    ])
    vout = table.shape[1]
    estimated = (joint_counts + alpha0 / vout) / (context_counts[:, None] + alpha0)
    return {
        "context_counts": context_counts,
        "joint_counts": joint_counts,
        "estimated_transition": estimated,
    }


def cross_fit_psi_hat(tokens, K=5):
    """K-fold block cross-fit estimate, unbiased for Psi_{n(1-1/K)} under iid."""
    values = np.asarray(tokens)
    if values.ndim == 0:
        raise ValueError("tokens must contain a sample axis")
    n = len(values)
    K = int(K)
    if K < 2 or n == 0 or n % K != 0:
        raise ValueError("K >= 2 and len(tokens) must be a positive multiple of K")
    if values.ndim == 1:
        _, encoded = np.unique(values, return_inverse=True)
    else:
        _, encoded = np.unique(values, axis=0, return_inverse=True)
    n_contexts = int(encoded.max()) + 1
    fold_size = n // K
    total_counts = np.bincount(encoded, minlength=n_contexts)
    estimates = np.empty(K, dtype=float)
    for fold in range(K):
        start = fold * fold_size
        stop = start + fold_size
        held_counts = np.bincount(encoded[start:stop], minlength=n_contexts)
        train_counts = total_counts - held_counts
        estimates[fold] = np.sum(
            (held_counts / fold_size) / np.sqrt(train_counts + 1.0)
        )
    return float(estimates.mean())
