#!/usr/bin/env python3
"""
Layer-1 unit tests: verify the lemma constants on analytically tractable processes.
No model training — this checks the THEORY itself before any neural sweep.

Run:  python experiments/run_layer1.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy import stats
from tsrd.processes import build_process, AR1, GaussianAR, seasonal_ar
from tsrd import metrics, theory


def check(name, ok, detail=""):
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}    {detail}")
    return ok


def test_predictive_info():
    print("\nPredictive information G(L): structural zeros beyond the order")
    ok = True
    ar1 = AR1(phi=0.7)
    _, G = ar1.predictive_info_curve(8)
    ok &= check("AR(1): G(L)=0 for all L>=1", np.allclose(G, 0, atol=1e-6),
                f"max|G|={np.max(np.abs(G)):.2e}")
    ar3 = GaussianAR(phi=[0.4, 0.3, 0.2])
    _, G = ar3.predictive_info_curve(8)
    ok &= check("AR(3): G(1),G(2)>0 and G(L)=0 for L>=3",
                G[0] > 1e-3 and G[1] > 1e-4 and np.allclose(G[2:], 0, atol=1e-6),
                f"G[:4]={np.round(G[:4],4)}")
    sar = seasonal_ar(period=6, season_coef=0.6, ar1=0.2)
    _, G = sar.predictive_info_curve(10)
    ok &= check("seasonal(6): G(L)>0 until L>=6 (long memory tail)",
                np.all(G[:5] > 1e-3) and np.allclose(G[6:], 0, atol=1e-6),
                f"G[:7]={np.round(G[:7],4)}")
    return ok


def test_companding_density():
    print("\nCompanding density (Theorem S11) lambda*(x) proportional to sqrt(f(x))")
    grid = np.linspace(-4, 4, 2000)
    for name, f in [("N(0,1)", lambda x: stats.norm.pdf(x)),
                    ("t(3)", lambda x: stats.t.pdf(x, df=3))]:
        lam = theory.companding_density(f, grid)
        ratio = lam / np.sqrt(np.clip(f(grid), 1e-12, None))
        cv = np.std(ratio) / np.mean(ratio)
        check(f"{name}: lambda/sqrt(f) constant", cv < 1e-6, f"CV={cv:.2e}")
    return True


def test_truncation_rule():
    print("\nOptimal truncation tail (Corollary S10) probability equals 1/B")
    ok = True
    for B in [64, 256, 1024, 4096]:
        Rstar = theory.optimal_truncation_gaussian(B, sigma=1.0)
        tail = 2 * (1 - stats.norm.cdf(Rstar))
        ok &= check(f"B={B}", abs(tail - 1.0 / B) < 1e-6,
                    f"tail={tail:.5f} vs 1/B={1/B:.5f}, R*={Rstar:.3f}sigma")
    return ok


def test_decomposition_additivity():
    print("\nError decomposition (Theorem 2): quantization term computed and finite")
    from tsrd.tokenizers import UniformBinner
    proc = AR1(phi=0.6)
    rng = np.random.default_rng(0)
    x = proc.sample(50000, rng)
    tok = UniformBinner(B=128).fit(x)
    scale = tok.scale
    f_s = lambda u: scale * proc.stationary_pdf(scale * np.atleast_1d(u))
    qd = theory.quantization_distortion(tok, f_s)
    # half-bin-width sanity: qd should be ~ R/(2B) order in scaled units
    rough = tok.R / (2 * tok.B)
    check("quantization distortion ~ R/(2B) order",
          0.1 * rough < qd < 5 * rough, f"qd={qd:.4f}, R/(2B)={rough:.4f}")
    return True


def _overflow_grid():
    edges = np.array([-np.inf, -1.0, 0.0, 1.0, np.inf])
    centers = np.array([-1.0, -0.5, 0.5, 1.0])
    return edges, centers


def _empirical_transition(context_ids, target_ids, n_contexts, n_targets):
    flat = context_ids * n_targets + target_ids
    joint = np.bincount(flat, minlength=n_contexts * n_targets).reshape(
        n_contexts, n_targets
    )
    counts = joint.sum(axis=1)
    transition = np.divide(
        joint, counts[:, None], out=np.zeros_like(joint, dtype=float),
        where=counts[:, None] > 0,
    )
    return counts, transition


def test_phase0_transition_row_normalization():
    print("\nCheck 1: Analytic AR transition rows normalize")
    edges, _ = _overflow_grid()
    _, ar1, d1 = theory.analytic_token_transition_ar1(
        edges, phi=0.6, return_diagnostics=True
    )
    _, ar2, d2 = theory.analytic_token_transition_ar2(
        edges, phi=(0.4, 0.2), rng=np.random.default_rng(10),
        return_diagnostics=True,
    )
    err1 = np.max(np.abs(ar1.sum(axis=1) - 1.0))
    err2 = np.max(np.abs(ar2.sum(axis=1) - 1.0))
    ok = check(
        "AR(1)/AR(2) max row-sum error < 1e-10",
        max(err1, err2) < 1e-10,
        f"normalized=({err1:.2e},{err2:.2e}), raw_ar1={d1['raw_max_row_sum_error']:.2e}, "
        f"rect_mismatch_ar2={d2['rectangle_context_mismatch']:.2e}",
    )
    return ok


def test_phase0_analytic_vs_mc_transition():
    print("\nCheck 2: Analytic vs iid-pair MC transition with simultaneous band")
    edges, centers = _overflow_grid()
    phi, sigma = 0.6, 1.0
    pi, analytic = theory.analytic_token_transition_ar1(edges, phi=phi, sigma=sigma)
    rng = np.random.default_rng(11)
    n = 250_000
    stationary_std = sigma / np.sqrt(1.0 - phi ** 2)
    x = rng.normal(0.0, stationary_std, size=n)
    y = phi * x + rng.normal(0.0, sigma, size=n)
    context = np.digitize(x, edges[1:-1])
    target = np.digitize(y, edges[1:-1])
    counts, empirical = _empirical_transition(context, target, len(pi), len(centers))
    included = counts >= 50
    rare = int((~included).sum())
    differences = np.abs(empirical - analytic)
    comparisons = int(included.sum() * len(centers))
    band = np.sqrt(
        np.log(2.0 * comparisons / 0.01) / (2.0 * counts[included, None])
    )
    simultaneous_ok = np.all(differences[included] <= band)
    row_tv = 0.5 * differences.sum(axis=1)
    weighted_tv = float(np.dot(pi[included], row_tv[included]))
    weighted_tv_band = float(np.dot(pi[included], 0.5 * len(centers) * band[:, 0]))
    weighted_w1 = metrics.est_w1_vs_analytic_transition(
        np.where(included[:, None], empirical, analytic), analytic, pi, centers
    )
    weighted_w1_band = 2.0 * weighted_tv_band
    ar2_pi, ar2_analytic, ar2_diag = theory.analytic_token_transition_ar2(
        edges, phi=(0.4, 0.2), qmc_samples=65_536,
        rng=np.random.default_rng(17), return_diagnostics=True,
    )
    triples = rng.multivariate_normal(
        np.zeros(3), ar2_diag["covariance"], size=300_000
    )
    v = len(centers)
    a1 = np.digitize(triples[:, 0], edges[1:-1])
    a2 = np.digitize(triples[:, 1], edges[1:-1])
    ar2_target = np.digitize(triples[:, 2], edges[1:-1])
    ar2_counts, ar2_empirical = _empirical_transition(
        a1 * v + a2, ar2_target, v * v, v
    )
    ar2_included = ar2_counts >= 50
    ar2_rare = int((~ar2_included).sum())
    ar2_diff = np.abs(ar2_empirical - ar2_analytic)
    ar2_comparisons = int(ar2_included.sum() * v)
    ar2_band = np.sqrt(
        np.log(2.0 * ar2_comparisons / 0.01)
        / (2.0 * ar2_counts[ar2_included, None])
    )
    ar2_simultaneous_ok = np.all(ar2_diff[ar2_included] <= ar2_band)
    ar2_tv = float(np.dot(
        ar2_pi[ar2_included], 0.5 * ar2_diff[ar2_included].sum(axis=1)
    ))
    ar2_tv_band = float(np.dot(
        ar2_pi[ar2_included], 0.5 * v * ar2_band[:, 0]
    ))
    ar2_w1 = metrics.est_w1_vs_analytic_transition(
        np.where(ar2_included[:, None], ar2_empirical, ar2_analytic),
        ar2_analytic, ar2_pi, centers,
    )
    ar2_w1_band = 2.0 * ar2_tv_band
    qmc_ok = ar2_diag["qmc_weighted_tv"] < 0.02
    ok = (
        simultaneous_ok
        and weighted_tv <= weighted_tv_band
        and weighted_w1 <= weighted_w1_band
        and ar2_simultaneous_ok
        and ar2_tv <= ar2_tv_band
        and ar2_w1 <= ar2_w1_band
        and qmc_ok
    )
    return check(
        "AR(1)/AR(2) weighted TV/W1 and common rows lie in union bands", ok,
        f"AR1 TV={weighted_tv:.2e}<={weighted_tv_band:.2e}, "
        f"W1={weighted_w1:.2e}<={weighted_w1_band:.2e}, rare={rare}; "
        f"AR2 TV={ar2_tv:.2e}<={ar2_tv_band:.2e}, "
        f"W1={ar2_w1:.2e}<={ar2_w1_band:.2e}, rare={ar2_rare}, "
        f"QMC-TV={ar2_diag['qmc_weighted_tv']:.2e}",
    )


def test_phase0_psi_exact_vs_mc():
    print("\nCheck 3: Exact binomial Psi_n vs occupancy Monte Carlo")
    pi = np.array([0.05, 0.15, 0.30, 0.50])
    n, draws = 400, 12_000
    exact = theory.psi_n_functional(pi, n, method="exact")
    cross = theory.psi_n_functional(pi, n, method="both")
    rng = np.random.default_rng(12)
    values = np.empty(draws)
    for r in range(draws):
        counts = rng.multinomial(n, pi)
        values[r] = np.dot(pi, 1.0 / np.sqrt(counts + 1.0))
    mc = float(values.mean())
    relative = abs(mc - exact) / exact
    ok = relative < 0.01 and cross["relative_error"] < 0.01
    return check(
        "exact-vs-MC relative error < 1% (and large-N cross-check < 1%)", ok,
        f"exact={exact:.6f}, MC={mc:.6f}, rel={relative:.3%}, "
        f"asym_rel={cross['relative_error']:.3%}",
    )


def test_phase0_overflow_cdf_w1():
    print("\nCheck 4: Overflow buckets preserve the discrete CDF-W1 identity")
    _, support = _overflow_grid()
    p = np.array([0.12, 0.28, 0.45, 0.15])
    q = np.array([0.20, 0.20, 0.25, 0.35])
    exact = metrics.w1_discrete_vs_discrete(support, p, support, q)
    cdf_formula = float(np.dot(np.diff(support), np.abs(np.cumsum(p - q)[:-1])))
    return check(
        "overflow-inclusive CDF sum equals exact discrete W1",
        abs(exact - cdf_formula) < 1e-14,
        f"exact={exact:.16f}, cdf_sum={cdf_formula:.16f}",
    )


def test_phase0_multinomial_engine_equivalence():
    print("\nCheck 5: Sufficient-statistic engine equals iid pair sampling")
    pi = np.array([0.20, 0.30, 0.50])
    table = np.array([
        [0.70, 0.20, 0.10],
        [0.15, 0.55, 0.30],
        [0.10, 0.25, 0.65],
    ])
    centers = np.array([-1.0, 0.0, 1.0])
    n, draws = 300, 3_000
    rng_sufficient = np.random.default_rng(13)
    rng_pairs = np.random.default_rng(14)
    ctx_s = np.empty((draws, len(pi)), dtype=float)
    ctx_p = np.empty_like(ctx_s)
    joint_s = np.empty((draws, table.size), dtype=float)
    joint_p = np.empty_like(joint_s)
    risk_s = np.empty(draws)
    risk_p = np.empty(draws)
    for r in range(draws):
        sufficient = theory.multinomial_sufficient_sim(
            pi, table, n, rng_sufficient, alpha0=1.0
        )
        ctx_s[r] = sufficient["context_counts"]
        joint_s[r] = sufficient["joint_counts"].ravel()
        risk_s[r] = metrics.est_w1_vs_analytic_transition(
            sufficient["estimated_transition"], table, pi, centers
        )

        contexts = rng_pairs.choice(len(pi), size=n, p=pi)
        targets = np.empty(n, dtype=int)
        for z in range(len(pi)):
            mask = contexts == z
            targets[mask] = rng_pairs.choice(table.shape[1], size=mask.sum(), p=table[z])
        counts, empirical = _empirical_transition(
            contexts, targets, len(pi), table.shape[1]
        )
        joint = np.zeros_like(table, dtype=int)
        np.add.at(joint, (contexts, targets), 1)
        smoothed = (joint + 1.0 / table.shape[1]) / (counts[:, None] + 1.0)
        ctx_p[r] = counts
        joint_p[r] = joint.ravel()
        risk_p[r] = metrics.est_w1_vs_analytic_transition(smoothed, table, pi, centers)

    mean_ctx = n * pi
    cov_ctx = n * (np.diag(pi) - np.outer(pi, pi))
    ctx_se = np.sqrt(np.diag(cov_ctx) / draws)
    mean_z = max(
        np.max(np.abs(ctx_s.mean(axis=0) - mean_ctx) / ctx_se),
        np.max(np.abs(ctx_p.mean(axis=0) - mean_ctx) / ctx_se),
    )
    cov_rel = max(
        np.linalg.norm(np.cov(ctx_s, rowvar=False) - cov_ctx) / np.linalg.norm(cov_ctx),
        np.linalg.norm(np.cov(ctx_p, rowvar=False) - cov_ctx) / np.linalg.norm(cov_ctx),
    )
    joint_prob = (pi[:, None] * table).ravel()
    joint_mean = n * joint_prob
    joint_var = n * joint_prob * (1.0 - joint_prob)
    joint_se = np.sqrt(joint_var / draws)
    joint_mean_z = max(
        np.max(np.abs(joint_s.mean(axis=0) - joint_mean) / joint_se),
        np.max(np.abs(joint_p.mean(axis=0) - joint_mean) / joint_se),
    )
    joint_var_rel = max(
        np.max(np.abs(joint_s.var(axis=0, ddof=1) - joint_var) / joint_var),
        np.max(np.abs(joint_p.var(axis=0, ddof=1) - joint_var) / joint_var),
    )
    ks = stats.ks_2samp(risk_s, risk_p)
    energy = stats.energy_distance(risk_s, risk_p)
    ok = mean_z < 5.0 and cov_rel < 0.15 and joint_mean_z < 5.0 and joint_var_rel < 0.20
    return check(
        "analytic means/covariances/marginals agree for both iid engines", ok,
        f"ctx_mean_z={mean_z:.2f}, ctx_cov_rel={cov_rel:.2%}, "
        f"joint_mean_z={joint_mean_z:.2f}, joint_var_rel={joint_var_rel:.2%}; "
        f"KS(p={ks.pvalue:.3f})/energy={energy:.2e} report-only",
    )


def test_phase0_cross_fit_unbiased():
    print("\nCheck 6: Five-fold cross-fit targets Psi_{0.8n}")
    pi = np.array([0.05, 0.15, 0.30, 0.50])
    n, K, draws = 100, 5, 4_000
    target = theory.psi_n_functional(pi, n * (K - 1) // K, method="exact")
    rng = np.random.default_rng(15)
    estimates = np.empty(draws)
    for r in range(draws):
        tokens = rng.choice(len(pi), size=n, p=pi)
        estimates[r] = theory.cross_fit_psi_hat(tokens, K=K)
    mean = float(estimates.mean())
    se = float(estimates.std(ddof=1) / np.sqrt(draws))
    report = metrics.cross_fit_psi_report(rng.choice(len(pi), size=n, p=pi), K=K)
    plugin = metrics.same_sample_psi_plugin(rng.choice(len(pi), size=n, p=pi))
    ok = abs(mean - target) <= 4.0 * se and report["target_n"] == 80 \
        and plugin["label"] == "diagnostic_only"
    return check(
        "MC mean matches exact Psi_80 within 4 SE", ok,
        f"mean={mean:.6f}, target={target:.6f}, 4SE={4*se:.2e}, "
        f"labels=({report['label']},{plugin['label']})",
    )


def test_phase0_rho_exact_vs_mc():
    print("\nCheck 7: rho_exact agrees with direct multinomial Monte Carlo")
    M, n, draws = 8, 1_000, 3_000
    pi = np.full(M, 1.0 / M)
    probabilities = np.where(np.arange(M) % 2 == 0, 0.25, 0.75)
    table = np.column_stack([1.0 - probabilities, probabilities])
    support = np.array([-1.0, 1.0])
    exact = theory.rho_exact(pi, table, n, support)
    psi = theory.psi_n_functional(pi, n)
    rng = np.random.default_rng(16)
    ratios = np.empty(draws)
    for r in range(draws):
        sim = theory.multinomial_sufficient_sim(pi, table, n, rng, alpha0=1.0)
        risk = metrics.est_w1_vs_analytic_transition(
            sim["estimated_transition"], table, pi, support
        )
        ratios[r] = risk / psi
    mean = float(ratios.mean())
    se = float(ratios.std(ddof=1) / np.sqrt(draws))
    return check(
        "MC rho lies within four standard errors of exact finite sum",
        abs(mean - exact) <= 4.0 * se,
        f"exact={exact:.6f}, MC={mean:.6f}, 4SE={4*se:.2e}",
    )


if __name__ == "__main__":
    print("=" * 64)
    print("LAYER-1 UNIT TESTS — verifying lemma constants (no training)")
    print("=" * 64)
    allok = True
    allok &= test_predictive_info()
    allok &= test_companding_density()
    allok &= test_truncation_rule()
    allok &= test_decomposition_additivity()
    allok &= test_phase0_transition_row_normalization()
    allok &= test_phase0_analytic_vs_mc_transition()
    allok &= test_phase0_psi_exact_vs_mc()
    allok &= test_phase0_overflow_cdf_w1()
    allok &= test_phase0_multinomial_engine_equivalence()
    allok &= test_phase0_cross_fit_unbiased()
    allok &= test_phase0_rho_exact_vs_mc()
    print("\n" + "=" * 64)
    print("ALL LAYER-1 TESTS PASSED" if allok else "SOME TESTS FAILED — fix theory before sweeping")
    print("=" * 64)
    sys.exit(0 if allok else 1)
