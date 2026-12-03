"""
Config-driven sweep runner.

A sweep config is a base spec plus a `grid` of lists; the runner takes the
Cartesian product over the gridded fields ONLY (everything else fixed) and runs
run_single on each point. Crucially you should sweep ONE axis at a time per
prediction (see configs/) so the grid stays small — do NOT take a full product
over all five axes.

Outputs a tidy pandas DataFrame and provides the per-prediction analyses:
  - analyze_vocab_scaling  (vocabulary scaling law and utilization): B*(n) and fitted exponent
  - analyze_truncation     (truncation rule):  empirical R* vs P(|X|>R*)=1/B
  - analyze_companding     (companding):  companding/uniform W1 ratio vs tail
"""
from __future__ import annotations
import itertools
import copy
import numpy as np
import pandas as pd

from .runner import run_single
from . import theory


# --------------------------------------------------------------------------- #
def _expand_grid(base: dict, grid: dict):
    """grid: {dotted.key: [values]}. Yields concrete specs."""
    keys = list(grid.keys())
    for combo in itertools.product(*[grid[k] for k in keys]):
        spec = copy.deepcopy(base)
        for k, v in zip(keys, combo):
            d = spec
            parts = k.split(".")
            for p in parts[:-1]:
                d = d.setdefault(p, {})
            d[parts[-1]] = v
        yield spec


def run_sweep(config: dict, seeds=(0, 1, 2), progress=True):
    base = config["base"]
    grid = config.get("grid", {})
    rows = []
    specs = list(_expand_grid(base, grid))
    total = len(specs) * len(seeds)
    done = 0
    for spec in specs:
        for seed in seeds:
            s = copy.deepcopy(spec)
            s["seed"] = seed
            try:
                rows.append(run_single(s))
            except Exception as e:
                rows.append({**_flatten(s), "error": str(e)})
            done += 1
            if progress and done % max(1, total // 20) == 0:
                print(f"  sweep {done}/{total}")
    return pd.DataFrame(rows)


def _flatten(spec):
    return {
        "process": spec.get("process", {}).get("kind"),
        "tokenizer": spec.get("tokenizer", {}).get("kind"),
        "n": spec.get("n"), "seed": spec.get("seed"),
    }


# --------------------------------------------------------------------------- #
#  Per-prediction analyses
# --------------------------------------------------------------------------- #
def analyze_vocab_scaling(df, metric="w1", group_extra=None):
    """Vocabulary scaling law: for each n (and optional extra grouping like k), find B* = argmin
    metric, then regress log B* on log n. Returns a summary dict + the B*(n) table."""
    group_extra = group_extra or []
    agg = (df.groupby(["n", "B"] + group_extra)[metric]
             .mean().reset_index())
    results = {}
    tables = {}
    for key, sub in agg.groupby(group_extra) if group_extra else [((), agg)]:
        bstars, ns = [], []
        for n, s2 in sub.groupby("n"):
            row = s2.loc[s2[metric].idxmin()]
            ns.append(n); bstars.append(row["B"])
        slope, inter, r2 = theory.fit_scaling_exponent(ns, bstars)
        results[key] = dict(slope=slope, intercept=inter, r2=r2,
                            ns=ns, Bstars=bstars)
        tables[key] = pd.DataFrame({"n": ns, "B_star": bstars})
    return results, tables


def analyze_utilization_signflip(df, metric="w1"):
    """Utilization sign-flip: correlation between utilization and error should be +below B*,
    -above B*. Return correlation in each regime per n."""
    out = []
    for n, sub in df.groupby("n"):
        sub = sub.groupby("B")[["util", metric]].mean().reset_index()
        Bstar = sub.loc[sub[metric].idxmin(), "B"]
        below = sub[sub.B <= Bstar]
        above = sub[sub.B >= Bstar]
        r_below = theory.utilization_error_correlation(below["util"], below[metric])
        r_above = theory.utilization_error_correlation(above["util"], above[metric])
        out.append(dict(n=n, B_star=Bstar, corr_below=r_below, corr_above=r_above))
    return pd.DataFrame(out)


def analyze_bracket(df_model, df_count):
    """Summarize the neural/count sandwich bracket by matched sweep point.

    Rows are joined by the stable experimental coordinates fixed before the runs.  Missing optional coordinates (R, df) are ignored when absent.
    """
    keys = ["process", "tokenizer", "B", "n", "R", "df", "seed"]
    keys = [k for k in keys if k in df_model.columns and k in df_count.columns]
    model_cols = keys + ["w1", "minimax_lower"]
    count_cols = keys + ["w1"]
    missing_model = [c for c in model_cols if c not in df_model.columns]
    missing_count = [c for c in count_cols if c not in df_count.columns]
    if missing_model or missing_count:
        raise KeyError(f"missing columns: model={missing_model}, count={missing_count}")

    joined = pd.merge(
        df_model[model_cols],
        df_count[count_cols],
        on=keys,
        suffixes=("_model", "_count"),
    )
    if "w1_model" not in joined.columns:
        joined = joined.rename(columns={"w1": "w1_model"})
    joined = joined.rename(columns={"minimax_lower": "minimax_lower_model"})
    joined["bracket_ok"] = (
        (joined["w1_model"] >= 0.95 * joined["minimax_lower_model"]) &
        (joined["w1_model"] <= 1.10 * joined["w1_count"])
    )
    joined["model_over_count"] = joined["w1_model"] / joined["w1_count"]
    summary = {
        "n_joined": int(len(joined)),
        "bracket_fraction": float(joined["bracket_ok"].mean()) if len(joined) else np.nan,
        "median_model_over_count": (
            float(joined["model_over_count"].median()) if len(joined) else np.nan
        ),
    }
    return summary, joined


def analyze_truncation(df, sigma=1.0, metric="crps"):
    """Truncation rule: for each B, empirical R* = argmin metric over R; compare to the
    theory rule R*_theory with tail 1/B."""
    out = []
    for B, sub in df.groupby("B"):
        sub = sub.groupby("R")[metric].mean().reset_index()
        Rstar_emp = sub.loc[sub[metric].idxmin(), "R"]
        Rstar_th = theory.optimal_truncation_gaussian(int(B), sigma)
        out.append(dict(B=B, R_star_empirical=Rstar_emp, R_star_theory=Rstar_th))
    return pd.DataFrame(out)


def analyze_alpha_scaling(df, metric="w1"):
    """
    Estimation-aware companding: for each n, empirical alpha* = argmin metric
    over the swept alpha grid. Prediction: alpha*(n) increases monotonically in n
    toward the finite-B quantization optimum alpha_q. Returns the alpha*(n) table.
    """
    col = "tok_alpha"
    if col not in df.columns:
        raise KeyError("expected swept tokenizer alpha in column 'tok_alpha' — "
                       "use tokenizer kind power_companding and grid tokenizer.alpha")
    out = []
    for n, sub in df.groupby("n"):
        g = sub.groupby(col)[metric].mean().reset_index()
        astar = g.loc[g[metric].idxmin(), col]
        out.append(dict(n=n, alpha_star=float(astar),
                        best_metric=float(g[metric].min())))
    tab = pd.DataFrame(out).sort_values("n").reset_index(drop=True)
    # monotonicity check
    mono = bool(np.all(np.diff(tab["alpha_star"].values) >= -1e-9))
    return tab, mono


def estimation_aware_reference(process_spec, R, B, k, ns, metric="w1",
                               n_draws=400, n_grid=2000, seed=0):
    """
    Compute the THEORY reference for estimation-aware companding independently of the sweep: the risk-model
    alpha*(n) and the finite-B quantization optimum alpha_q, for direct overlay on
    the empirical alpha*(n) from analyze_alpha_scaling.
    """
    from .processes import build_process
    proc = build_process(process_spec)
    # use a representative scale (meanabs of a sample) to define scaled pdf/cdf
    rng = np.random.default_rng(seed)
    x = proc.sample(50000, rng)
    scale = np.mean(np.abs(x)) + 1e-8
    f_s = lambda u: scale * np.asarray(proc.stationary_pdf(scale * np.atleast_1d(u)), float)
    F_s = lambda u: np.asarray(proc.stationary_cdf(scale * np.atleast_1d(u)), float)
    alpha_q = theory.quantization_optimal_alpha(f_s, F_s, R, B, n_grid=n_grid)
    rows = []
    for n in ns:
        astar, _ = theory.optimal_alpha(f_s, F_s, R, B, n, k,
                                        n_draws=n_draws, n_grid=n_grid,
                                        rng=np.random.default_rng(seed))
        rows.append(dict(n=n, alpha_star_model=astar))
    return pd.DataFrame(rows), alpha_q
