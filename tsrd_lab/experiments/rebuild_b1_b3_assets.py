#!/usr/bin/env python3
"""Rebuild descriptive b1/b2/b3 paper assets from raw result CSVs only.

Inputs are the primary raw CSVs of the b1-b3 runs (no intermediate
summary CSV is read).  Every headline number is recomputed here and checked
against independently verified acceptance values via the semantic asserts in
validate_*().
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = "results"

INPUTS = {
    "b1a_occupancy": f"{BASE}/b1/b1a_occupancy_raw.csv",
    "b1a_dimensions": f"{BASE}/b1/b1a_dimension_per_curve.csv",
    "b1b_bound": f"{BASE}/b1/b1b_bound_raw.csv",
    "b1b_risk": f"{BASE}/b1/b1b_risk_raw.csv",
    "b1b_oracles": f"{BASE}/b1/b1b_population_oracles.csv",
    "b2_decisions": f"{BASE}/b2/b2_decisions_raw.csv",
    "b2_synthetic": f"{BASE}/b2/b2_synthetic_raw.csv",
    "b3_runs": f"{BASE}/b3/b3_runs_raw.csv",
    "b3_audit": f"{BASE}/b3/b3_w1_robustness_raw.csv",
}

BOOT_SEED = 20260717
BOOT_REPS = 10_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------- B1a
def b1a_dimension_summary(dim: pd.DataFrame) -> pd.DataFrame:
    d = dim[dim.range_mode == "fixed"]
    rows = []
    for (arm, process, k), g in d.groupby(["arm", "process", "k"]):
        rows.append(
            {
                "arm": arm,
                "process": process,
                "k": int(k),
                "n_curves": int(len(g)),
                "d_med": float(g.d_hat.median()),
                "d_lo": float(g.d_hat.quantile(0.025)),
                "d_hi": float(g.d_hat.quantile(0.975)),
            }
        )
    return pd.DataFrame(rows)


def validate_b1a(dims: pd.DataFrame) -> None:
    wn = dims[dims.arm == "white_noise"].set_index("k")
    for k in (2, 3, 5):
        if abs(wn.loc[k, "d_med"] - k) / k > 0.03:
            raise RuntimeError(f"white-noise analytic dimension drifted at k={k}")
    sine = dims[dims.arm == "sine_manifold"]
    if not ((sine.d_med > 1.0) & (sine.d_med < 1.10)).all():
        raise RuntimeError("sine-manifold dimension outside (1.0, 1.10)")
    near = dims[dims.arm == "near_manifold_ar1"].set_index("process")
    d98 = near.loc["ar1_phi_0.98", "d_med"]
    d995 = near.loc["ar1_phi_0.995", "d_med"]
    if not (1.0 < d995 < d98 < 2.0):
        raise RuntimeError("near-manifold dimensions not strictly between 1 and 2")


# ---------------------------------------------------------------- B1b
def b1b_regret_table(
    bound: pd.DataFrame, risk: pd.DataFrame, oracles: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    riskd = risk[risk.is_discrimination]
    risk_cells = set(map(tuple, riskd[["process", "n"]].drop_duplicates().to_numpy()))
    disc = bound[bound.n_role == "risk_discrimination"].sort_values("B")
    # The bound table also carries bound-only curves (e.g. phi=0.995) without
    # matching risk runs; keep only (process, n) cells that have risk data.
    disc = disc[[tuple(t) in risk_cells for t in disc[["process", "n"]].to_numpy()]]
    # g_n is the full bound objective (distortion + estimation term); the
    # envelope_value column is only the estimation-term component.
    idx = disc.groupby(["process", "n", "envelope", "seed"])["g_n"].idxmin()
    sel = disc.loc[idx, ["process", "n", "envelope", "seed", "B", "selected_B"]].copy()
    if not (sel.B == sel.selected_B).all():
        raise RuntimeError("recomputed bound argmin disagrees with stored selected_B")

    risk_l = riskd.set_index(["process", "n", "seed", "B"])["est_W1"]
    orc = oracles.set_index(["process", "n"])["population_oracle_B"]

    def _regret(row) -> float:
        r_sel = risk_l[(row.process, row.n, row.seed, row.B)]
        r_orc = risk_l[(row.process, row.n, row.seed, int(orc[(row.process, row.n)]))]
        return float(r_sel / r_orc - 1.0)

    sel["regret_pct"] = sel.apply(_regret, axis=1) * 100.0
    med = (
        sel.groupby(["process", "n", "envelope"])["regret_pct"]
        .agg(["median", "count"])
        .reset_index()
    )

    rng = np.random.default_rng(BOOT_SEED)
    ci_rows = []
    for (process, n), g in sel.groupby(["process", "n"]):
        wide = g.pivot(index="seed", columns="envelope", values="regret_pct")
        diff = (wide["K_envelope"] - wide["naive_dimension"]).to_numpy()
        boots = np.median(
            diff[rng.integers(0, len(diff), size=(BOOT_REPS, len(diff)))], axis=1
        )
        ci_rows.append(
            {
                "process": process,
                "n": int(n),
                "k_minus_naive_median": float(np.median(diff)),
                "ci_lo": float(np.percentile(boots, 2.5)),
                "ci_hi": float(np.percentile(boots, 97.5)),
            }
        )
    stats = {
        "seed_counts": sorted(med["count"].unique().tolist()),
        "processes": sorted(med.process.unique().tolist()),
    }
    return med, pd.DataFrame(ci_rows), stats


def validate_b1b(med: pd.DataFrame, ci: pd.DataFrame) -> None:
    if sorted(med["count"].unique()) != [30]:
        raise RuntimeError("B1b discrimination cells do not all have 30 seeds")
    p98 = med[med.process.str.contains("0.98")]
    for env in ("K_envelope", "exact_binomial_plugin"):
        vals = p98[p98.envelope == env]["median"]
        if not (vals.abs() < 1e-12).all():
            raise RuntimeError(f"{env} median regret nonzero on phi=0.98")
    naive = p98[p98.envelope == "naive_dimension"]["median"]
    if not (naive > 25.0).all():
        raise RuntimeError("naive-dimension median regret unexpectedly small")
    ar2 = med[~med.process.str.contains("0.98")]
    spread = ar2.pivot(index="n", columns="envelope", values="median")
    if not (spread.max(axis=1) - spread.min(axis=1) < 1e-9).all():
        raise RuntimeError("AR(2) control arms are not identical")
    ci98 = ci[ci.process.str.contains("0.98")]
    if not (ci98.ci_hi < 0).all():
        raise RuntimeError("K-minus-naive bootstrap CI not strictly negative on phi=0.98")


# ---------------------------------------------------------------- B2
B2_ARMS = ["TokenScore", "CV3", "inner_holdout20", "fixed_32", "fixed_64", "fixed_256"]


def b2_stats(dec: pd.DataFrame, synth: pd.DataFrame) -> dict:
    if len(dec) != 749:
        raise RuntimeError("b2 decisions row count drifted")
    out: dict = {"pooled": {}, "per_dataset_median": {}, "selection": {}, "workload": {}}
    for arm in B2_ARMS:
        g = dec[dec.arm == arm]
        r = g.relative_CRPS_regret * 100.0
        out["pooled"][arm] = {
            "median": float(r.median()),
            "mean": float(r.mean()),
            "p90": float(r.quantile(0.90)),
            "p95": float(r.quantile(0.95)),
            "oracle_rate": float(100.0 * g.exact_oracle_selection.mean()),
        }
        out["workload"][arm] = {
            "tokenizer_fits": int(g.tokenizer_fit_count.sum()),
            "count_fits": int(g.count_fit_count.sum()),
            "validation_predictions": int(g.validation_prediction_count.sum()),
        }
    for arm in ("TokenScore", "CV3"):
        g = dec[dec.arm == arm]
        out["per_dataset_median"][arm] = {
            ds: float(sub.relative_CRPS_regret.median() * 100.0)
            for ds, sub in g.groupby("dataset")
        }
        out["selection"][arm] = {
            int(b): int(c) for b, c in g.selected_B.value_counts().items()
        }

    wide = dec[dec.arm.isin(["TokenScore", "CV3"])].pivot_table(
        index=["dataset", "series"], columns="arm", values="relative_CRPS_regret"
    )
    diff = (wide["TokenScore"] - wide["CV3"]) * 100.0
    out["paired"] = {"median": float(diff.median()), "mean": float(diff.mean()), "n": int(len(diff))}

    datasets = wide.index.get_level_values(0).unique().tolist()
    per_ds = {ds: diff.loc[ds].to_numpy() for ds in datasets}
    rng = np.random.default_rng(BOOT_SEED)
    boots = np.empty(BOOT_REPS)
    for i in range(BOOT_REPS):
        chosen = rng.choice(len(datasets), size=len(datasets), replace=True)
        boots[i] = np.median(np.concatenate([per_ds[datasets[j]] for j in chosen]))
    out["paired"]["cluster_ci"] = [
        float(np.percentile(boots, 2.5)),
        float(np.percentile(boots, 97.5)),
    ]

    syn = synth[synth.arm.isin(["TokenScore", "CV3"])]
    out["synthetic_median"] = {
        f"{p}_n{n}_{arm}": float(g.relative_est_W1_regret.median() * 100.0)
        for (p, n, arm), g in syn.groupby(["process", "n", "arm"])
    }
    return out


def validate_b2(stats: dict) -> None:
    ts, cv = stats["pooled"]["TokenScore"], stats["pooled"]["CV3"]
    if not (3.0 < ts["median"] < 3.6):
        raise RuntimeError("TokenScore pooled median regret drifted")
    if cv["median"] != 0.0:
        raise RuntimeError("CV3 pooled median regret drifted from 0")
    if not (45.0 < stats["pooled"]["fixed_256"]["median"] < 52.0):
        raise RuntimeError("fixed_256 pooled median regret drifted")
    paired = stats["paired"]
    if paired["n"] != 107 or paired["median"] != 0.0:
        raise RuntimeError("paired TokenScore-CV3 summary drifted")
    lo, hi = paired["cluster_ci"]
    if not (lo <= 0.01 and 4.0 < hi < 5.5):
        raise RuntimeError("cluster bootstrap CI outside verified range")
    if stats["workload"]["TokenScore"]["validation_predictions"] != 0:
        raise RuntimeError("TokenScore workload accounting drifted")


# ---------------------------------------------------------------- B3
B3_METRICS = ["D_q", "est_W1", "raw_CRPS"]


def b3_best_arm_counts(runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    g = runs[runs.binner != "oracle_sqrt_f"]
    cell_means = g.groupby(["nu", "n", "B", "binner"])[B3_METRICS].mean().reset_index()
    counts = {m: {} for m in B3_METRICS}
    n_cells = 0
    for (_, _, _), cell in cell_means.groupby(["nu", "n", "B"]):
        n_cells += 1
        for m in B3_METRICS:
            best = cell.loc[cell[m].idxmin(), "binner"]
            counts[m][best] = counts[m].get(best, 0) + 1
    table = pd.DataFrame(counts).fillna(0).astype(int)
    return table, {"n_cells": n_cells}


def validate_b3(table: pd.DataFrame, meta: dict, audit: pd.DataFrame) -> None:
    if meta["n_cells"] != 36:
        raise RuntimeError("B3 cell count drifted from 36")
    if table.loc["kde_sqrt_f", "D_q"] != 36:
        raise RuntimeError("B3 D_q best-arm count drifted")
    if audit.passed.any():
        raise RuntimeError("B3 W1 audit unexpectedly passed")
    lo, hi = audit.relative_delta.min(), audit.relative_delta.max()
    if not (0.005 < lo <= hi < 0.010):
        raise RuntimeError("B3 W1 audit deltas outside disclosed range")


# ---------------------------------------------------------------- figure
def make_figure(
    occ: pd.DataFrame, dims: pd.DataFrame, med: pd.DataFrame, out_pdf: Path
) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "legend.fontsize": 5.8,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.0,
            "lines.markersize": 2.6,
            "pdf.fonttype": 42,
        }
    )
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.3, 4.4), constrained_layout=True)

    f = occ[(occ.range_mode == "fixed") & (occ.B <= 128)]
    dmed = dims.set_index(["arm", "process", "k"])["d_med"]

    for k, ls in ((2, ":"), (3, "-."), (5, "--")):
        g = f[(f.arm == "white_noise") & (f.k == k)].sort_values("B")
        ax1.plot(g.B, g.K_half, color="0.45", ls=ls, marker="")
        ax1.annotate(
            f"$k{{=}}{k}$",
            (g.B.iloc[-1], g.K_half.iloc[-1]),
            textcoords="offset points",
            xytext=(3, -2),
            fontsize=5.8,
            color="0.35",
        )
    blues = {2: "#9ecae1", 3: "#4292c6", 5: "#08519c"}
    for k, marker in ((2, "o"), (3, "s"), (5, "^")):
        g = (
            f[(f.arm == "sine_manifold") & (f.k == k)]
            .groupby("B")["K_half"]
            .median()
            .reset_index()
        )
        d = dmed[("sine_manifold", f"sine_k{k}", k)]
        ax1.plot(
            g.B, g.K_half, color=blues[k], marker=marker, ls="-",
            label=f"sine, $k{{=}}{k}$ ($\\hat d{{=}}{d:.2f}$)",
        )
    near_colors = {"ar1_phi_0.98": "#d62728", "ar1_phi_0.995": "#ff7f0e"}
    near_labels = {"ar1_phi_0.98": "0.98", "ar1_phi_0.995": "0.995"}
    for process, color in near_colors.items():
        g = (
            f[(f.arm == "near_manifold_ar1") & (f.process == process)]
            .groupby("B")["K_half"]
            .median()
            .reset_index()
        )
        d = dmed[("near_manifold_ar1", process, 2)]
        ax1.plot(
            g.B, g.K_half, color=color, marker="D", ls="-",
            label=f"AR(1), $\\varphi{{=}}{near_labels[process]}$ ($\\hat d{{=}}{d:.2f}$)",
        )
    ax1.plot([], [], color="0.45", ls="--", label="white noise (analytic)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("input bins per lag $B$")
    ax1.set_ylabel("$K_{1/2}$")
    ax1.set_title("(a) occupancy geometry follows effective dimension", fontsize=7)
    ax1.legend(loc="upper left", frameon=False, handlelength=1.6)

    env_style = [
        ("K_envelope", "$K_{1/2}$ envelope", "#1f77b4"),
        ("exact_binomial_plugin", "exact binomial", "#2ca02c"),
        ("naive_dimension", "naive $B^{k}$", "0.55"),
    ]
    p98 = sorted(p for p in med.process.unique() if "0.98" in p)[0]
    par2 = sorted(p for p in med.process.unique() if "0.98" not in p)[0]
    groups = [(p98, n) for n in (8000, 32000, 128000)] + [
        (par2, n) for n in (8000, 32000, 128000)
    ]
    x = np.array([0, 1, 2, 3.6, 4.6, 5.6])
    width = 0.26
    lookup = med.set_index(["process", "n", "envelope"])["median"]
    for j, (env, label, color) in enumerate(env_style):
        vals = [lookup[(p, n, env)] for p, n in groups]
        bars = ax2.bar(x + (j - 1) * width, vals, width, label=label, color=color)
        for rect, v in zip(bars, vals):
            ax2.annotate(
                f"{v:.0f}" if v >= 0.5 else "0",
                (rect.get_x() + rect.get_width() / 2, v),
                textcoords="offset points",
                xytext=(0, 1),
                ha="center",
                fontsize=5.0,
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(["8k", "32k", "128k", "8k", "32k", "128k"])
    ax2.set_ylabel("median selection regret (%)")
    ax2.set_xlabel("sample size $n$")
    ax2.text(1.0, -0.32, "AR(1) $\\varphi{=}0.98$", transform=ax2.get_xaxis_transform(),
             ha="center", fontsize=6.2)
    ax2.text(4.6, -0.32, "AR(2) control", transform=ax2.get_xaxis_transform(),
             ha="center", fontsize=6.2)
    ax2.set_title("(b) selecting $B$ by envelope vs. naive count", fontsize=7)
    ax2.set_ylim(0, 88)
    ax2.legend(loc="upper left", frameon=False)

    fig.savefig(out_pdf, metadata={"CreationDate": None})
    plt.close(fig)


# ---------------------------------------------------------------- tables
def fmt_pct(v: float, nd: int = 2) -> str:
    return f"{v:.{nd}f}"


def table_b1(dims: pd.DataFrame) -> str:
    order = [
        ("white_noise", "white_noise", 2, "White noise (analytic)"),
        ("white_noise", "white_noise", 3, "White noise (analytic)"),
        ("white_noise", "white_noise", 5, "White noise (analytic)"),
        ("sine_manifold", "sine_k2", 2, "Sine manifold"),
        ("sine_manifold", "sine_k3", 3, "Sine manifold"),
        ("sine_manifold", "sine_k5", 5, "Sine manifold"),
        ("near_manifold_ar1", "ar1_phi_0.98", 2, "AR(1), $\\varphi=0.98$"),
        ("near_manifold_ar1", "ar1_phi_0.995", 2, "AR(1), $\\varphi=0.995$"),
    ]
    idx = dims.set_index(["arm", "process", "k"])
    lines = []
    for arm, process, k, label in order:
        row = idx.loc[(arm, process, k)]
        if row.n_curves > 1:
            rng = f"$[{row.d_lo:.3f},\\,{row.d_hi:.3f}]$"
        else:
            rng = "---"
        lines.append(f"{label} & {k} & {row.d_med:.3f} & {rng} \\\\")
    body = "\n".join(lines)
    return f"""% Generated by tsrd_lab/experiments/rebuild_b1_b3_assets.py
\\begin{{table}}[!htbp]
\\centering
\\caption{{Occupancy geometry (descriptive): occupancy dimension $\\hat d$ fitted from local
$\\log K_{{1/2}}$--$\\log B$ slopes on a fixed range.  Median and central 95\\%
range over 30 sampled trajectories per process ($n{{=}}10^6$ pairs); white
noise uses the analytic product-measure occupancy.}}
\\label{{tab:blayer-b1}}
\\small
\\begin{{tabular}}{{@{{}}lccl@{{}}}}
\\toprule
Process & $k$ & $\\hat d$ & 95\\% range \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def table_b2(stats: dict) -> str:
    label_map = {
        "TokenScore": "Calibrated selector ($\\hat c=0.1$, fixed)",
        "CV3": "3-fold expanding-window CV",
        "inner_holdout20": "20\\% inner holdout",
        "fixed_32": "fixed $B{=}32$",
        "fixed_64": "fixed $B{=}64$",
        "fixed_256": "fixed $B{=}256$",
    }
    lines = []
    for arm in B2_ARMS:
        p = stats["pooled"][arm]
        lines.append(
            f"{label_map[arm]} & {fmt_pct(p['median'])} & {fmt_pct(p['mean'])} & "
            f"{fmt_pct(p['p90'])} & {fmt_pct(p['p95'])} & {fmt_pct(p['oracle_rate'], 1)} \\\\"
        )
    body = "\n".join(lines)
    ci = stats["paired"]["cluster_ci"]
    pd_ts = stats["per_dataset_median"]["TokenScore"]
    pd_cv = stats["per_dataset_median"]["CV3"]
    return f"""% Generated by tsrd_lab/experiments/rebuild_b1_b3_assets.py
\\begin{{table}}[!htbp]
\\centering
\\caption{{Selector regret (descriptive): relative CRPS regret (\\%) against the per-series
oracle vocabulary over 107 real series (ETTh1 7, Electricity 50, Traffic 50;
candidate $B\\in\\{{8,16,\\dots,1024\\}}$, count estimator, $k{{=}}1$).  The
selector-regret reading is unchanged.}}
\\label{{tab:blayer-b2}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{3.5pt}}
\\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\\toprule
Selector & Median & Mean & P90 & P95 & Oracle \\% \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\vspace{{2pt}}
\\parbox{{0.97\\columnwidth}}{{\\footnotesize Paired selector$-$CV
difference: median {stats['paired']['median']:.2f}\\,pp, mean
$+{stats['paired']['mean']:.2f}$\\,pp ($n{{=}}107$); exploratory
dataset-cluster bootstrap 95\\% CI $[{ci[0]:.2f}, {ci[1]:.2f}]$\\,pp (3
clusters).  Per-dataset medians (selector/CV): ETTh1
{pd_ts['ETTh1']:.2f}/{pd_cv['ETTh1']:.2f}, Electricity
{pd_ts['Electricity']:.2f}/{pd_cv['Electricity']:.2f}, Traffic
{pd_ts['Traffic']:.2f}/{pd_cv['Traffic']:.2f}.}}
\\end{{table}}
"""


def table_b3(table: pd.DataFrame, audit: pd.DataFrame) -> str:
    label_map = {
        "uniform": "uniform",
        "quantile": "quantile",
        "kde_sqrt_f": "$\\sqrt{f}$-companding (KDE)",
    }
    lines = []
    for binner in ("uniform", "quantile", "kde_sqrt_f"):
        row = table.loc[binner] if binner in table.index else None
        vals = [int(row[m]) if row is not None else 0 for m in B3_METRICS]
        lines.append(f"{label_map[binner]} & {vals[0]} & {vals[1]} & {vals[2]} \\\\")
    body = "\n".join(lines)
    lo = 100 * audit.relative_delta.min()
    hi = 100 * audit.relative_delta.max()
    return f"""% Generated by tsrd_lab/experiments/rebuild_b1_b3_assets.py
\\begin{{table}}[!htbp]
\\centering
\\caption{{Heavy-tail designs (descriptive): number of the 36 heavy-tail cells
(Student-$t$ AR(1); $\\nu\\in\\{{3,5,10\\}}$, $n$ up to $128$k,
$B\\in\\{{32,\\dots,256\\}}$) in which each bin design attains the best
seed-averaged value of each metric.}}
\\label{{tab:blayer-b3}}
\\small
\\begin{{tabular}}{{@{{}}lccc@{{}}}}
\\toprule
Bin design & $D_q$ & est-$\\Wone$ & CRPS \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\vspace{{2pt}}
\\parbox{{0.97\\columnwidth}}{{\\footnotesize An integration-grid
audit of the est-$\\Wone$ pipeline failed its $0.1\\%$ reproducibility
threshold (observed {lo:.2f}--{hi:.2f}\\%), so est-$\\Wone$ differences below
$\\approx${hi:.1f}\\% are not interpreted.}}
\\end{{table}}
"""


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/b_experiments")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    frames = {name: pd.read_csv(ROOT / path) for name, path in INPUTS.items()}

    dims = b1a_dimension_summary(frames["b1a_dimensions"])
    validate_b1a(dims)
    med, ci, b1b_meta = b1b_regret_table(
        frames["b1b_bound"], frames["b1b_risk"], frames["b1b_oracles"]
    )
    validate_b1b(med, ci)
    b2 = b2_stats(frames["b2_decisions"], frames["b2_synthetic"])
    validate_b2(b2)
    b3_table_df, b3_meta = b3_best_arm_counts(frames["b3_runs"])
    validate_b3(b3_table_df, b3_meta, frames["b3_audit"])

    fig_path = output / "FIG_B1.pdf"
    make_figure(frames["b1a_occupancy"], dims, med, fig_path)

    generated = {
        "TABLE_B1.tex": table_b1(dims),
        "TABLE_B2.tex": table_b2(b2),
        "TABLE_B3.tex": table_b3(b3_table_df, frames["b3_audit"]),
    }
    for name, value in generated.items():
        (output / name).write_text(value, encoding="utf-8")

    stats = {
        "b1a_dimensions": dims.to_dict(orient="records"),
        "b1b_median_regret_pct": med.to_dict(orient="records"),
        "b1b_k_minus_naive_ci": ci.to_dict(orient="records"),
        "b1b_meta": b1b_meta,
        "b2": b2,
        "b3_best_arm_counts": {m: b3_table_df[m].to_dict() for m in B3_METRICS},
        "b3_audit_relative_delta_pct": [
            100 * float(frames["b3_audit"].relative_delta.min()),
            100 * float(frames["b3_audit"].relative_delta.max()),
        ],
    }
    (output / "blayer_stats.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    manifest = {
        "schema_version": 1,
        "generator": str(Path(__file__).resolve().relative_to(ROOT)),
        "inputs": {
            name: {"path": path, "sha256": sha256(ROOT / path)}
            for name, path in INPUTS.items()
        },
        "outputs": {
            name: {"sha256": sha256(output / name)}
            for name in [*generated, "FIG_B1.pdf", "blayer_stats.json"]
        },
        "semantic_checks": {
            "b1a_dimension_hierarchy": True,
            "b1b_envelope_zero_regret_phi098": True,
            "b1b_ar2_control_identical": True,
            "b2_749_decisions_paired_ci_not_separated": True,
            "b3_dq_kde_36_of_36_and_audit_failed": True,
        },
    }
    (output / "blayer_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "files": sorted(manifest["outputs"])}, indent=2))


if __name__ == "__main__":
    main()
