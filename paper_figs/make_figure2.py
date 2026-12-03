#!/usr/bin/env python3
"""FIG_B1 v3 (final paper version): same data and curves as v2, the two panels side by side
instead of stacked, to save column height.  Text shortened to fit the narrower panels.

Reads frozen b-experiments CSVs (read-only); writes ONLY the paper asset.
Derived from tsrd_lab/experiments/rebuild_b1_b3_assets.py::make_figure.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tsrd_lab" / "experiments"))
import rebuild_b1_b3_assets as R  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "paper_figs/out/figure2.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)

# Only the two B1a inputs and the regret summary are read.  The summary file holds the
# per-cell medians of the raw bound table (b1b_bound_raw.csv, also in this directory).
B1 = R.ROOT / R.BASE / "b1"
dims = R.b1a_dimension_summary(pd.read_csv(B1 / "b1a_dimension_per_curve.csv"))
occ = pd.read_csv(B1 / "b1a_occupancy_raw.csv")
med = pd.read_csv(B1 / "b1b_discrimination_regret_summary.csv")
med["median"] = 100.0 * med["median_relative_regret"]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 6.5,
        "axes.labelsize": 6.3,
        "axes.titlesize": 7,
        "legend.fontsize": 5.0,
        "xtick.labelsize": 5.4,
        "ytick.labelsize": 5.4,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 2.6,
        "pdf.fonttype": 42,
    }
)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.3, 1.95), constrained_layout=True)

f = occ[(occ.range_mode == "fixed") & (occ.B <= 128)]
dmed = dims.set_index(["arm", "process", "k"])["d_med"]

for k, ls in ((2, ":"), (3, "-."), (5, "--")):
    g = f[(f.arm == "white_noise") & (f.k == k)].sort_values("B")
    ax1.plot(g.B, g.K_half, color="0.5", ls=ls, marker="")
    dx, dy, va = (-2, -7, "top") if k == 5 else (-2, 3, "bottom")
    ax1.annotate(
        f"$k{{=}}{k}$",
        (g.B.iloc[-1], g.K_half.iloc[-1]),
        textcoords="offset points",
        xytext=(dx, dy),
        ha="right",
        va=va,
        fontsize=5.0,
        color="0.35",
    )
sine_colors = {2: "#74a9cf", 3: "#2b8cbe", 5: "#045a8d"}
for k, marker in ((2, "o"), (3, "s"), (5, "^")):
    g = (
        f[(f.arm == "sine_manifold") & (f.k == k)]
        .groupby("B")["K_half"]
        .median()
        .reset_index()
    )
    ax1.plot(g.B, g.K_half, color=sine_colors[k], marker=marker, ls="-")
near_colors = {"ar1_phi_0.98": "#D55E00", "ar1_phi_0.995": "#E69F00"}
for process, color in near_colors.items():
    g = (
        f[(f.arm == "near_manifold_ar1") & (f.process == process)]
        .groupby("B")["K_half"]
        .median()
        .reset_index()
    )
    ax1.plot(g.B, g.K_half, color=color, marker="D", ls="-")
ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_ylim(6, 3e13)
ax1.set_xlabel("input bins per lag $B$", labelpad=1)
ax1.set_ylabel("$K_{1/2}$")
ax1.set_title("(a) slope of $K_{1/2}(B)$ = dimension $d$", fontsize=6.3, pad=3)
d_sine = [dmed[("sine_manifold", f"sine_k{k}", k)] for k in (2, 3, 5)]
d_ar = [dmed[("near_manifold_ar1", p, 2)] for p in ("ar1_phi_0.98", "ar1_phi_0.995")]
group_lines = [
    (
        f"sine manifold: $\\hat d={min(d_sine):.2f}$–${max(d_sine):.2f}$",
        "#2b8cbe",
    ),
    (
        f"near-unit-root AR(1): ${min(d_ar):.2f}$–${max(d_ar):.2f}$",
        "#D55E00",
    ),
    ("white noise: slope $=k$", "0.4"),
]
for i, (txt, c) in enumerate(group_lines):
    ax1.text(
        0.04, 0.975 - 0.085 * i, txt,
        transform=ax1.transAxes, ha="left", va="top",
        fontsize=5.0, color=c,
    )
env_style = [
    ("K_envelope", "$K_{1/2}$", "#0072B2"),
    ("exact_binomial_plugin", "binomial", "#009E73"),
    ("naive_dimension", "naive $B^{k}$", "0.62"),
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
    for (p_, n_), rect, v in zip(groups, bars, vals):
        # where the three selectors coincide (AR(2) control) label the group once
        tie = len({round(lookup[(p_, n_, e)], 6) for e, _, _ in env_style}) == 1
        if tie and j != 1:
            continue
        ax2.annotate(
            f"{v:.0f}" if v >= 0.5 else "0",
            (rect.get_x() + rect.get_width() / 2, v),
            textcoords="offset points",
            xytext=(0, 1),
            ha="center",
            fontsize=4.3,
        )
ax2.set_xticks(x)
ax2.set_xticklabels(["8k", "32k", "128k", "8k", "32k", "128k"])
ax2.set_ylabel("median regret (%)", labelpad=1)
ax2.set_xlabel("sample size $n$", labelpad=1)
ax2.text(1.0, -0.33, "AR(1) $\\varphi{=}0.98$", transform=ax2.get_xaxis_transform(),
         ha="center", fontsize=5.2)
ax2.text(4.6, -0.33, "AR(2) control", transform=ax2.get_xaxis_transform(),
         ha="center", fontsize=5.2)
ax2.set_title("(b) selection regret vs. oracle", fontsize=6.3, pad=3)
ax2.set_ylim(0, 100)
ax2.legend(loc="upper left", frameon=False, handlelength=1.0, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.25)
ax2.text(5.75, 96, "0 = oracle recovered\n(30/30 seeds)", ha="right", va="top", fontsize=4.8, color="0.25")

fig.savefig(OUT)
plt.close(fig)
print("wrote", OUT)
