#!/usr/bin/env python3
"""Per-metric appendix B5 figures: est-W1 / CRPS / occupancy bound.

Splits the frozen 4x9 FIG_B5 panel into three 3x4 figures (rows = n,
columns = processes), one per metric, for legibility.  Reads only the
frozen b5_risk.csv / b5_bound.csv; the frozen asset builder
(rebuild_b5_b6_assets.py) and its outputs are untouched.  Color scale is
shared per (process, metric) across the three sample sizes, matching the
frozen figure's normalization.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RISK = ROOT / "results/b5/b5_risk.csv"
DEFAULT_BOUND = ROOT / "results/b5/b5_bound.csv"
DEFAULT_OUTPUT = ROOT / "artifacts/b_experiments"
PROCESSES = ["P-lt", "P-cc", "P-ht", "P-fd"]
N_VALUES = [8000, 32000, 128000]


def build_metric_figure(source: pd.DataFrame, value_column: str,
                        aggregation: str, metric_label: str,
                        stem: str, output: Path) -> None:
    B_in = sorted(source["B_in"].unique())
    B_out = sorted(source["B_out"].unique())
    limits = {
        process: (float(source[source["process"] == process][value_column].min()),
                  float(source[source["process"] == process][value_column].max()))
        for process in PROCESSES
    }
    figure, axes = plt.subplots(len(N_VALUES), len(PROCESSES),
                                figsize=(7.4, 5.6), constrained_layout=True)
    for row_index, n in enumerate(N_VALUES):
        for col_index, process in enumerate(PROCESSES):
            frame = source[(source["process"] == process) & (source["n"] == n)]
            grouped = frame.groupby(["B_in", "B_out"])[value_column]
            surface = grouped.mean() if aggregation == "mean" else grouped.first()
            matrix = surface.unstack("B_out").loc[B_in, B_out].to_numpy()
            axis = axes[row_index, col_index]
            vmin, vmax = limits[process]
            image = axis.imshow(matrix, origin="lower", aspect="auto",
                                cmap="viridis", vmin=vmin, vmax=vmax)
            free_row, free_col = np.unravel_index(np.argmin(matrix), matrix.shape)
            diag = np.arange(len(B_in))
            tied_index = int(np.argmin(matrix[diag, diag]))
            axis.plot([-0.5, len(B_in) - 0.5], [-0.5, len(B_in) - 0.5],
                      color="white", linestyle=":", linewidth=0.8)
            axis.scatter(free_col, free_row, marker="x", color="white",
                         s=30, linewidths=1.3)
            axis.scatter(tied_index, tied_index, marker="o", facecolors="none",
                         edgecolors="white", s=30, linewidths=1.1)
            axis.set_title(f"{process}, n={n:,}", fontsize=7)
            axis.set_xticks(range(len(B_out)), B_out, rotation=60, fontsize=5)
            axis.set_yticks(range(len(B_in)), B_in, fontsize=5)
            if row_index == len(N_VALUES) - 1:
                axis.set_xlabel(r"$B_{\mathrm{out}}$", fontsize=7, labelpad=1)
            if col_index == 0:
                axis.set_ylabel(r"$B_{\mathrm{in}}$", fontsize=7, labelpad=1)
            bar = figure.colorbar(image, ax=axis, fraction=0.05, pad=0.02)
            bar.ax.tick_params(labelsize=5)
    figure.suptitle(metric_label, fontsize=9)
    figure.savefig(output / f"{stem}.png", dpi=220,
                   metadata={"Software": "TSRD B5 split figures"})
    figure.savefig(output / f"{stem}.pdf", metadata={
        "Creator": "TSRD B5 split figures", "Producer": "matplotlib",
        "CreationDate": None, "ModDate": None,
    })
    plt.close(figure)
    print(f"wrote {output / f'{stem}.pdf'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--risk", type=Path, default=DEFAULT_RISK)
    parser.add_argument("--bound", type=Path, default=DEFAULT_BOUND)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    risk = pd.read_csv(args.risk, low_memory=False)
    bound = pd.read_csv(args.bound, low_memory=False)
    if len(risk) != 17280:
        raise RuntimeError("frozen b5_risk.csv row count mismatch")
    if len(bound) != 576:
        raise RuntimeError("frozen b5_bound.csv row count mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    build_metric_figure(risk, "est_W1", "mean",
                        "est-$W_1$ (across-seed mean)", "FIG_B5_W1", args.output)
    build_metric_figure(risk, "raw_CRPS", "mean",
                        "held-out CRPS (across-seed mean)", "FIG_B5_CRPS", args.output)
    build_metric_figure(bound, "g_bound", "first",
                        "population-occupancy bound $g$", "FIG_B5_BOUND", args.output)


if __name__ == "__main__":
    main()
