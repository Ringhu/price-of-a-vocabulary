#!/usr/bin/env python3
"""Compact main-text B5 figure: one est-W1 panel per process at n=32000.

Reads the frozen b5_risk.csv only; the appendix asset builder
(rebuild_b5_b6_assets.py) is untouched.  n=32000 is the preregistered
check sample size of the frozen B5 analysis, so the panel choice is not
result-dependent.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results/b5/b5_risk.csv"
DEFAULT_OUTPUT = ROOT / "artifacts/b_experiments"
PROCESSES = ["P-lt", "P-cc", "P-ht", "P-fd"]
GATE_N = 32000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    risk = pd.read_csv(args.input, low_memory=False)
    if len(risk) != 17280:
        raise RuntimeError("frozen b5_risk.csv row count mismatch")
    B_in = sorted(risk["B_in"].unique())
    B_out = sorted(risk["B_out"].unique())

    figure, axes = plt.subplots(1, 4, figsize=(7.0, 1.85), constrained_layout=True)
    for index, process in enumerate(PROCESSES):
        frame = risk[(risk["process"] == process) & (risk["n"] == GATE_N)]
        surface = frame.groupby(["B_in", "B_out"])["est_W1"].mean()
        matrix = surface.unstack("B_out").loc[B_in, B_out].to_numpy()
        axis = axes[index]
        image = axis.imshow(
            matrix, origin="lower", aspect="auto", cmap="viridis",
            norm=LogNorm(vmin=matrix.min(), vmax=matrix.max()),
        )
        free_row, free_col = np.unravel_index(np.argmin(matrix), matrix.shape)
        diag = np.arange(len(B_in))
        tied_index = int(np.argmin(matrix[diag, diag]))
        axis.plot([-0.5, len(B_in) - 0.5], [-0.5, len(B_in) - 0.5],
                  color="white", linestyle=":", linewidth=0.9)
        axis.scatter(free_col, free_row, marker="x", color="white", s=34, linewidths=1.4)
        axis.scatter(tied_index, tied_index, marker="o", facecolors="none",
                     edgecolors="white", s=34, linewidths=1.2)
        axis.set_title(process, fontsize=8)
        axis.set_xticks(range(len(B_out)), B_out, rotation=60, fontsize=5.5)
        axis.set_yticks(range(len(B_in)), B_in, fontsize=5.5)
        axis.set_xlabel(r"$B_{\mathrm{out}}$", fontsize=7, labelpad=1)
        if index == 0:
            axis.set_ylabel(r"$B_{\mathrm{in}}$", fontsize=7, labelpad=1)
        bar = figure.colorbar(image, ax=axis, fraction=0.05, pad=0.02)
        bar.ax.tick_params(which="both", labelsize=5.5)
        bar.ax.minorticks_off()
    args.output.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output / "FIG_B5_MAIN.png", dpi=220,
                   metadata={"Software": "TSRD B5 main-text figure"})
    figure.savefig(args.output / "FIG_B5_MAIN.pdf", metadata={
        "Creator": "TSRD B5 main-text figure", "Producer": "matplotlib",
        "CreationDate": None, "ModDate": None,
    })
    plt.close(figure)
    print(f"wrote {args.output / 'FIG_B5_MAIN.pdf'}")


if __name__ == "__main__":
    main()
