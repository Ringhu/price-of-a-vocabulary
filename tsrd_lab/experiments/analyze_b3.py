#!/usr/bin/env python3
"""Rebuild B3 metric and paired-contrast tables and figures from raw CSV only."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def contrasts(raw: pd.DataFrame) -> pd.DataFrame:
    main = raw[raw["binner"].isin(["uniform", "quantile", "kde_sqrt_f"])]
    wide = main.pivot(index=["nu", "n", "B", "seed"], columns="binner", values=["est_W1", "raw_CRPS", "D_q", "K_half", "Psi_hat"]).reset_index()
    rows = []
    for _, row in wide.iterrows():
        for baseline in ["uniform", "quantile"]:
            for metric in ["est_W1", "raw_CRPS", "D_q", "K_half", "Psi_hat"]:
                rows.append({
                    "nu": int(row[("nu", "")]), "n": int(row[("n", "")]),
                    "B": int(row[("B", "")]), "seed": int(row[("seed", "")]),
                    "contrast": f"kde_sqrt_f_minus_{baseline}", "metric": metric,
                    "difference": float(row[(metric, "kde_sqrt_f")] - row[(metric, baseline)]),
                })
    return pd.DataFrame(rows)


def save_figure(fig, output: Path, name: str) -> None:
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = args.input.resolve()
    output = (args.output or source).resolve()
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(source / "b3_runs_raw.csv")
    metric_summary = raw.groupby(["nu", "n", "B", "binner"], as_index=False).agg(
        est_W1_mean=("est_W1", "mean"), est_W1_median=("est_W1", "median"),
        raw_CRPS_mean=("raw_CRPS", "mean"), raw_CRPS_median=("raw_CRPS", "median"),
        D_q_mean=("D_q", "mean"), K_half_mean=("K_half", "mean"), Psi_hat_mean=("Psi_hat", "mean"),
        overflow_mean=("overflow_fraction", "mean"), visited_contexts_mean=("visited_contexts", "mean"),
    )
    contrast = contrasts(raw)
    contrast_summary = contrast.groupby(["nu", "n", "B", "contrast", "metric"], as_index=False).agg(
        mean_difference=("difference", "mean"), median_difference=("difference", "median"),
        ci_low=("difference", lambda x: np.quantile(x, 0.025)),
        ci_high=("difference", lambda x: np.quantile(x, 0.975)),
        win_rate=("difference", lambda x: np.mean(x < 0)),
    )
    atomic_csv(metric_summary, output / "b3_metric_summary.csv")
    atomic_csv(contrast, output / "b3_paired_contrasts.csv")
    atomic_csv(contrast_summary, output / "b3_paired_contrast_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    display = metric_summary[
        (metric_summary["nu"] == 3) & (metric_summary["n"] == metric_summary["n"].max())
    ]
    for binner, frame in display.groupby("binner"):
        grouped = frame.groupby("B")
        axes[0].plot(grouped["B"].first(), grouped["D_q_mean"].mean(), marker="o", label=binner)
        axes[1].plot(grouped["B"].first(), grouped["est_W1_mean"].mean(), marker="o", label=binner)
        axes[2].plot(grouped["B"].first(), grouped["raw_CRPS_mean"].mean(), marker="o", label=binner)
    for axis, title, ylabel in zip(axes, ["Reconstruction", "Predictive W1", "Predictive CRPS"], ["D_q", "est-W1", "raw CRPS"]):
        axis.set(xscale="log", xlabel="B", ylabel=ylabel, title=f"{title}: nu=3, n=128k")
        axis.legend(fontsize=6)
    fig.tight_layout()
    save_figure(fig, output, "b3_heavytail_e2e")
    print(f"B3 analysis rebuilt from raw CSV: {output}")


if __name__ == "__main__":
    main()
