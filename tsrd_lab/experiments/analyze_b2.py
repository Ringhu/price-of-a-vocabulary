#!/usr/bin/env python3
"""Rebuild B2 paired-regret tables and figures from raw CSV only."""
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


def cluster_bootstrap(paired: pd.DataFrame, replicates: int = 10000, seed: int = 20260717) -> pd.DataFrame:
    datasets = np.array(sorted(paired["dataset"].unique()), dtype=object)
    rng = np.random.default_rng(seed)
    rows = []
    for replicate in range(replicates):
        sampled = rng.choice(datasets, size=len(datasets), replace=True)
        values = np.concatenate([
            paired.loc[paired["dataset"] == dataset, "paired_regret_difference"].to_numpy(float)
            for dataset in sampled
        ])
        rows.append({"replicate": replicate, "median_paired_regret_difference": float(np.median(values))})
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
    decisions = pd.read_csv(source / "b2_decisions_raw.csv")
    moving = pd.read_csv(source / "b2_moving_block_raw.csv")
    summary = decisions.groupby(["arm"], as_index=False).agg(
        median_regret=("relative_CRPS_regret", "median"), mean_regret=("relative_CRPS_regret", "mean"),
        p90_regret=("relative_CRPS_regret", lambda x: np.quantile(x, 0.90)),
        p95_regret=("relative_CRPS_regret", lambda x: np.quantile(x, 0.95)),
        exact_oracle_selection_rate=("exact_oracle_selection", "mean"),
        tokenizer_fits=("tokenizer_fit_count", "sum"), count_fits=("count_fit_count", "sum"),
        validation_predictions=("validation_prediction_count", "sum"), outer_refits=("outer_refit_count", "sum"),
    )
    by_dataset = decisions.groupby(["dataset", "arm"], as_index=False).agg(
        n_series=("series", "size"), median_regret=("relative_CRPS_regret", "median"),
        mean_regret=("relative_CRPS_regret", "mean"),
        exact_oracle_selection_rate=("exact_oracle_selection", "mean"),
    )
    pivot = decisions.pivot(index=["dataset", "series"], columns="arm", values="relative_CRPS_regret").reset_index()
    pivot["paired_regret_difference"] = pivot["TokenScore"] - pivot["CV3"]
    bootstrap = cluster_bootstrap(pivot)
    ci = np.quantile(bootstrap["median_paired_regret_difference"], [0.025, 0.975])
    paired_summary = pd.DataFrame([{
        "contrast": "TokenScore_minus_CV3", "median_difference": float(np.median(pivot["paired_regret_difference"])),
        "mean_difference": float(np.mean(pivot["paired_regret_difference"])),
        "cluster_bootstrap_ci_low": float(ci[0]), "cluster_bootstrap_ci_high": float(ci[1]),
        "cluster_count": 3, "CI_label": "exploratory",
        "TokenScore_pooled_median": float(decisions.loc[decisions["arm"] == "TokenScore", "relative_CRPS_regret"].median()),
        "CV3_pooled_median": float(decisions.loc[decisions["arm"] == "CV3", "relative_CRPS_regret"].median()),
        "negative_gate_triggered": bool(
            decisions.loc[decisions["arm"] == "TokenScore", "relative_CRPS_regret"].median()
            > decisions.loc[decisions["arm"] == "CV3", "relative_CRPS_regret"].median()
            and ci[0] > 0
        ),
    }])
    moving_summary = moving.groupby(["arm", "seed"], as_index=False)["relative_CRPS_regret"].median()
    selected_distribution = decisions.groupby(["arm", "selected_B"], as_index=False).size()
    synthetic_path = source / "b2_synthetic_raw.csv"
    synthetic = pd.read_csv(synthetic_path)
    synthetic_summary = synthetic.groupby(["process", "n", "arm"], as_index=False).agg(
        median_relative_est_W1_regret=("relative_est_W1_regret", "median"),
        mean_relative_est_W1_regret=("relative_est_W1_regret", "mean"),
        p90_relative_est_W1_regret=("relative_est_W1_regret", lambda x: np.quantile(x, 0.90)),
    )
    atomic_csv(summary, output / "b2_regret_summary.csv")
    atomic_csv(by_dataset, output / "b2_regret_by_dataset.csv")
    atomic_csv(pivot, output / "b2_paired_differences.csv")
    atomic_csv(bootstrap, output / "b2_cluster_bootstrap.csv")
    atomic_csv(paired_summary, output / "b2_paired_summary.csv")
    atomic_csv(moving_summary, output / "b2_moving_block_summary.csv")
    atomic_csv(selected_distribution, output / "b2_selected_B_distribution.csv")
    atomic_csv(synthetic_summary, output / "b2_synthetic_regret_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    order = summary.sort_values("median_regret")["arm"]
    plot_summary = summary.set_index("arm").loc[order]
    axes[0].bar(np.arange(len(plot_summary)), plot_summary["median_regret"])
    axes[0].set_xticks(np.arange(len(plot_summary)), plot_summary.index, rotation=45, ha="right")
    axes[0].set(ylabel="median relative regret", title="Selector regret")
    for dataset, frame in by_dataset.groupby("dataset"):
        ts = float(frame.loc[frame["arm"] == "TokenScore", "median_regret"].iloc[0])
        cv = float(frame.loc[frame["arm"] == "CV3", "median_regret"].iloc[0])
        axes[1].scatter(cv, ts, label=dataset, s=45)
    limit = max(axes[1].get_xlim()[1], axes[1].get_ylim()[1])
    axes[1].plot([0, limit], [0, limit], color="black", lw=0.7)
    axes[1].set(xlabel="CV3 median regret", ylabel="TokenScore median regret", title="Dataset heterogeneity")
    axes[1].legend(fontsize=7)
    for arm in ["TokenScore", "CV3"]:
        frame = moving_summary[moving_summary["arm"] == arm]
        axes[2].plot(frame["seed"], frame["relative_CRPS_regret"], marker="o", ms=2, label=arm)
    axes[2].set(xlabel="moving-block seed", ylabel="median regret", title="Temporal sensitivity")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, output, "b2_selector_regret")
    print(f"B2 analysis rebuilt from raw CSV: {output}")


if __name__ == "__main__":
    main()
