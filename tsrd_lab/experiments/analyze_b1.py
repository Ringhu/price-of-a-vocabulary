#!/usr/bin/env python3
"""Rebuild every B1 table and figure from primary raw CSV files only."""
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


def curve_summary(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, frame in raw.groupby(["arm", "process", "k", "seed", "range_mode"], sort=False):
        resolved = frame[~frame["occupancy_underresolved"].astype(bool)]
        if len(resolved) < 2:
            resolved = frame
        d_coef = np.polyfit(np.log(resolved["B"]), np.log(resolved["K_half"]), 1)
        s_coef = np.polyfit(
            np.log(resolved["B"]), np.log(np.clip(resolved["distortion_l1_raw"], 1e-15, None)), 1
        )
        rows.append({
            "arm": key[0], "process": key[1], "k": int(key[2]), "seed": int(key[3]),
            "range_mode": key[4], "d_hat": float(d_coef[0]), "s_hat": float(-s_coef[0]),
            "n_fit_points": len(resolved), "underresolved_points": int(frame["occupancy_underresolved"].sum()),
        })
    return pd.DataFrame(rows)


def selection_slopes(bound: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, frame in bound.groupby(["process", "k", "seed", "envelope"], sort=False):
        choices = frame[frame["n_role"] == "bound_slope"].drop_duplicates("n").sort_values("n")
        interior = choices[~choices["selected_is_boundary"].astype(bool)]
        enough = len(interior) >= 4
        slopes = {}
        for label, column in [("selected", "selected_B"), ("near_min", "near_min_B"), ("near_max", "near_max_B")]:
            slopes[label] = float(np.polyfit(np.log(interior["n"]), np.log(interior[column]), 1)[0]) if enough else np.nan
        rows.append({
            "process": key[0], "k": int(key[1]), "seed": int(key[2]), "envelope": key[3],
            "n_interior": len(interior), "insufficient_interior": not enough,
            "selected_slope": slopes["selected"], "near_min_slope": slopes["near_min"],
            "near_max_slope": slopes["near_max"],
            "predicted_slope": float(choices.iloc[0]["predicted_slope"]),
        })
    return pd.DataFrame(rows)


def risk_outputs(risk: pd.DataFrame, bound: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    population = risk.groupby(["process", "n", "B"], as_index=False)["est_W1"].mean()
    oracle_rows = []
    for (process, n), frame in population.groupby(["process", "n"], sort=False):
        best = frame.sort_values(["est_W1", "B"]).iloc[0]
        oracle_rows.append({"process": process, "n": int(n), "population_oracle_B": int(best["B"]), "population_oracle_W1": float(best["est_W1"])})
    oracle = pd.DataFrame(oracle_rows)
    choices = bound[bound["n_role"] == "risk_discrimination"].drop_duplicates(
        ["process", "seed", "n", "envelope"]
    )[["process", "seed", "n", "envelope", "selected_B"]]
    lookup = risk[["process", "seed", "n", "B", "est_W1"]].rename(
        columns={"B": "selected_B", "est_W1": "selected_W1"}
    )
    regret = choices.merge(lookup, on=["process", "seed", "n", "selected_B"], how="inner")
    regret = regret.merge(oracle, on=["process", "n"], how="left")
    oracle_seed = risk[["process", "seed", "n", "B", "est_W1"]].merge(
        oracle[["process", "n", "population_oracle_B"]], on=["process", "n"], how="inner"
    )
    oracle_seed = oracle_seed[oracle_seed["B"] == oracle_seed["population_oracle_B"]][
        ["process", "seed", "n", "est_W1"]
    ].rename(columns={"est_W1": "seed_risk_at_population_oracle"})
    regret = regret.merge(oracle_seed, on=["process", "seed", "n"], how="left")
    regret["relative_regret"] = (
        regret["selected_W1"] - regret["seed_risk_at_population_oracle"]
    ) / regret["seed_risk_at_population_oracle"]
    return oracle, regret


def discrimination_bootstrap(regret: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(20260717)
    pivot = regret.pivot(
        index=["process", "n", "seed"], columns="envelope", values="relative_regret"
    ).reset_index()
    pivot["paired_difference"] = pivot["K_envelope"] - pivot["naive_dimension"]
    for (process, n), frame in pivot.groupby(["process", "n"], sort=False):
        values = frame["paired_difference"].to_numpy(float)
        median_draws = np.empty(10000)
        mean_draws = np.empty(10000)
        for replicate in range(10000):
            draw = rng.choice(values, size=len(values), replace=True)
            median_draws[replicate] = np.median(draw)
            mean_draws[replicate] = np.mean(draw)
        rows.append({
            "process": process, "n": int(n), "contrast": "K_envelope_minus_naive_dimension",
            "paired_mean": float(np.mean(values)), "paired_median": float(np.median(values)),
            "mean_ci_low": float(np.quantile(mean_draws, 0.025)),
            "mean_ci_high": float(np.quantile(mean_draws, 0.975)),
            "median_ci_low": float(np.quantile(median_draws, 0.025)),
            "median_ci_high": float(np.quantile(median_draws, 0.975)),
        })
    return pd.DataFrame(rows)


def oracle_argmins_and_slopes(risk: pd.DataFrame, oracle: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (process, n, seed), frame in risk.groupby(["process", "n", "seed"], sort=False):
        best = frame.sort_values(["est_W1", "B"]).iloc[0]
        rows.append({"process": process, "n": int(n), "seed": int(seed), "seed_argmin_B": int(best["B"]), "seed_min_W1": float(best["est_W1"])})
    per_seed = pd.DataFrame(rows)
    slope_rows = []
    for process in ["ar1_phi_0.6", "ar2", "sine_manifold"]:
        frame = oracle[oracle["process"] == process].sort_values("n")
        slope = float(np.polyfit(np.log(frame["n"]), np.log(frame["population_oracle_B"]), 1)[0])
        slope_rows.append({"process": process, "population_oracle_slope": slope, "n_points": len(frame)})
    return per_seed, pd.DataFrame(slope_rows)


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
    occupancy = pd.read_csv(source / "b1a_occupancy_raw.csv")
    bound = pd.read_csv(source / "b1b_bound_raw.csv")
    risk = pd.read_csv(source / "b1b_risk_raw.csv")
    dimensions = curve_summary(occupancy)
    slopes = selection_slopes(bound)
    oracle, regret = risk_outputs(risk, bound)
    bootstrap = discrimination_bootstrap(regret)
    seed_argmins, oracle_slopes = oracle_argmins_and_slopes(risk, oracle)
    dim_summary = dimensions.groupby(["arm", "process", "k", "range_mode"], as_index=False).agg(
        d_mean=("d_hat", "mean"), d_median=("d_hat", "median"),
        d_ci_low=("d_hat", lambda x: np.quantile(x, 0.025)),
        d_ci_high=("d_hat", lambda x: np.quantile(x, 0.975)),
        s_mean=("s_hat", "mean"), s_median=("s_hat", "median"),
        underresolved_points=("underresolved_points", "sum"),
    )
    slope_summary = slopes.groupby(["process", "k", "envelope"], as_index=False).agg(
        slope_median=("selected_slope", "median"),
        slope_ci_low=("selected_slope", lambda x: np.nanquantile(x, 0.025)),
        slope_ci_high=("selected_slope", lambda x: np.nanquantile(x, 0.975)),
        predicted_slope=("predicted_slope", "median"),
        insufficient_interior=("insufficient_interior", "sum"),
    )
    regret_summary = regret.groupby(["process", "n", "envelope"], as_index=False).agg(
        mean_relative_regret=("relative_regret", "mean"),
        median_relative_regret=("relative_regret", "median"),
        p90_relative_regret=("relative_regret", lambda x: np.quantile(x, 0.90)),
    )
    atomic_csv(dimensions, output / "b1a_dimension_per_curve.csv")
    atomic_csv(dim_summary, output / "b1a_dimension_summary.csv")
    atomic_csv(slopes, output / "b1b_selection_slopes.csv")
    atomic_csv(slope_summary, output / "b1b_selection_slope_summary.csv")
    atomic_csv(oracle, output / "b1b_population_oracles.csv")
    atomic_csv(regret, output / "b1b_discrimination_regret.csv")
    atomic_csv(regret_summary, output / "b1b_discrimination_regret_summary.csv")
    atomic_csv(bootstrap, output / "b1b_discrimination_paired_bootstrap.csv")
    atomic_csv(seed_argmins, output / "b1b_seed_argmins.csv")
    atomic_csv(oracle_slopes, output / "b1b_population_oracle_slopes.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    fixed = occupancy[(occupancy["range_mode"] == "fixed") & ~occupancy["arm"].eq("white_noise_mc_audit")]
    for (process, k), frame in fixed.groupby(["process", "k"]):
        agg = frame.groupby("B")["K_half"].median()
        axes[0].plot(agg.index, agg.values, marker="o", ms=3, label=f"{process} k={k}")
    axes[0].set(xscale="log", yscale="log", xlabel="B", ylabel=r"$K_{1/2}$", title="Occupancy geometry")
    axes[0].legend(fontsize=6)
    choices = bound[
        (bound["n_role"] == "bound_slope") & (bound["process"] == "ar1_phi_0.98")
    ].drop_duplicates(["process", "seed", "n", "envelope"])
    for envelope, frame in choices.groupby("envelope"):
        agg = frame.groupby("n")["selected_B"].median()
        axes[1].plot(agg.index, agg.values, marker="o", ms=3, label=envelope)
    axes[1].set(xscale="log", yscale="log", xlabel="n", ylabel="selected B", title="Bound minimizers: AR(1) 0.98")
    axes[1].legend(fontsize=6)
    for (process, envelope), frame in regret_summary.groupby(["process", "envelope"]):
        axes[2].plot(
            frame["n"], frame["median_relative_regret"], marker="o",
            label=f"{process}: {envelope}",
        )
    axes[2].axhline(0, color="black", lw=0.7)
    axes[2].set(xscale="log", xlabel="n", ylabel="median relative regret", title="Discrimination risk")
    axes[2].legend(fontsize=6)
    fig.tight_layout()
    save_figure(fig, output, "b1_results")
    print(f"B1 analysis rebuilt from raw CSV: {output}")


if __name__ == "__main__":
    main()
