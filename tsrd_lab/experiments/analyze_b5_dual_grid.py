#!/usr/bin/env python3
"""Deterministic B5 summaries and preregistered mechanical check fields."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results/b5"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def choose_index(values: np.ndarray, pairs: np.ndarray, allowed: np.ndarray | None = None) -> int:
    candidates = np.arange(len(values)) if allowed is None else np.flatnonzero(allowed)
    minimum = float(np.min(values[candidates]))
    tied = candidates[values[candidates] <= minimum * (1.0 + 1.0e-12)]
    order = np.lexsort((pairs[tied, 1], pairs[tied, 0]))
    return int(tied[order[0]])


def paired_bootstrap(
    matrix: np.ndarray, pairs: np.ndarray, tied_mask: np.ndarray, replicates: int, seed: int
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=float)
    n_seeds = matrix.shape[0]
    for index in range(replicates):
        surface = matrix[rng.integers(0, n_seeds, size=n_seeds)].mean(axis=0)
        free = float(surface[choose_index(surface, pairs)])
        tied = float(surface[choose_index(surface, pairs, tied_mask)])
        values[index] = (tied - free) / tied
    low, high = np.quantile(values, [0.025, 0.975])
    return float(np.mean(values)), float(low), float(high)


def analyze(input_dir: Path) -> dict:
    risk_path, bound_path = input_dir / "b5_risk.csv", input_dir / "b5_bound.csv"
    manifest_path = input_dir / "b5_manifest.json"
    audit_path = input_dir / "b5_audit_manifest.json"
    for path in [risk_path, bound_path, manifest_path, audit_path]:
        if not path.exists():
            raise FileNotFoundError(path)
    risk, bound = pd.read_csv(risk_path), pd.read_csv(bound_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if len(risk) != 17280 or len(bound) != 576:
        raise RuntimeError("B5 raw row count mismatch")
    if (risk["status"] != "ok").any() or (bound["status"] != "ok").any():
        raise RuntimeError("B5 contains non-ok rows")

    surfaces = risk.groupby(["process", "n", "B_in", "B_out"], as_index=False).agg(
        est_W1_mean=("est_W1", "mean"), est_W1_std_seed=("est_W1", "std"),
        raw_CRPS_mean=("raw_CRPS", "mean"), raw_CRPS_std_seed=("raw_CRPS", "std"),
    )
    surfaces = surfaces.merge(
        bound[["process", "n", "B_in", "B_out", "g_bound"]],
        on=["process", "n", "B_in", "B_out"], how="left", validate="one_to_one",
    )
    atomic_csv(surfaces, input_dir / "b5_surface_summary.csv")

    dynamic_line = float(audit["w1_precision"]["dynamic_interpretation_line"])
    numerically_not_evaluable = bool(audit["w1_precision"]["numerically_not_evaluable"])
    summary_rows, seed_rows = [], []
    B_in_min, B_in_max = int(risk["B_in"].min()), int(risk["B_in"].max())
    B_out_min, B_out_max = int(risk["B_out"].min()), int(risk["B_out"].max())
    for (process, n), group in risk.groupby(["process", "n"], sort=True):
        pairs = group[["B_in", "B_out"]].drop_duplicates().sort_values(["B_in", "B_out"]).to_numpy(int)
        pair_index = {tuple(pair): index for index, pair in enumerate(pairs)}
        tied_mask = np.array([pair[0] == pair[1] and pair[0] <= 128 for pair in pairs], dtype=bool)
        for metric, column in [("est_W1", "est_W1"), ("raw_CRPS", "raw_CRPS")]:
            matrix = np.empty((30, len(pairs)), dtype=float)
            for seed, seed_frame in group.groupby("seed"):
                for row in seed_frame.itertuples():
                    matrix[int(seed), pair_index[(int(row.B_in), int(row.B_out))]] = float(getattr(row, column))
            surface = matrix.mean(axis=0)
            free_index = choose_index(surface, pairs)
            tied_index = choose_index(surface, pairs, tied_mask)
            free_value, tied_value = float(surface[free_index]), float(surface[tied_index])
            near_mask = surface <= 1.01 * free_value
            near_pairs = pairs[near_mask]
            touches = bool(np.any(
                (near_pairs[:, 0] == B_in_min) | (near_pairs[:, 0] == B_in_max) |
                (near_pairs[:, 1] == B_out_min) | (near_pairs[:, 1] == B_out_max)
            ))
            all_reverse = bool(np.all(near_pairs[:, 0] > near_pairs[:, 1]))
            evaluable = not touches
            reverse = bool(evaluable and all_reverse)
            improvement = (tied_value - free_value) / tied_value
            _, ci_low, ci_high = paired_bootstrap(
                matrix, pairs, tied_mask, 10000,
                20260717 + int(n) + sum(ord(char) for char in process) + (0 if metric == "est_W1" else 1),
            )
            bound_surface = surfaces[
                (surfaces["process"] == process) & (surfaces["n"] == n)
            ].sort_values(["B_in", "B_out"])["g_bound"].to_numpy(float)
            spearman = float(stats.spearmanr(bound_surface, surface).statistic)
            unresolved = bool(metric == "est_W1" and improvement < dynamic_line)
            summary_rows.append({
                "process": process, "n": int(n), "metric": metric,
                "free_B_in": int(pairs[free_index, 0]), "free_B_out": int(pairs[free_index, 1]),
                "free_risk": free_value, "tied_B": int(pairs[tied_index, 0]),
                "tied_risk": tied_value, "free_vs_tied_relative_improvement": improvement,
                "paired_bootstrap_ci_low": ci_low, "paired_bootstrap_ci_high": ci_high,
                "dynamic_precision_line": dynamic_line,
                "numerically_unresolved": unresolved,
                "near_set_size": int(len(near_pairs)),
                "near_set_pairs": json.dumps([[int(a), int(b)] for a, b in near_pairs]),
                "near_B_in_min": int(near_pairs[:, 0].min()), "near_B_in_max": int(near_pairs[:, 0].max()),
                "near_B_out_min": int(near_pairs[:, 1].min()), "near_B_out_max": int(near_pairs[:, 1].max()),
                "touches_boundary": touches, "all_Bin_gt_Bout": all_reverse,
                "evaluable": evaluable, "reverse_process": reverse,
                "numerically_not_evaluable": numerically_not_evaluable,
                "bound_risk_spearman": spearman,
            })
            for seed in range(30):
                seed_index = choose_index(matrix[seed], pairs)
                seed_rows.append({
                    "process": process, "n": int(n), "metric": metric, "seed": seed,
                    "argmin_B_in": int(pairs[seed_index, 0]),
                    "argmin_B_out": int(pairs[seed_index, 1]),
                    "minimum_risk": float(matrix[seed, seed_index]),
                    "is_boundary": bool(
                        pairs[seed_index, 0] in {B_in_min, B_in_max} or
                        pairs[seed_index, 1] in {B_out_min, B_out_max}
                    ),
                })
    summary = pd.DataFrame(summary_rows)
    gate_rows = summary[(summary["n"] == 32000) & (summary["metric"] == "est_W1")]
    followup_trigger = bool(not numerically_not_evaluable and int(gate_rows["reverse_process"].sum()) >= 2)
    summary["followup_trigger"] = followup_trigger
    atomic_csv(summary, input_dir / "b5_summary.csv")
    seed_argmins = pd.DataFrame(seed_rows)
    atomic_csv(seed_argmins, input_dir / "b5_seed_argmins.csv")
    frequencies = seed_argmins.groupby(
        ["process", "n", "metric", "argmin_B_in", "argmin_B_out"], as_index=False
    ).size().rename(columns={"size": "frequency_out_of_30"})
    atomic_csv(frequencies, input_dir / "b5_argmin_frequencies.csv")

    train_hash_ok = bool(
        risk.groupby(["process", "seed", "n"])["train_pairs_sha256"].nunique().eq(1).all()
    )
    eval_hash_ok = bool(
        risk.groupby(["process", "seed"])[["w1_eval_sha256", "crps_eval_sha256"]].nunique().eq(1).all().all()
    )
    distinct_ok = bool(
        risk.groupby(["process", "n", "B_in", "B_out"])["est_W1"].nunique().eq(30).all()
    )
    checks = {
        "risk_rows": int(len(risk)), "bound_rows": int(len(bound)),
        "zero_error_rows": True, "all_cells_have_30_distinct_est_W1": distinct_ok,
        "training_hash_shared_across_48_cells": train_hash_ok,
        "evaluation_hash_shared_across_n_and_grid": eval_hash_ok,
        "probability_sum_max_abs_error": float(risk["probability_sum_max_abs_error"].max()),
        "finite_nonnegative_metrics": bool(
            np.isfinite(risk[["est_W1", "raw_CRPS"]]).all().all() and
            (risk[["est_W1", "raw_CRPS"]] >= 0).all().all()
        ),
        "followup_trigger": followup_trigger, "numerically_not_evaluable": numerically_not_evaluable,
    }
    manifest["sha256"]["analyzer"] = sha256(Path(__file__))
    manifest["analysis"] = checks
    manifest["analysis_outputs"] = {
        name: sha256(input_dir / name) for name in [
            "b5_surface_summary.csv", "b5_summary.csv", "b5_seed_argmins.csv",
            "b5_argmin_frequencies.csv",
        ]
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (input_dir / "b5_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    print(json.dumps(analyze(args.input.resolve()), indent=2))


if __name__ == "__main__":
    main()
