#!/usr/bin/env python3
"""Frozen P20 aggregation, paired bootstrap, consistency check, and verdict."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e8_chronos as e8
import run_p20_masking as p20


def load_metrics(output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    queue = pd.read_csv(output / "p20_queue.csv")
    frames, missing = [], []
    for task in queue.itertuples(index=False):
        job_dir = output / "jobs" / str(task.job_id)
        if not (job_dir / "DONE").exists() or not (job_dir / "metrics.csv").exists():
            missing.append(str(task.job_id))
            continue
        frame = pd.read_csv(job_dir / "metrics.csv")
        frame["phase"] = str(task.phase)
        frames.append(frame)
    if missing:
        (output / "p20_missing_jobs.txt").write_text("\n".join(missing) + "\n")
        raise RuntimeError(f"P20 analysis requires a complete queue; missing {len(missing)} jobs")
    return queue, pd.concat(frames, ignore_index=True)


def summarize_cells(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    seed_mean = (
        metrics.groupby(["phase", "dataset", "mask", "V_out", "channel"], as_index=False)[
            "normalized_CRPS"
        ]
        .mean()
        .rename(columns={"normalized_CRPS": "mean_normalized_CRPS_over_seeds"})
    )
    rows = []
    for keys, group in seed_mean.groupby(["phase", "dataset", "mask", "V_out"]):
        phase, dataset, mask, V_out = keys
        values = group["mean_normalized_CRPS_over_seeds"].to_numpy(float)
        rows.append(
            {
                "phase": phase,
                "dataset": dataset,
                "mask": mask,
                "V_in": 256,
                "V_out": int(V_out),
                "n_seeds": 5,
                "n_channels": int(len(values)),
                "median_normalized_CRPS": float(np.median(values)),
                "mean_normalized_CRPS": float(np.mean(values)),
            }
        )
    summary = pd.DataFrame(rows).sort_values(["phase", "dataset", "mask", "V_out"])
    return seed_mean, summary.reset_index(drop=True)


def paired_delta_bootstrap(seed_mean: pd.DataFrame, proto: dict) -> pd.DataFrame:
    boot_cfg = proto["summarization"]["bootstrap"]
    reps, seed, confidence = (
        int(boot_cfg["replicates"]),
        int(boot_cfg["seed"]),
        float(boot_cfg["confidence"]),
    )
    rows = []
    for (phase, dataset), group in seed_mean.groupby(["phase", "dataset"]):
        pivot = group.pivot(index="channel", columns=["mask", "V_out"], values="mean_normalized_CRPS_over_seeds")
        required = [("last", 256), ("last", 4096), ("dense", 256), ("dense", 4096)]
        missing = [column for column in required if column not in pivot.columns]
        if missing:
            raise RuntimeError(f"{dataset}: missing paired cells {missing}")
        pivot = pivot.dropna(subset=required)
        S_last = np.log(pivot[("last", 4096)]) - np.log(pivot[("last", 256)])
        S_dense = np.log(pivot[("dense", 4096)]) - np.log(pivot[("dense", 256)])
        delta = (S_dense - S_last).to_numpy(float)
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, len(delta), size=(reps, len(delta)))
        samples = np.median(delta[indices], axis=1)
        alpha = 1.0 - confidence
        ci_low, ci_high = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
        rows.append(
            {
                "phase": phase,
                "dataset": dataset,
                "n_channels": int(len(delta)),
                "S_last_channel_median": float(np.median(S_last)),
                "S_dense_channel_median": float(np.median(S_dense)),
                "deltaS_channel_median": float(np.median(delta)),
                "ci95_low": float(ci_low),
                "ci95_high": float(ci_high),
                "bootstrap_replicates": reps,
                "bootstrap_seed": seed,
                "confirmed": bool(ci_high < 0),
                "significant_reverse": bool(ci_low > 0),
            }
        )
    return pd.DataFrame(rows).sort_values(["phase", "dataset"]).reset_index(drop=True)


def last_consistency_check(summary: pd.DataFrame, reference: Path, proto: dict) -> tuple[pd.DataFrame, dict]:
    archived = pd.read_csv(reference)
    archived = archived[archived["V_in"] == 256].copy()
    archived = archived.rename(columns={"median_across_channels": "p18arch_median_normalized_CRPS"})
    current = summary[summary["mask"] == "last"].copy()
    current = current.rename(columns={"median_normalized_CRPS": "p20_last_median_normalized_CRPS"})
    joined = current.merge(
        archived[["dataset", "V_out", "p18arch_median_normalized_CRPS"]],
        on=["dataset", "V_out"], how="left", validate="one_to_one",
    )
    if joined["p18arch_median_normalized_CRPS"].isna().any():
        missing = joined.loc[joined["p18arch_median_normalized_CRPS"].isna(), ["dataset", "V_out"]]
        raise RuntimeError(f"missing P18-arch reference cells:\n{missing}")
    joined["relative_difference"] = (
        joined["p20_last_median_normalized_CRPS"] - joined["p18arch_median_normalized_CRPS"]
    ) / joined["p18arch_median_normalized_CRPS"]
    joined["absolute_relative_difference"] = joined["relative_difference"].abs()
    threshold = float(
        proto["summarization"]["last_consistency"][
            "median_absolute_relative_difference_pause_threshold"
        ]
    )
    median_abs = float(joined["absolute_relative_difference"].median())
    result = {
        "reference": str(reference),
        "n_cells": int(len(joined)),
        "median_absolute_relative_difference": median_abs,
        "threshold": threshold,
        "passed": bool(median_abs <= threshold),
    }
    joined["overall_median_absolute_relative_difference"] = median_abs
    joined["consistency_threshold"] = threshold
    joined["consistency_passed"] = result["passed"]
    columns = [
        "phase", "dataset", "V_in", "V_out", "p20_last_median_normalized_CRPS",
        "p18arch_median_normalized_CRPS", "relative_difference",
        "absolute_relative_difference", "overall_median_absolute_relative_difference",
        "consistency_threshold", "consistency_passed",
    ]
    return joined[columns].sort_values(["phase", "dataset", "V_out"]), result


def build_verdict(summary: pd.DataFrame, delta: pd.DataFrame, consistency: dict, proto: dict) -> dict:
    per_dataset = {}
    for row in delta.itertuples(index=False):
        cells = summary[summary["dataset"] == row.dataset]
        argmins = {}
        for mask, group in cells.groupby("mask"):
            best = group.sort_values(["median_normalized_CRPS", "V_out"]).iloc[0]
            argmins[str(mask)] = {
                "V_out": int(best["V_out"]),
                "median_normalized_CRPS": float(best["median_normalized_CRPS"]),
            }
        status = "CONFIRMED" if row.confirmed else (
            "SIGNIFICANT_REVERSE" if row.significant_reverse else "NOT_CONFIRMED"
        )
        per_dataset[row.dataset] = {
            "phase": row.phase,
            "status": status,
            "deltaS": float(row.deltaS_channel_median),
            "ci95": [float(row.ci95_low), float(row.ci95_high)],
            "n_channels": int(row.n_channels),
            "E_P20b_argmin_V_out": argmins,
        }
    main = delta[delta["phase"] == "main"]
    n_confirmed = int(main["confirmed"].sum())
    n_reverse = int(main["significant_reverse"].sum())
    confirmed = n_confirmed >= 2 and n_reverse == 0
    negative_gate = n_reverse >= 2
    batch_status = "CONFIRMED" if confirmed else (
        "FALSIFIED" if negative_gate else "NOT_CONFIRMED"
    )
    return {
        "signal": "E-P20a",
        "status": batch_status,
        "main_batch": {
            "datasets": p20.MAIN_DATASETS,
            "n_confirmed": n_confirmed,
            "n_significant_reverse": n_reverse,
            "rule": ">=2/3 CONFIRMED and 0 significant reverse",
            "negative_gate_triggered": negative_gate,
        },
        "extension_included": bool((delta["phase"] == "extension").any()),
        "per_dataset": per_dataset,
        "last_vs_p18arch_consistency": consistency,
        "bootstrap": proto["summarization"]["bootstrap"],
        "protocol_sha256": e8.sha256(p20.PROTOCOL_PATH),
        "source_git_hash": e8.git_hash(),
        "created_at_utc": e8.utc_now(),
    }


def analyze(output: Path, reference: Path) -> dict:
    proto = p20.load_protocol()
    p20.validate_protocol(proto)
    _, metrics = load_metrics(output)
    seed_mean, summary = summarize_cells(metrics)
    delta = paired_delta_bootstrap(seed_mean, proto)
    check, consistency = last_consistency_check(summary, reference, proto)
    verdict = build_verdict(summary, delta, consistency, proto)
    summary.to_csv(output / "p20_per_cell_summary.csv", index=False)
    delta.to_csv(output / "p20_deltaS_bootstrap.csv", index=False)
    check.to_csv(output / "p20_last_vs_p18arch_check.csv", index=False)
    (output / "p20_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    manifest_path = output / "p20_manifest.yaml"
    manifest = e8.read_yaml(manifest_path)
    current_protocol_sha = e8.sha256(p20.PROTOCOL_PATH)
    initial_protocol_sha = manifest.get("protocol_sha256")
    if initial_protocol_sha != current_protocol_sha:
        manifest["initial_protocol_sha256"] = initial_protocol_sha
        manifest["execution_amendments"] = [
            {
                "kind": "carrier_compatibility_fix",
                "reason": "restored P18 exclude_columns rules before any traffic job completed",
                "completed_jobs_before_pause": 58,
                "numerically_unaffected_completed_datasets": ["ETTh1", "ETTm1"],
                "amended_protocol_sha256": current_protocol_sha,
            }
        ]
    manifest.update(
        {
            "status": "ANALYZED",
            "analysis_completed_at_utc": e8.utc_now(),
            "completed_jobs": int(metrics["job_id"].nunique()),
            "analysis_source_git_hash": e8.git_hash(),
            "protocol_sha256": current_protocol_sha,
            "last_consistency": consistency,
            "verdict_status": verdict["status"],
        }
    )
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--p18-reference",
        type=Path,
        default=Path("/PATH/TO/WORKSPACE/p18_arch_decoder/p18arch_per_cell_summary.csv"),
    )
    args = parser.parse_args()
    analyze(args.output.resolve(), args.p18_reference.resolve())


if __name__ == "__main__":
    main()
