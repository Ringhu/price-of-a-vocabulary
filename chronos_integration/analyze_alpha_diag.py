#!/usr/bin/env python3
"""Aggregate alpha-diagnostic far-mass jobs. Reads only the alpha_diag output tree."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/PATH/TO/WORKSPACE/alpha_diag")
CODE = ROOT / "code"
JOBS = ROOT / "jobs"
SUMMARY = ROOT / "summary"
P20_REF = Path("/PATH/TO/WORKSPACE/p20_masking/jobs")
V_OUTS = np.array([256, 1024, 4096], dtype=np.float64)
SEEDS = [6501, 6502, 6503, 6504, 6505]
BOOT_REPLICATES = 10000
BOOT_SEED = 20261027
# Nominal V includes specials; the tokenizer's output segment length is B = V - 3.
B_OUT = {256: 253, 1024: 1021, 4096: 4093}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.dot(xc, xc))
    if denom == 0.0:
        raise RuntimeError("OLS x has zero variance")
    return float(np.dot(xc, yc) / denom)


def verdict(low: float, high: float) -> str:
    if low > 0.5:
        return "consistent_with_per_cell_prior"
    if high < 0.25:
        return "consistent_with_fixed_total_prior"
    return "indistinguishable"


def load_jobs() -> pd.DataFrame:
    rows = []
    missing = []
    expected = pd.read_csv(ROOT / "a2_tasks.csv")
    for job_id in expected["job_id"]:
        job_dir = JOBS / job_id
        if not (job_dir / "DONE").exists():
            missing.append(job_id)
            continue
        meta = json.loads((job_dir / "metadata.json").read_text())
        far = pd.read_csv(job_dir / "far_mass.csv")
        metrics = pd.read_csv(job_dir / "metrics.csv")
        # Real data: mean over windows inside each channel, then median over channels.
        # Synthetic has one channel, so this is the window mean.
        per_channel = far.groupby("channel", sort=False)[["F", "n_far", "F_unseen"]].mean()
        rows.append({
            "job": job_id,
            "dataset": meta["dataset"],
            "mask": meta["mask"],
            "steps": int(meta["steps"]),
            "V_out": int(meta["V_out"]),
            "B_out": int(meta["B_out"]),
            "seed": int(meta["seed"]),
            "mean_F": float(per_channel["F"].median()) if meta["dataset"] == "ar1_phi0p6" else np.nan,
            "mean_n_far": float(per_channel["n_far"].median()) if meta["dataset"] == "ar1_phi0p6" else np.nan,
            "mean_F_unseen": float(per_channel["F_unseen"].median()),
            "U": int(meta["n_unseen"]),
            "m": float(meta["m_label_presentations"]),
            "CRPS_median": float(metrics["normalized_CRPS"].median()),
            "replication_median_abs_rel": meta.get("replication_median_abs_rel"),
            "replication_max_abs_rel": meta.get("replication_max_abs_rel"),
        })
    if missing:
        raise SystemExit(f"{len(missing)} jobs not DONE; first={missing[0]}")
    frame = pd.DataFrame(rows)
    if len(frame) != 105:
        raise SystemExit(f"expected 105 finished jobs, found {len(frame)}")
    return frame


def slope_block(values_by_v: dict[int, np.ndarray], rng: np.random.Generator) -> dict:
    """values_by_v[V] is the length-5 vector aligned with SEEDS."""
    point_means = np.array([float(np.mean(values_by_v[int(v)])) for v in V_OUTS])
    if np.any(point_means <= 0) or not np.all(np.isfinite(point_means)):
        raise RuntimeError(f"non-positive seed-mean, cannot take log: {point_means}")
    point = ols_slope(np.log(V_OUTS), np.log(point_means))
    slopes = np.empty(BOOT_REPLICATES, dtype=np.float64)
    for rep in range(BOOT_REPLICATES):
        drawn = rng.integers(0, 5, size=5)
        means = np.array([float(np.mean(values_by_v[int(v)][drawn])) for v in V_OUTS])
        if np.any(means <= 0) or not np.all(np.isfinite(means)):
            slopes[rep] = np.nan
            continue
        slopes[rep] = ols_slope(np.log(V_OUTS), np.log(means))
    if not np.all(np.isfinite(slopes)):
        raise RuntimeError("bootstrap produced a non-finite slope")
    low, high = np.percentile(slopes, [2.5, 97.5])
    return {
        "slope": point,
        "ci95": [float(low), float(high)],
        "seed_means": {str(int(v)): float(m) for v, m in zip(V_OUTS, point_means)},
    }


def collect(frame: pd.DataFrame, dataset: str, mask: str, steps: int, column: str) -> dict[int, np.ndarray]:
    out = {}
    for v_out in V_OUTS:
        part = frame[
            (frame["dataset"] == dataset)
            & (frame["mask"] == mask)
            & (frame["steps"] == steps)
            & (frame["V_out"] == int(v_out))
        ].set_index("seed")
        if list(part.index) != [] and sorted(part.index) != SEEDS:
            raise RuntimeError(f"seeds missing for {dataset} {mask} {steps} {v_out}")
        out[int(v_out)] = np.array([float(part.loc[seed, column]) for seed in SEEDS], dtype=np.float64)
    return out


def main() -> None:
    SUMMARY.mkdir(parents=True, exist_ok=True)
    frame = load_jobs()
    per_job = frame.rename(columns={"U": "|U|"})[
        ["job", "dataset", "mask", "steps", "V_out", "seed", "mean_F", "mean_n_far",
         "mean_F_unseen", "|U|", "m", "CRPS_median"]
    ]
    per_job.to_csv(SUMMARY / "per_job.csv", index=False)

    slopes = {}
    f_configs = [
        ("ar1_phi0p6", "last", 1200),
        ("ar1_phi0p6", "dense", 1200),
        ("ar1_phi0p6", "last", 4800),
    ]
    for dataset, mask, steps in f_configs:
        # Fresh generator per config so the 10,000 draws do not depend on config order.
        rng = np.random.default_rng(BOOT_SEED)
        block = slope_block(collect(frame, dataset, mask, steps, "mean_F"), rng)
        block["verdict"] = verdict(block["ci95"][0], block["ci95"][1])
        block["quantity"] = "F"
        slopes[f"{dataset}__{mask}__{steps}__F"] = block

    f_unseen_configs = [
        ("ar1_phi0p6", "last", 1200),
        ("ar1_phi0p6", "dense", 1200),
        ("ar1_phi0p6", "last", 4800),
        ("ETTh1", "last", 1200),
        ("ETTh1", "dense", 1200),
        ("traffic", "last", 1200),
        ("traffic", "dense", 1200),
    ]
    for dataset, mask, steps in f_unseen_configs:
        rng = np.random.default_rng(BOOT_SEED)
        block = slope_block(collect(frame, dataset, mask, steps, "mean_F_unseen"), rng)
        block["verdict"] = None
        block["quantity"] = "F_unseen"
        slopes[f"{dataset}__{mask}__{steps}__F_unseen"] = block
    (SUMMARY / "slopes.json").write_text(json.dumps(slopes, indent=2) + "\n")

    ratio_rows = []
    for v_out in V_OUTS:
        dense = frame[(frame.dataset == "ar1_phi0p6") & (frame["mask"] == "dense") & (frame.steps == 1200) & (frame.V_out == int(v_out))]["mean_F"].mean()
        last = frame[(frame.dataset == "ar1_phi0p6") & (frame["mask"] == "last") & (frame.steps == 1200) & (frame.V_out == int(v_out))]["mean_F"].mean()
        long = frame[(frame.dataset == "ar1_phi0p6") & (frame["mask"] == "last") & (frame.steps == 4800) & (frame.V_out == int(v_out))]["mean_F"].mean()
        ratio_rows.append({
            "V_out": int(v_out),
            "F_dense_over_F_last_steps1200": float(dense / last),
            "F_last_4800_over_F_last_1200": float(long / last),
            "seed_mean_F_last_1200": float(last),
            "seed_mean_F_dense_1200": float(dense),
            "seed_mean_F_last_4800": float(long),
        })
    pd.DataFrame(ratio_rows).to_csv(SUMMARY / "ratios.csv", index=False)

    alpha_rows = []
    synth = frame[frame.dataset == "ar1_phi0p6"]
    for row in synth.itertuples(index=False):
        cells = int(row.B_out)
        if cells != B_OUT[int(row.V_out)]:
            raise RuntimeError(f"B_out {cells} does not match tokenizer convention for V_out {row.V_out}")
        denom = float(row.mean_n_far) - float(row.mean_F) * cells
        alpha = float(row.mean_F) * float(row.m) / denom
        alpha_rows.append({
            "row_type": "job",
            "mask": row.mask,
            "steps": int(row.steps),
            "V_out": int(row.V_out),
            "B_out_cells": cells,
            "seed": int(row.seed),
            "alpha_hat": alpha,
            "denominator": denom,
        })
    alpha = pd.DataFrame(alpha_rows)
    summaries = []
    for (mask, steps, v_out), part in alpha.groupby(["mask", "steps", "V_out"], sort=True):
        summaries.append({
            "row_type": "seed_mean",
            "mask": mask,
            "steps": int(steps),
            "V_out": int(v_out),
            "B_out_cells": int(part["B_out_cells"].iloc[0]),
            "seed": "",
            "alpha_hat": float(part["alpha_hat"].mean()),
            "denominator": float(part["denominator"].mean()),
        })
    pd.concat([alpha, pd.DataFrame(summaries)], ignore_index=True).to_csv(SUMMARY / "alpha_hat.csv", index=False)

    code_hashes = {
        str(path.relative_to(CODE)): sha256(path)
        for path in sorted(CODE.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }
    manifest = {
        "N": 64214,
        "training_windows": 38400,
        "code_sha256": code_hashes,
        "protocol_sha256": sha256(CODE / "chronos_integration" / "alpha_diag.yaml"),
        "data_sha256": {"ar1_phi0p6.csv": sha256(ROOT / "data" / "ar1_phi0p6.csv")},
        "B_out_used_in_alpha_hat": "tokenizer output-segment length B = V_out - n_special_tokens - 1",
        "bootstrap_rng": "np.random.default_rng(20261027) reseeded per slope config",
        "f_unseen_config_count": 7,
        "analyzed_at_utc": datetime.now(timezone.utc).isoformat(),
        "p20_reference": str(P20_REF),
    }
    (SUMMARY / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"jobs": len(frame), "slopes": len(slopes)}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
