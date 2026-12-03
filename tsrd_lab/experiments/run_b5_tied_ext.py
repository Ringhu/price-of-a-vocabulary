#!/usr/bin/env python3
"""Post-hoc robustness extension: tied-diagonal cells at B in {256, 512}.

The frozen B5 protocol caps the tied-diagonal comparison at
``inference.tied_diagonal_max_B = 128``, which left three (process, n)
cells censored at the grid edge.  This script extends the tied diagonal to
B_in = B_out in {256, 512} for all four frozen processes, n in
{8k, 32k, 128k}, seeds 0..29 (720 cells), as a post-hoc robustness check.

Frozen artifacts are read-only: the frozen config is loaded and validated
unchanged, per-process radii and calibration pairs come from the frozen
``b5_audit_manifest.json`` / ``b5_calibration_cache.npz``, and all outputs
go to a separate directory.  Every code path (RNG streams, encoder,
estimator, W1/CRPS evaluation) is imported from ``run_b5_dual_grid``.
Anchor cells (tied B=128, n=8000, seed 0, every process) are recomputed
and compared against the frozen ``b5_risk.csv`` — SHA-exact data match and
metric agreement are required before the extension rows are trusted.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from run_b5_dual_grid import (  # noqa: E402
    DEFAULT_CONFIG, atomic_csv, atomic_json, centers_uniform, encode_uniform,
    evaluate_prepared_cell, exact_plugin_psi_from_counts, generate_seed_data,
    git_evidence, load_calibration, pack_contexts, process_spec, read_yaml,
    sha256, utc_now, validate_config,
)

B_EXT = [256, 512]
FROZEN_MAX_N = 128000
ANCHOR_B = 128
ANCHOR_N = 8000
ANCHOR_SEED = 0
METRIC_REL_TOL = 1e-9


def ext_job(job: tuple[dict, dict, int, list[int], list[int], float, bool]) -> list[dict]:
    cfg, spec, seed, n_grid, B_grid, radius, include_anchor = job
    data = generate_seed_data(cfg, spec, seed, FROZEN_MAX_N)
    pad = float(cfg["metrics"]["w1"]["pad"])
    w1_grid = int(cfg["metrics"]["w1"]["n_grid"])
    cells = []
    if include_anchor:
        cells.append((ANCHOR_N, ANCHOR_B, True))
    cells.extend((int(n), int(B), False) for n in n_grid for B in B_grid)
    rows = []
    for n, B, is_anchor in cells:
        measured = evaluate_prepared_cell(spec, data, n, B, B, radius, pad, w1_grid)
        rows.append({
            "process": spec["name"], "role": spec["role"],
            "context_order": int(spec["context_order"]), "seed": int(seed),
            "n": n, "B_in": B, "B_out": B, "range_raw": radius,
            "is_anchor": is_anchor, **measured,
        })
    return rows


def check_anchors(anchor_rows: pd.DataFrame, frozen_risk: pd.DataFrame) -> list[dict]:
    checks = []
    for _, row in anchor_rows.iterrows():
        match = frozen_risk[
            (frozen_risk["process"] == row["process"])
            & (frozen_risk["seed"] == ANCHOR_SEED)
            & (frozen_risk["n"] == ANCHOR_N)
            & (frozen_risk["B_in"] == ANCHOR_B)
            & (frozen_risk["B_out"] == ANCHOR_B)
        ]
        if len(match) != 1:
            raise RuntimeError(f"anchor lookup failed for {row['process']}: {len(match)} rows")
        frozen = match.iloc[0]
        w1_rel = abs(row["est_W1"] - frozen["est_W1"]) / max(abs(frozen["est_W1"]), 1e-300)
        crps_rel = abs(row["raw_CRPS"] - frozen["raw_CRPS"]) / max(abs(frozen["raw_CRPS"]), 1e-300)
        sha_match = all(
            row[key] == frozen[key]
            for key in ("train_pairs_sha256", "w1_eval_sha256", "crps_eval_sha256")
        )
        checks.append({
            "process": str(row["process"]),
            "frozen_est_W1": float(frozen["est_W1"]),
            "recomputed_est_W1": float(row["est_W1"]),
            "est_W1_rel_diff": float(w1_rel),
            "frozen_raw_CRPS": float(frozen["raw_CRPS"]),
            "recomputed_raw_CRPS": float(row["raw_CRPS"]),
            "raw_CRPS_rel_diff": float(crps_rel),
            "data_sha256_match": bool(sha_match),
            "pass": bool(sha_match and w1_rel <= METRIC_REL_TOL and crps_rel <= METRIC_REL_TOL),
        })
    return checks


def build_tied_ext_bound(cfg: dict, audit: dict, calibration: dict, B_grid: list[int]) -> pd.DataFrame:
    rows = []
    for spec in cfg["processes"]:
        name = spec["name"]
        contexts, targets = calibration[name]
        radius = float(audit["range_calibration"][name]["range_raw"])
        input_values = contexts.reshape(-1)
        for B in B_grid:
            occupancy = np.unique(
                pack_contexts(encode_uniform(contexts, int(B), radius), int(B)),
                return_counts=True,
            )[1]
            decoded_in = centers_uniform(int(B), radius)[encode_uniform(input_values, int(B), radius)]
            D_in = float(np.mean(np.abs(input_values - decoded_in)))
            decoded_out = centers_uniform(int(B), radius)[encode_uniform(targets, int(B), radius)]
            D_out = float(np.mean(np.abs(targets - decoded_out)))
            for n in cfg["grid"]["n"]:
                psi = exact_plugin_psi_from_counts(occupancy, int(n))
                rows.append({
                    "process": name, "role": spec["role"],
                    "context_order": int(spec["context_order"]), "n": int(n),
                    "B_in": int(B), "B_out": int(B), "D_hat_in": D_in,
                    "D_hat_out": D_out, "lambda_tot": float(spec["lambda_tot"]),
                    "R_out": radius, "Psi_exact_binomial_plugin": psi,
                    "g_bound": D_out + 2.0 * float(spec["lambda_tot"]) * D_in + 4.0 * radius * psi,
                    "occupancy_n_pairs": int(len(contexts)),
                    "calibration_sha256": audit["range_calibration"][name]["calibration_sha256"],
                    "status": "ok", "error": "",
                })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--frozen-dir", type=Path, required=True,
                        help="frozen B5 output directory (read-only)")
    parser.add_argument("--output", type=Path, required=True,
                        help="new directory for extension outputs")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = read_yaml(args.config)
    validate_config(cfg)
    frozen = args.frozen_dir.resolve()
    output = args.output.resolve()
    if output == frozen:
        raise RuntimeError("extension output must not be the frozen B5 directory")
    output.mkdir(parents=True, exist_ok=True)

    audit, calibration = load_calibration(frozen)
    frozen_risk_path = frozen / "b5_risk.csv"
    frozen_risk = pd.read_csv(frozen_risk_path)
    if len(frozen_risk) != 17280:
        raise RuntimeError(f"frozen b5_risk.csv has {len(frozen_risk)} rows, expected 17280")

    if args.smoke:
        jobs = [
            (cfg, process_spec(cfg, "P-lt"), 0, [8000], [256],
             float(audit["range_calibration"]["P-lt"]["range_raw"]), True),
            (cfg, process_spec(cfg, "P-cc"), 0, [8000], [256],
             float(audit["range_calibration"]["P-cc"]["range_raw"]), True),
            (cfg, process_spec(cfg, "P-cc"), 0, [128000], [512],
             float(audit["range_calibration"]["P-cc"]["range_raw"]), False),
        ]
        expected_ext_rows = 3
        expected_anchor_rows = 2
    else:
        seeds = list(map(int, cfg["execution"]["seed_values"]))
        n_grid = list(map(int, cfg["grid"]["n"]))
        jobs = [
            (cfg, spec, seed, n_grid, list(B_EXT),
             float(audit["range_calibration"][spec["name"]]["range_raw"]), seed == ANCHOR_SEED)
            for spec in cfg["processes"] for seed in seeds
        ]
        expected_ext_rows = len(cfg["processes"]) * len(seeds) * len(n_grid) * len(B_EXT)
        expected_anchor_rows = len(cfg["processes"])

    rows, errors = [], []
    wall_started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(ext_job, job): job for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            try:
                rows.extend(future.result())
            except Exception as exc:
                errors.append({
                    "process": job[1]["name"], "seed": job[2], "error": repr(exc),
                    "traceback": traceback.format_exc(),
                })
            print(f"[B5-tied-ext {'smoke' if args.smoke else 'full'}] "
                  f"{index}/{len(futures)} errors={len(errors)}", flush=True)
    wall = time.perf_counter() - wall_started

    frame = pd.DataFrame(rows)
    suffix = "_smoke" if args.smoke else ""
    atomic_csv(frame, output / f"b5_tied_ext_risk{suffix}.csv")
    atomic_csv(
        pd.DataFrame(errors, columns=["process", "seed", "error", "traceback"]),
        output / f"b5_tied_ext_errors{suffix}.csv",
    )
    if errors:
        raise RuntimeError(f"B5 tied extension completed with {len(errors)} job errors")

    anchor_rows = frame[frame["is_anchor"]]
    ext_rows = frame[~frame["is_anchor"]]
    if len(ext_rows) != expected_ext_rows or len(anchor_rows) != expected_anchor_rows:
        raise RuntimeError(
            f"row accounting mismatch: ext={len(ext_rows)}/{expected_ext_rows}, "
            f"anchor={len(anchor_rows)}/{expected_anchor_rows}"
        )
    anchor_checks = check_anchors(anchor_rows, frozen_risk)
    anchors_pass = all(check["pass"] for check in anchor_checks)

    if not args.smoke:
        bound = build_tied_ext_bound(cfg, audit, calibration, list(B_EXT))
        atomic_csv(bound, output / "b5_tied_ext_bound.csv")

    cell_seconds = frame["elapsed_seconds_cell"].to_numpy(float)
    manifest = {
        "status": "COMPLETE" if anchors_pass else "ANCHOR_MISMATCH",
        "mode": "smoke" if args.smoke else "full",
        "created_at_utc": utc_now(),
        "purpose": ("post-hoc robustness extension of the frozen B5 tied diagonal past "
                    "tied_diagonal_max_B=128; not part of the frozen b5 protocol; "
                    "frozen artifacts read-only"),
        "B_ext": list(B_EXT),
        "anchor_cell": {"B": ANCHOR_B, "n": ANCHOR_N, "seed": ANCHOR_SEED},
        "anchor_checks": anchor_checks,
        "anchors_all_pass": anchors_pass,
        "config_path": str(args.config), "config_sha256": sha256(args.config),
        "frozen_dir": str(frozen),
        "frozen_risk_sha256": sha256(frozen_risk_path),
        "frozen_audit_sha256": sha256(frozen / "b5_audit_manifest.json"),
        "rows": {"extension": int(len(ext_rows)), "anchor": int(len(anchor_rows))},
        "wall_seconds": wall, "workers": int(args.workers),
        "cell_seconds": {
            "p50": float(np.quantile(cell_seconds, 0.5)),
            "p95": float(np.quantile(cell_seconds, 0.95)),
            "max": float(cell_seconds.max()),
        },
        "max_rss_mb": float(frame["max_rss_mb"].max()),
        "probability_sum_max_abs_error": float(frame["probability_sum_max_abs_error"].max()),
        "git": git_evidence(),
    }
    atomic_json(manifest, output / f"b5_tied_ext_manifest{suffix}.json")
    if not anchors_pass:
        raise RuntimeError(f"anchor mismatch against frozen b5_risk.csv: {anchor_checks}")
    print(f"[B5-tied-ext] {manifest['status']} rows={manifest['rows']} wall={wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
