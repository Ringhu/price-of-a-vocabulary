#!/usr/bin/env python3
"""b5 dual input/output grids under the frozen protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats
from scipy.linalg import toeplitz
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tsrd_lab"))
sys.path.insert(0, str(SCRIPT_DIR))

from tsrd import metrics  # noqa: E402
from tsrd.processes import build_process  # noqa: E402
from run_b1a_occupancy import exact_plugin_psi_from_counts  # noqa: E402

DEFAULT_CONFIG = ROOT / "tsrd_lab/configs/b5_dual_grid.yaml"
ANALYZER = SCRIPT_DIR / "analyze_b5_dual_grid.py"


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.view(np.uint8))
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def git_evidence() -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip())
        return {"commit": commit, "dirty_worktree": dirty, "git_metadata_available": True}
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {
            "commit": "ebda877a2258a64397cb3ac01824b791d89262a6",
            "dirty_worktree": True,
            "git_metadata_available": False,
            "note": "execution copy has no .git; commit taken from the source checkout",
        }


def validate_config(cfg: dict) -> None:
    if cfg["status"] != "frozen":
        raise RuntimeError("b5 config is not frozen")
    if cfg["grid"]["B_in"] != [4, 8, 16, 32, 64, 128]:
        raise RuntimeError("B5 B_in grid drifted")
    if cfg["grid"]["B_out"] != [4, 8, 16, 32, 64, 128, 256, 512]:
        raise RuntimeError("B5 B_out grid drifted")
    if cfg["grid"]["n"] != [8000, 32000, 128000]:
        raise RuntimeError("B5 n grid drifted")
    if cfg["execution"]["seed_values"] != list(range(30)):
        raise RuntimeError("B5 requires seeds 0..29")
    if len(cfg["processes"]) != 4 or len(cfg["precision_audit"]["cells"]) < 8:
        raise RuntimeError("B5 process or precision-audit grid drifted")
    if cfg["expected_rows"] != {"b5_risk.csv": 17280, "b5_bound.csv": 576}:
        raise RuntimeError("B5 expected row accounting drifted")
    estimator = cfg["estimator"]
    if estimator["formula"] != "(N_zj + 1/B_out) / (N_z + 1)" or not estimator["existing_CountEstimator_forbidden"]:
        raise RuntimeError("B5 estimator formula drifted")


def process_spec(cfg: dict, name: str) -> dict:
    matches = [item for item in cfg["processes"] if item["name"] == name]
    if len(matches) != 1:
        raise RuntimeError(f"unknown B5 process {name}")
    return matches[0]


def build_local_process(spec: dict):
    if spec["kind"] == "ar1":
        return build_process({"kind": "ar1", "phi": float(spec["phi"]), "sigma": float(spec["sigma"])})
    if spec["kind"] == "gaussian_ar":
        return build_process({"kind": "gaussian_ar", "phi": spec["phi"], "sigma": float(spec["sigma"])})
    if spec["kind"] == "heavytail_ar1":
        return build_process({
            "kind": "heavytail_ar1", "phi": float(spec["phi"]),
            "df": float(spec["df"]), "scale": float(spec["scale"]),
        })
    raise RuntimeError(spec["kind"])


def exact_gaussian_pairs(spec: dict, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    proc = build_local_process(spec)
    order = int(spec["context_order"])
    covariance = toeplitz(proc.autocov(order))
    chol = np.linalg.cholesky(covariance)
    joint = rng.standard_normal((int(n), order + 1)) @ chol.T
    return joint[:, :order], joint[:, order]


def heavytail_pairs(
    spec: dict, n: int, burn: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    n = int(n)
    state = np.zeros(n, dtype=float)
    phi, df, scale = float(spec["phi"]), float(spec["df"]), float(spec["scale"])
    for _ in range(int(burn)):
        state = phi * state + scale * rng.standard_t(df, size=n)
    context = state.copy()
    target = phi * state + scale * rng.standard_t(df, size=n)
    return context[:, None], target


def stationary_pairs(
    spec: dict, n: int, rng: np.random.Generator, heavytail_burn: int
) -> tuple[np.ndarray, np.ndarray]:
    if spec["kind"] == "heavytail_ar1":
        return heavytail_pairs(spec, n, heavytail_burn, rng)
    return exact_gaussian_pairs(spec, n, rng)


def rng_for(process_index: int, seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([20260717, 5, process_index, seed, stream]))


def encode_uniform(values: np.ndarray, B: int, radius: float) -> np.ndarray:
    scaled = (np.asarray(values, dtype=float) + radius) * (float(B) / (2.0 * radius))
    return np.clip(np.floor(scaled), 0, B - 1).astype(np.int64)


def centers_uniform(B: int, radius: float) -> np.ndarray:
    return np.linspace(-radius, radius, B, endpoint=False) + radius / B


def pack_contexts(encoded: np.ndarray, B: int) -> np.ndarray:
    values = np.asarray(encoded, dtype=np.int64)
    if values.ndim == 1:
        return values.copy()
    packed = values[:, 0].copy()
    for column in range(1, values.shape[1]):
        packed = packed * int(B) + values[:, column]
    return packed


def fit_sparse_total_one(
    context_ids: np.ndarray, target_ids: np.ndarray, B_out: int
) -> tuple[np.ndarray, np.ndarray]:
    visited, inverse = np.unique(context_ids.astype(np.int64), return_inverse=True)
    rows = np.zeros((len(visited), int(B_out)), dtype=np.float64)
    np.add.at(rows, (inverse, target_ids.astype(np.int64)), 1.0)
    return visited, rows


def predict_sparse_total_one(
    visited: np.ndarray, counts: np.ndarray, context_ids: np.ndarray, B_out: int
) -> np.ndarray:
    contexts = np.asarray(context_ids, dtype=np.int64)
    output = np.full((len(contexts), int(B_out)), 1.0 / B_out, dtype=np.float64)
    positions = np.searchsorted(visited, contexts)
    valid = positions < len(visited)
    matched = np.zeros(len(contexts), dtype=bool)
    matched[valid] = visited[positions[valid]] == contexts[valid]
    if np.any(matched):
        selected = counts[positions[matched]]
        output[matched] = (selected + 1.0 / B_out) / (selected.sum(axis=1, keepdims=True) + 1.0)
    return output


def crps_ordered(centers: np.ndarray, probabilities: np.ndarray, targets: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(probabilities, axis=1)
    self_term = np.sum(
        probabilities * centers[None, :] * (2.0 * cumulative - probabilities - 1.0), axis=1
    )
    point_term = np.sum(probabilities * np.abs(centers[None, :] - targets[:, None]), axis=1)
    return point_term - self_term


def generate_seed_data(cfg: dict, spec: dict, seed: int, n_train: int) -> dict:
    process_index = next(i for i, item in enumerate(cfg["processes"]) if item["name"] == spec["name"])
    burn = int(cfg["data_generation"]["heavytail_burn"])
    train_contexts, train_targets = stationary_pairs(spec, n_train, rng_for(process_index, seed, 1), burn)
    w1_contexts, _ = stationary_pairs(
        spec, int(cfg["data_generation"]["evaluation"]["analytic_w1_histories"]),
        rng_for(process_index, seed, 2), burn,
    )
    crps_contexts, crps_targets = stationary_pairs(
        spec, int(cfg["data_generation"]["evaluation"]["iid_crps_pairs"]),
        rng_for(process_index, seed, 3), burn,
    )
    return {
        "train_contexts": train_contexts, "train_targets": train_targets,
        "w1_contexts": w1_contexts, "crps_contexts": crps_contexts,
        "crps_targets": crps_targets,
    }


def evaluate_prepared_cell(
    spec: dict, data: dict, n: int, B_in: int, B_out: int, radius: float,
    pad: float, n_grid: int,
) -> dict:
    started = time.perf_counter()
    train_contexts = data["train_contexts"][:n]
    train_targets = data["train_targets"][:n]
    encoded_contexts = encode_uniform(train_contexts, B_in, radius)
    context_ids = pack_contexts(encoded_contexts, B_in)
    target_ids = encode_uniform(train_targets, B_out, radius)
    visited, counts = fit_sparse_total_one(context_ids, target_ids, B_out)

    w1_context_ids = pack_contexts(encode_uniform(data["w1_contexts"], B_in, radius), B_in)
    w1_probabilities = predict_sparse_total_one(visited, counts, w1_context_ids, B_out)
    centers = centers_uniform(B_out, radius)
    proc = build_local_process(spec)
    risks = np.empty(len(w1_probabilities), dtype=float)
    for index, history in enumerate(data["w1_contexts"]):
        risks[index] = metrics.w1_discrete_vs_analytic(
            centers, w1_probabilities[index], proc.true_conditional(history),
            pad=float(pad), n_grid=int(n_grid),
        )

    crps_context_ids = pack_contexts(encode_uniform(data["crps_contexts"], B_in, radius), B_in)
    crps_probabilities = predict_sparse_total_one(visited, counts, crps_context_ids, B_out)
    crps_values = crps_ordered(centers, crps_probabilities, data["crps_targets"])
    probability_error = max(
        float(np.max(np.abs(w1_probabilities.sum(axis=1) - 1.0))),
        float(np.max(np.abs(crps_probabilities.sum(axis=1) - 1.0))),
    )
    return {
        "est_W1": float(np.mean(risks)),
        "est_W1_std_histories": float(np.std(risks)),
        "raw_CRPS": float(np.mean(crps_values)),
        "raw_CRPS_std_pairs": float(np.std(crps_values)),
        "n_eval_histories": int(len(risks)), "n_crps_pairs": int(len(crps_values)),
        "probability_sum_max_abs_error": probability_error,
        "visited_contexts": int(len(visited)),
        "train_pairs_sha256": array_sha256(train_contexts, train_targets),
        "w1_eval_sha256": array_sha256(data["w1_contexts"]),
        "crps_eval_sha256": array_sha256(data["crps_contexts"], data["crps_targets"]),
        "elapsed_seconds_cell": time.perf_counter() - started,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "status": "ok", "error": "",
    }


def calibration_cache_path(output: Path) -> Path:
    return output / "b5_calibration_cache.npz"


def build_calibration(cfg: dict, output: Path) -> tuple[dict, dict[str, tuple[np.ndarray, np.ndarray]]]:
    arrays: dict[str, np.ndarray] = {}
    evidence: dict[str, dict] = {}
    n_pairs = int(cfg["range_calibration"]["n_pairs"])
    for process_index, spec in enumerate(cfg["processes"]):
        burn = int(cfg["range_calibration"]["heavytail_reference_burn"])
        contexts, targets = stationary_pairs(spec, n_pairs, rng_for(process_index, 0, 90), burn)
        radius = float(np.quantile(np.abs(targets), float(cfg["range_calibration"]["absolute_quantile"])))
        if not np.isfinite(radius) or radius <= 0:
            raise RuntimeError(f"invalid B5 range for {spec['name']}")
        arrays[f"{spec['name']}_contexts"] = contexts
        arrays[f"{spec['name']}_targets"] = targets
        evidence[spec["name"]] = {
            "range_raw": radius, "calibration_sha256": array_sha256(contexts, targets),
            "n_pairs": n_pairs, "burn": burn if spec["kind"] == "heavytail_ar1" else 0,
        }
    np.savez(calibration_cache_path(output), **arrays)
    loaded = {name: (arrays[f"{name}_contexts"], arrays[f"{name}_targets"]) for name in evidence}
    return evidence, loaded


def load_calibration(output: Path) -> tuple[dict, dict[str, tuple[np.ndarray, np.ndarray]]]:
    audit_path = output / "b5_audit_manifest.json"
    cache_path = calibration_cache_path(output)
    if not audit_path.exists() or not cache_path.exists():
        raise FileNotFoundError("B5 audit and calibration cache must exist before smoke/full")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    cache = np.load(cache_path)
    values = {
        name: (cache[f"{name}_contexts"], cache[f"{name}_targets"])
        for name in audit["range_calibration"]
    }
    return audit, values


def estimator_audit_rows(cfg: dict, ranges: dict[str, dict]) -> list[dict]:
    choices = [
        ("P-lt", 0, 8000, 4, 8),
        ("P-cc", 1, 32000, 32, 128),
        ("P-fd", 0, 128000, 128, 512),
    ]
    output = []
    for name, seed, n, B_in, B_out in choices:
        spec = process_spec(cfg, name)
        data = generate_seed_data(cfg, spec, seed, n)
        radius = float(ranges[name]["range_raw"])
        contexts = pack_contexts(encode_uniform(data["train_contexts"], B_in, radius), B_in)
        targets = encode_uniform(data["train_targets"], B_out, radius)
        visited, counts = fit_sparse_total_one(contexts, targets, B_out)
        row_index = int(np.argmax(counts.sum(axis=1)))
        observed = predict_sparse_total_one(
            visited, counts, np.array([visited[row_index]], dtype=np.int64), B_out
        )[0]
        manual = (counts[row_index] + 1.0 / B_out) / (counts[row_index].sum() + 1.0)
        output.append({
            "process": name, "seed": seed, "n": n, "B_in": B_in, "B_out": B_out,
            "context_id": int(visited[row_index]), "N_z": int(counts[row_index].sum()),
            "counts_json": json.dumps(counts[row_index].astype(int).tolist()),
            "probabilities_json": json.dumps(observed.tolist()),
            "manual_probabilities_json": json.dumps(manual.tolist()),
            "max_abs_difference": float(np.max(np.abs(observed - manual))),
            "probability_sum_abs_error": float(abs(observed.sum() - 1.0)),
            "exact_match": bool(np.array_equal(observed, manual)), "status": "ok", "error": "",
        })
    return output


def run_audit(cfg_path: Path, output: Path) -> None:
    cfg = read_yaml(cfg_path)
    validate_config(cfg)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    range_evidence, calibration = build_calibration(cfg, output)

    ht_spec = process_spec(cfg, "P-ht")
    process_index = next(i for i, item in enumerate(cfg["processes"]) if item["name"] == "P-ht")
    n_endpoints = int(cfg["heavytail_stationarity_audit"]["n_endpoints"])
    production_contexts, production_targets = heavytail_pairs(
        ht_spec, n_endpoints, int(cfg["heavytail_stationarity_audit"]["production_burn"]),
        rng_for(process_index, 0, 91),
    )
    reference_targets = calibration["P-ht"][1]
    probabilities = np.asarray(cfg["heavytail_stationarity_audit"]["quantile_probabilities"], dtype=float)
    production_quantiles = np.quantile(production_targets, probabilities)
    reference_quantiles = np.quantile(reference_targets, probabilities)
    ks = stats.ks_2samp(production_targets, reference_targets, method="auto")
    stationarity = pd.DataFrame({
        "probability": probabilities, "production_quantile": production_quantiles,
        "reference_quantile": reference_quantiles,
        "absolute_difference": np.abs(production_quantiles - reference_quantiles),
    })
    stationarity["ks_statistic"] = float(ks.statistic)
    stationarity["ks_pvalue"] = float(ks.pvalue)
    stationarity["max_quantile_absolute_difference"] = float(stationarity["absolute_difference"].max())
    stationarity["production_endpoints_sha256"] = array_sha256(production_contexts, production_targets)
    stationarity["reference_endpoints_sha256"] = range_evidence["P-ht"]["calibration_sha256"]
    atomic_csv(stationarity, output / "b5_stationarity_audit.csv")

    precision_rows = []
    for cell in cfg["precision_audit"]["cells"]:
        spec = process_spec(cfg, cell["process"])
        for seed in cfg["precision_audit"]["seeds_per_cell"]:
            data = generate_seed_data(cfg, spec, int(seed), int(cell["n"]))
            radius = float(range_evidence[spec["name"]]["range_raw"])
            base = evaluate_prepared_cell(
                spec, data, int(cell["n"]), int(cell["B_in"]), int(cell["B_out"]), radius,
                float(cfg["metrics"]["w1"]["pad"]), int(cfg["metrics"]["w1"]["n_grid"]),
            )
            high = evaluate_prepared_cell(
                spec, data, int(cell["n"]), int(cell["B_in"]), int(cell["B_out"]), radius,
                float(cfg["precision_audit"]["high_precision_w1"]["pad"]),
                int(cfg["precision_audit"]["high_precision_w1"]["n_grid"]),
            )
            relative = abs(high["est_W1"] - base["est_W1"]) / max(abs(high["est_W1"]), 1e-15)
            precision_rows.append({
                **{key: cell[key] for key in ["process", "n", "B_in", "B_out", "location"]},
                "seed": int(seed), "production_est_W1": base["est_W1"],
                "high_precision_est_W1": high["est_W1"], "relative_difference": relative,
                "train_pairs_sha256": base["train_pairs_sha256"],
                "w1_eval_sha256": base["w1_eval_sha256"], "status": "ok", "error": "",
            })
    precision = pd.DataFrame(precision_rows)
    atomic_csv(precision, output / "b5_precision_audit.csv")
    estimator = pd.DataFrame(estimator_audit_rows(cfg, range_evidence))
    atomic_csv(estimator, output / "b5_estimator_audit.csv")

    max_relative = float(precision["relative_difference"].max())
    dynamic_line = max(float(cfg["precision_audit"]["interpretation_floor_relative"]), max_relative)
    audit = {
        "schema_version": 1, "run_id": cfg["run_id"], "status": "COMPLETE",
        "created_at_utc": utc_now(), "completed_before_full_run": True,
        "config_sha256": sha256(cfg_path), "runner_sha256": sha256(Path(__file__)),
        "range_calibration": range_evidence,
        "calibration_cache_sha256": sha256(calibration_cache_path(output)),
        "heavytail_stationarity": {
            "production_burn": int(cfg["heavytail_stationarity_audit"]["production_burn"]),
            "reference_burn": int(cfg["heavytail_stationarity_audit"]["reference_burn"]),
            "n_endpoints": n_endpoints, "ks_statistic": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "max_quantile_absolute_difference": float(stationarity["absolute_difference"].max()),
        },
        "w1_precision": {
            "n_cells": int(len(cfg["precision_audit"]["cells"])),
            "n_recomputations": int(len(precision)), "maximum_relative_difference": max_relative,
            "dynamic_interpretation_line": dynamic_line,
            "numerically_not_evaluable": dynamic_line >= float(cfg["precision_audit"]["numerically_not_evaluable_threshold"]),
        },
        "estimator_manual_recomputation": {
            "n_grids": int(len(estimator)), "all_exact": bool(estimator["exact_match"].all()),
            "maximum_absolute_difference": float(estimator["max_abs_difference"].max()),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    atomic_json(audit, output / "b5_audit_manifest.json")
    print(json.dumps(audit, indent=2), flush=True)


def risk_job(job: tuple[dict, dict, int, list[int], list[int], list[int], dict]) -> list[dict]:
    cfg, spec, seed, n_grid, B_in_grid, B_out_grid, range_info = job
    data = generate_seed_data(cfg, spec, seed, max(n_grid))
    rows = []
    for n in n_grid:
        for B_in in B_in_grid:
            for B_out in B_out_grid:
                measured = evaluate_prepared_cell(
                    spec, data, int(n), int(B_in), int(B_out), float(range_info["range_raw"]),
                    float(cfg["metrics"]["w1"]["pad"]), int(cfg["metrics"]["w1"]["n_grid"]),
                )
                rows.append({
                    "process": spec["name"], "role": spec["role"],
                    "context_order": int(spec["context_order"]), "seed": int(seed),
                    "n": int(n), "B_in": int(B_in), "B_out": int(B_out),
                    "range_raw": float(range_info["range_raw"]), **measured,
                })
    return rows


def build_bound(cfg: dict, audit: dict, calibration: dict[str, tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    rows = []
    for spec in cfg["processes"]:
        name = spec["name"]
        contexts, targets = calibration[name]
        radius = float(audit["range_calibration"][name]["range_raw"])
        input_values = contexts.reshape(-1)
        input_by_B, occupancy_by_B = {}, {}
        for B_in in cfg["grid"]["B_in"]:
            encoded = encode_uniform(contexts, int(B_in), radius)
            occupancy_by_B[int(B_in)] = np.unique(pack_contexts(encoded, int(B_in)), return_counts=True)[1]
            decoded = centers_uniform(int(B_in), radius)[encode_uniform(input_values, int(B_in), radius)]
            input_by_B[int(B_in)] = float(np.mean(np.abs(input_values - decoded)))
        output_by_B = {}
        for B_out in cfg["grid"]["B_out"]:
            decoded = centers_uniform(int(B_out), radius)[encode_uniform(targets, int(B_out), radius)]
            output_by_B[int(B_out)] = float(np.mean(np.abs(targets - decoded)))
        for n in cfg["grid"]["n"]:
            for B_in in cfg["grid"]["B_in"]:
                psi = exact_plugin_psi_from_counts(occupancy_by_B[int(B_in)], int(n))
                for B_out in cfg["grid"]["B_out"]:
                    D_in, D_out = input_by_B[int(B_in)], output_by_B[int(B_out)]
                    g = D_out + 2.0 * float(spec["lambda_tot"]) * D_in + 4.0 * radius * psi
                    rows.append({
                        "process": name, "role": spec["role"],
                        "context_order": int(spec["context_order"]), "n": int(n),
                        "B_in": int(B_in), "B_out": int(B_out), "D_hat_in": D_in,
                        "D_hat_out": D_out, "lambda_tot": float(spec["lambda_tot"]),
                        "R_out": radius, "Psi_exact_binomial_plugin": psi, "g_bound": g,
                        "occupancy_n_pairs": int(len(contexts)),
                        "calibration_sha256": audit["range_calibration"][name]["calibration_sha256"],
                        "status": "ok", "error": "",
                    })
    return pd.DataFrame(rows)


def run_risk(cfg_path: Path, output: Path, workers: int, smoke: bool) -> None:
    cfg = read_yaml(cfg_path)
    validate_config(cfg)
    output.mkdir(parents=True, exist_ok=True)
    audit, calibration = load_calibration(output)
    if not smoke and bool(audit["w1_precision"]["numerically_not_evaluable"]):
        raise RuntimeError("B5 dynamic precision line is >=1%; full run is forbidden pending escalation")
    if smoke:
        specs = [process_spec(cfg, name) for name in cfg["smoke"]["processes"]]
        seeds = list(map(int, cfg["smoke"]["seeds"]))
        n_grid = [int(cfg["smoke"]["n"])]
        B_in_grid = [int(cfg["smoke"]["B_in"])]
        B_out_grid = [int(cfg["smoke"]["B_out"])]
    else:
        specs = cfg["processes"]
        seeds = list(map(int, cfg["execution"]["seed_values"]))
        n_grid = list(map(int, cfg["grid"]["n"]))
        B_in_grid = list(map(int, cfg["grid"]["B_in"]))
        B_out_grid = list(map(int, cfg["grid"]["B_out"]))
    jobs = [
        (cfg, spec, seed, n_grid, B_in_grid, B_out_grid, audit["range_calibration"][spec["name"]])
        for spec in specs for seed in seeds
    ]
    rows, errors, job_timings, job_rss = [], [], [], []
    wall_started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(risk_job, job): job for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            try:
                result = future.result()
                rows.extend(result)
                job_timings.append(float(result[-1]["elapsed_seconds_cell"]))
                job_rss.append(float(result[-1]["max_rss_mb"]))
            except Exception as exc:
                errors.append({
                    "process": job[1]["name"], "seed": job[2], "error": repr(exc),
                    "traceback": traceback.format_exc(),
                })
            print(f"[B5 {'smoke' if smoke else 'full'}] {index}/{len(futures)} errors={len(errors)}", flush=True)
    risk = pd.DataFrame(rows)
    suffix = "_smoke" if smoke else ""
    atomic_csv(risk, output / f"b5_risk{suffix}.csv")
    atomic_csv(pd.DataFrame(errors, columns=["process", "seed", "error", "traceback"]), output / f"b5_errors{suffix}.csv")
    wall = time.perf_counter() - wall_started
    if errors:
        raise RuntimeError(f"B5 completed with {len(errors)} job errors")
    if smoke:
        cell_times = risk["elapsed_seconds_cell"].to_numpy(float)
        smoke_manifest = {
            "status": "COMPLETE", "created_at_utc": utc_now(), "n_cells": int(len(risk)),
            "wall_seconds": wall,
            "cell_seconds": {"p50": float(np.quantile(cell_times, 0.5)), "p95": float(np.quantile(cell_times, 0.95))},
            "max_rss_mb": float(risk["max_rss_mb"].max()), "workers": int(workers),
        }
        atomic_json(smoke_manifest, output / "b5_smoke_manifest.json")
        return

    bound = build_bound(cfg, audit, calibration)
    atomic_csv(bound, output / "b5_bound.csv")
    expected = cfg["expected_rows"]
    actual = {"b5_risk.csv": int(len(risk)), "b5_bound.csv": int(len(bound))}
    if actual != expected:
        raise RuntimeError(f"B5 row accounting mismatch: expected={expected}, actual={actual}")
    smoke_path = output / "b5_smoke_manifest.json"
    if not smoke_path.exists():
        raise FileNotFoundError("B5 smoke manifest missing before full manifest")
    manifest = {
        "schema_version": 1, "run_id": cfg["run_id"], "status": "COMPLETE", "mode": "full",
        "created_at_utc": utc_now(), **git_evidence(),
        "sha256": {
            "config": sha256(cfg_path), "runner": sha256(Path(__file__)),
            "analyzer": sha256(ANALYZER) if ANALYZER.exists() else None,
        },
        "expected_rows": expected, "actual_rows": actual,
        "range_calibration": audit["range_calibration"],
        "heavytail_stationarity_audit": audit["heavytail_stationarity"],
        "w1_precision_audit": audit["w1_precision"],
        "estimator_manual_recomputation": audit["estimator_manual_recomputation"],
        "audit_completed_before_full_run": bool(audit["completed_before_full_run"]),
        "smoke": json.loads(smoke_path.read_text(encoding="utf-8")),
        "full_wall_seconds": wall, "workers": int(workers),
        "probability_sum_max_abs_error": float(risk["probability_sum_max_abs_error"].max()),
        "environment": {
            "host": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
            "executable": sys.executable, "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "registered_config": cfg,
    }
    atomic_json(manifest, output / "b5_manifest.json")
    (output / "b5_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")


def validate_crps() -> float:
    rng = np.random.default_rng(20260717)
    maximum = 0.0
    for B in [4, 8, 32]:
        centers = np.sort(rng.normal(size=B))
        probabilities = rng.dirichlet(np.ones(B), size=8)
        targets = rng.normal(size=8)
        fast = crps_ordered(centers, probabilities, targets)
        slow = np.array([metrics.crps_discrete(centers, p, y) for p, y in zip(probabilities, targets)])
        maximum = max(maximum, float(np.max(np.abs(fast - slow))))
    return maximum


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["validate", "audit", "smoke", "run"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    cfg_path = args.config.resolve()
    cfg = read_yaml(cfg_path)
    validate_config(cfg)
    if args.command == "validate":
        crps_error = validate_crps()
        if crps_error > float(cfg["metrics"]["crps"]["equivalence_tolerance"]):
            raise RuntimeError(f"ordered CRPS audit failed: {crps_error}")
        print(json.dumps({
            "valid": True, "config_sha256": sha256(cfg_path),
            "runner_sha256": sha256(Path(__file__)), "crps_max_abs_error": crps_error,
            "expected_rows": cfg["expected_rows"],
        }, indent=2))
        return
    output = (args.output or Path(cfg["execution"]["output_root"])).resolve()
    if args.command == "audit":
        run_audit(cfg_path, output)
    else:
        run_risk(cfg_path, output, int(args.workers or cfg["execution"]["workers"]), args.command == "smoke")


if __name__ == "__main__":
    main()
