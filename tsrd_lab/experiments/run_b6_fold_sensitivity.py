#!/usr/bin/env python3
"""B6 fold-structure and q-thinning sensitivity under the frozen protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from scipy.linalg import toeplitz
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tsrd_lab"))
sys.path.insert(0, str(SCRIPT_DIR))

from tsrd import metrics  # noqa: E402
from run_b1a_occupancy import exact_plugin_psi_from_counts  # noqa: E402

DEFAULT_CONFIG = ROOT / "tsrd_lab/configs/b6_fold_sensitivity.yaml"
ANALYZER = SCRIPT_DIR / "analyze_b6_fold_sensitivity.py"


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
        raise RuntimeError("b6 config is not frozen")
    if cfg["real_domain"]["B"] != [8, 16, 32, 64, 128, 256, 512, 1024]:
        raise RuntimeError("B6 B grid drifted")
    if cfg["real_domain"]["q"] != [1, 2, 4, 8, 16]:
        raise RuntimeError("B6 q grid drifted")
    if cfg["cross_fit"]["random"]["fold_seeds"] != list(range(30)):
        raise RuntimeError("B6 random fold seeds drifted")
    expected = {
        "b6_real_psi.csv": 822616, "b6_real_risk_offset.csv": 26536,
        "b6_real_selector.csv": 16585, "b6_synth.csv": 6480,
        "b6_exact_full_task_count_for_eta": 872217,
    }
    if cfg["expected_rows"] != expected:
        raise RuntimeError("B6 expected row accounting drifted")
    estimator = cfg["real_domain"]["estimator"]
    if estimator["formula"] != "(N_zj + 1/B) / (N_z + 1)" or not estimator["existing_CountEstimator_forbidden"]:
        raise RuntimeError("B6 estimator formula drifted")
    entropy = cfg["cross_fit"]["random"]["seed_sequence_entropy"]
    if entropy != [20260717, "fold_seed", "q", "offset"]:
        raise RuntimeError("B6 random fold SeedSequence drifted")


def dataset_columns(spec: dict, frame: pd.DataFrame) -> list[str]:
    candidates = [str(column) for column in frame.columns if str(column).lower() != "date"]
    if spec["columns"] == "all_7_non_date_columns":
        if len(candidates) != 7:
            raise RuntimeError(f"expected seven ETTh1 series, found {len(candidates)}")
        return candidates
    if spec["columns"] == "sample_50_without_replacement_seed_42":
        return [str(value) for value in np.random.default_rng(42).choice(candidates, 50, replace=False)]
    raise RuntimeError(spec["columns"])


def load_series(cfg: dict) -> tuple[list[dict], dict]:
    output, evidence = [], {}
    for dataset_index, spec in enumerate(cfg["real_domain"]["datasets_spec"]):
        path = Path(spec["path"])
        observed = sha256(path)
        if observed != spec["sha256"]:
            raise RuntimeError(f"dataset hash drifted: {spec['name']}")
        frame = pd.read_csv(path)
        columns = dataset_columns(spec, frame)
        evidence[spec["name"]] = {"path": str(path), "sha256": observed, "columns": columns}
        for series_index, column in enumerate(columns):
            values = frame[column].to_numpy(dtype=float)
            if not np.all(np.isfinite(values)):
                values = pd.Series(values).ffill().bfill().to_numpy(dtype=float)
            output.append({
                "dataset_index": dataset_index, "dataset": str(spec["name"]),
                "series_index": series_index, "series": str(column), "values": values,
            })
    if len(output) != 107:
        raise RuntimeError(f"B6 requires 107 real series, found {len(output)}")
    return output, evidence


def fit_uniform_context(values: np.ndarray, B: int) -> dict:
    flat = np.asarray(values, dtype=float).reshape(-1)
    if len(flat) == 0:
        raise RuntimeError("cannot fit tokenizer on empty contexts")
    scale = float(np.mean(np.abs(flat)) + 1.0e-8)
    radius_scaled = float(np.quantile(np.abs(flat / scale), 1.0 - 1.0 / int(B)))
    radius_raw = radius_scaled * scale
    if not np.isfinite(radius_raw) or radius_raw <= 0:
        raise RuntimeError("invalid B6 tokenizer radius")
    return {"B": int(B), "scale": scale, "radius_scaled": radius_scaled, "radius_raw": radius_raw}


def encode_uniform(values: np.ndarray, mapping: dict) -> np.ndarray:
    B, radius = int(mapping["B"]), float(mapping["radius_raw"])
    scaled = (np.asarray(values, dtype=float) + radius) * (float(B) / (2.0 * radius))
    return np.clip(np.floor(scaled), 0, B - 1).astype(np.int64)


def centers_uniform(mapping: dict) -> np.ndarray:
    B, radius = int(mapping["B"]), float(mapping["radius_raw"])
    return np.linspace(-radius, radius, B, endpoint=False) + radius / B


def pack_contexts(encoded: np.ndarray, B: int) -> np.ndarray:
    values = np.asarray(encoded, dtype=np.int64)
    if values.ndim == 1:
        return values.copy()
    packed = values[:, 0].copy()
    for column in range(1, values.shape[1]):
        packed = packed * int(B) + values[:, column]
    return packed


def assignment_folds(m: int, scheme: str, fold_seed: int, q: int, offset: int) -> tuple[list[np.ndarray], str]:
    indices = np.arange(int(m), dtype=np.int64)
    if scheme == "random":
        rng = np.random.default_rng(np.random.SeedSequence([20260717, int(fold_seed), int(q), int(offset)]))
        permutation = rng.permutation(indices)
        folds = [np.asarray(part, dtype=np.int64) for part in np.array_split(permutation, 5)]
    elif scheme == "blocked":
        folds = [np.asarray(part, dtype=np.int64) for part in np.array_split(indices, 5)]
    else:
        raise RuntimeError(scheme)
    assignment = np.empty(m, dtype=np.int8)
    for fold_index, held in enumerate(folds):
        assignment[held] = fold_index
    return folds, array_sha256(assignment)


def cross_fit_psi(
    contexts: np.ndarray, B: int, scheme: str, fold_seed: int, q: int, offset: int
) -> dict:
    started = time.perf_counter()
    m = len(contexts)
    folds, assignment_hash = assignment_folds(m, scheme, fold_seed, q, offset)
    if any(len(held) == 0 for held in folds):
        return {
            "Psi_hat": np.nan, "assignment_sha256": assignment_hash,
            "probability_weight_sum_abs_error": np.nan, "elapsed_seconds_task": time.perf_counter() - started,
            "status": "error", "error": "empty_fold",
        }
    all_indices = np.arange(m, dtype=np.int64)
    weighted, held_total, weight_error = 0.0, 0, 0.0
    fold_ranges, fold_scales = [], []
    for held in folds:
        train = np.setdiff1d(all_indices, held, assume_unique=True)
        mapping = fit_uniform_context(contexts[train], B)
        train_ids = pack_contexts(encode_uniform(contexts[train], mapping), B)
        held_ids = pack_contexts(encode_uniform(contexts[held], mapping), B)
        train_unique, train_counts = np.unique(train_ids, return_counts=True)
        held_unique, held_counts = np.unique(held_ids, return_counts=True)
        positions = np.searchsorted(train_unique, held_unique)
        valid = positions < len(train_unique)
        matched = np.zeros(len(held_unique), dtype=bool)
        matched[valid] = train_unique[positions[valid]] == held_unique[valid]
        corresponding = np.zeros(len(held_unique), dtype=float)
        corresponding[matched] = train_counts[positions[matched]]
        weights = held_counts.astype(float) / len(held)
        fold_psi = float(np.sum(weights / np.sqrt(corresponding + 1.0)))
        weighted += fold_psi * len(held)
        held_total += len(held)
        weight_error = max(weight_error, float(abs(weights.sum() - 1.0)))
        fold_ranges.append(float(mapping["radius_raw"]))
        fold_scales.append(float(mapping["scale"]))
    return {
        "Psi_hat": weighted / held_total, "assignment_sha256": assignment_hash,
        "probability_weight_sum_abs_error": weight_error,
        "fold_range_min": min(fold_ranges), "fold_range_max": max(fold_ranges),
        "fold_scale_min": min(fold_scales), "fold_scale_max": max(fold_scales),
        "elapsed_seconds_task": time.perf_counter() - started,
        "status": "ok", "error": "",
    }


def fit_sparse_total_one(
    context_ids: np.ndarray, target_ids: np.ndarray, B: int
) -> tuple[np.ndarray, np.ndarray]:
    visited, inverse = np.unique(context_ids.astype(np.int64), return_inverse=True)
    rows = np.zeros((len(visited), int(B)), dtype=np.float64)
    np.add.at(rows, (inverse, target_ids.astype(np.int64)), 1.0)
    return visited, rows


def predict_sparse_total_one(
    visited: np.ndarray, counts: np.ndarray, context_ids: np.ndarray, B: int
) -> np.ndarray:
    contexts = np.asarray(context_ids, dtype=np.int64)
    output = np.full((len(contexts), int(B)), 1.0 / B, dtype=np.float64)
    positions = np.searchsorted(visited, contexts)
    valid = positions < len(visited)
    matched = np.zeros(len(contexts), dtype=bool)
    matched[valid] = visited[positions[valid]] == contexts[valid]
    if np.any(matched):
        selected = counts[positions[matched]]
        output[matched] = (selected + 1.0 / B) / (selected.sum(axis=1, keepdims=True) + 1.0)
    return output


def crps_ordered(centers: np.ndarray, probabilities: np.ndarray, targets: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(probabilities, axis=1)
    self_term = np.sum(
        probabilities * centers[None, :] * (2.0 * cumulative - probabilities - 1.0), axis=1
    )
    point_term = np.sum(probabilities * np.abs(centers[None, :] - targets[:, None]), axis=1)
    return point_term - self_term


def risk_for_offset(
    contexts: np.ndarray, targets: np.ndarray, test_contexts: np.ndarray,
    test_targets: np.ndarray, B: int,
) -> dict:
    started = time.perf_counter()
    mapping = fit_uniform_context(contexts, B)
    context_ids = pack_contexts(encode_uniform(contexts, mapping), B)
    target_ids = encode_uniform(targets, mapping)
    visited, counts = fit_sparse_total_one(context_ids, target_ids, B)
    test_ids = pack_contexts(encode_uniform(test_contexts, mapping), B)
    probabilities = predict_sparse_total_one(visited, counts, test_ids, B)
    centers = centers_uniform(mapping)
    scores = crps_ordered(centers, probabilities, test_targets)
    decoded_targets = centers[target_ids]
    return {
        "raw_CRPS": float(np.mean(scores)), "raw_CRPS_std_targets": float(np.std(scores)),
        "D_hat_out": float(np.mean(np.abs(targets - decoded_targets))),
        "R_raw": float(mapping["radius_raw"]), "scale": float(mapping["scale"]),
        "visited_contexts": int(len(visited)),
        "probability_sum_max_abs_error": float(np.max(np.abs(probabilities.sum(axis=1) - 1.0))),
        "elapsed_seconds_task": time.perf_counter() - started,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "status": "ok", "error": "",
    }


def choose_smallest_B(frame: pd.DataFrame, score_column: str) -> int:
    minimum = float(frame[score_column].min())
    tolerance = max(abs(minimum), 1.0) * 1.0e-12
    return int(frame.loc[frame[score_column] <= minimum + tolerance, "B"].min())


def real_series_job(job: tuple[dict, dict, bool]) -> tuple[list[dict], list[dict], list[dict], dict]:
    cfg, item, smoke = job
    values = np.asarray(item["values"], dtype=float)
    T = len(values)
    T_tr = int(math.floor(float(cfg["real_domain"]["outer_train_fraction"]) * T))
    train_indices = np.arange(T_tr - 1, dtype=np.int64)
    train_contexts_all = values[:T_tr - 1, None]
    train_targets_all = values[1:T_tr]
    outer_contexts_all = values[T_tr - 1:-1, None]
    outer_targets_all = values[T_tr:]
    n_test = int(cfg["real_domain"]["outer_test_targets"])
    if len(outer_targets_all) < n_test:
        raise RuntimeError(f"series has fewer than {n_test} outer targets")
    selected = np.linspace(0, len(outer_targets_all) - 1, n_test).astype(np.int64)
    test_contexts, test_targets = outer_contexts_all[selected], outer_targets_all[selected]
    test_hash = array_sha256(selected, test_contexts, test_targets)

    if smoke:
        q_grid = [int(cfg["smoke"]["q"])]
        B_grid = [int(cfg["smoke"]["B"])]
        random_seeds = list(map(int, cfg["smoke"]["random_fold_seeds"]))
    else:
        q_grid = list(map(int, cfg["real_domain"]["q"]))
        B_grid = list(map(int, cfg["real_domain"]["B"]))
        random_seeds = list(map(int, cfg["cross_fit"]["random"]["fold_seeds"]))

    psi_rows, risk_rows = [], []
    for q in q_grid:
        offsets = [int(cfg["smoke"]["offset"])] if smoke else list(range(q))
        for offset in offsets:
            pair_rows = train_indices[offset::q]
            contexts, targets = train_contexts_all[pair_rows], train_targets_all[pair_rows]
            pair_hash = array_sha256(pair_rows)
            for B in B_grid:
                risk = risk_for_offset(contexts, targets, test_contexts, test_targets, B)
                risk_rows.append({
                    "dataset": item["dataset"], "series": item["series"],
                    "dataset_index": int(item["dataset_index"]), "series_index": int(item["series_index"]),
                    "T": T, "T_tr": T_tr, "q": q, "offset": offset, "B": B,
                    "n_pairs": int(len(pair_rows)), "pair_indices_sha256": pair_hash,
                    "test_set_sha256": test_hash, "n_test_targets": n_test, **risk,
                })
                schemes = [("blocked", -1)] + [("random", seed) for seed in random_seeds]
                for scheme, fold_seed in schemes:
                    psi = cross_fit_psi(contexts, B, scheme, fold_seed, q, offset)
                    psi_rows.append({
                        "dataset": item["dataset"], "series": item["series"],
                        "dataset_index": int(item["dataset_index"]), "series_index": int(item["series_index"]),
                        "q": q, "offset": offset, "B": B, "scheme": scheme,
                        "fold_seed": int(fold_seed), "n_pairs": int(len(pair_rows)),
                        "pair_indices_sha256": pair_hash, **psi,
                    })

    psi_frame, risk_frame = pd.DataFrame(psi_rows), pd.DataFrame(risk_rows)
    selector_rows = []
    if not smoke:
        q_risk = risk_frame.groupby(["q", "B"], as_index=False).agg(
            raw_CRPS=("raw_CRPS", "mean"), D_hat_out=("D_hat_out", "mean"),
            R_raw=("R_raw", "mean"), n_pairs_total_offsets=("n_pairs", "sum"),
        )
        q1_oracle = None
        oracle_by_q = {}
        for q, group in q_risk.groupby("q"):
            oracle_B = choose_smallest_B(group, "raw_CRPS")
            oracle_CRPS = float(group.loc[group["B"] == oracle_B, "raw_CRPS"].iloc[0])
            oracle_by_q[int(q)] = (oracle_B, oracle_CRPS)
            if int(q) == 1:
                q1_oracle = oracle_CRPS
        if q1_oracle is None:
            raise RuntimeError("missing q=1 oracle")
        merged = psi_frame.merge(
            risk_frame[["q", "offset", "B", "raw_CRPS", "D_hat_out", "R_raw"]],
            on=["q", "offset", "B"], how="left", validate="many_to_one",
        )
        merged["offset_selector_score"] = merged["D_hat_out"] + 0.1 * merged["R_raw"] * merged["Psi_hat"]
        selector_grid = merged.groupby(["q", "scheme", "fold_seed", "B"], as_index=False).agg(
            Psi_hat=("Psi_hat", "mean"), D_hat_out=("D_hat_out", "mean"),
            R_times_Psi=("offset_selector_score", "mean"),
        ).rename(columns={"R_times_Psi": "selector_score"})
        for (q, scheme, fold_seed), grid in selector_grid.groupby(["q", "scheme", "fold_seed"]):
            selected_B = choose_smallest_B(grid, "selector_score")
            q_grid_risk = q_risk[q_risk["q"] == q]
            selected_CRPS = float(q_grid_risk.loc[q_grid_risk["B"] == selected_B, "raw_CRPS"].iloc[0])
            oracle_B, oracle_CRPS = oracle_by_q[int(q)]
            selector_rows.append({
                "dataset": item["dataset"], "series": item["series"],
                "dataset_index": int(item["dataset_index"]), "series_index": int(item["series_index"]),
                "q": int(q), "scheme": scheme, "fold_seed": int(fold_seed),
                "selected_B": selected_B, "q_oracle_B": int(oracle_B),
                "selected_CRPS": selected_CRPS, "q_oracle_CRPS": oracle_CRPS,
                "relative_regret": (selected_CRPS - oracle_CRPS) / oracle_CRPS,
                "q_oracle_relative_increment_vs_q1": (oracle_CRPS - q1_oracle) / q1_oracle,
                "selector_score": float(grid.loc[grid["B"] == selected_B, "selector_score"].iloc[0]),
                "test_set_sha256": test_hash, "status": "ok", "error": "",
            })
    evidence = {
        "dataset": item["dataset"], "series": item["series"], "T": T, "T_tr": T_tr,
        "test_set_sha256": test_hash,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    return psi_rows, risk_rows, selector_rows, evidence


def gaussian_ar1_sample(phi: float, n: int, rng: np.random.Generator) -> np.ndarray:
    stat_std = 1.0 / math.sqrt(1.0 - phi * phi)
    values = np.empty(int(n), dtype=float)
    values[0] = rng.normal(0.0, stat_std)
    for index in range(1, len(values)):
        values[index] = phi * values[index - 1] + rng.normal()
    return values


def population_psi_cache(cfg: dict) -> dict[tuple[str, int, int, int], float]:
    cache = {}
    n_population = int(cfg["synthetic_audit"]["population_pairs"])
    for process_index, spec in enumerate(cfg["synthetic_audit"]["processes"]):
        phi = float(spec["phi"])
        covariance = toeplitz(np.array([1.0, phi]) / (1.0 - phi * phi))
        contexts = np.random.default_rng(
            np.random.SeedSequence([20260717, 6, process_index])
        ).standard_normal((n_population, 2)) @ np.linalg.cholesky(covariance).T
        for B in cfg["synthetic_audit"]["B"]:
            mapping = fit_uniform_context(contexts, int(B))
            counts = np.unique(pack_contexts(encode_uniform(contexts, mapping), int(B)), return_counts=True)[1]
            for n in cfg["synthetic_audit"]["n"]:
                for q in [1, 2, 4, 8]:
                    matched = int(n) // q
                    cache[(spec["name"], int(n), int(B), q)] = exact_plugin_psi_from_counts(counts, matched)
    return cache


def synth_job(job: tuple[dict, dict, int, int, dict]) -> list[dict]:
    cfg, spec, n, seed, population_cache = job
    phi = float(spec["phi"])
    values = gaussian_ar1_sample(
        phi, int(n) + 2,
        np.random.default_rng(np.random.SeedSequence([20260717, 6, int(seed), int(round(phi * 1000))])),
    )
    contexts_all = np.column_stack([values[:n], values[1:n + 1]])
    rows = []
    for B in cfg["synthetic_audit"]["B"]:
        for variant in cfg["synthetic_audit"]["variants"]:
            q = int(variant["q"])
            matched = (int(n) // q) * q
            contexts = contexts_all[:matched:q]
            if variant["kind"] == "population":
                psi = {
                    "Psi_hat": float(population_cache[(spec["name"], int(n), int(B), q)]),
                    "assignment_sha256": "deterministic_population_reference",
                    "probability_weight_sum_abs_error": 0.0,
                    "elapsed_seconds_task": 0.0, "status": "ok", "error": "",
                }
                estimator_seed = -1
            else:
                fold_seed = int(seed) if variant["kind"] == "random" else -1
                psi = cross_fit_psi(contexts, int(B), variant["kind"], fold_seed, q, 0)
                estimator_seed = fold_seed
            rows.append({
                "process": spec["name"], "phi": phi, "context_order": 2,
                "n": int(n), "B": int(B), "paired_seed": int(seed),
                "estimator_seed": estimator_seed, "variant": variant["name"],
                "kind": variant["kind"], "q": q, "offset": 0,
                "n_pairs": int(len(contexts)), "pair_indices_sha256": array_sha256(np.arange(0, matched, q)),
                "deterministic_population_reference": variant["kind"] == "population", **psi,
            })
    return rows


def run_synthetic(cfg: dict, workers: int) -> tuple[pd.DataFrame, list[dict]]:
    population_cache = population_psi_cache(cfg)
    jobs = [
        (cfg, spec, int(n), int(seed), population_cache)
        for spec in cfg["synthetic_audit"]["processes"]
        for n in cfg["synthetic_audit"]["n"]
        for seed in cfg["synthetic_audit"]["seeds"]
    ]
    rows, errors = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(synth_job, job): job for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            try:
                rows.extend(future.result())
            except Exception as exc:
                errors.append({"job": repr(futures[future][1:4]), "error": repr(exc), "traceback": traceback.format_exc()})
            print(f"[B6 synth] {index}/{len(futures)} errors={len(errors)}", flush=True)
    return pd.DataFrame(rows), errors


def run(cfg_path: Path, output: Path, workers: int, smoke: bool) -> None:
    cfg = read_yaml(cfg_path)
    validate_config(cfg)
    output.mkdir(parents=True, exist_ok=True)
    series, dataset_evidence = load_series(cfg)
    if smoke:
        traffic = [item for item in series if item["dataset"] == cfg["smoke"]["dataset"]]
        series = [max(traffic, key=lambda item: len(item["values"]))]
    else:
        smoke_path = output / "b6_smoke_manifest.json"
        if not smoke_path.exists():
            raise FileNotFoundError("B6 smoke manifest and ETA must precede the full run")
    jobs = [(cfg, item, smoke) for item in series]
    psi_rows, risk_rows, selector_rows, errors, evidence = [], [], [], [], []
    wall_started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(real_series_job, job): job for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            try:
                psi, risk, selector, item_evidence = future.result()
                psi_rows.extend(psi)
                risk_rows.extend(risk)
                selector_rows.extend(selector)
                evidence.append(item_evidence)
            except Exception as exc:
                errors.append({
                    "dataset": job[1]["dataset"], "series": job[1]["series"],
                    "error": repr(exc), "traceback": traceback.format_exc(),
                })
            print(f"[B6 {'smoke' if smoke else 'real'}] {index}/{len(futures)} errors={len(errors)}", flush=True)
    wall = time.perf_counter() - wall_started
    suffix = "_smoke" if smoke else ""
    psi = pd.DataFrame(psi_rows)
    risk = pd.DataFrame(risk_rows)
    selector = pd.DataFrame(selector_rows)
    atomic_csv(psi, output / f"b6_real_psi{suffix}.csv")
    atomic_csv(risk, output / f"b6_real_risk_offset{suffix}.csv")
    atomic_csv(selector, output / f"b6_real_selector{suffix}.csv")
    atomic_csv(pd.DataFrame(errors, columns=["dataset", "series", "error", "traceback"]), output / f"b6_errors{suffix}.csv")
    if errors:
        raise RuntimeError(f"B6 real run completed with {len(errors)} series errors")

    if smoke:
        task_times = np.r_[psi["elapsed_seconds_task"].to_numpy(float), risk["elapsed_seconds_task"].to_numpy(float)]
        p50, p95 = float(np.quantile(task_times, 0.5)), float(np.quantile(task_times, 0.95))
        exact_tasks = int(cfg["expected_rows"]["b6_exact_full_task_count_for_eta"])
        smoke_manifest = {
            "status": "COMPLETE", "created_at_utc": utc_now(), "wall_seconds": wall,
            "n_timed_tasks": int(len(task_times)), "task_seconds": {"p50": p50, "p95": p95},
            "max_rss_mb": float(risk["max_rss_mb"].max()), "workers": int(workers),
            "exact_full_task_count": exact_tasks,
            "eta_serial_seconds_p95_times_exact_tasks": p95 * exact_tasks,
            "eta_wall_seconds_at_workers": p95 * exact_tasks / workers,
        }
        atomic_json(smoke_manifest, output / "b6_smoke_manifest.json")
        print(json.dumps(smoke_manifest, indent=2), flush=True)
        return

    synth, synth_errors = run_synthetic(cfg, workers)
    atomic_csv(synth, output / "b6_synth.csv")
    atomic_csv(pd.DataFrame(synth_errors, columns=["job", "error", "traceback"]), output / "b6_synth_errors.csv")
    if synth_errors:
        raise RuntimeError(f"B6 synthetic run completed with {len(synth_errors)} errors")
    expected = {key: int(value) for key, value in cfg["expected_rows"].items() if key.endswith(".csv")}
    actual = {
        "b6_real_psi.csv": int(len(psi)), "b6_real_risk_offset.csv": int(len(risk)),
        "b6_real_selector.csv": int(len(selector)), "b6_synth.csv": int(len(synth)),
    }
    if actual != expected:
        raise RuntimeError(f"B6 row accounting mismatch: expected={expected}, actual={actual}")
    pair_index_ok = bool(
        psi.groupby(["dataset", "series", "q", "offset"])["pair_indices_sha256"].nunique().eq(1).all()
    )
    assignment_counts = psi[psi["scheme"] == "random"].groupby(
        ["dataset", "series", "q", "offset", "B"]
    )["assignment_sha256"].nunique()
    assignments_unique = bool(assignment_counts.eq(30).all())
    smoke_manifest = json.loads((output / "b6_smoke_manifest.json").read_text(encoding="utf-8"))
    manifest = {
        "schema_version": 1, "run_id": cfg["run_id"], "status": "COMPLETE", "mode": "full",
        "created_at_utc": utc_now(), **git_evidence(),
        "sha256": {
            "config": sha256(cfg_path), "runner": sha256(Path(__file__)),
            "analyzer": sha256(ANALYZER) if ANALYZER.exists() else None,
        },
        "dataset_evidence": dataset_evidence, "expected_rows": expected, "actual_rows": actual,
        "smoke": smoke_manifest, "full_wall_seconds": wall, "workers": int(workers),
        "pair_index_audit": {
            "random_blocked_pair_indices_elementwise_identical": pair_index_ok,
            "all_random_30_assignment_seeds_unique": assignments_unique,
        },
        "test_set_hashes": {f"{item['dataset']}/{item['series']}": item["test_set_sha256"] for item in evidence},
        "probability_sum_max_abs_error": float(risk["probability_sum_max_abs_error"].max()),
        "environment": {
            "host": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
            "executable": sys.executable, "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "registered_config": cfg,
    }
    atomic_json(manifest, output / "b6_manifest.json")
    (output / "b6_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")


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
    parser.add_argument("command", choices=["validate", "smoke", "run"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    cfg_path = args.config.resolve()
    cfg = read_yaml(cfg_path)
    validate_config(cfg)
    if args.command == "validate":
        crps_error = validate_crps()
        if crps_error > float(cfg["risk"]["crps"]["equivalence_tolerance"]):
            raise RuntimeError(f"ordered CRPS audit failed: {crps_error}")
        print(json.dumps({
            "valid": True, "config_sha256": sha256(cfg_path),
            "runner_sha256": sha256(Path(__file__)), "crps_max_abs_error": crps_error,
            "expected_rows": cfg["expected_rows"],
        }, indent=2))
        return
    output = (args.output or Path(cfg["execution"]["output_root"])).resolve()
    run(cfg_path, output, int(args.workers or cfg["execution"]["workers"]), args.command == "smoke")


if __name__ == "__main__":
    main()
