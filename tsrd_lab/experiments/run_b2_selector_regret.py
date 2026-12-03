#!/usr/bin/env python3
"""B2: frozen TokenScore decisions versus leakage-free expanding-window CV."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import socket
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tsrd_lab"))

from tsrd.estimators import CountEstimator  # noqa: E402
from tsrd import metrics  # noqa: E402
from tsrd.processes import build_process  # noqa: E402
from tsrd.tokenizers import UniformBinner, fit_scale  # noqa: E402

DEFAULT_CONFIG = ROOT / "tsrd_lab/configs/b2_selector_regret.yaml"


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def validate_config(cfg: dict) -> None:
    if cfg["status"] != "frozen":
        raise RuntimeError("B2 config is not frozen")
    if cfg["real_domain"]["B"] != [8, 16, 32, 64, 128, 256, 512, 1024]:
        raise RuntimeError("B2 B grid drifted")
    if float(cfg["TokenScore"]["c"]) != 0.1 or not cfg["TokenScore"]["recalibration_forbidden"]:
        raise RuntimeError("B2 must use frozen c=0.1 without recalibration")
    if cfg["nested_cv"]["break_formula"] != "e_r=floor(T_tr*(0.4+0.2*r)),r=0,1,2,3":
        raise RuntimeError("B2 fold formula drifted")
    if int(cfg["moving_block_sensitivity"]["seeds"]) != 30:
        raise RuntimeError("B2 moving-block sensitivity requires 30 seeds")


def dataset_columns(spec: dict, frame: pd.DataFrame) -> list[str]:
    candidates = [str(column) for column in frame.columns if str(column).lower() != "date"]
    rule = str(spec["columns"])
    if rule == "all_7_non_date_columns":
        if len(candidates) != 7:
            raise RuntimeError(f"expected seven ETTh1 series, found {len(candidates)}")
        return candidates
    if rule == "sample_50_without_replacement_seed_42":
        return [str(value) for value in np.random.default_rng(42).choice(candidates, 50, replace=False)]
    raise RuntimeError(f"unknown series rule {rule}")


def load_series(e5_cfg: dict) -> tuple[list[dict], dict]:
    output, evidence = [], {}
    for dataset_index, spec in enumerate(e5_cfg["evaluation"]["real_datasets"]):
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
        raise RuntimeError(f"B2 requires 107 series, found {len(output)}")
    return output, evidence


def tail_binner(x_train: np.ndarray, B: int) -> UniformBinner:
    scale = fit_scale(x_train, "meanabs")
    radius = float(np.quantile(np.abs(x_train / scale), 1.0 - 1.0 / B))
    if not np.isfinite(radius) or radius <= 0:
        raise RuntimeError("invalid 1/B-tail radius")
    return UniformBinner(B=B, R=radius, scale_method="meanabs").fit(x_train)


def crps_per_point(centers: np.ndarray, probabilities: np.ndarray, targets: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(probabilities, axis=1)
    self_term = np.sum(
        probabilities * centers[None, :] * (2.0 * cumulative - probabilities - 1.0), axis=1
    )
    point_term = np.sum(probabilities * np.abs(centers[None, :] - targets[:, None]), axis=1)
    return point_term - self_term


def probabilities_for_context_ids(estimator: CountEstimator, context_ids: np.ndarray) -> np.ndarray:
    unique, inverse = np.unique(context_ids.astype(np.int64), return_inverse=True)
    rows = np.vstack([estimator.predict_proba_one([int(context)]) for context in unique])
    return rows[inverse]


def fit_score_segment(
    values: np.ndarray, train_end: int, val_start: int, val_end: int, B: int
) -> tuple[float, int, float]:
    if train_end < 2 or val_end <= val_start:
        raise RuntimeError("empty B2 fold")
    tokenizer = tail_binner(values[:train_end], B)
    z_train = tokenizer.encode(values[:train_end])
    estimator = CountEstimator(B, order=1, alpha=1.0, backoff=True).fit(z_train)
    context_values = values[val_start - 1:val_end - 1]
    targets = values[val_start:val_end]
    contexts = tokenizer.encode(context_values)
    probabilities = probabilities_for_context_ids(estimator, contexts)
    centers = tokenizer.centers * tokenizer.scale
    scores = crps_per_point(centers, probabilities, targets)
    probability_error = float(np.max(np.abs(probabilities.sum(axis=1) - 1.0)))
    return float(np.mean(scores)), int(len(scores)), probability_error


def outer_point_scores(values: np.ndarray, train_end: int, B: int) -> tuple[np.ndarray, float, int]:
    tokenizer = tail_binner(values[:train_end], B)
    z_train = tokenizer.encode(values[:train_end])
    estimator = CountEstimator(B, order=1, alpha=1.0, backoff=True).fit(z_train)
    contexts = tokenizer.encode(values[train_end - 1:-1])
    probabilities = probabilities_for_context_ids(estimator, contexts)
    centers = tokenizer.centers * tokenizer.scale
    scores = crps_per_point(centers, probabilities, values[train_end:])
    return scores, float(np.max(np.abs(probabilities.sum(axis=1) - 1.0))), estimator.n_visited_contexts()


def choose_smallest(frame: pd.DataFrame, score_column: str) -> int:
    return int(frame.sort_values([score_column, "B"], ascending=[True, True]).iloc[0]["B"])


def circular_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    pieces = []
    while sum(len(piece) for piece in pieces) < n:
        start = int(rng.integers(0, n))
        pieces.append((start + np.arange(block)) % n)
    return np.concatenate(pieces)[:n]


def real_series_job(job: tuple[dict, dict, int, list[int], bool]) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    cfg, item, frozen_selected_B, block_seeds, smoke = job
    values = np.asarray(item["values"], dtype=float)
    started = time.perf_counter()
    T = len(values)
    T_tr = int(math.floor(0.8 * T))
    e = [int(math.floor(T_tr * (0.4 + 0.2 * r))) for r in range(4)]
    if e[0] < 2 or any(e[r] <= e[r - 1] for r in range(1, 4)):
        raise RuntimeError(f"invalid CV fold boundaries for {item['dataset']}/{item['series']}")
    B_grid = list(map(int, cfg["real_domain"]["B"]))
    if smoke:
        B_grid_for_cv = [max(B_grid)]
    else:
        B_grid_for_cv = B_grid
    cv_rows = []
    for B in B_grid_for_cv:
        weighted_sum = 0.0
        total_targets = 0
        for r in [1, 2, 3]:
            score, n_targets, probability_error = fit_score_segment(values, e[r - 1], e[r - 1], e[r], B)
            weighted_sum += score * n_targets
            total_targets += n_targets
            cv_rows.append({
                "dataset": item["dataset"], "series": item["series"], "method": "CV3",
                "B": B, "fold": r, "train_end": e[r - 1], "val_start": e[r - 1],
                "val_end": e[r], "n_targets": n_targets, "fold_raw_CRPS": score,
                "probability_sum_max_abs_error": probability_error, "status": "ok", "error": "",
            })
        cv_rows.append({
            "dataset": item["dataset"], "series": item["series"], "method": "CV3_weighted",
            "B": B, "fold": 0, "train_end": e[0], "val_start": e[0], "val_end": e[-1],
            "n_targets": total_targets, "fold_raw_CRPS": weighted_sum / total_targets,
            "probability_sum_max_abs_error": max(
                row["probability_sum_max_abs_error"] for row in cv_rows
                if row["B"] == B and row["method"] == "CV3"
            ), "status": "ok", "error": "",
        })
        inner_train_end = int(math.floor(0.8 * T_tr))
        score, n_targets, probability_error = fit_score_segment(
            values, inner_train_end, inner_train_end, T_tr, B
        )
        cv_rows.append({
            "dataset": item["dataset"], "series": item["series"], "method": "inner_holdout20",
            "B": B, "fold": 0, "train_end": inner_train_end, "val_start": inner_train_end,
            "val_end": T_tr, "n_targets": n_targets, "fold_raw_CRPS": score,
            "probability_sum_max_abs_error": probability_error, "status": "ok", "error": "",
        })
    cv_frame = pd.DataFrame(cv_rows)
    if smoke:
        cv_selected = inner_selected = max(B_grid)
    else:
        cv_selected = choose_smallest(cv_frame[cv_frame["method"] == "CV3_weighted"], "fold_raw_CRPS")
        inner_selected = choose_smallest(cv_frame[cv_frame["method"] == "inner_holdout20"], "fold_raw_CRPS")
    outer_rows, score_by_B = [], {}
    for B in B_grid:
        scores, probability_error, visited = outer_point_scores(values, T_tr, B)
        score_by_B[B] = scores
        outer_rows.append({
            "dataset": item["dataset"], "series": item["series"], "B": B,
            "T": T, "T_tr": T_tr, "n_test": len(scores), "raw_CRPS": float(np.mean(scores)),
            "probability_sum_max_abs_error": probability_error, "visited_contexts": visited,
            "status": "ok", "error": "",
        })
    outer = pd.DataFrame(outer_rows)
    oracle_B = choose_smallest(outer, "raw_CRPS")
    oracle_score = float(outer.loc[outer["B"] == oracle_B, "raw_CRPS"].iloc[0])
    selections = {
        "TokenScore": int(frozen_selected_B), "CV3": int(cv_selected),
        "inner_holdout20": int(inner_selected), "fixed_32": 32,
        "fixed_64": 64, "fixed_256": 256, "oracle": oracle_B,
    }
    costs = {
        "TokenScore": (len(B_grid), 0, 0, 1),
        "CV3": (3 * len(B_grid), 3 * len(B_grid), 3 * len(B_grid), 1),
        "inner_holdout20": (len(B_grid), len(B_grid), len(B_grid), 1),
        "fixed_32": (0, 0, 0, 1), "fixed_64": (0, 0, 0, 1), "fixed_256": (0, 0, 0, 1),
        "oracle": (0, 0, 0, len(B_grid)),
    }
    decision_rows = []
    for arm, selected_B in selections.items():
        selected_score = float(outer.loc[outer["B"] == selected_B, "raw_CRPS"].iloc[0])
        tokenizer_fit, count_fit, validation_prediction, outer_refit = costs[arm]
        decision_rows.append({
            "dataset": item["dataset"], "series": item["series"], "arm": arm,
            "selected_B": selected_B, "oracle_B": oracle_B, "selected_CRPS": selected_score,
            "oracle_CRPS": oracle_score,
            "relative_CRPS_regret": (selected_score - oracle_score) / oracle_score,
            "exact_oracle_selection": selected_B == oracle_B,
            "tokenizer_fit_count": tokenizer_fit, "count_fit_count": count_fit,
            "validation_prediction_count": validation_prediction, "outer_refit_count": outer_refit,
            "T": T, "T_tr": T_tr, "elapsed_seconds_series": time.perf_counter() - started,
            "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "status": "ok", "error": "",
        })
    moving_rows = []
    block = int(cfg["moving_block_sensitivity"]["seasonal_block_length"][item["dataset"]])
    for seed in block_seeds:
        indices = circular_block_indices(
            len(next(iter(score_by_B.values()))), block,
            np.random.default_rng(510_000 + 1009 * int(seed) + item["dataset_index"] * 10000 + item["series_index"]),
        )
        means = {B: float(np.mean(scores[indices])) for B, scores in score_by_B.items()}
        bootstrap_oracle_B = min(means, key=lambda B: (means[B], B))
        bootstrap_oracle_score = means[bootstrap_oracle_B]
        for arm, selected_B in selections.items():
            selected_score = means[selected_B]
            moving_rows.append({
                "dataset": item["dataset"], "series": item["series"], "seed": int(seed),
                "block_length": block, "arm": arm, "selected_B": selected_B,
                "bootstrap_oracle_B": bootstrap_oracle_B, "selected_CRPS": selected_score,
                "bootstrap_oracle_CRPS": bootstrap_oracle_score,
                "relative_CRPS_regret": (selected_score - bootstrap_oracle_score) / bootstrap_oracle_score,
                "status": "ok", "error": "",
            })
    return cv_rows, outer_rows, decision_rows, moving_rows


def load_frozen_decisions(cfg: dict) -> tuple[dict[tuple[str, str], int], dict]:
    root = Path(cfg["frozen_e5_output"])
    decisions_path = root / "real_decisions.csv"
    runs_path = root / "real_runs.csv"
    calibrated_path = root / "calibrated_c.json"
    if not all(path.exists() for path in [decisions_path, runs_path, calibrated_path]):
        raise FileNotFoundError("frozen E-5 artifacts are incomplete")
    calibrated = json.loads(calibrated_path.read_text(encoding="utf-8"))
    if float(calibrated["selected_c"]) != 0.1:
        raise RuntimeError("frozen E-5 c is not 0.1")
    decisions = pd.read_csv(decisions_path)
    full = decisions[np.isclose(decisions["train_fraction"], 1.0)]
    mapping = {(str(row.dataset), str(row.series)): int(row.selected_B) for row in full.itertuples()}
    if len(mapping) != 107:
        raise RuntimeError(f"expected 107 frozen full-prefix decisions, found {len(mapping)}")
    return mapping, {
        "real_decisions_sha256": sha256(decisions_path), "real_runs_sha256": sha256(runs_path),
        "calibrated_c_sha256": sha256(calibrated_path), "selected_c": 0.1,
    }


def gaussian_ar_sample(phi: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    phi = np.asarray(phi, dtype=float)
    burn = 1000
    values = np.zeros(int(n) + burn, dtype=float)
    for index in range(len(phi), len(values)):
        values[index] = float(phi @ values[index - len(phi):index][::-1]) + rng.normal()
    return values[burn:]


def synthetic_w1_score(
    proc, tokenizer, estimator: CountEstimator, values: np.ndarray,
    target_start: int, target_end: int, order: int, max_histories: int,
) -> tuple[float, float]:
    targets = np.arange(max(target_start, order), target_end, dtype=int)
    if len(targets) > max_histories:
        targets = targets[np.linspace(0, len(targets) - 1, max_histories).astype(int)]
    probabilities = np.vstack([
        estimator.predict_proba_one(tokenizer.encode(values[index - order:index]))
        for index in targets
    ])
    centers = tokenizer.centers * tokenizer.scale
    risks = np.empty(len(targets), dtype=float)
    for out_index, target_index in enumerate(targets):
        conditional = proc.true_conditional(values[target_index - order:target_index])
        risks[out_index] = metrics.w1_discrete_vs_analytic(
            centers, probabilities[out_index], conditional, pad=8.0, n_grid=4000
        )
    return float(np.mean(risks)), float(np.max(np.abs(probabilities.sum(axis=1) - 1.0)))


def synthetic_tokenscore(tokenizer, z_train: np.ndarray, B: int, order: int) -> float:
    decoded = tokenizer.decode(z_train)
    # Caller passes the matching raw training segment through the temporary attribute.
    D_hat = float(np.mean(np.abs(tokenizer._b2_raw_train - decoded)))
    contexts = z_train[:-1] if order == 1 else np.array([
        np.ravel_multi_index(tuple(z_train[index - order:index]), (B,) * order)
        for index in range(order, len(z_train))
    ])
    _, counts = np.unique(contexts, return_counts=True)
    pi = counts / counts.sum()
    psi = float(np.sum(pi * np.minimum(1.0, np.sqrt(B / counts))))
    R_raw = float(tokenizer.R * tokenizer.scale)
    return D_hat + 0.1 * R_raw * psi


def synthetic_job(job: tuple[dict, dict, int, bool]) -> list[dict]:
    cfg, spec, seed, smoke = job
    B_grid = list(map(int, cfg["real_domain"]["B"]))
    n_grid = list(map(int, cfg["synthetic_supplement"]["n"]))
    if smoke:
        n_grid = [max(n_grid)]
    order = int(spec["order"])
    phi = np.asarray(spec["phi"] if isinstance(spec["phi"], list) else [spec["phi"]], dtype=float)
    proc = build_process({"kind": spec["kind"], "phi": spec["phi"]})
    train_pool = gaussian_ar_sample(phi, max(n_grid) + order, np.random.default_rng(810_000 + seed + 1000 * order))
    evaluation = gaussian_ar_sample(phi, 256 + order, np.random.default_rng(820_000 + seed + 1000 * order))
    rows = []
    for n in n_grid:
        values = train_pool[: n + order]
        T_tr = n
        e = [int(math.floor(T_tr * (0.4 + 0.2 * r))) for r in range(4)]
        grid_rows = []
        for B in B_grid:
            tokenizer = tail_binner(values[:T_tr], B)
            tokenizer._b2_raw_train = values[:T_tr]
            z_train = tokenizer.encode(values[:T_tr])
            estimator = CountEstimator(B, order=order, alpha=1.0, backoff=True).fit(z_train)
            outer_w1, probability_error = synthetic_w1_score(
                proc, tokenizer, estimator, evaluation, order, len(evaluation), order, 128
            )
            cv_weighted, cv_targets = 0.0, 0
            for r in [1, 2, 3]:
                fold_tokenizer = tail_binner(values[:e[r - 1]], B)
                fold_z = fold_tokenizer.encode(values[:e[r - 1]])
                fold_estimator = CountEstimator(B, order=order, alpha=1.0, backoff=True).fit(fold_z)
                fold_w1, fold_error = synthetic_w1_score(
                    proc, fold_tokenizer, fold_estimator, values, e[r - 1], e[r], order, 64
                )
                actual = min(64, e[r] - max(e[r - 1], order))
                cv_weighted += fold_w1 * actual
                cv_targets += actual
                probability_error = max(probability_error, fold_error)
            inner_end = int(math.floor(0.8 * T_tr))
            inner_tokenizer = tail_binner(values[:inner_end], B)
            inner_z = inner_tokenizer.encode(values[:inner_end])
            inner_estimator = CountEstimator(B, order=order, alpha=1.0, backoff=True).fit(inner_z)
            inner_w1, inner_error = synthetic_w1_score(
                proc, inner_tokenizer, inner_estimator, values, inner_end, T_tr, order, 64
            )
            grid_rows.append({
                "B": B, "outer_est_W1": outer_w1, "CV3_est_W1": cv_weighted / cv_targets,
                "inner_holdout20_est_W1": inner_w1,
                "TokenScore": synthetic_tokenscore(tokenizer, z_train, B, order),
                "probability_sum_max_abs_error": max(probability_error, inner_error),
            })
        grid = pd.DataFrame(grid_rows)
        oracle_B = choose_smallest(grid.rename(columns={"outer_est_W1": "score"}), "score")
        oracle_w1 = float(grid.loc[grid["B"] == oracle_B, "outer_est_W1"].iloc[0])
        selections = {
            "TokenScore": choose_smallest(grid, "TokenScore"),
            "CV3": choose_smallest(grid, "CV3_est_W1"),
            "inner_holdout20": choose_smallest(grid, "inner_holdout20_est_W1"),
            "fixed_32": 32, "fixed_64": 64, "fixed_256": 256, "oracle": oracle_B,
        }
        for arm, selected_B in selections.items():
            selected_w1 = float(grid.loc[grid["B"] == selected_B, "outer_est_W1"].iloc[0])
            rows.append({
                "process": spec["name"], "order": order, "n": int(n), "seed": int(seed),
                "arm": arm, "selected_B": int(selected_B), "oracle_B": oracle_B,
                "selected_est_W1": selected_w1, "oracle_est_W1": oracle_w1,
                "relative_est_W1_regret": (selected_w1 - oracle_w1) / oracle_w1,
                "probability_sum_max_abs_error": float(grid["probability_sum_max_abs_error"].max()),
                "status": "ok", "error": "",
            })
    return rows


def run_synthetic(cfg: dict, output: Path, workers: int, smoke: bool) -> None:
    seeds = list(range(2)) if smoke else list(range(int(cfg["synthetic_supplement"]["seeds"])))
    jobs = [
        (cfg, spec, seed, smoke)
        for spec in cfg["synthetic_supplement"]["processes"] for seed in seeds
    ]
    rows, errors = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(synthetic_job, job): job for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            try:
                rows.extend(future.result())
            except Exception as exc:
                errors.append({"job": repr(futures[future][1:]), "error": repr(exc), "traceback": traceback.format_exc()})
            print(f"[B2 synthetic] {index}/{len(futures)} errors={len(errors)}", flush=True)
    suffix = "_smoke" if smoke else "_raw"
    atomic_csv(pd.DataFrame(rows), output / f"b2_synthetic{suffix}.csv")
    atomic_csv(pd.DataFrame(errors, columns=["job", "error", "traceback"]), output / f"b2_synthetic_errors{suffix}.csv")
    if errors:
        raise RuntimeError(f"B2 synthetic supplement completed with {len(errors)} errors")


def write_manifest(
    output: Path, cfg_path: Path, cfg: dict, mode: str, evidence: dict,
    frozen: dict, decisions: pd.DataFrame,
) -> None:
    timings = decisions.drop_duplicates(["dataset", "series"])["elapsed_seconds_series"].to_numpy(float)
    rss = decisions.drop_duplicates(["dataset", "series"])["max_rss_mb"].to_numpy(float)
    manifest = {
        "schema_version": 1, "run_id": cfg["run_id"], "status": "COMPLETE", "mode": mode,
        "created_at_utc": utc_now(), "config_sha256": sha256(cfg_path),
        "source_sha256": sha256(Path(__file__)), "dataset_evidence": evidence,
        "frozen_E5_evidence": frozen,
        "timing_seconds_series": {
            "p50": float(np.quantile(timings, 0.5)), "p95": float(np.quantile(timings, 0.95)),
        },
        "max_rss_mb": {"p50": float(np.quantile(rss, 0.5)), "p95": float(np.quantile(rss, 0.95))},
        "fold_formula": cfg["nested_cv"]["break_formula"],
        "environment": {
            "host": socket.gethostname(), "platform": platform.platform(),
            "python": sys.version, "executable": sys.executable,
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        },
        "registered_config": cfg,
    }
    (output / "b2_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    (output / "b2_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def run_real(cfg_path: Path, output: Path, workers: int, smoke: bool) -> None:
    cfg = read_yaml(cfg_path)
    validate_config(cfg)
    e5_cfg = read_yaml(ROOT / cfg["frozen_e5_config"])
    series, dataset_evidence = load_series(e5_cfg)
    frozen_decisions, frozen_evidence = load_frozen_decisions(cfg)
    if smoke:
        series = sorted(series, key=lambda item: len(item["values"]), reverse=True)[:2]
        block_seeds = cfg["moving_block_sensitivity"]["seed_values"][:2]
    else:
        block_seeds = cfg["moving_block_sensitivity"]["seed_values"]
    jobs = [
        (cfg, item, frozen_decisions[(item["dataset"], item["series"])], block_seeds, smoke)
        for item in series
    ]
    cv_rows, outer_rows, decision_rows, moving_rows, errors = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(real_series_job, job): job for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            try:
                cv, outer, decisions, moving = future.result()
                cv_rows.extend(cv)
                outer_rows.extend(outer)
                decision_rows.extend(decisions)
                moving_rows.extend(moving)
            except Exception as exc:
                errors.append({
                    "dataset": job[1]["dataset"], "series": job[1]["series"],
                    "error": repr(exc), "traceback": traceback.format_exc(),
                })
            print(f"[B2 real] {index}/{len(futures)} errors={len(errors)}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if smoke else "_raw"
    cv = pd.DataFrame(cv_rows)
    outer = pd.DataFrame(outer_rows)
    decisions = pd.DataFrame(decision_rows)
    moving = pd.DataFrame(moving_rows)
    atomic_csv(cv, output / f"b2_cv{suffix}.csv")
    atomic_csv(outer, output / f"b2_outer{suffix}.csv")
    atomic_csv(decisions, output / f"b2_decisions{suffix}.csv")
    atomic_csv(moving, output / f"b2_moving_block{suffix}.csv")
    atomic_csv(pd.DataFrame(errors, columns=["dataset", "series", "error", "traceback"]), output / f"b2_errors{suffix}.csv")
    if len(decisions):
        write_manifest(output, cfg_path, cfg, "smoke" if smoke else "full", dataset_evidence, frozen_evidence, decisions)
    if errors:
        raise RuntimeError(f"B2 completed with {len(errors)} series errors")
    run_synthetic(cfg, output, workers, smoke)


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
        frozen, evidence = load_frozen_decisions(cfg)
        print(json.dumps({"valid": True, "n_frozen_decisions": len(frozen), **evidence}, indent=2))
        return
    output = (args.output or Path(cfg["execution"]["output_root"])).resolve()
    run_real(cfg_path, output, int(args.workers or cfg["execution"]["workers"]), args.command == "smoke")


if __name__ == "__main__":
    main()
