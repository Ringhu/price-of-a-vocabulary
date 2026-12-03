#!/usr/bin/env python3
"""Preregistered E-5 TokenScore and E-11 five-fraction runner."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import optimize
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tsrd_lab"))

from tsrd.estimators import CountEstimator  # noqa: E402
from tsrd.tokenizers import UniformBinner, fit_scale  # noqa: E402

DEFAULT_CONFIG = ROOT / "tsrd_lab/configs/e5_e11_tokenscore.yaml"


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_hash() -> str:
    injected = os.environ.get("TSRD_SOURCE_GIT_HASH")
    if injected:
        return injected
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "no Git metadata; set TSRD_SOURCE_GIT_HASH when running from a copy without .git"
        ) from exc


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_yaml(path: Path, value: dict) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def validate_config(cfg_path: Path, cfg: dict) -> None:
    if cfg_path.name != "e5_e11_tokenscore.yaml":
        raise RuntimeError("unexpected E-5/E-11 config filename")
    if cfg["status"] != "preregistered_frozen_before_any_e5_or_e11_result":
        raise RuntimeError("E-5/E-11 protocol is not frozen before results")
    disclosure = cfg["legacy_disclosure"]
    if not disclosure["prior_real_data_B_sweeps_observed"]:
        raise RuntimeError("legacy real-data B sweeps must be disclosed")
    if disclosure["prior_TokenScore_values_observed"] or disclosure["prior_five_fraction_n0_fit_observed"]:
        raise RuntimeError("protocol claims results existed before the freeze")
    B_values = list(map(int, cfg["tokenizer_candidates"]["B"]))
    if B_values != [8, 16, 32, 64, 128, 256, 512, 1024]:
        raise RuntimeError("TokenScore candidate B grid drifted")
    token = cfg["tokenscore"]
    if token["formula"] != "D_hat_out_plus_c_times_R_times_Psi_hat_n":
        raise RuntimeError("TokenScore formula drifted")
    if token["c"]["calibration_data"] != "synthetic_only" or not token["c"]["frozen_before_real_evaluation"]:
        raise RuntimeError("TokenScore c must be calibrated synthetically then frozen")
    if list(map(float, token["c"]["train_fractions"])) != [0.1, 0.3, 1.0]:
        raise RuntimeError("synthetic c-calibration fractions drifted")
    e5 = cfg["E5"]
    if float(e5["numeric_threshold"]) != 0.05:
        raise RuntimeError("E-5 numeric threshold drifted")
    if e5["pass_rule"] != "median_relative_CRPS_regret_less_than_or_equal_to_0.05":
        raise RuntimeError("E-5 pass rule drifted")
    if e5["inference"]["bootstrap_unit"] != "dataset":
        raise RuntimeError("E-5 bootstrap must preserve dataset-level dependence")
    if list(map(int, cfg["E11"]["fractions_percent"])) != [1, 3, 10, 30, 100]:
        raise RuntimeError("E-11 requires exactly five frozen fractions")
    if float(cfg["E11"]["stability_rule"]["CI_upper_divided_by_CI_lower_max"]) != 100.0:
        raise RuntimeError("E-11 stability rule drifted")
    if len(cfg["evaluation"]["real_datasets"]) != 3:
        raise RuntimeError("E-5/E-11 requires the frozen 107-series benchmark")


def dataset_columns(spec: dict, frame: pd.DataFrame) -> list[str]:
    candidates = [str(column) for column in frame.columns if str(column).lower() != "date"]
    rule = str(spec["columns"])
    if rule == "all_7_non_date_columns":
        if len(candidates) != 7:
            raise RuntimeError(f"expected seven ETTh1 domains, found {len(candidates)}")
        return candidates
    if rule == "sample_50_without_replacement_seed_42":
        if len(candidates) < 50:
            raise RuntimeError(f"dataset {spec['name']} has fewer than 50 series")
        rng = np.random.default_rng(42)
        return [str(value) for value in rng.choice(candidates, size=50, replace=False)]
    raise RuntimeError(f"unknown series-selection rule: {rule}")


def validate_real_datasets(cfg: dict, load_values: bool = False) -> tuple[list[dict], dict]:
    series = []
    evidence = {}
    for dataset_index, spec in enumerate(cfg["evaluation"]["real_datasets"]):
        path = Path(spec["path"])
        if not path.exists():
            raise FileNotFoundError(f"missing authoritative dataset: {path}")
        observed_hash = sha256(path)
        if observed_hash != spec["sha256"]:
            raise RuntimeError(f"dataset hash drifted: {spec['name']}")
        frame = pd.read_csv(path)
        columns = dataset_columns(spec, frame)
        evidence[spec["name"]] = {
            "path": str(path), "sha256": observed_hash, "columns": columns,
        }
        for series_index, column in enumerate(columns):
            item = {
                "dataset_index": dataset_index,
                "dataset": str(spec["name"]),
                "series_index": series_index,
                "series": column,
                "path": str(path),
            }
            if load_values:
                values = frame[column].to_numpy(dtype=float)
                if not np.all(np.isfinite(values)):
                    values = pd.Series(values).ffill().bfill().to_numpy(dtype=float)
                item["values"] = values
            series.append(item)
    if len(series) != 107:
        raise RuntimeError(f"frozen benchmark requires 107 series, found {len(series)}")
    return series, evidence


def real_fractions(cfg: dict) -> list[float]:
    values = list(map(float, cfg["E5"]["real_train_fractions"]))
    values.extend(float(value) / 100.0 for value in cfg["E11"]["fractions_percent"])
    return sorted(set(values))


def enumerate_real_jobs(cfg: dict, series: list[dict]) -> list[dict]:
    jobs = []
    for item in series:
        for fraction in real_fractions(cfg):
            jobs.append(
                {
                    "job_id": f"real|{item['dataset']}|{item['series']}|f{fraction:.2f}",
                    "dataset_index": int(item["dataset_index"]),
                    "dataset": item["dataset"],
                    "series_index": int(item["series_index"]),
                    "series": item["series"],
                    "train_fraction": fraction,
                }
            )
    return jobs


def source_hashes(cfg_path: Path) -> dict:
    paths = [
        cfg_path,
        ROOT / "tsrd_lab/experiments/run_e5_e11_tokenscore.py",
        ROOT / "tsrd_lab/tsrd/tokenizers.py",
        ROOT / "tsrd_lab/tsrd/estimators.py",
        ROOT / "tsrd_lab/tsrd/metrics.py",
    ]
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def preregister(cfg_path: Path, cfg: dict, output: Path) -> None:
    validate_config(cfg_path, cfg)
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("real_runs_shard*.csv")) or (output / "calibrated_c.json").exists():
        raise RuntimeError("cannot preregister after E-5/E-11 results exist")
    if (output / "manifest.yaml").exists():
        raise RuntimeError("E-5/E-11 manifest already exists")
    series, datasets = validate_real_datasets(cfg)
    jobs = pd.DataFrame(enumerate_real_jobs(cfg, series))
    atomic_csv(jobs, output / "real_jobs.csv")
    manifest = {
        "schema_version": 1,
        "run_id": cfg["run_id"],
        "experiment": cfg["experiment"],
        "status": "PREREGISTERED_BEFORE_E5_E11_RESULTS",
        "registered_at_utc": utc_now(),
        "source_git_hash": git_hash(),
        "config_path": str(cfg_path.relative_to(ROOT)),
        "config_sha256": sha256(cfg_path),
        "source_file_sha256": source_hashes(cfg_path),
        "dataset_evidence": datasets,
        "resolved": {
            "B": list(map(int, cfg["tokenizer_candidates"]["B"])),
            "real_fractions": real_fractions(cfg),
            "n_series": len(series),
            "n_real_jobs": len(jobs),
            "E5_numeric_threshold": float(cfg["E5"]["numeric_threshold"]),
            "E11_fractions_percent": list(map(int, cfg["E11"]["fractions_percent"])),
        },
        "environment": {
            "host": socket.gethostname(), "platform": platform.platform(),
            "python": sys.version, "executable": sys.executable,
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        },
        "registered_config": cfg,
    }
    write_yaml(output / "manifest.yaml", manifest)
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"output": str(output), "real_jobs": len(jobs)}, indent=2))


def verify_registration(cfg_path: Path, output: Path) -> dict:
    path = output / "manifest.json"
    if not path.exists():
        raise RuntimeError("run preregister before calibration or real evaluation")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["config_sha256"] != sha256(cfg_path):
        raise RuntimeError("registered config hash drifted")
    if manifest["source_git_hash"] != git_hash():
        raise RuntimeError("execution source hash drifted")
    expected_hashes = source_hashes(cfg_path)
    if manifest["source_file_sha256"] != expected_hashes:
        raise RuntimeError("registered source file hashes drifted")
    return manifest


def chronological_split(values: np.ndarray, train_fraction: float, holdout_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    n_eval = int(math.floor(len(values) * holdout_fraction))
    n_pool = len(values) - n_eval
    n_train = max(4, int(math.floor(n_pool * train_fraction)))
    if n_train > n_pool:
        raise RuntimeError("training fraction exceeds chronological pool")
    return values[:n_train], values[n_pool:]


def tail_binner(x_train: np.ndarray, B: int) -> UniformBinner:
    scale = fit_scale(x_train, "meanabs")
    radius = float(np.quantile(np.abs(x_train / scale), 1.0 - 1.0 / B))
    if not np.isfinite(radius) or radius <= 0:
        raise RuntimeError("invalid 1/B tail radius")
    return UniformBinner(B=B, R=radius, scale_method="meanabs").fit(x_train)


def occupancy_psi(tokens: np.ndarray, B: int, order: int) -> float:
    if order != 1:
        raise RuntimeError("this frozen TokenScore implementation requires order=1")
    contexts = np.asarray(tokens[:-1], dtype=np.int64)
    counts = np.bincount(contexts, minlength=B).astype(float)
    n = counts.sum()
    if n <= 0:
        raise RuntimeError("empty context sample")
    occupied = counts > 0
    return float(np.sum((counts[occupied] / n) * np.minimum(1.0, np.sqrt(B / counts[occupied]))))


def crps_per_point(centers: np.ndarray, probabilities: np.ndarray, targets: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    cumulative = np.cumsum(probabilities, axis=1)
    self_term = np.sum(
        probabilities * centers[None, :] * (2.0 * cumulative - probabilities - 1.0), axis=1
    )
    point_term = np.sum(probabilities * np.abs(centers[None, :] - targets[:, None]), axis=1)
    return point_term - self_term


def evaluate_B(x_train: np.ndarray, x_eval: np.ndarray, B: int, cfg: dict) -> dict:
    tokenizer = tail_binner(x_train, B)
    z_train = tokenizer.encode(x_train)
    z_eval = tokenizer.encode(x_eval)
    order = int(cfg["estimator"]["order"])
    estimator = CountEstimator(
        B, order=order, alpha=float(cfg["estimator"]["alpha"]),
        backoff=bool(cfg["estimator"]["backoff"]),
    ).fit(z_train)
    probabilities, _ = estimator.predict_proba(z_eval)
    targets = x_eval[order:order + len(probabilities)]
    centers = tokenizer.centers * tokenizer.scale
    crps = float(np.mean(crps_per_point(centers, probabilities, targets)))
    decoded_train = tokenizer.decode(z_train)
    D_hat = float(np.mean(np.abs(x_train - decoded_train)))
    R = float(tokenizer.R * tokenizer.scale)
    psi = occupancy_psi(z_train, B, order)
    return {
        "B": B,
        "n_train": len(x_train),
        "n_eval": len(targets),
        "raw_CRPS": crps,
        "D_hat_out": D_hat,
        "R_raw": R,
        "Psi_hat_n": psi,
        "R_times_Psi": R * psi,
        "scale": float(tokenizer.scale),
        "R_scaled": float(tokenizer.R),
        "n_visited_contexts": estimator.n_visited_contexts(),
    }


def evaluate_grid(x_train: np.ndarray, x_eval: np.ndarray, cfg: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [evaluate_B(x_train, x_eval, int(B), cfg) for B in cfg["tokenizer_candidates"]["B"]]
    )


def synthetic_values(spec: dict, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    kind = spec["kind"]
    phi = np.asarray(spec["phi"], dtype=float)
    if kind not in {"ar1", "ar2", "heavytail_ar1"}:
        raise RuntimeError(f"unknown synthetic calibration process: {kind}")
    roots = np.roots(np.concatenate(([1.0], -phi)))
    if np.any(np.abs(roots) >= 1.0):
        raise RuntimeError(f"nonstationary synthetic calibration process: {spec['name']}")
    length = int(spec["length"])
    burn = 1000
    values = np.zeros(length + burn, dtype=float)
    for index in range(len(phi), len(values)):
        history = values[index - len(phi):index][::-1]
        if kind == "heavytail_ar1":
            innovation = float(spec["innovation_scale"]) * rng.standard_t(float(spec["df"]))
        else:
            innovation = rng.normal(0.0, float(spec["sigma"]))
        values[index] = float(phi @ history) + innovation
    return values[burn:]


def choose_B(frame: pd.DataFrame, value_column: str) -> int:
    ordered = frame.sort_values([value_column, "B"], ascending=[True, True])
    return int(ordered.iloc[0]["B"])


def relative_regret(frame: pd.DataFrame, selected_B: int) -> tuple[int, float, float, float]:
    oracle_B = choose_B(frame, "raw_CRPS")
    selected_crps = float(frame.loc[frame["B"] == selected_B, "raw_CRPS"].iloc[0])
    oracle_crps = float(frame.loc[frame["B"] == oracle_B, "raw_CRPS"].iloc[0])
    regret = (selected_crps - oracle_crps) / oracle_crps
    return oracle_B, selected_crps, oracle_crps, float(regret)


def calibrate_c(cfg_path: Path, cfg: dict, output: Path) -> dict:
    verify_registration(cfg_path, output)
    if list(output.glob("real_runs_shard*.csv")):
        raise RuntimeError("cannot calibrate c after real E-5/E-11 results exist")
    if (output / "calibrated_c.json").exists():
        raise RuntimeError("calibrated c is already frozen")
    rows = []
    holdout = float(cfg["evaluation"]["holdout_fraction"])
    for process_index, spec in enumerate(cfg["tokenscore"]["c"]["synthetic_processes"]):
        for seed in cfg["tokenscore"]["c"]["seeds"]:
            values = synthetic_values(spec, int(seed))
            for fraction in cfg["tokenscore"]["c"]["train_fractions"]:
                x_train, x_eval = chronological_split(values, float(fraction), holdout)
                frame = evaluate_grid(x_train, x_eval, cfg)
                frame.insert(0, "process_index", process_index)
                frame.insert(1, "process", spec["name"])
                frame.insert(2, "seed", int(seed))
                frame.insert(3, "train_fraction", float(fraction))
                rows.extend(frame.to_dict("records"))
    runs = pd.DataFrame(rows)
    atomic_csv(runs, output / "calibration_runs.csv")
    summaries = []
    decisions = []
    keys = ["process_index", "process", "seed", "train_fraction"]
    for c in map(float, cfg["tokenscore"]["c"]["candidate_grid"]):
        regrets = []
        for key, frame in runs.groupby(keys, sort=False):
            scored = frame.copy()
            scored["TokenScore"] = scored["D_hat_out"] + c * scored["R_times_Psi"]
            selected_B = choose_B(scored, "TokenScore")
            oracle_B, selected_crps, oracle_crps, regret = relative_regret(scored, selected_B)
            decisions.append(
                {
                    **dict(zip(keys, key)), "c": c, "selected_B": selected_B,
                    "oracle_B": oracle_B, "selected_CRPS": selected_crps,
                    "oracle_CRPS": oracle_crps, "relative_CRPS_regret": regret,
                }
            )
            regrets.append(regret)
        summaries.append(
            {
                "c": c, "median_relative_CRPS_regret": float(np.median(regrets)),
                "mean_relative_CRPS_regret": float(np.mean(regrets)),
            }
        )
    summary = pd.DataFrame(summaries).sort_values(
        ["median_relative_CRPS_regret", "c"], ascending=[True, True]
    )
    selected = summary.iloc[0]
    result = {
        "status": "CALIBRATED_C_FROZEN_BEFORE_REAL_EVALUATION",
        "selected_c": float(selected["c"]),
        "selection_rule": cfg["tokenscore"]["c"]["selection"],
        "median_relative_CRPS_regret": float(selected["median_relative_CRPS_regret"]),
        "n_synthetic_scenarios": int(len(runs.groupby(keys))),
        "config_sha256": sha256(cfg_path),
        "source_git_hash": git_hash(),
        "created_at_utc": utc_now(),
    }
    atomic_csv(pd.DataFrame(decisions), output / "calibration_decisions.csv")
    atomic_csv(summary, output / "calibration_c_summary.csv")
    write_json(output / "calibrated_c.json", result)
    write_yaml(output / "calibrated_c.yaml", result)
    return result


def load_frozen_c(cfg_path: Path, output: Path) -> dict:
    path = output / "calibrated_c.json"
    if not path.exists():
        raise RuntimeError("calibrate and freeze c before real evaluation")
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["status"] != "CALIBRATED_C_FROZEN_BEFORE_REAL_EVALUATION":
        raise RuntimeError("calibrated c is not frozen")
    if result["config_sha256"] != sha256(cfg_path) or result["source_git_hash"] != git_hash():
        raise RuntimeError("calibrated c provenance drifted")
    return result


def real_series_map(cfg: dict) -> dict[tuple[str, str], np.ndarray]:
    series, _ = validate_real_datasets(cfg, load_values=True)
    return {(item["dataset"], item["series"]): item["values"] for item in series}


def run_real_shard(
    cfg_path: Path, cfg: dict, output: Path, shard_index: int, num_shards: int
) -> None:
    verify_registration(cfg_path, output)
    frozen_c = load_frozen_c(cfg_path, output)
    c = float(frozen_c["selected_c"])
    jobs = pd.read_csv(output / "real_jobs.csv")
    selected = jobs.iloc[shard_index::num_shards]
    path = output / f"real_runs_shard{shard_index}.csv"
    existing_frame = pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()
    completed = set(existing_frame.get("job_id", pd.Series(dtype=str)).astype(str))
    rows = existing_frame.to_dict("records")
    lock_handle = (output / f"real_shard{shard_index}.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"real shard {shard_index} already has a writer") from exc
    values_by_series = real_series_map(cfg)
    holdout = float(cfg["evaluation"]["holdout_fraction"])
    print(f"[E5/E11 shard {shard_index}] total={len(selected)} existing={len(completed)}", flush=True)
    try:
        for job in selected.itertuples(index=False):
            if str(job.job_id) in completed:
                continue
            started = time.perf_counter()
            try:
                values = values_by_series[(str(job.dataset), str(job.series))]
                x_train, x_eval = chronological_split(values, float(job.train_fraction), holdout)
                frame = evaluate_grid(x_train, x_eval, cfg)
                frame["TokenScore"] = frame["D_hat_out"] + c * frame["R_times_Psi"]
                for record in frame.to_dict("records"):
                    rows.append(
                        {
                            **job._asdict(), **record, "calibrated_c": c,
                            "status": "ok", "error": "", "traceback": "",
                            "elapsed_seconds_job": time.perf_counter() - started,
                        }
                    )
            except Exception as exc:
                rows.append(
                    {
                        **job._asdict(), "B": np.nan, "calibrated_c": c,
                        "status": "error", "error": repr(exc),
                        "traceback": traceback.format_exc(limit=12),
                        "elapsed_seconds_job": time.perf_counter() - started,
                    }
                )
            completed.add(str(job.job_id))
            if len(completed) % 5 == 0 or len(completed) == len(selected):
                atomic_csv(pd.DataFrame(rows), path)
                print(
                    f"[E5/E11 shard {shard_index}] {len(completed)}/{len(selected)} "
                    f"last={job.job_id}", flush=True,
                )
    finally:
        fcntl.flock(lock_handle, fcntl.LOCK_UN)
        lock_handle.close()


def dataset_bootstrap_median(
    frame: pd.DataFrame, value: str, replicates: int, seed: int
) -> np.ndarray:
    datasets = np.array(sorted(frame["dataset"].unique()), dtype=object)
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=float)
    for replicate in range(replicates):
        sampled = rng.choice(datasets, size=len(datasets), replace=True)
        pieces = [frame[frame["dataset"] == dataset][value].to_numpy(dtype=float) for dataset in sampled]
        draws[replicate] = float(np.median(np.concatenate(pieces)))
    return draws


def fit_n0(frame: pd.DataFrame, exponent: float) -> dict:
    ordered = frame.sort_values("n_train")
    n = ordered["n_train"].to_numpy(dtype=float)
    B = ordered["oracle_B"].to_numpy(dtype=float)
    if len(n) != 5 or len(np.unique(n)) != 5:
        raise RuntimeError("E-11 n0 fit requires five distinct sample sizes")

    def residual(params: np.ndarray) -> np.ndarray:
        log_a, log_n0 = params
        return log_a + exponent * np.log(n + np.exp(log_n0)) - np.log(B)

    initial_n0 = max(1.0, float(np.median(n)))
    result = optimize.least_squares(
        residual,
        x0=np.array([float(np.mean(np.log(B) - exponent * np.log(n + initial_n0))), np.log(initial_n0)]),
        bounds=(np.array([-30.0, np.log(1.0e-6)]), np.array([30.0, np.log(float(n.max()) * 1.0e6)])),
        xtol=1.0e-12, ftol=1.0e-12, gtol=1.0e-12, max_nfev=5000,
    )
    fitted = np.exp(result.x[0]) * (n + np.exp(result.x[1])) ** exponent
    return {
        "a": float(np.exp(result.x[0])),
        "n0": float(np.exp(result.x[1])),
        "rmse_log_B": float(np.sqrt(np.mean((np.log(fitted) - np.log(B)) ** 2))),
        "optimizer_success": bool(result.success),
        "optimizer_status": int(result.status),
    }


def aggregate(cfg_path: Path, cfg: dict, output: Path) -> dict:
    manifest = verify_registration(cfg_path, output)
    frozen_c = load_frozen_c(cfg_path, output)
    shard_paths = sorted(output.glob("real_runs_shard*.csv"))
    if len(shard_paths) != int(cfg["execution"]["num_shards"]):
        raise RuntimeError("not all E-5/E-11 shard outputs exist")
    runs = pd.concat([pd.read_csv(path) for path in shard_paths], ignore_index=True)
    errors = runs[runs["status"] != "ok"]
    if len(errors):
        raise RuntimeError(f"E-5/E-11 has {len(errors)} error rows")
    expected_jobs = pd.read_csv(output / "real_jobs.csv")
    B_values = list(map(int, cfg["tokenizer_candidates"]["B"]))
    counts = runs.groupby("job_id")["B"].agg(lambda values: set(map(int, values)))
    if len(counts) != len(expected_jobs) or not all(values == set(B_values) for values in counts):
        raise RuntimeError("E-5/E-11 job-by-B coverage is incomplete")
    decisions = []
    for job_id, frame in runs.groupby("job_id", sort=False):
        selected_B = choose_B(frame, "TokenScore")
        oracle_B, selected_crps, oracle_crps, regret = relative_regret(frame, selected_B)
        first = frame.iloc[0]
        decisions.append(
            {
                "job_id": job_id, "dataset": first["dataset"], "series": str(first["series"]),
                "train_fraction": float(first["train_fraction"]), "n_train": int(first["n_train"]),
                "selected_B": selected_B, "oracle_B": oracle_B,
                "selected_CRPS": selected_crps, "oracle_CRPS": oracle_crps,
                "relative_CRPS_regret": regret,
            }
        )
    decisions_frame = pd.DataFrame(decisions)
    atomic_csv(runs, output / "real_runs.csv")
    atomic_csv(decisions_frame, output / "real_decisions.csv")

    e5_fractions = set(map(float, cfg["E5"]["real_train_fractions"]))
    e5 = decisions_frame[decisions_frame["train_fraction"].isin(e5_fractions)].copy()
    inference = cfg["E5"]["inference"]
    bootstrap = dataset_bootstrap_median(
        e5, "relative_CRPS_regret", int(inference["replicates"]), int(inference["seed"])
    )
    alpha = 1.0 - float(inference["confidence"])
    e5_ci = np.quantile(bootstrap, [alpha / 2.0, 1.0 - alpha / 2.0])
    e5_median = float(np.median(e5["relative_CRPS_regret"]))
    e5_passed = bool(e5_median <= float(cfg["E5"]["numeric_threshold"]))
    atomic_csv(
        pd.DataFrame({"replicate": np.arange(len(bootstrap)), "median_relative_CRPS_regret": bootstrap}),
        output / "e5_dataset_bootstrap.csv",
    )
    e5_result = {
        "signal": cfg["E5"]["signal"],
        "status": "CONFIRMED_APPENDIX" if e5_passed else "NOT_CONFIRMED_APPENDIX",
        "passed": e5_passed,
        "numeric_threshold": float(cfg["E5"]["numeric_threshold"]),
        "median_relative_CRPS_regret": e5_median,
        "mean_relative_CRPS_regret": float(np.mean(e5["relative_CRPS_regret"])),
        "ci95_median_relative_CRPS_regret": list(map(float, e5_ci)),
        "n_series_fraction_cells": len(e5),
        "bootstrap_unit": "dataset",
        "calibrated_c": float(frozen_c["selected_c"]),
        "limitation": cfg["E5"]["limitation"],
    }

    e11_fractions = {float(value) / 100.0 for value in cfg["E11"]["fractions_percent"]}
    e11 = decisions_frame[decisions_frame["train_fraction"].isin(e11_fractions)].copy()
    fits = []
    exponent = 1.0 / (float(cfg["E11"]["d"]) + 2.0)
    for (dataset, series), frame in e11.groupby(["dataset", "series"], sort=False):
        fit = fit_n0(frame, exponent)
        fits.append({"dataset": dataset, "series": series, **fit})
    fits_frame = pd.DataFrame(fits)
    atomic_csv(fits_frame, output / "e11_series_n0_fits.csv")
    e11_cfg = cfg["E11"]
    n0_bootstrap = dataset_bootstrap_median(
        fits_frame, "n0", int(e11_cfg["bootstrap_replicates"]), int(e11_cfg["bootstrap_seed"])
    )
    alpha11 = 1.0 - float(e11_cfg["confidence"])
    n0_ci = np.quantile(n0_bootstrap, [alpha11 / 2.0, 1.0 - alpha11 / 2.0])
    atomic_csv(
        pd.DataFrame({"replicate": np.arange(len(n0_bootstrap)), "median_n0": n0_bootstrap}),
        output / "e11_dataset_bootstrap.csv",
    )
    stable = bool(
        np.all(np.isfinite(n0_ci))
        and n0_ci[0] > 0
        and n0_ci[1] / n0_ci[0]
        <= float(e11_cfg["stability_rule"]["CI_upper_divided_by_CI_lower_max"])
    )
    monotone = []
    for _, frame in e11.groupby(["dataset", "series"]):
        ordered = frame.sort_values("n_train")
        monotone.append(bool(np.all(np.diff(ordered["oracle_B"].to_numpy(dtype=float)) >= 0)))
    e11_result = {
        "status": "NUMERIC_N0_STABLE" if stable else "QUALITATIVE_REMARK_ONLY",
        "five_fraction_protocol_complete": True,
        "fractions_percent": list(map(int, e11_cfg["fractions_percent"])),
        "n_series": len(fits_frame),
        "fraction_of_series_with_nondecreasing_oracle_B": float(np.mean(monotone)),
        "median_n0": float(np.median(fits_frame["n0"])) if stable else None,
        "ci95_median_n0": list(map(float, n0_ci)) if stable else None,
        "diagnostic_unreported_n0_ci": list(map(float, n0_ci)),
        "CI_upper_divided_by_CI_lower": float(n0_ci[1] / n0_ci[0]),
        "numeric_n0_report_allowed": stable,
        "unstable_action": e11_cfg["unstable_action"],
    }
    result = {
        "status": "COMPLETE",
        "created_at_utc": utc_now(),
        "source_git_hash": git_hash(),
        "config_sha256": sha256(cfg_path),
        "n_expected_jobs": len(expected_jobs),
        "n_complete_jobs": len(counts),
        "n_error_rows": 0,
        "E5": e5_result,
        "E11": e11_result,
    }
    write_json(output / "e5_verdict.json", e5_result)
    write_json(output / "e11_result.json", e11_result)
    write_json(output / "completion.json", result)
    manifest.update({"status": "COMPLETE", "completed_at_utc": utc_now(), "result": result})
    write_yaml(output / "manifest.yaml", manifest)
    write_json(output / "manifest.json", manifest)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=["validate", "preregister", "calibrate", "run-real-shard", "aggregate"]
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    args = parser.parse_args()
    cfg_path = args.config.resolve()
    cfg = read_yaml(cfg_path)
    validate_config(cfg_path, cfg)
    output = (args.output or Path(cfg["execution"]["output_root"])).resolve()
    if args.command == "validate":
        print(json.dumps({"valid": True, "config_sha256": sha256(cfg_path)}, indent=2))
    elif args.command == "preregister":
        preregister(cfg_path, cfg, output)
    elif args.command == "calibrate":
        print(json.dumps(calibrate_c(cfg_path, cfg, output), indent=2))
    elif args.command == "run-real-shard":
        if args.shard_index is None or args.num_shards is None:
            parser.error("run-real-shard requires --shard-index and --num-shards")
        if not 0 <= args.shard_index < args.num_shards:
            parser.error("shard index must be in [0, num-shards)")
        if args.num_shards != int(cfg["execution"]["num_shards"]):
            parser.error("num-shards must match the frozen config")
        run_real_shard(cfg_path, cfg, output, args.shard_index, args.num_shards)
    elif args.command == "aggregate":
        print(json.dumps(aggregate(cfg_path, cfg, output), indent=2))


if __name__ == "__main__":
    main()
