#!/usr/bin/env python3
"""P15-H96-LTSF: descriptive LTSF re-evaluation of the 70 P15 phase-1 weights.

Reuses the frozen chronos scratch pipeline from ``run_e8_chronos`` (never
modifies it) and the frozen P15 protocol / weights (never modifies them).
For each (dataset, V, seed) checkpoint the runner:

  1. Rebuilds the exact scratch pipeline via ``e8.configure_pipeline`` with the
     P15 base config and the training seed, then loads ``model_state.pt`` with
     ``strict=True``.
  2. Enumerates up to 100 deterministic ``endpoints`` per channel from the
     base-config test split, constrained so ``endpoint - 96 >= 0`` and
     ``endpoint + 336 <= len(values)``.
  3. Calls ``pipeline.predict(contexts, prediction_length=336, num_samples=20,
     limit_prediction_length=False)``, which reduces to 336 sequential 1-step
     samples: each step decodes samples via the chronos tokenizer, appends the
     per-window sample-median to the running context, and generates the next.
  4. Computes normalized CRPS (per-step CRPS averaged over h=1..H, divided by
     train-MAD) at ``H in {96, 192, 336}``.  Also computes z-scored MAE / MSE
     (point prediction = per-step sample median, standardised by the train-set
     mean / std of that channel), reported at the same cutpoints.

Status: descriptive only, no decision line, does not modify any frozen P15
result.
"""
from __future__ import annotations

import argparse
import copy
import json
import socket
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e8_chronos as e8  # frozen upstream, imported never modified
import run_p15_replication as p15  # frozen upstream, imported never modified

PROTOCOL_PATH = HERE / "p15_h96_ltsf.yaml"


# --- I/O helpers ----------------------------------------------------------

def load_protocol(path: Path = PROTOCOL_PATH) -> dict:
    return e8.read_yaml(path)


def validate_protocol(proto: dict, base_cfg: dict, p15_proto: dict) -> None:
    """Guardrails: no result-driven drift, no accidental reuse of a different
    frozen upstream."""
    if proto["status"] != "preregistered_frozen_before_any_result":
        raise RuntimeError("P15-H96-LTSF protocol is not frozen")
    base = proto["base"]
    observed_cfg_sha = e8.sha256(HERE / base["config_file"])
    if observed_cfg_sha != base["config_sha256"]:
        raise RuntimeError(
            "frozen E-8 base config drifted; refusing to run P15-H96-LTSF "
            f"(observed sha256={observed_cfg_sha}, expected={base['config_sha256']})"
        )
    observed_runner_sha = e8.sha256(HERE / base["runner_file"])
    if observed_runner_sha != base["runner_sha256"]:
        raise RuntimeError("frozen E-8 runner drifted; refusing to run P15-H96-LTSF")
    observed_p15_proto_sha = e8.sha256(HERE / base["p15_protocol_file"])
    if observed_p15_proto_sha != base["p15_protocol_sha256"]:
        raise RuntimeError("frozen P15 protocol drifted; refusing to run P15-H96-LTSF")
    observed_p15_runner_sha = e8.sha256(HERE / base["p15_runner_file"])
    if observed_p15_runner_sha != base["p15_runner_sha256"]:
        raise RuntimeError("frozen P15 runner drifted; refusing to run P15-H96-LTSF")
    ltsf = proto["ltsf"]
    if int(ltsf["lookback"]) != 96:
        raise RuntimeError("LTSF lookback must be 96 (frozen)")
    if int(ltsf["H_max"]) != 336:
        raise RuntimeError("LTSF H_max must be 336 (frozen)")
    if list(map(int, ltsf["H_cutpoints"])) != [96, 192, 336]:
        raise RuntimeError("LTSF cutpoints must be [96, 192, 336] (frozen)")
    if int(ltsf["forecast_samples"]) != 20:
        raise RuntimeError("forecast_samples must be 20 (P15 convention)")
    design = proto["design"]
    if list(map(int, design["V_pair"])) != [1024, 4096]:
        raise RuntimeError("V_pair must be [1024, 4096] (P15 convention)")
    if list(map(int, design["seeds"])) != [6301, 6302, 6303, 6304, 6305]:
        raise RuntimeError("seeds must be the P15 phase-1 seeds")
    if set(design["datasets"]) != set(p15_proto["datasets"]["target_full"]):
        raise RuntimeError("dataset list must match the P15 target_full set")
    if int(design["expected_evaluations"]) != 70:
        raise RuntimeError("expected_evaluations must be 70 (7 datasets x 2 V x 5 seeds)")
    boot = proto["contrast"]["bootstrap"]
    if int(boot["replicates"]) != 10000:
        raise RuntimeError("bootstrap.replicates locked to 10000")
    if int(boot["seed"]) != 918281:
        raise RuntimeError("bootstrap.seed locked to 918281 (fixed before the runs)")
    if float(boot["confidence"]) != 0.95:
        raise RuntimeError("bootstrap.confidence locked to 0.95")


# --- Endpoint selection under the LTSF constraint -------------------------

def ltsf_endpoints(values: np.ndarray, base_cfg: dict, lookback: int, h_max: int, target: int) -> np.ndarray:
    """Deterministic evenly-spaced endpoints for the LTSF eval.

    Constraints:
      * endpoint - lookback >= 0        (a full 96-step context precedes it)
      * endpoint + h_max   <= len(values) (a full 336-step target follows it)
      * endpoint in the base-config test split, i.e. >= dev_end

    The candidate range is intersected with those constraints, and ``target``
    endpoints are drawn via ``np.linspace`` on the integer indices (P15
    convention: fixed evenly-spaced coverage, no result-dependent subsampling).
    """
    _, dev_end = e8.split_indices(len(values), base_cfg)
    start = max(int(lookback), int(dev_end))
    stop = int(len(values)) - int(h_max)  # exclusive upper bound for endpoint
    if stop <= start:
        return np.empty(0, dtype=np.int64)
    endpoints = np.arange(start, stop, dtype=np.int64)
    if len(endpoints) > int(target):
        endpoints = endpoints[np.linspace(0, len(endpoints) - 1, int(target), dtype=int)]
    return endpoints


# --- Weight loading -------------------------------------------------------

def _p15_root(proto: dict) -> Path:
    return Path(proto["phase1_weights"]["source_root"])


def _phase1_weight_path(proto: dict, dataset: str, V: int, seed: int) -> Path:
    job_id = f"p15__{dataset}__scratch__V{int(V)}__seed{int(seed)}"
    return _p15_root(proto) / job_id / proto["phase1_weights"]["filename"]


def _phase1_sentinel_path(proto: dict, dataset: str, V: int, seed: int) -> Path:
    job_id = f"p15__{dataset}__scratch__V{int(V)}__seed{int(seed)}"
    return _p15_root(proto) / job_id / proto["phase1_weights"]["sentinel"]


def audit_phase1_weights(proto: dict) -> dict:
    """Count the 70 phase-1 checkpoints. Fails loudly if the count drifts."""
    design = proto["design"]
    datasets = list(design["datasets"])
    seeds = list(map(int, design["seeds"]))
    Vs = list(map(int, design["V_pair"]))
    rows = []
    for dataset in datasets:
        for V in Vs:
            for seed in seeds:
                weight = _phase1_weight_path(proto, dataset, V, seed)
                sentinel = _phase1_sentinel_path(proto, dataset, V, seed)
                rows.append({
                    "dataset": dataset,
                    "V": int(V),
                    "seed": int(seed),
                    "weight_path": str(weight),
                    "weight_exists": bool(weight.exists()),
                    "sentinel_exists": bool(sentinel.exists()),
                    "weight_bytes": int(weight.stat().st_size) if weight.exists() else 0,
                })
    frame = pd.DataFrame(rows)
    total_expected = int(design["expected_evaluations"])
    n_weights = int(frame["weight_exists"].sum())
    n_sentinels = int(frame["sentinel_exists"].sum())
    report = {
        "expected": total_expected,
        "weights_present": n_weights,
        "sentinels_present": n_sentinels,
        "missing": [
            {"dataset": row.dataset, "V": int(row.V), "seed": int(row.seed)}
            for row in frame.itertuples(index=False)
            if not row.weight_exists or not row.sentinel_exists
        ],
        "median_weight_bytes": int(frame["weight_bytes"].median()),
        "checked_at_utc": e8.utc_now(),
        "source_root": str(_p15_root(proto)),
    }
    return report


def _load_weights(pipeline, weight_path: Path, device: str) -> None:
    import torch

    state = torch.load(weight_path, map_location=device, weights_only=True)
    pipeline.model.model.load_state_dict(state, strict=True)


# --- Rollout + metrics ----------------------------------------------------

def _per_step_crps(samples_step: np.ndarray, target: float) -> float:
    """P15's sample_crps re-exported for clarity; identical formula."""
    return e8.sample_crps(samples_step, float(target))


def rollout_channel(
    pipeline,
    values: np.ndarray,
    endpoints: np.ndarray,
    lookback: int,
    h_max: int,
    num_samples: int,
    eval_batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``samples`` of shape (n_windows, num_samples, h_max) and ``targets``
    of shape (n_windows, h_max)."""
    import torch

    n_windows = len(endpoints)
    all_samples = np.empty((n_windows, int(num_samples), int(h_max)), dtype=np.float32)
    all_targets = np.empty((n_windows, int(h_max)), dtype=np.float32)
    for start in range(0, n_windows, int(eval_batch_size)):
        batch_endpoints = endpoints[start:start + int(eval_batch_size)]
        contexts = [
            torch.as_tensor(values[endpoint - int(lookback):endpoint])
            for endpoint in batch_endpoints
        ]
        with torch.no_grad():
            preds = pipeline.predict(
                contexts,
                prediction_length=int(h_max),
                num_samples=int(num_samples),
                limit_prediction_length=False,
            )
        preds_np = preds.detach().cpu().numpy()  # (B, num_samples, h_max)
        for row, endpoint in enumerate(batch_endpoints):
            all_samples[start + row] = preds_np[row]
            all_targets[start + row] = values[endpoint:endpoint + int(h_max)]
    return all_samples, all_targets


def metrics_from_rollout(
    samples: np.ndarray,
    targets: np.ndarray,
    train_mean: float,
    train_std: float,
    train_mad: float,
    cutpoints: list[int],
) -> dict:
    """Compute per-cutpoint normalized CRPS, z-scored MAE, z-scored MSE.

    Convention (frozen in the yaml):
      * normalized CRPS = (1/H) * sum_{h=1..H} sample_crps(samples[:, :, h-1],
        target[h-1]) / train_MAD, averaged first over windows.
      * z-scored MAE   = mean_{h=1..H} |median(samples[:, :, h-1]) - target[h-1]|
        / train_std, using the per-channel train std.
      * z-scored MSE   = mean_{h=1..H} ((median - target) / train_std) ** 2.
    """
    n_windows, num_samples, h_max = samples.shape
    if train_mad <= 0:
        train_mad = 1.0
    if train_std <= 0:
        train_std = 1.0
    # Per-window medians per horizon: shape (n_windows, h_max).
    medians = np.median(samples, axis=1)
    # Per-step CRPS matrix: shape (n_windows, h_max).
    per_step_crps = np.empty((n_windows, h_max), dtype=np.float64)
    for w in range(n_windows):
        for h in range(h_max):
            per_step_crps[w, h] = e8.sample_crps(samples[w, :, h], float(targets[w, h]))
    metrics = {}
    for H in cutpoints:
        if H > h_max:
            raise RuntimeError(f"cutpoint {H} exceeds rollout horizon {h_max}")
        crps_avg = per_step_crps[:, :H].mean(axis=1) / float(train_mad)
        abs_err_z = np.abs(medians[:, :H] - targets[:, :H]) / float(train_std)
        sq_err_z = (abs_err_z ** 2)
        metrics[H] = {
            "normalized_CRPS_per_window": crps_avg,
            "z_MAE_per_window": abs_err_z.mean(axis=1),
            "z_MSE_per_window": sq_err_z.mean(axis=1),
        }
    return metrics


def train_stats(values: np.ndarray, base_cfg: dict) -> tuple[float, float, float]:
    train_end, _ = e8.split_indices(len(values), base_cfg)
    train_values = values[:train_end]
    if len(train_values) == 0:
        return 0.0, 1.0, 1.0
    mean = float(np.mean(train_values))
    std = float(np.std(train_values))
    mad = float(np.mean(np.abs(train_values - mean)))
    if not std > 0:
        std = 1.0
    if not mad > 0:
        mad = 1.0
    return mean, std, mad


# --- Per-checkpoint job ---------------------------------------------------

def evaluate_checkpoint(
    proto: dict,
    base_cfg: dict,
    p15_proto: dict,
    dataset: str,
    V: int,
    seed: int,
    device: str,
    output_root: Path,
    windows_per_channel: int,
    eval_batch_size_override: int | None = None,
) -> dict:
    """Evaluate a single P15 phase-1 checkpoint under the LTSF protocol."""
    import torch

    ltsf = proto["ltsf"]
    lookback = int(ltsf["lookback"])
    h_max = int(ltsf["H_max"])
    cutpoints = [int(H) for H in ltsf["H_cutpoints"]]
    num_samples = int(ltsf["forecast_samples"])
    eval_batch_size = int(
        eval_batch_size_override
        if eval_batch_size_override is not None
        else proto["evaluation"]["eval_batch_size"]
    )
    # Reuse P15's per-dataset configuration.
    cfg = p15.build_dataset_cfg(p15_proto, base_cfg, dataset)
    domains = e8.load_domains(cfg)
    pipeline = e8.configure_pipeline(cfg, "scratch", int(V), int(seed), device)
    weight_path = _phase1_weight_path(proto, dataset, V, seed)
    if not weight_path.exists():
        raise FileNotFoundError(f"phase-1 weight missing: {weight_path}")
    _load_weights(pipeline, weight_path, device)
    # Deterministic eval sampling seed (P15 convention: 700000 + seed).
    torch.manual_seed(700000 + int(seed))
    job_id = f"p15h96__{dataset}__scratch__V{int(V)}__seed{int(seed)}"
    job_dir = output_root / "jobs" / job_id
    if (job_dir / proto["execution"]["resume_marker"]).exists():
        return {"status": "already_done", "job_id": job_id}
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / proto["execution"]["resume_stub"]).write_text(
        f"{e8.utc_now()}\n", encoding="ascii"
    )
    channel_rows = []
    per_channel_seconds = []
    start_time = time.monotonic()
    for domain, values in domains.items():
        channel = domain.split("/", 1)[1]
        train_mean, train_std, train_mad = train_stats(values, cfg)
        endpoints = ltsf_endpoints(values, cfg, lookback, h_max, int(windows_per_channel))
        if len(endpoints) == 0:
            # Channel too short for LTSF: log and skip; do not crash the whole run.
            channel_rows.append({
                "job_id": job_id,
                "dataset": dataset,
                "V": int(V),
                "seed": int(seed),
                "channel": channel,
                "n_windows": 0,
                "note": "insufficient_test_span_for_H336",
            })
            continue
        t0 = time.monotonic()
        samples, targets = rollout_channel(
            pipeline, values, endpoints, lookback, h_max, num_samples, eval_batch_size
        )
        per_channel_seconds.append(float(time.monotonic() - t0))
        rollout_metrics = metrics_from_rollout(
            samples, targets, train_mean, train_std, train_mad, cutpoints
        )
        for H in cutpoints:
            row = {
                "job_id": job_id,
                "dataset": dataset,
                "V": int(V),
                "seed": int(seed),
                "channel": channel,
                "H": int(H),
                "n_windows": int(len(endpoints)),
                "normalized_CRPS": float(rollout_metrics[H]["normalized_CRPS_per_window"].mean()),
                "z_MAE": float(rollout_metrics[H]["z_MAE_per_window"].mean()),
                "z_MSE": float(rollout_metrics[H]["z_MSE_per_window"].mean()),
                "train_MAD": float(train_mad),
                "train_std": float(train_std),
                "train_mean": float(train_mean),
            }
            channel_rows.append(row)
    wallclock = float(time.monotonic() - start_time)
    frame = pd.DataFrame(channel_rows)
    frame.to_csv(job_dir / "metrics.csv", index=False)
    metadata = {
        "job_id": job_id,
        "dataset": dataset,
        "V": int(V),
        "seed": int(seed),
        "windows_per_channel_target": int(windows_per_channel),
        "windows_per_channel_max": int(proto["evaluation"]["windows_per_channel_max"]),
        "n_channels": int(len(domains)),
        "lookback": int(lookback),
        "H_max": int(h_max),
        "H_cutpoints": [int(H) for H in cutpoints],
        "forecast_samples": int(num_samples),
        "eval_batch_size": int(eval_batch_size),
        "eval_seed": 700000 + int(seed),
        "wallclock_seconds": wallclock,
        "per_channel_seconds": per_channel_seconds,
        "device": device,
        "host": socket.gethostname(),
        "completed_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
        "weight_path": str(weight_path),
    }
    (job_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (job_dir / proto["execution"]["resume_marker"]).write_text("COMPLETE\n", encoding="ascii")
    return {"status": "ok", "job_id": job_id, "wallclock_seconds": wallclock, "n_channels": len(domains)}


# --- Job enumeration ------------------------------------------------------

def all_jobs(proto: dict) -> list[dict]:
    design = proto["design"]
    jobs = []
    # Same small-first ordering as P15 for tmux-friendly progress.
    ordered = sorted(design["datasets"], key=p15._dataset_sort_key)
    for dataset in ordered:
        for V in map(int, design["V_pair"]):
            for seed in map(int, design["seeds"]):
                jobs.append({
                    "job_id": f"p15h96__{dataset}__scratch__V{int(V)}__seed{int(seed)}",
                    "dataset": dataset,
                    "V": int(V),
                    "seed": int(seed),
                })
    return jobs


def build_manifest(proto: dict, output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "p15_h96_jobs.csv"
    if not manifest_path.exists():
        pd.DataFrame(all_jobs(proto)).to_csv(manifest_path, index=False)
    return manifest_path


# --- Preflight ------------------------------------------------------------

def preflight(proto: dict, base_cfg: dict, p15_proto: dict, output_root: Path, device: str) -> dict:
    """Preflight: 1 checkpoint, 1 channel, 5 windows, 3 cutpoints, no state stored."""
    pf = proto["preflight"]
    ltsf = proto["ltsf"]
    dataset = str(pf["dataset"])
    V = int(pf["V"])
    seed = int(pf["seed"])
    channel = str(pf["channel"])
    n_windows = int(pf["windows"])
    lookback = int(ltsf["lookback"])
    h_max = int(ltsf["H_max"])
    cutpoints = [int(H) for H in ltsf["H_cutpoints"]]
    num_samples = int(ltsf["forecast_samples"])
    weight_path = _phase1_weight_path(proto, dataset, V, seed)
    if not weight_path.exists():
        raise FileNotFoundError(f"preflight weight missing: {weight_path}")
    cfg = p15.build_dataset_cfg(p15_proto, base_cfg, dataset)
    if channel not in [d["domain_columns"][0] for d in cfg["data"]["datasets"]] and \
       channel not in cfg["data"]["datasets"][0]["domain_columns"]:
        raise RuntimeError(f"preflight channel {channel} not in {dataset} domain list")
    domains = e8.load_domains(cfg)
    key = f"{dataset}/{channel}"
    if key not in domains:
        raise RuntimeError(f"domain {key} missing after load_domains")
    values = domains[key]
    train_mean, train_std, train_mad = train_stats(values, cfg)
    endpoints = ltsf_endpoints(values, cfg, lookback, h_max, n_windows)
    if len(endpoints) != n_windows:
        raise RuntimeError(
            f"preflight expected {n_windows} endpoints, got {len(endpoints)} for {key}"
        )
    pipeline = e8.configure_pipeline(cfg, "scratch", V, seed, device)
    _load_weights(pipeline, weight_path, device)
    import torch
    torch.manual_seed(700000 + seed)
    t0 = time.monotonic()
    samples, targets = rollout_channel(
        pipeline, values, endpoints, lookback, h_max, num_samples,
        eval_batch_size=int(proto["evaluation"]["eval_batch_size"]),
    )
    wallclock = float(time.monotonic() - t0)
    if samples.shape != (n_windows, num_samples, h_max):
        raise RuntimeError(f"preflight sample shape drift: {samples.shape}")
    if not np.all(np.isfinite(samples)):
        raise RuntimeError("preflight samples contain non-finite values")
    if not np.all(np.isfinite(targets)):
        raise RuntimeError("preflight targets contain non-finite values (channel corrupt)")
    rollout_metrics = metrics_from_rollout(
        samples, targets, train_mean, train_std, train_mad, cutpoints
    )
    horizon_summary = []
    for H in cutpoints:
        horizon_summary.append({
            "H": int(H),
            "normalized_CRPS": float(rollout_metrics[H]["normalized_CRPS_per_window"].mean()),
            "z_MAE": float(rollout_metrics[H]["z_MAE_per_window"].mean()),
            "z_MSE": float(rollout_metrics[H]["z_MSE_per_window"].mean()),
        })
    # Monotone-reasonable sanity: log which cutpoints saw error growth.
    monotone_crps = all(
        horizon_summary[i]["normalized_CRPS"] <= horizon_summary[i + 1]["normalized_CRPS"]
        for i in range(len(horizon_summary) - 1)
    )
    monotone_zmae = all(
        horizon_summary[i]["z_MAE"] <= horizon_summary[i + 1]["z_MAE"]
        for i in range(len(horizon_summary) - 1)
    )
    per_window_seconds = wallclock / n_windows
    n_total_windows_full_run_estimate = 100 * 25  # ~worst-case: ~25 channels per dataset avg
    report = {
        "dataset": dataset,
        "V": V,
        "seed": seed,
        "channel": channel,
        "n_windows": int(n_windows),
        "sample_shape": list(samples.shape),
        "targets_shape": list(targets.shape),
        "samples_finite": True,
        "targets_finite": True,
        "horizon_summary": horizon_summary,
        "monotone_normalized_CRPS_across_H": monotone_crps,
        "monotone_z_MAE_across_H": monotone_zmae,
        "wallclock_seconds": wallclock,
        "per_window_seconds": per_window_seconds,
        "train_MAD": train_mad,
        "train_std": train_std,
        "train_mean": train_mean,
        "device": device,
        "host": socket.gethostname(),
        "completed_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "preflight_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in (
        "dataset", "V", "seed", "channel", "sample_shape",
        "horizon_summary", "wallclock_seconds", "per_window_seconds",
    )}, indent=2, default=float))
    return report


# --- Shards ---------------------------------------------------------------

def run_shard(
    proto: dict,
    base_cfg: dict,
    p15_proto: dict,
    output_root: Path,
    shard_index: int,
    num_shards: int,
    device: str,
    windows_per_channel: int,
    eval_batch_size_override: int | None = None,
) -> None:
    manifest_path = build_manifest(proto, output_root)
    manifest = pd.read_csv(manifest_path)
    manifest = manifest.reset_index(drop=True)
    selected = manifest.iloc[shard_index::num_shards]
    for job in selected.to_dict("records"):
        try:
            result = evaluate_checkpoint(
                proto,
                base_cfg,
                p15_proto,
                dataset=str(job["dataset"]),
                V=int(job["V"]),
                seed=int(job["seed"]),
                device=device,
                output_root=output_root,
                windows_per_channel=int(windows_per_channel),
                eval_batch_size_override=eval_batch_size_override,
            )
            print(json.dumps(result, default=float))
        except Exception as exc:
            print(json.dumps({
                "status": "error",
                "job_id": job["job_id"],
                "error": repr(exc),
            }))
            raise


# --- Aggregation ---------------------------------------------------------

def _relative_delta(v_ref: float, v_base: float) -> float:
    if v_base == 0:
        return float("nan")
    return (v_ref - v_base) / v_base


def _bootstrap_median_ci(values: np.ndarray, replicates: int, seed: int, confidence: float) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    medians = np.median(values[indices], axis=1)
    alpha = 1.0 - confidence
    lower, upper = np.quantile(medians, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(np.median(values)), float(lower), float(upper)


def aggregate(proto: dict, output_root: Path) -> pd.DataFrame:
    """Produce ``p15h96_contrast.csv`` with per (dataset, H, metric) relative
    delta of 1024 vs 4096 and its bootstrap CI over channels."""
    design = proto["design"]
    manifest = pd.read_csv(output_root / "p15_h96_jobs.csv")
    frames = []
    for job in manifest.to_dict("records"):
        metrics_path = output_root / "jobs" / str(job["job_id"]) / "metrics.csv"
        if not metrics_path.exists():
            continue
        frames.append(pd.read_csv(metrics_path))
    if not frames:
        raise RuntimeError("no metrics.csv produced yet; nothing to aggregate")
    all_metrics = pd.concat(frames, ignore_index=True)
    all_metrics = all_metrics[all_metrics["n_windows"] > 0].copy()
    boot = proto["contrast"]["bootstrap"]
    replicates = int(boot["replicates"])
    seed = int(boot["seed"])
    confidence = float(boot["confidence"])
    metric_columns = ["normalized_CRPS", "z_MAE", "z_MSE"]
    rows = []
    for dataset in sorted(all_metrics["dataset"].unique()):
        ds_sub = all_metrics[all_metrics["dataset"] == dataset]
        for H in [int(h) for h in proto["ltsf"]["H_cutpoints"]]:
            h_sub = ds_sub[ds_sub["H"] == H]
            for metric in metric_columns:
                # Seed-mean per (channel, V).
                seed_mean = (
                    h_sub.groupby(["channel", "V"], as_index=False)[metric]
                    .mean()
                    .rename(columns={metric: "value"})
                )
                pivot = seed_mean.pivot(index="channel", columns="V", values="value").sort_index()
                if 1024 not in pivot.columns or 4096 not in pivot.columns:
                    continue
                pivot = pivot.dropna(subset=[1024, 4096])
                if pivot.empty:
                    continue
                deltas = (pivot[1024] - pivot[4096]) / pivot[4096]
                deltas = deltas.replace([np.inf, -np.inf], np.nan).dropna()
                if deltas.empty:
                    continue
                values = deltas.to_numpy(dtype=float)
                median_delta, lower, upper = _bootstrap_median_ci(values, replicates, seed, confidence)
                rows.append({
                    "dataset": dataset,
                    "H": int(H),
                    "metric": metric,
                    "n_channels": int(len(values)),
                    "median_relative_delta_1024_vs_4096": median_delta,
                    "mean_relative_delta_1024_vs_4096": float(np.mean(values)),
                    "ci95_lower_median_delta": lower,
                    "ci95_upper_median_delta": upper,
                    "median_metric_V1024": float(pivot[1024].median()),
                    "median_metric_V4096": float(pivot[4096].median()),
                })
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["metric", "H", "dataset"]).reset_index(drop=True)
    frame.to_csv(output_root / "p15h96_contrast.csv", index=False)
    return frame


# --- CLI -----------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["validate", "audit-weights", "preflight", "list-jobs",
                 "run-shard", "aggregate"],
    )
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    parser.add_argument(
        "--windows-per-channel", type=int, default=None,
        help="override windows_per_channel_target; default = protocol value",
    )
    parser.add_argument(
        "--eval-batch-size", type=int, default=None,
        help="override eval batch size; default = protocol value",
    )
    args = parser.parse_args()
    proto = load_protocol(args.protocol.resolve())
    base_cfg = e8.read_yaml(HERE / proto["base"]["config_file"])
    p15_proto = e8.read_yaml(HERE / proto["base"]["p15_protocol_file"])
    validate_protocol(proto, base_cfg, p15_proto)
    output_root = Path(args.output or proto["execution"]["output_root"]).resolve()
    if args.command == "validate":
        print(json.dumps({
            "valid": True,
            "protocol_sha256": e8.sha256(args.protocol.resolve()),
        }, indent=2))
    elif args.command == "audit-weights":
        report = audit_phase1_weights(proto)
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "phase1_weights_audit.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({k: v for k, v in report.items() if k != "missing"}, indent=2))
        if report["missing"]:
            raise RuntimeError(
                f"phase-1 weight count drift: {len(report['missing'])} missing; refusing to proceed"
            )
    elif args.command == "list-jobs":
        print(pd.DataFrame(all_jobs(proto)).to_csv(index=False), end="")
    elif args.command == "preflight":
        preflight(proto, base_cfg, p15_proto, output_root, args.device)
    elif args.command == "run-shard":
        if args.shard_index is None or args.num_shards is None:
            parser.error("run-shard requires --shard-index and --num-shards")
        if not 0 <= args.shard_index < args.num_shards:
            parser.error("shard index must be in [0, num-shards)")
        windows = (
            int(args.windows_per_channel)
            if args.windows_per_channel is not None
            else int(proto["evaluation"]["windows_per_channel_target"])
        )
        run_shard(
            proto,
            base_cfg,
            p15_proto,
            output_root,
            args.shard_index,
            args.num_shards,
            args.device,
            windows,
            args.eval_batch_size,
        )
    elif args.command == "aggregate":
        frame = aggregate(proto, output_root)
        if frame.empty:
            print(json.dumps({"status": "empty"}))
        else:
            print(frame.to_csv(index=False), end="")


if __name__ == "__main__":
    main()
