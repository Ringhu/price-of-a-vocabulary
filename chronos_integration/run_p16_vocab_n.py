#!/usr/bin/env python3
"""Preregistered P16: optimal vocabulary vs. training data-quantity scan.

Signal P16 (protocol p16_vocab_n.yaml, fixed before any p16 result):
per-dataset test that the small-vocab advantage SHRINKS as training data grows.
Reuses the frozen e8 scratch training/eval path (never modifies it).
Two-phase protocol:
  phase 1: train scratch model per task, run stage-3 evaluate_pipeline, and
           store metrics.csv + DONE (existing frozen convention).
  phase 2: adjudicate() collates metrics into per-dataset delta(n) and the
           judgment statistic with cluster (channel) bootstrap.

Nothing here modifies run_e8_chronos.py or e8_preregistered.yaml.
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e8_chronos as e8  # frozen module: imported, never modified

PROTOCOL_PATH = HERE / "p16_vocab_n.yaml"
FAMILY = "scratch"

# ----------------------------------------------------------------------------
# protocol
# ----------------------------------------------------------------------------


def load_protocol(path: Path) -> dict:
    return e8.read_yaml(path)


def validate_protocol(proto: dict) -> None:
    if proto["status"] != "preregistered_frozen_before_any_result":
        raise RuntimeError("P16 protocol is not frozen before results")
    base = proto["base"]
    if e8.sha256(HERE / base["config_file"]) != base["config_sha256"]:
        raise RuntimeError("frozen E-8 base config drifted; refusing to run P16")
    if e8.sha256(HERE / base["runner_file"]) != base["runner_sha256"]:
        raise RuntimeError("frozen E-8 runner drifted; refusing to run P16")
    design = proto["design"]
    v_grid = list(map(int, design["V_grid"]))
    if v_grid != [32, 64, 128, 256, 512, 1024]:
        raise RuntimeError("V grid drifted from frozen [32,64,128,256,512,1024]")
    n_labels = list(design["n_frac_grid_labels"])
    if n_labels != ["n1_16", "n1_4", "n1_1"]:
        raise RuntimeError("n_frac label list drifted")
    n_vals = design["n_frac_values"]
    if abs(float(n_vals["n1_16"]) - 1.0 / 16.0) > 1e-12:
        raise RuntimeError("n_frac n1_16 must equal 1/16")
    if abs(float(n_vals["n1_4"]) - 0.25) > 1e-12:
        raise RuntimeError("n_frac n1_4 must equal 1/4")
    if abs(float(n_vals["n1_1"]) - 1.0) > 1e-12:
        raise RuntimeError("n_frac n1_1 must equal 1")
    if list(map(int, design["seeds"])) != [6401, 6402, 6403, 6404, 6405]:
        raise RuntimeError("seed set drifted from frozen [6401..6405]")
    if int(design["steps_must_equal"]) != 1200:
        raise RuntimeError("P16 must use the frozen 1200-step budget")
    if int(proto["training"]["steps"]) != 1200:
        raise RuntimeError("training steps drifted")
    if int(proto["training"]["batch_size"]) != 32:
        raise RuntimeError("batch_size drifted")
    judgment = proto["judgment"]
    if int(judgment["contrast_V_pair"]["small_V"]) != 64:
        raise RuntimeError("judgment small_V drifted from 64")
    if int(judgment["contrast_V_pair"]["large_V"]) != 1024:
        raise RuntimeError("judgment large_V drifted from 1024")
    boot = judgment["bootstrap"]
    if int(boot["replicates"]) != 10000 or int(boot["seed"]) != 918279:
        raise RuntimeError("bootstrap parameters drifted")
    if float(boot["confidence"]) != 0.95:
        raise RuntimeError("bootstrap confidence drifted")
    if judgment["layer"] != "per_dataset_independent_no_cross_dataset_aggregation":
        raise RuntimeError("judgment layer drifted")
    if not bool(judgment["no_cross_dataset_aggregation"]):
        raise RuntimeError("cross-dataset aggregation flag drifted")
    if judgment["pass_rule"] != "bootstrap_ci95_lower_endpoint_of_judgment_statistic_strictly_greater_than_zero":
        raise RuntimeError("pass rule drifted")
    queue = proto["queue"]
    expected = queue["expected_task_count"]
    if int(expected["total_before_missing_dataset_skips"]) != 300:
        raise RuntimeError("expected total task count drifted")
    if int(expected["per_dataset_full_surface"]) != 90:
        raise RuntimeError("per-dataset full-surface count drifted")
    if int(expected["per_dataset_judgment"]) != 20:
        raise RuntimeError("per-dataset judgment count drifted")
    gpu_pool = list(map(int, proto["execution"]["gpu_pool"]))
    if gpu_pool != [5, 6, 7]:
        raise RuntimeError("GPU pool drifted from frozen [5,6,7]")


# ----------------------------------------------------------------------------
# dataset loading (multi-dataset, tolerant of missing weather/traffic)
# ----------------------------------------------------------------------------


def dataset_available(proto: dict, dataset: dict) -> bool:
    return (Path(proto["data"]["authoritative_root"]) / dataset["file"]).exists()


def load_dataset_channels(proto: dict, dataset: dict) -> dict:
    """Return {channel_name: 1D float32 np.ndarray} for one dataset.

    Applies the preregistered channel selection rule for the given dataset.
    Fails if any selected channel contains non-finite values.
    """
    path = Path(proto["data"]["authoritative_root"]) / dataset["file"]
    if not path.exists():
        raise FileNotFoundError(f"authoritative dataset missing: {path}")
    frame = pd.read_csv(path)
    rule = dataset["selection_rule"]
    if rule in {"use_all_seven_ETT_columns", "use_all_eight_exchange_columns", "use_all_twenty_one_weather_columns"}:
        channels = list(dataset.get("channels") or [])
        if rule == "use_all_twenty_one_weather_columns" and not channels:
            # weather.csv layout not known until it lands; drop the leading date/timestamp
            # column and use the remaining 21 numeric columns in file order.
            candidate = [c for c in frame.columns if c.lower() not in {"date", "time", "timestamp"}]
            if len(candidate) != 21:
                raise RuntimeError(
                    f"weather.csv exposes {len(candidate)} non-time columns; expected 21"
                )
            channels = candidate
        missing = [c for c in channels if c not in frame.columns]
        if missing:
            raise RuntimeError(f"dataset {dataset['name']} missing channels {missing}")
    elif rule == "sample_32_columns_with_default_rng_424242":
        # electricity path: pool is col_0 .. col_(pool_count-1) (all present in file).
        prefix = dataset["column_pool_prefix"]
        pool_count = int(dataset["column_pool_count"])
        candidates = [f"{prefix}{i}" for i in range(pool_count)]
        available = [c for c in candidates if c in frame.columns]
        if len(available) != pool_count:
            raise RuntimeError(
                f"dataset {dataset['name']} exposes {len(available)}/{pool_count} pooled columns"
            )
        rng = np.random.default_rng(int(dataset["channel_sample_seed"]))
        picks = np.sort(rng.choice(pool_count, size=int(dataset["channel_sample_size"]), replace=False))
        channels = [candidates[int(i)] for i in picks]
    elif rule == "sample_32_columns_from_explicit_pool_with_default_rng_424242":
        # traffic path: real column names are date + "0".."860" + "OT"; the
        # non-date pool has 862 members. We only ever sample 32 for this run.
        layout = dataset["channel_pool_layout"]
        if layout == "integer_names_0_through_860_plus_OT":
            candidates = [str(i) for i in range(861)] + ["OT"]
        else:
            raise RuntimeError(f"unknown channel_pool_layout for {dataset['name']}: {layout}")
        pool_count = len(candidates)
        missing = [c for c in candidates if c not in frame.columns]
        if missing:
            raise RuntimeError(
                f"dataset {dataset['name']} missing pool columns: first-5 {missing[:5]}"
            )
        rng = np.random.default_rng(int(dataset["channel_sample_seed"]))
        picks = np.sort(rng.choice(pool_count, size=int(dataset["channel_sample_size"]), replace=False))
        channels = [candidates[int(i)] for i in picks]
    else:
        raise RuntimeError(f"unknown selection_rule for {dataset['name']}: {rule}")
    out = {}
    for channel in channels:
        values = frame[channel].to_numpy(dtype=np.float32)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"non-finite values in {dataset['name']}/{channel}")
        out[channel] = values
    return out


def all_datasets(proto: dict) -> list[dict]:
    return list(proto["data"]["descriptive_datasets"]) + list(proto["data"]["judgment_datasets"])


def dataset_by_name(proto: dict, name: str) -> dict:
    for dataset in all_datasets(proto):
        if dataset["name"] == name:
            return dataset
    raise RuntimeError(f"unknown dataset {name}")


# ----------------------------------------------------------------------------
# n_frac subsampling of training-window pool
# ----------------------------------------------------------------------------


def subsample_train_pool_indices(proto: dict, dataset_index: int, n_code: int, pool_size: int) -> np.ndarray:
    """Deterministic training-pool subsample.

    Uses np.random.default_rng([6499, dataset_index, n_code]).choice(pool_size,
    size=..., replace=False) then argsort-ascending. Shared across all V and
    training seeds within (dataset, n_frac).
    """
    rule = proto["data"]["subsample_rule"]
    if rule["key"] != "numpy_default_rng_of_list_6499_dataset_index_n_code":
        raise RuntimeError("subsample rule drifted")
    if bool(rule["replace"]):
        raise RuntimeError("subsample must be without replacement")
    if int(n_code) == 1:
        # keep the full pool; still return a deterministic sorted array
        return np.arange(pool_size, dtype=np.int64)
    keep = max(1, int(math.floor(pool_size / int(n_code))))
    if keep > pool_size:
        raise RuntimeError(f"subsample keep={keep} exceeds pool size {pool_size}")
    rng = np.random.default_rng([6499, int(dataset_index), int(n_code)])
    picks = rng.choice(pool_size, size=keep, replace=False)
    return np.sort(picks.astype(np.int64))


# ----------------------------------------------------------------------------
# window construction (per dataset, with subsampled train pool)
# ----------------------------------------------------------------------------


def make_dataset_train_windows(
    proto: dict, dataset: dict, channels: dict, n_code: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return (contexts, targets, channel_ids, full_pool_size) for one dataset.

    `full_pool_size` reflects the pool BEFORE subsampling and lets us report
    diagnostics. Contexts/targets are already subsampled to the retained rows.
    """
    context_length = int(proto["data"]["context_length"])
    train_frac = float(proto["data"]["split"]["train"])
    dev_frac = float(proto["data"]["split"]["dev"])
    # We reuse e8.split_indices semantics for chronology preservation.
    full_pool_indices: list[np.ndarray] = []
    per_channel_endpoints: dict = {}
    all_contexts: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_channel_ids: list[str] = []
    # Build the full pool first for stable dataset_index seeding.
    channel_offsets: dict = {}
    running = 0
    for channel, values in channels.items():
        length = len(values)
        train_end = int(math.floor(length * train_frac))
        # Chronos context+target: endpoints run over [context_length, train_end)
        endpoints = np.arange(context_length, train_end, dtype=np.int64)
        per_channel_endpoints[channel] = endpoints
        channel_offsets[channel] = (running, running + len(endpoints))
        running += len(endpoints)
    full_pool_size = running
    keep = subsample_train_pool_indices(proto, int(dataset["dataset_index"]), n_code, full_pool_size)
    kept_set = np.zeros(full_pool_size, dtype=bool)
    kept_set[keep] = True
    for channel, values in channels.items():
        lo, hi = channel_offsets[channel]
        mask = kept_set[lo:hi]
        endpoints = per_channel_endpoints[channel][mask]
        for endpoint in endpoints:
            all_contexts.append(values[endpoint - context_length:endpoint])
            all_targets.append(values[endpoint:endpoint + 1])
            all_channel_ids.append(channel)
    if not all_contexts:
        raise RuntimeError(f"empty subsampled training pool for {dataset['name']} n_code={n_code}")
    contexts = np.asarray(all_contexts, dtype=np.float32)
    targets = np.asarray(all_targets, dtype=np.float32)
    channel_ids = np.asarray(all_channel_ids)
    return contexts, targets, channel_ids, full_pool_size


def evaluation_endpoints_for_channel(values: np.ndarray, context_length: int, split_train: float, split_dev: float, limit: int | str) -> np.ndarray:
    length = len(values)
    train_end = int(math.floor(length * split_train))
    dev_end = train_end + int(math.floor(length * split_dev))
    start = max(context_length, dev_end)
    endpoints = np.arange(start, length, dtype=np.int64)
    if limit != "all" and limit is not None and len(endpoints) > int(limit):
        endpoints = endpoints[np.linspace(0, len(endpoints) - 1, int(limit), dtype=int)]
    return endpoints


# ----------------------------------------------------------------------------
# job manifest
# ----------------------------------------------------------------------------


def _label_from_n_code(n_code: int) -> str:
    return {16: "n1_16", 4: "n1_4", 1: "n1_1"}[int(n_code)]


def dataset_effective_task_specs(proto: dict, dataset: dict) -> list[tuple[int, int, int]]:
    """(V, n_code, seed) tuples belonging to this dataset."""
    design = proto["design"]
    seeds = list(map(int, design["seeds"]))
    if dataset["layer"] == "descriptive_surface":
        v_list = list(map(int, design["V_grid"]))
        n_codes = [16, 4, 1]
    elif dataset["layer"] == "judgment_only":
        v_list = [64, 1024]
        n_codes = [16, 1]
    else:
        raise RuntimeError(f"unknown layer for {dataset['name']}: {dataset['layer']}")
    tasks = []
    for V in v_list:
        for n_code in n_codes:
            for seed in seeds:
                tasks.append((int(V), int(n_code), int(seed)))
    return tasks


def is_judgment_unit(V: int, n_code: int) -> bool:
    return int(V) in {64, 1024} and int(n_code) in {1, 16}


def all_tasks(proto: dict) -> pd.DataFrame:
    rows = []
    for dataset in all_datasets(proto):
        for V, n_code, seed in dataset_effective_task_specs(proto, dataset):
            label = _label_from_n_code(n_code)
            job_id = f"p16__{dataset['name']}__V{V}__{label}__seed{seed}"
            rows.append(
                {
                    "job_id": job_id,
                    "dataset": dataset["name"],
                    "dataset_index": int(dataset["dataset_index"]),
                    "layer": dataset["layer"],
                    "V": int(V),
                    "n_code": int(n_code),
                    "n_frac_label": label,
                    "seed": int(seed),
                    "judgment_unit": bool(is_judgment_unit(V, n_code)),
                }
            )
    frame = pd.DataFrame(rows)
    if frame["job_id"].duplicated().any():
        raise RuntimeError("duplicate job ids in P16 manifest")
    return frame


def queue_ordered_tasks(proto: dict, tasks: pd.DataFrame) -> pd.DataFrame:
    """Sort so judgment units come first, then descriptive surface tasks.

    Within each block, stable sort by dataset then V then n_code then seed for
    determinism. This is the FROZEN queue order.
    """
    frame = tasks.copy()
    frame["queue_priority"] = np.where(frame["judgment_unit"], 0, 1)
    frame = frame.sort_values(
        ["queue_priority", "dataset_index", "V", "n_code", "seed"],
        ascending=[True, True, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return frame


# ----------------------------------------------------------------------------
# per-task run (phase 1)
# ----------------------------------------------------------------------------


def build_synthetic_base_cfg_for_dataset(proto: dict, dataset: dict) -> dict:
    """Create the frozen-e8-compatible base_cfg for a single dataset.

    e8.configure_pipeline, e8.train_pipeline, and e8.evaluate_pipeline consume
    a base_cfg-shaped dict. We reuse most of the frozen values (context length,
    R_out_scaled, checkpoint metadata, training hparams) and only override the
    `data` block to point at the current dataset.
    """
    frozen = e8.read_yaml(HERE / proto["base"]["config_file"])
    cfg = json.loads(json.dumps(frozen))  # deep copy
    cfg["data"] = {
        "authoritative_root": proto["data"]["authoritative_root"],
        "datasets": [
            {
                "name": dataset["name"],
                "file": dataset["file"],
                "domain_columns": list(),  # not used; we override make_windows
            }
        ],
        "split": {
            "train": float(proto["data"]["split"]["train"]),
            "dev": float(proto["data"]["split"]["dev"]),
            "test": float(proto["data"]["split"]["test"]),
            "chronology_preserved": True,
        },
        "train_fraction": 1.0,  # unused; we bypass e8.make_windows
        "fraction_definition": frozen["data"]["fraction_definition"],
        "n_definition": frozen["data"]["n_definition"],
        "context_length": int(proto["data"]["context_length"]),
        "prediction_length_primary": frozen["data"]["prediction_length_primary"],
        "raw_points_token_count_and_thinned_n_eff_reported_together": True,
    }
    # training hparams: enforce 1200 steps for stage 3
    cfg["training"]["stage3_steps"] = int(proto["training"]["steps"])
    cfg["training"]["stage3_seeds"] = list(map(int, proto["design"]["seeds"]))
    cfg["training"]["learning_rate"] = float(proto["training"]["learning_rate"])
    cfg["training"]["weight_decay"] = float(proto["training"]["weight_decay"])
    cfg["training"]["batch_size"] = int(proto["training"]["batch_size"])
    cfg["training"]["gradient_clip_norm"] = float(proto["training"]["gradient_clip_norm"])
    # eval: reused code path expects stage3_test_windows_per_domain string; we
    # will not call e8.evaluate_pipeline directly (see run_evaluation below).
    cfg["arms"] = json.loads(json.dumps(frozen["arms"]))  # keep scratch/finetune=true
    return cfg


def _dataset_normalizers(channels: dict, split_train: float) -> dict[str, float]:
    normalizers = {}
    for channel, values in channels.items():
        train_end = int(math.floor(len(values) * split_train))
        train_values = values[:train_end]
        center = float(np.mean(train_values))
        mad = float(np.mean(np.abs(train_values - center)))
        normalizers[channel] = mad if mad > 0 else 1.0
    return normalizers


def evaluate_dataset_windows(
    pipeline,
    dataset: dict,
    channels: dict,
    proto: dict,
    forecast_samples: int,
    eval_seed: int,
) -> pd.DataFrame:
    """Explicit multi-dataset evaluator (mirrors e8.evaluate_pipeline logic).

    Unlike e8.evaluate_pipeline, this consumes a `channels` dict + the
    P16-preregistered per-dataset eval_windows_per_domain limit, and applies
    an evenly-spaced subsample when the limit is finite.
    """
    import torch

    context_length = int(proto["data"]["context_length"])
    split_train = float(proto["data"]["split"]["train"])
    split_dev = float(proto["data"]["split"]["dev"])
    normalizers = _dataset_normalizers(channels, split_train)
    limit = dataset["eval_windows_per_domain"]
    rows = []
    model = pipeline.model.model
    model.eval()
    torch.manual_seed(int(eval_seed))
    eval_batch_size = 16
    for channel, values in channels.items():
        endpoints = evaluation_endpoints_for_channel(values, context_length, split_train, split_dev, limit)
        if len(endpoints) == 0:
            raise RuntimeError(f"no eval endpoints for {dataset['name']}/{channel}")
        crps_values = []
        target_values = []
        for start in range(0, len(endpoints), eval_batch_size):
            batch_endpoints = endpoints[start:start + eval_batch_size]
            contexts = [
                torch.as_tensor(values[endpoint - context_length:endpoint])
                for endpoint in batch_endpoints
            ]
            with torch.no_grad():
                samples = pipeline.predict(
                    contexts,
                    prediction_length=1,
                    num_samples=int(forecast_samples),
                    limit_prediction_length=True,
                ).detach().cpu().numpy()
            for row_i, endpoint in enumerate(batch_endpoints):
                target = float(values[endpoint])
                crps_values.append(e8.sample_crps(samples[row_i, :, 0], target) / normalizers[channel])
                target_values.append(target)
        rows.append(
            {
                "cluster_id": f"{dataset['name']}/{channel}",
                "dataset": dataset["name"],
                "channel": channel,
                "n_eval_windows": int(len(endpoints)),
                "normalized_CRPS": float(np.mean(crps_values)),
                "raw_target_mean_abs": float(np.mean(np.abs(target_values))),
            }
        )
    return pd.DataFrame(rows)


def run_task(proto: dict, task: dict, device: str, output: Path) -> dict:
    """Train + evaluate a single P16 task; idempotent on DONE."""
    import torch

    dataset = dataset_by_name(proto, task["dataset"])
    job_dir = output / "jobs" / task["job_id"]
    if (job_dir / "DONE").exists():
        return {"job_id": task["job_id"], "status": "already_complete"}
    job_dir.mkdir(parents=True, exist_ok=True)
    if not dataset_available(proto, dataset):
        raise RuntimeError(f"MISSING_DATASET: {dataset['name']}.csv not present; skip at queue level, not here")
    channels = load_dataset_channels(proto, dataset)
    contexts, targets, channel_ids, full_pool_size = make_dataset_train_windows(
        proto, dataset, channels, int(task["n_code"])
    )
    per_channel_kept = {
        channel: int(np.sum(channel_ids == channel)) for channel in channels
    }
    cfg = build_synthetic_base_cfg_for_dataset(proto, dataset)
    torch.manual_seed(int(task["seed"]))
    pipeline = e8.configure_pipeline(cfg, FAMILY, int(task["V"]), int(task["seed"]), device)
    train_start = time.monotonic()
    losses = e8.train_pipeline(pipeline, contexts, targets, cfg, 3, int(task["seed"]), FAMILY)
    train_wallclock = time.monotonic() - train_start
    losses_arr = np.asarray(losses, dtype=float)
    training_gates = {
        "n_steps": int(len(losses_arr)),
        "losses_all_finite": bool(np.all(np.isfinite(losses_arr))),
        "initial_loss": float(losses_arr[0]) if len(losses_arr) else float("nan"),
        "final_loss": float(losses_arr[-1]) if len(losses_arr) else float("nan"),
        "final_leq_initial": bool(losses_arr[-1] <= losses_arr[0]) if len(losses_arr) else False,
        "steps_match_1200": bool(int(len(losses_arr)) == 1200),
    }
    if not training_gates["losses_all_finite"] or not training_gates["steps_match_1200"]:
        raise RuntimeError(f"EXECUTION_FAILURE: training gate failed for {task['job_id']}: {training_gates}")
    eval_seed = 800000 + int(task["seed"])
    eval_start = time.monotonic()
    metrics = evaluate_dataset_windows(
        pipeline,
        dataset,
        channels,
        proto,
        forecast_samples=int(proto["evaluation"]["forecast_samples"]),
        eval_seed=eval_seed,
    )
    eval_wallclock = time.monotonic() - eval_start
    metrics.insert(0, "job_id", task["job_id"])
    metrics.insert(1, "V", int(task["V"]))
    metrics.insert(2, "n_code", int(task["n_code"]))
    metrics.insert(3, "n_frac_label", str(task["n_frac_label"]))
    metrics.insert(4, "seed", int(task["seed"]))
    metrics.insert(5, "layer", str(task["layer"]))
    metrics.insert(6, "judgment_unit", bool(task["judgment_unit"]))
    if not np.all(np.isfinite(metrics["normalized_CRPS"])):
        raise RuntimeError(f"EXECUTION_FAILURE: non-finite CRPS for {task['job_id']}")
    if not np.all(metrics["normalized_CRPS"] > 0):
        raise RuntimeError(f"EXECUTION_FAILURE: non-positive CRPS for {task['job_id']}")
    if len(metrics) != len(channels):
        raise RuntimeError(
            f"EXECUTION_FAILURE: {task['job_id']} produced {len(metrics)} rows, expected {len(channels)}"
        )
    metrics.to_csv(job_dir / "metrics.csv", index=False)
    pd.DataFrame({"step": np.arange(len(losses_arr)), "loss": losses_arr}).to_csv(
        job_dir / "training_loss.csv", index=False
    )
    metadata = {
        "job_id": task["job_id"],
        "dataset": dataset["name"],
        "dataset_index": int(dataset["dataset_index"]),
        "layer": task["layer"],
        "V": int(task["V"]),
        "n_code": int(task["n_code"]),
        "n_frac_label": task["n_frac_label"],
        "seed": int(task["seed"]),
        "family": FAMILY,
        "training_gates": training_gates,
        "train_wallclock_seconds": float(train_wallclock),
        "eval_wallclock_seconds": float(eval_wallclock),
        "eval_sampling_seed": int(eval_seed),
        "n_channels": int(len(channels)),
        "per_channel_kept_windows": per_channel_kept,
        "full_train_pool_size": int(full_pool_size),
        "kept_train_pool_size": int(len(contexts)),
        "n_eval_windows_per_channel_limit": dataset["eval_windows_per_domain"],
        "device": device,
        "host": socket.gethostname(),
        "completed_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
        "base_config_sha256": proto["base"]["config_sha256"],
        "base_runner_sha256": proto["base"]["runner_sha256"],
    }
    (job_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")
    (job_dir / "DONE").write_text("COMPLETE\n", encoding="ascii")
    return {"job_id": task["job_id"], "train_seconds": round(train_wallclock, 1), "eval_seconds": round(eval_wallclock, 1)}


# ----------------------------------------------------------------------------
# shard runner (used by tmux windows)
# ----------------------------------------------------------------------------


def wait_for_dataset(proto: dict, dataset: dict) -> bool:
    """Poll for weather/traffic arrival per protocol.

    Returns True if arrived within the deadline, False if we should skip.
    Datasets other than weather/traffic never poll: caller must have
    dataset_available(...)==True already.
    """
    if dataset["name"] not in {"weather", "traffic"}:
        return dataset_available(proto, dataset)
    gate = dataset.get("arrival_gate") or {}
    interval = int(gate.get("poll_interval_seconds", 1200))
    max_hours = float(gate.get("poll_max_hours", 3))
    deadline = time.monotonic() + max_hours * 3600.0
    while True:
        if dataset_available(proto, dataset):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(interval)


def run_shard(proto: dict, output: Path, shard_index: int, num_shards: int, device: str) -> None:
    queue_path = output / "p16_queue.csv"
    if not queue_path.exists():
        raise RuntimeError("run preregister before any shard")
    queue = pd.read_csv(queue_path)
    selected = queue.iloc[shard_index::num_shards].to_dict("records")
    # Split the shard's tasks into three bands:
    #   (a) tasks whose dataset is already present on disk -- run first, in
    #       the frozen queue order;
    #   (b) tasks on weather/traffic (may need polling) -- run after (a) so
    #       shards can consume all available work before blocking on I/O;
    #   (c) tasks on unrecognised-missing datasets -- fail loudly (should
    #       not happen: only weather/traffic can be missing per protocol).
    def _dataset_is_pollable(name: str) -> bool:
        return name in {"weather", "traffic"}
    already_present = []
    pollable = []
    for task in selected:
        dataset = dataset_by_name(proto, task["dataset"])
        if dataset_available(proto, dataset):
            already_present.append(task)
        elif _dataset_is_pollable(task["dataset"]):
            pollable.append(task)
        else:
            raise RuntimeError(
                f"EXECUTION_FAILURE: dataset {task['dataset']} is missing but not on the pollable list"
            )
    ordered_tasks = already_present + pollable
    print(
        f"[shard {shard_index}] running {len(already_present)} present-dataset tasks "
        f"then {len(pollable)} weather/traffic tasks (queue length {len(selected)})",
        flush=True,
    )
    dataset_status: dict = {}
    dataset_pollable_names = list(dict.fromkeys(
        task["dataset"] for task in pollable
    ))
    # Poll deadlines are shared per dataset so we don't burn 3h per task.
    for task in ordered_tasks:
        name = task["dataset"]
        dataset = dataset_by_name(proto, name)
        if name in dataset_status and not dataset_status[name]:
            continue  # dataset was already declared unavailable this shard
        if not dataset_available(proto, dataset):
            if not _dataset_is_pollable(name):
                raise RuntimeError(
                    f"EXECUTION_FAILURE: dataset {name} missing at run time"
                )
            print(f"[shard {shard_index}] polling for {name}.csv arrival (max {dataset['arrival_gate']['poll_max_hours']}h)")
            arrived = wait_for_dataset(proto, dataset)
            dataset_status[name] = arrived
            if not arrived:
                skip_note = output / "logs" / f"skipped__{name}.log"
                skip_note.parent.mkdir(parents=True, exist_ok=True)
                skip_note.write_text(
                    f"skipped dataset {name} on shard {shard_index}: deadline exceeded at {e8.utc_now()}\n",
                    encoding="utf-8",
                )
                print(f"[shard {shard_index}] SKIP dataset {name}: deadline exceeded")
                continue
        dataset_status[name] = True
        try:
            info = run_task(proto, task, device, output)
            print(json.dumps({"shard": shard_index, **info}), flush=True)
        except Exception as exc:
            print(f"[shard {shard_index}] FAILURE on {task['job_id']}: {exc}", flush=True)
            raise


# ----------------------------------------------------------------------------
# preregistration & preflight
# ----------------------------------------------------------------------------


def preregister(proto: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("jobs/*/metrics.csv")):
        raise RuntimeError("cannot preregister after P16 results exist")
    tasks = all_tasks(proto)
    queue = queue_ordered_tasks(proto, tasks)
    tasks.to_csv(output / "p16_tasks.csv", index=False)
    queue.to_csv(output / "p16_queue.csv", index=False)
    manifest = {
        "schema_version": 1,
        "run_id": proto["run_id"],
        "signal": proto["signal"],
        "status": "PREREGISTERED",
        "preregistered_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
        "base_config_sha256": proto["base"]["config_sha256"],
        "base_runner_sha256": proto["base"]["runner_sha256"],
        "expected_tasks_total": int(len(tasks)),
        "judgment_unit_count": int(tasks["judgment_unit"].sum()),
        "descriptive_task_count": int((~tasks["judgment_unit"]).sum()),
        "gpu_pool": list(map(int, proto["execution"]["gpu_pool"])),
        "num_shards": int(proto["execution"]["num_shards"]),
        "host": socket.gethostname(),
        "python": sys.version,
    }
    (output / "p16_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    print(json.dumps(
        {
            "output": str(output),
            "expected_tasks": len(tasks),
            "judgment_unit_count": int(tasks["judgment_unit"].sum()),
            "descriptive_task_count": int((~tasks["judgment_unit"]).sum()),
        },
        indent=2,
    ))


def _count_free_gpus() -> tuple[int, str]:
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return 1, "nvidia-smi unavailable; assuming G=1"
    free = 0
    for line in raw.strip().splitlines():
        _, mem, util = [item.strip() for item in line.split(",")]
        if float(mem) < 1024 and float(util) < 5:
            free += 1
    return max(free, 1), raw


def preflight(proto: dict, output: Path, device: str) -> dict:
    """Run one single-task probe (ETTh1, V=64, n_frac=1/16, seed=6401)."""
    pf = proto["preflight"]
    output.mkdir(parents=True, exist_ok=True)
    task = {
        "job_id": "p16_preflight__ETTh1__V64__n1_16__seed6401",
        "dataset": pf["dataset"],
        "dataset_index": int(dataset_by_name(proto, pf["dataset"])["dataset_index"]),
        "layer": "descriptive_surface",
        "V": int(pf["V"]),
        "n_code": int(proto["design"]["n_code_map"][pf["n_frac_label"]]),
        "n_frac_label": pf["n_frac_label"],
        "seed": int(pf["seed"]),
        "judgment_unit": bool(is_judgment_unit(int(pf["V"]), int(proto["design"]["n_code_map"][pf["n_frac_label"]]))),
    }
    preflight_dir = output / "preflight"
    preflight_dir.mkdir(parents=True, exist_ok=True)
    (preflight_dir / "task.json").write_text(json.dumps(task, indent=2) + "\n", encoding="utf-8")
    # run under a preflight sub-output so we don't overwrite the real jobs/ dir
    result = run_task(proto, task, device, preflight_dir)
    # Read back the persisted diagnostics for a compact summary.
    job_dir = preflight_dir / "jobs" / task["job_id"]
    metadata = json.loads((job_dir / "metadata.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(job_dir / "metrics.csv")
    G, nvidia_raw = _count_free_gpus()
    gpu_pool = list(map(int, proto["execution"]["gpu_pool"]))
    G_effective = max(1, min(G, len(gpu_pool)))
    n_tasks = int(len(all_tasks(proto)))
    t_job = float(metadata["train_wallclock_seconds"]) + float(metadata["eval_wallclock_seconds"])
    eta = math.ceil(n_tasks / G_effective) * t_job + 600.0
    report = {
        "task": task,
        "training_gates": metadata["training_gates"],
        "train_wallclock_seconds": metadata["train_wallclock_seconds"],
        "eval_wallclock_seconds": metadata["eval_wallclock_seconds"],
        "t_job_seconds": t_job,
        "n_channels": int(metadata["n_channels"]),
        "full_train_pool_size": int(metadata["full_train_pool_size"]),
        "kept_train_pool_size": int(metadata["kept_train_pool_size"]),
        "per_channel_kept_windows": metadata["per_channel_kept_windows"],
        "metrics_row_count": int(len(metrics)),
        "metrics_row_count_matches_channels": bool(len(metrics) == metadata["n_channels"]),
        "normalized_CRPS_min": float(metrics["normalized_CRPS"].min()),
        "normalized_CRPS_max": float(metrics["normalized_CRPS"].max()),
        "normalized_CRPS_all_finite_positive": bool(
            np.all(np.isfinite(metrics["normalized_CRPS"])) and np.all(metrics["normalized_CRPS"] > 0)
        ),
        "G_free_gpus_reported_by_nvidia_smi": int(G),
        "G_effective_for_eta": int(G_effective),
        "gpu_pool_frozen": gpu_pool,
        "n_tasks_expected": int(n_tasks),
        "eta_seconds_300_tasks_on_3_gpus": eta,
        "eta_hours_300_tasks_on_3_gpus": eta / 3600.0,
        "nvidia_smi_raw": nvidia_raw,
        "created_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
    }
    (preflight_dir / "preflight_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in [
        "training_gates", "train_wallclock_seconds", "eval_wallclock_seconds",
        "metrics_row_count", "metrics_row_count_matches_channels",
        "normalized_CRPS_all_finite_positive", "eta_hours_300_tasks_on_3_gpus"
    ]}, indent=2))
    return report


# ----------------------------------------------------------------------------
# adjudication (phase 2)
# ----------------------------------------------------------------------------


def _load_all_metrics(output: Path) -> pd.DataFrame:
    tasks = pd.read_csv(output / "p16_tasks.csv")
    frames = []
    missing = []
    for task in tasks.itertuples(index=False):
        metrics_path = output / "jobs" / str(task.job_id) / "metrics.csv"
        done_path = output / "jobs" / str(task.job_id) / "DONE"
        if not metrics_path.exists() or not done_path.exists():
            missing.append(str(task.job_id))
            continue
        frames.append(pd.read_csv(metrics_path))
    if missing:
        # Non-fatal: adjudication only requires the judgment cells; we simply
        # record what's missing and continue. The judgment check below will
        # fail loudly if the missing tasks are judgment-critical.
        (output / "missing_jobs.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
    if not frames:
        raise RuntimeError("no completed jobs found; nothing to adjudicate")
    return pd.concat(frames, ignore_index=True)


def _judgment_statistic_from_channel_deltas(
    delta_full: np.ndarray, delta_small: np.ndarray
) -> float:
    """(median_channels[delta_full]) - (median_channels[delta_small])."""
    return float(np.median(delta_full) - np.median(delta_small))


def _bootstrap_judgment_stat(
    delta_full: np.ndarray, delta_small: np.ndarray, replicates: int, seed: int
) -> np.ndarray:
    if len(delta_full) != len(delta_small):
        raise RuntimeError("mismatched channel counts between n_frac cells")
    n = len(delta_full)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(replicates), n))
    return np.median(delta_full[idx], axis=1) - np.median(delta_small[idx], axis=1)


def adjudicate(proto: dict, output: Path) -> dict:
    metrics = _load_all_metrics(output)
    judgment = proto["judgment"]
    boot = judgment["bootstrap"]
    small_V = int(judgment["contrast_V_pair"]["small_V"])
    large_V = int(judgment["contrast_V_pair"]["large_V"])
    per_dataset_verdicts: dict = {}
    per_dataset_deltas = []
    # Only the frozen judgment layer (V in {64, 1024} and n_frac in {n1_16, n1_1})
    # feeds the per-dataset verdict. Full-surface tasks contribute to the
    # descriptive surface only.
    for dataset in all_datasets(proto):
        name = dataset["name"]
        block = metrics[
            (metrics["dataset"] == name)
            & (metrics["V"].isin([small_V, large_V]))
            & (metrics["n_frac_label"].isin(["n1_16", "n1_1"]))
        ]
        if len(block) == 0:
            per_dataset_verdicts[name] = {
                "status": "MISSING_DATA",
                "reason": "no judgment cells present (dataset may have been skipped)",
            }
            continue
        # seed-mean per channel per (V, n_frac_label)
        seed_mean = (
            block.groupby(["channel", "V", "n_frac_label"], as_index=False)["normalized_CRPS"]
            .mean()
            .rename(columns={"normalized_CRPS": "mean_normalized_CRPS_over_seeds"})
        )
        pivot = seed_mean.pivot(
            index="channel", columns=["V", "n_frac_label"], values="mean_normalized_CRPS_over_seeds"
        ).sort_index()
        expected_cols = {(small_V, "n1_16"), (small_V, "n1_1"), (large_V, "n1_16"), (large_V, "n1_1")}
        missing = expected_cols - set(map(tuple, pivot.columns.to_list()))
        if missing:
            per_dataset_verdicts[name] = {
                "status": "MISSING_DATA",
                "reason": f"missing cells: {sorted(missing)}",
            }
            continue
        delta_full = (
            (pivot[(small_V, "n1_1")] - pivot[(large_V, "n1_1")]) / pivot[(large_V, "n1_1")]
        ).to_numpy(dtype=float)
        delta_small = (
            (pivot[(small_V, "n1_16")] - pivot[(large_V, "n1_16")]) / pivot[(large_V, "n1_16")]
        ).to_numpy(dtype=float)
        stat = _judgment_statistic_from_channel_deltas(delta_full, delta_small)
        bootstrap = _bootstrap_judgment_stat(
            delta_full, delta_small, int(boot["replicates"]), int(boot["seed"])
        )
        alpha = 1.0 - float(boot["confidence"])
        lower, upper = np.quantile(bootstrap, [alpha / 2.0, 1.0 - alpha / 2.0])
        passed = bool(lower > 0.0)
        per_dataset_verdicts[name] = {
            "status": "CONFIRMED" if passed else "NOT_CONFIRMED",
            "n_channels": int(len(delta_full)),
            "delta_n_full_median": float(np.median(delta_full)),
            "delta_n_small_median": float(np.median(delta_small)),
            "judgment_statistic": float(stat),
            "ci95": [float(lower), float(upper)],
            "passed": passed,
            "criterion": judgment["pass_rule"],
            "interpretation": judgment["interpretation"],
        }
        for channel, d_full, d_small in zip(pivot.index, delta_full, delta_small):
            per_dataset_deltas.append(
                {
                    "dataset": name,
                    "channel": channel,
                    "delta_at_n_full": float(d_full),
                    "delta_at_n_small": float(d_small),
                }
            )
    delta_frame = pd.DataFrame(per_dataset_deltas)
    delta_frame.to_csv(output / "p16_channel_deltas.csv", index=False)
    # Descriptive surface (full grid on descriptive_surface datasets).
    descriptive = metrics[metrics["layer"] == "descriptive_surface"]
    if len(descriptive):
        seed_mean = (
            descriptive.groupby(["dataset", "V", "n_frac_label", "channel"], as_index=False)["normalized_CRPS"]
            .mean()
            .rename(columns={"normalized_CRPS": "mean_normalized_CRPS_over_seeds"})
        )
        surface = (
            seed_mean.groupby(["dataset", "V", "n_frac_label"], as_index=False)["mean_normalized_CRPS_over_seeds"]
            .agg(["median", "mean"])
            .reset_index()
            .rename(columns={"median": "median_across_channels", "mean": "mean_across_channels"})
        )
        surface.to_csv(output / "p16_descriptive_surface.csv", index=False)
        argmin_rows = []
        for (dataset, label), group in surface.groupby(["dataset", "n_frac_label"]):
            best = group.sort_values(["median_across_channels", "V"], ascending=[True, True]).iloc[0]
            argmin_rows.append(
                {
                    "dataset": dataset,
                    "n_frac_label": label,
                    "argmin_V": int(best["V"]),
                    "median_across_channels_at_argmin": float(best["median_across_channels"]),
                }
            )
        pd.DataFrame(argmin_rows).to_csv(output / "p16_argmin_per_n.csv", index=False)
    else:
        surface_flag = "no_descriptive_surface_data"
        (output / "p16_descriptive_surface.csv").write_text(f"# {surface_flag}\n", encoding="utf-8")
    verdict = {
        "signal": proto["signal"],
        "experiment": proto["experiment"],
        "judgment_layer": judgment["layer"],
        "no_cross_dataset_aggregation": True,
        "small_V": small_V,
        "large_V": large_V,
        "bootstrap": {
            "replicates": int(boot["replicates"]),
            "seed": int(boot["seed"]),
            "confidence": float(boot["confidence"]),
        },
        "per_dataset": per_dataset_verdicts,
        "frozen_verdicts_untouched": judgment["frozen_verdicts_untouched"],
        "created_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
    }
    (output / "p16_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    return verdict


# ----------------------------------------------------------------------------
# cli
# ----------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["validate", "preregister", "list-tasks", "list-queue", "preflight", "run-shard", "run-job", "adjudicate"],
    )
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--job-id")
    args = parser.parse_args()
    proto = load_protocol(args.protocol.resolve())
    validate_protocol(proto)
    output = (args.output or Path(proto["execution"]["output_root"])).resolve()
    if args.command == "validate":
        print(json.dumps({"valid": True, "protocol_sha256": e8.sha256(args.protocol.resolve())}, indent=2))
    elif args.command == "preregister":
        preregister(proto, output)
    elif args.command == "list-tasks":
        print(all_tasks(proto).to_csv(index=False), end="")
    elif args.command == "list-queue":
        tasks = all_tasks(proto)
        print(queue_ordered_tasks(proto, tasks).to_csv(index=False), end="")
    elif args.command == "preflight":
        preflight(proto, output, args.device)
    elif args.command == "run-shard":
        if args.shard_index is None or args.num_shards is None:
            parser.error("run-shard requires --shard-index and --num-shards")
        if not 0 <= args.shard_index < args.num_shards:
            parser.error("shard index must be in [0, num-shards)")
        run_shard(proto, output, args.shard_index, args.num_shards, args.device)
    elif args.command == "run-job":
        if not args.job_id:
            parser.error("run-job requires --job-id")
        queue = pd.read_csv(output / "p16_queue.csv")
        row = queue[queue["job_id"] == args.job_id]
        if len(row) != 1:
            raise RuntimeError(f"unknown or ambiguous job_id: {args.job_id}")
        record = row.iloc[0].to_dict()
        info = run_task(proto, record, args.device, output)
        print(json.dumps(info, indent=2))
    elif args.command == "adjudicate":
        adjudicate(proto, output)


if __name__ == "__main__":
    main()
