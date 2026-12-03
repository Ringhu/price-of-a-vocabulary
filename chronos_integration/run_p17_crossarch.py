#!/usr/bin/env python3
"""Preregistered P17: cross-architecture input-resolution tolerance probe.

Experiment p17 (protocol p17_crossarch.yaml, descriptive only,
no pass/fail line): the sibling of P14 that lifts
the input-coarsening probe from the tokenized Chronos-T5 family to two
non-tokenized new-generation checkpoints - Chronos-Bolt-Small (patch input,
quantile output) and Chronos-2 (encoder-only, quantile output). The runner
computes normalized quantile pinball loss per (model, dataset, B_in, channel)
at horizon 1, then reports per-dataset relative worsening curves. No pass/fail
line is written by the runner.

Design choices (mirrored from p14_input_tolerance.yaml where the
semantics overlap):
  - value_range for quantization operator: [-15, 15]
  - scale = mean absolute value of the raw context (fallback 1.0)
  - B_in grid: {8, 16, 32, 64, 128, 256, 512, 1024, native}
  - test_windows_per_channel cap: 2000 (deterministic evenly spaced indices)
  - split: reused chronology-preserving 0.6 / 0.2 / 0.2 split from the e8 runner

The quantize-dequantize implementation is copied from frozen
`run_e12_readout.py` (bin_boundaries / bin_centers / bin_index /
quantize_dequantize) and asserted to be per-value identical to the frozen
functions via a unit test (see test_p17_crossarch.py). The split_indices
helper is likewise reimplemented inline and asserted equal to the frozen e8
version.

Environment: this runner needs a conda environment separate from the one used for
the other experiments, because it needs a newer chronos-forecasting. That
environment (called `ts2` here) provides chronos-forecasting 2.2.2, which already exposes both
Chronos2Pipeline and ChronosBoltPipeline through BaseChronosPipeline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PROTOCOL_PATH = HERE / "p17_crossarch.yaml"
VALUE_LOW, VALUE_HIGH = -15.0, 15.0

# ---------------------------------------------------------------------------
# small utilities (do not depend on frozen files at import time; the SHA
# integrity of frozen files is checked in validate_protocol below)
# ---------------------------------------------------------------------------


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
            ["git", "rev-parse", "HEAD"], cwd=HERE.parent, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "no Git metadata; set TSRD_SOURCE_GIT_HASH when running from a copy without .git"
        ) from exc


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# quantization operator (copy of frozen run_e12_readout.bin_boundaries etc.;
# unit-tested for per-value equality against the frozen module)
# ---------------------------------------------------------------------------


def bin_boundaries(B: int) -> np.ndarray:
    return np.linspace(VALUE_LOW, VALUE_HIGH, int(B) + 1)


def bin_centers(B: int) -> np.ndarray:
    boundaries = bin_boundaries(B)
    return (boundaries[:-1] + boundaries[1:]) / 2.0


def bin_index(x: np.ndarray, B: int) -> np.ndarray:
    idx = np.searchsorted(bin_boundaries(B), np.asarray(x, dtype=np.float64), side="right") - 1
    return np.clip(idx, 0, int(B) - 1)


def quantize_dequantize(x: np.ndarray, B: int) -> np.ndarray:
    return bin_centers(B)[bin_index(x, B)]


def clip_fraction(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.mean((x < VALUE_LOW) | (x > VALUE_HIGH)))


# ---------------------------------------------------------------------------
# reused-from-e8: split_indices (reimplemented; unit test proves equivalence)
# ---------------------------------------------------------------------------


def split_indices(length: int, split_train: float, split_dev: float) -> tuple[int, int]:
    train_end = int(math.floor(length * float(split_train)))
    dev_end = train_end + int(math.floor(length * float(split_dev)))
    return train_end, dev_end


# ---------------------------------------------------------------------------
# metric: pinball loss averaged over native quantile levels
# ---------------------------------------------------------------------------


def pinball_loss(quantile_levels: np.ndarray, predictions: np.ndarray, target: float | np.ndarray) -> float:
    """Arithmetic mean over quantile levels of pinball loss.

    quantile_levels: shape (Q,)
    predictions: shape (Q,) or (H, Q); H must be 1 in this experiment.
    target: scalar or shape (H,); H must be 1.
    Returns a scalar.
    """
    q = np.asarray(quantile_levels, dtype=np.float64).reshape(-1)
    pred = np.asarray(predictions, dtype=np.float64).reshape(-1)
    tgt = float(np.asarray(target, dtype=np.float64).reshape(-1)[0])
    if pred.shape[0] != q.shape[0]:
        raise RuntimeError(
            f"pinball_loss: prediction length {pred.shape[0]} != quantile levels {q.shape[0]}"
        )
    diff = tgt - pred
    losses = np.maximum(q * diff, (q - 1.0) * diff)
    return float(losses.mean())


# ---------------------------------------------------------------------------
# protocol validation
# ---------------------------------------------------------------------------


def load_protocol(path: Path) -> dict:
    return read_yaml(path)


def validate_protocol(proto: dict) -> None:
    if proto["status"] != "descriptive_no_pass_fail_line":
        raise RuntimeError("P17 protocol status drifted")
    base = proto["base"]
    if sha256(HERE / base["e8_config_file"]) != base["e8_config_sha256"]:
        raise RuntimeError("frozen E-8 config drifted; refusing to run P17")
    if sha256(HERE / base["e8_runner_file"]) != base["e8_runner_sha256"]:
        raise RuntimeError("frozen E-8 runner drifted; refusing to run P17")
    if sha256(HERE / base["e12_runner_file"]) != base["e12_runner_sha256"]:
        raise RuntimeError("frozen E-12 runner drifted; refusing to run P17")
    design = proto["design"]
    b_grid = [str(v) for v in design["B_in_grid"]]
    if b_grid != ["8", "16", "32", "64", "128", "256", "512", "1024", "native"]:
        raise RuntimeError("B_in grid drifted")
    models = proto["interface"]["models"]
    if len(models) != 2:
        raise RuntimeError("expected exactly two models")
    ids = sorted(m["id"] for m in models)
    if ids != ["chronos_2", "chronos_bolt_small"]:
        raise RuntimeError(f"model set drifted: {ids}")


# ---------------------------------------------------------------------------
# data loading (per dataset) - channel-independent domains
# ---------------------------------------------------------------------------


def load_dataset_channels(proto: dict, dataset: dict) -> dict[str, np.ndarray]:
    path = Path(proto["data"]["authoritative_root"]) / dataset["file"]
    if not path.exists():
        raise FileNotFoundError(f"authoritative dataset missing: {path}")
    frame = pd.read_csv(path)
    rule = dataset["channel_rule"]
    if rule == "use_all_seven_target_columns":
        channels = list(dataset["channel_columns"])
    elif rule == "use_all_eight_currency_columns":
        channels = list(dataset["channel_columns"])
    elif rule == "use_all_twenty_one_weather_columns":
        candidate = [c for c in frame.columns if c.lower() not in {"date", "time", "timestamp"}]
        expected = int(dataset.get("channel_pool_expected_count", 21))
        if len(candidate) != expected:
            raise RuntimeError(
                f"weather.csv exposes {len(candidate)} non-time columns; expected {expected}"
            )
        channels = candidate
    elif rule == "rng_default_rng_seed_424242_choose_32_indices_without_replacement_then_sorted":
        prefix = str(dataset["channel_column_prefix"])
        pool_size = int(dataset["channel_pool_size"])
        n_channels = int(dataset["n_channels"])
        candidates = [f"{prefix}{i}" for i in range(pool_size)]
        present = [c for c in candidates if c in frame.columns]
        if len(present) != pool_size:
            raise RuntimeError(
                f"{dataset['name']} exposes {len(present)}/{pool_size} pooled columns"
            )
        rng = np.random.default_rng(int(dataset["channel_sampling_seed"]))
        picks = np.sort(rng.choice(pool_size, size=n_channels, replace=False))
        channels = [candidates[int(i)] for i in picks]
    else:
        raise RuntimeError(f"unknown channel_rule for {dataset['name']}: {rule}")
    out: dict[str, np.ndarray] = {}
    for channel in channels:
        values = frame[channel].to_numpy(dtype=np.float32)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"non-finite values in {dataset['name']}/{channel}")
        out[channel] = values
    return out


def wait_for_optional_datasets(proto: dict, poll_interval_seconds: int = 1200, max_wait_seconds: int = 3 * 3600) -> dict[str, bool]:
    """Poll for dataset presence at most 3 hours; return {name: present}."""
    presence: dict[str, bool] = {}
    for dataset in proto["data"]["datasets"]:
        path = Path(proto["data"]["authoritative_root"]) / dataset["file"]
        presence[dataset["name"]] = path.exists()
    to_wait = [
        d for d in proto["data"]["datasets"]
        if not bool(d.get("required", True)) and not presence[d["name"]]
    ]
    if not to_wait:
        return presence
    deadline = time.monotonic() + max_wait_seconds
    while time.monotonic() < deadline and to_wait:
        time.sleep(poll_interval_seconds)
        still_waiting = []
        for dataset in to_wait:
            path = Path(proto["data"]["authoritative_root"]) / dataset["file"]
            if path.exists():
                presence[dataset["name"]] = True
                print(json.dumps({"event": "optional_dataset_landed", "dataset": dataset["name"], "at": utc_now()}))
            else:
                still_waiting.append(dataset)
        to_wait = still_waiting
    for dataset in to_wait:
        print(json.dumps({"event": "optional_dataset_missing_after_wait", "dataset": dataset["name"], "at": utc_now()}))
    return presence


# ---------------------------------------------------------------------------
# window construction (per channel)
# ---------------------------------------------------------------------------


def build_test_windows_for_channel(values: np.ndarray, context_length: int, split_train: float, split_dev: float, cap: int) -> tuple[np.ndarray, np.ndarray]:
    length = len(values)
    train_end, dev_end = split_indices(length, split_train, split_dev)
    start = max(context_length, dev_end)
    endpoints = np.arange(start, length, dtype=np.int64)
    if cap is not None and len(endpoints) > int(cap):
        endpoints = endpoints[np.linspace(0, len(endpoints) - 1, int(cap), dtype=int)]
    return endpoints, values


def train_mean_absolute_deviation_for_channel(values: np.ndarray, context_length: int, split_train: float) -> float:
    length = len(values)
    train_end = int(math.floor(length * float(split_train)))
    train_values = values[:train_end]
    if len(train_values) < 2:
        return 1.0
    center = float(np.mean(train_values))
    mad = float(np.mean(np.abs(train_values - center)))
    return mad if mad > 0 else 1.0


# ---------------------------------------------------------------------------
# model loading and inference
# ---------------------------------------------------------------------------


def load_pipeline(model_spec: dict, device: str):
    from chronos import BaseChronosPipeline

    pipeline = BaseChronosPipeline.from_pretrained(
        model_spec["hf_name"],
        device_map=device,
    )
    # Native quantile levels the model was trained on. Prefer the attribute
    # ChronosBoltPipeline / Chronos2Pipeline expose directly; fall back to the
    # HF config's chronos_config.quantiles if the attribute is absent.
    q_levels = None
    if hasattr(pipeline, "quantiles"):
        candidate = pipeline.quantiles
        if candidate is not None:
            q_levels = list(candidate)
    if q_levels is None:
        inner = getattr(pipeline, "model", None)
        if inner is not None and hasattr(inner, "config"):
            cc = getattr(inner.config, "chronos_config", None)
            if cc is not None:
                q_levels = cc.get("quantiles")
    if q_levels is None:
        raise RuntimeError(f"cannot resolve native quantile levels for {model_spec['hf_name']}")
    q_levels = np.asarray(q_levels, dtype=np.float64)
    return pipeline, q_levels


def predict_quantiles(pipeline, family: str, context_np: np.ndarray, quantile_levels: np.ndarray, horizon: int) -> np.ndarray:
    """Return prediction array of shape (horizon, Q) for a single context."""
    batch = predict_quantiles_batch(pipeline, family, context_np[None, :], quantile_levels, horizon)
    return batch[0]


def predict_quantiles_batch(pipeline, family: str, contexts_np: np.ndarray, quantile_levels: np.ndarray, horizon: int) -> np.ndarray:
    """Batched wrapper: contexts_np is (batch, T). Returns (batch, horizon, Q).

    family: "bolt" or "chronos2".
    """
    import torch

    q_list = list(map(float, quantile_levels.tolist()))
    if family == "bolt":
        # ChronosBoltPipeline.predict_quantiles(inputs=(B, T), ...) returns
        # quantiles of shape (B, horizon, Q).
        inputs = torch.as_tensor(contexts_np, dtype=torch.float32)
        quantiles, _ = pipeline.predict_quantiles(
            inputs=inputs,
            prediction_length=int(horizon),
            quantile_levels=q_list,
        )
        return quantiles.detach().float().cpu().numpy()
    elif family == "chronos2":
        # Chronos2Pipeline.predict_quantiles accepts a list; treat each row as
        # a univariate series. The returned list has one tensor per input; each
        # tensor is (n_variates=1, horizon, Q). We stack them to (B, horizon, Q).
        inputs = [torch.as_tensor(row, dtype=torch.float32) for row in contexts_np]
        quantile_list, _ = pipeline.predict_quantiles(
            inputs=inputs,
            prediction_length=int(horizon),
            quantile_levels=q_list,
        )
        arrs = []
        for tensor in quantile_list:
            arr = tensor.detach().float().cpu().numpy()
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]  # drop n_variates axis
            arrs.append(arr)
        return np.stack(arrs, axis=0)
    else:
        raise RuntimeError(f"unknown model family: {family}")


# ---------------------------------------------------------------------------
# main per-model per-dataset loop
# ---------------------------------------------------------------------------


def apply_input_coarsening(context_np: np.ndarray, B_in_label: str) -> tuple[np.ndarray, float]:
    """Return (coarsened_context, clip_fraction_of_scaled)."""
    if B_in_label == "native":
        return context_np.astype(np.float64, copy=False), 0.0
    B = int(B_in_label)
    ctx = context_np.astype(np.float64, copy=False)
    scale = float(np.mean(np.abs(ctx)))
    if not scale > 0:
        scale = 1.0
    scaled = ctx / scale
    clip_frac = clip_fraction(scaled)
    coarsened_scaled = quantize_dequantize(scaled, B)
    return coarsened_scaled * scale, clip_frac


def evaluate_one_channel(
    proto: dict,
    pipeline,
    family: str,
    quantile_levels: np.ndarray,
    context_length: int,
    horizon: int,
    values: np.ndarray,
    endpoints: np.ndarray,
    B_in_labels: list[str],
    mad_norm: float,
    batch_size: int = 64,
) -> list[dict]:
    """Compute pinball loss for every (window, B_in) on this channel.

    All (endpoint, B_in) combinations are stacked into one long batch of shape
    (n_windows * n_B_in, context_length) and forwarded through the model in
    chunks of `batch_size`. Returns list of per-row dicts, ordered by
    (endpoint, B_in) matching the input order.
    """
    n_windows = len(endpoints)
    n_bins = len(B_in_labels)
    total = n_windows * n_bins
    if total == 0:
        return []
    stacked = np.empty((total, context_length), dtype=np.float32)
    clip_fracs = np.empty(total, dtype=np.float64)
    endpoint_out = np.empty(total, dtype=np.int64)
    B_in_out = [None] * total
    target_out = np.empty(total, dtype=np.float64)
    for i, endpoint in enumerate(endpoints):
        raw_context = np.asarray(values[endpoint - context_length:endpoint], dtype=np.float32)
        if raw_context.shape[0] != context_length:
            raise RuntimeError(f"malformed context at endpoint {endpoint}: len={raw_context.shape[0]}")
        target = float(values[endpoint])
        for j, B_in_label in enumerate(B_in_labels):
            idx = i * n_bins + j
            coarsened, clip_frac = apply_input_coarsening(raw_context, B_in_label)
            stacked[idx] = coarsened.astype(np.float32, copy=False)
            clip_fracs[idx] = float(clip_frac)
            endpoint_out[idx] = int(endpoint)
            B_in_out[idx] = B_in_label
            target_out[idx] = target
    # Batched forward pass.
    all_preds = np.empty((total, horizon, len(quantile_levels)), dtype=np.float64)
    for begin in range(0, total, batch_size):
        end = min(begin + batch_size, total)
        preds = predict_quantiles_batch(pipeline, family, stacked[begin:end], quantile_levels, horizon)
        if preds.shape != (end - begin, horizon, len(quantile_levels)):
            raise RuntimeError(
                f"unexpected prediction shape {preds.shape}; expected ({end - begin}, {horizon}, {len(quantile_levels)})"
            )
        all_preds[begin:end] = preds.astype(np.float64, copy=False)
    rows: list[dict] = []
    for idx in range(total):
        preds_row = all_preds[idx, 0]  # horizon 1 assumed
        pinball = pinball_loss(quantile_levels, preds_row, target_out[idx])
        rows.append(
            {
                "B_in": B_in_out[idx],
                "endpoint": int(endpoint_out[idx]),
                "normalized_pinball_loss": float(pinball / mad_norm),
                "clip_fraction_of_scaled_context": float(clip_fracs[idx]),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# per-dataset curve rollup
# ---------------------------------------------------------------------------


def compute_per_dataset_curve(per_window: pd.DataFrame) -> pd.DataFrame:
    per_channel = (
        per_window.groupby(["model_id", "dataset", "channel", "B_in"], as_index=False)
        ["normalized_pinball_loss"].mean()
        .rename(columns={"normalized_pinball_loss": "channel_mean_normalized_pinball"})
    )
    per_dataset = (
        per_channel.groupby(["model_id", "dataset", "B_in"], as_index=False)
        ["channel_mean_normalized_pinball"].median()
        .rename(columns={"channel_mean_normalized_pinball": "median_normalized_pinball_across_channels"})
    )
    baseline = per_dataset[per_dataset["B_in"] == "native"][
        ["model_id", "dataset", "median_normalized_pinball_across_channels"]
    ].rename(columns={"median_normalized_pinball_across_channels": "native_median"})
    merged = per_dataset.merge(baseline, on=["model_id", "dataset"], how="left")
    merged["relative_worsening_vs_native_median"] = (
        (merged["median_normalized_pinball_across_channels"] - merged["native_median"]) / merged["native_median"]
    )
    merged = merged.drop(columns=["native_median"])
    return merged


# ---------------------------------------------------------------------------
# top-level orchestration
# ---------------------------------------------------------------------------


def smoke_test(proto: dict, model_id: str, device: str, n_windows: int = 2, dataset_name: str = "ETTh1", channel: str | None = None) -> dict:
    """Minimal per-model inference verification.

    Runs `n_windows` from the tail of the given dataset through the model at
    both B_in='native' and B_in=8, and prints per-window normalized pinball
    losses. Returns a dict summary for record-keeping.
    """
    model_spec = next(m for m in proto["interface"]["models"] if m["id"] == model_id)
    dataset = next(d for d in proto["data"]["datasets"] if d["name"] == dataset_name)
    channels = load_dataset_channels(proto, dataset)
    if channel is None:
        channel = next(iter(channels.keys()))
    values = channels[channel]
    context_length = int(proto["data"]["context_length"])
    endpoints, _ = build_test_windows_for_channel(
        values, context_length, float(proto["data"]["split"]["train"]),
        float(proto["data"]["split"]["dev"]), cap=int(proto["data"]["test_windows_per_channel_cap"]),
    )
    endpoints = endpoints[-int(n_windows):]
    pipeline, quantile_levels = load_pipeline(model_spec, device)
    mad = train_mean_absolute_deviation_for_channel(values, context_length, float(proto["data"]["split"]["train"]))
    rows = evaluate_one_channel(
        proto, pipeline, model_spec["family"], quantile_levels, context_length,
        int(proto["data"]["prediction_length"]), values, endpoints,
        ["native", "8"], mad,
        batch_size=int(proto["execution"].get("eval_batch_size", 64)),
    )
    summary = {
        "model_id": model_id,
        "dataset": dataset_name,
        "channel": channel,
        "n_windows": int(n_windows),
        "device": device,
        "quantile_levels": [float(q) for q in quantile_levels.tolist()],
        "rows": rows,
    }
    print(json.dumps(summary, indent=2))
    return summary


def choose_active_datasets(proto: dict, presence: dict[str, bool]) -> list[dict]:
    active = []
    for dataset in proto["data"]["datasets"]:
        if not presence.get(dataset["name"], False):
            print(json.dumps({"event": "skip_missing_dataset", "dataset": dataset["name"], "at": utc_now()}))
            continue
        active.append(dataset)
    return active


def run_full(proto: dict, output: Path, device: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    presence = wait_for_optional_datasets(proto)
    active_datasets = choose_active_datasets(proto, presence)
    context_length = int(proto["data"]["context_length"])
    horizon = int(proto["data"]["prediction_length"])
    cap = int(proto["data"]["test_windows_per_channel_cap"])
    B_in_labels = [str(v) for v in proto["design"]["B_in_grid"]]
    manifest = {
        "run_id": proto["run_id"],
        "signal": proto["signal"],
        "status": proto["status"],
        "started_at_utc": utc_now(),
        "source_git_hash": git_hash(),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "host": socket.gethostname(),
        "python": sys.version,
        "device": device,
        "presence": presence,
        "active_datasets": [d["name"] for d in active_datasets],
        "B_in_grid": B_in_labels,
        "models": [m["id"] for m in proto["interface"]["models"]],
    }
    manifest_path = output / "p17_run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    per_window_path = output / "per_window_metric.csv"
    per_dataset_path = output / "per_dataset_curve.csv"
    all_rows: list[dict] = []
    if per_window_path.exists():
        # Resume: load existing rows so we skip completed (model, dataset) pairs.
        prev = pd.read_csv(per_window_path)
        already_done = set(zip(prev["model_id"], prev["dataset"]))
        all_rows = prev.to_dict("records")
    else:
        already_done = set()
    for model_spec in proto["interface"]["models"]:
        pipeline = None
        quantile_levels = None
        for dataset in active_datasets:
            key = (model_spec["id"], dataset["name"])
            if key in already_done:
                print(json.dumps({"event": "skip_completed_pair", "model_id": key[0], "dataset": key[1]}))
                continue
            if pipeline is None:
                print(json.dumps({"event": "loading_model", "model_id": model_spec["id"], "at": utc_now()}))
                pipeline, quantile_levels = load_pipeline(model_spec, device)
                print(json.dumps({"event": "model_loaded", "model_id": model_spec["id"], "n_quantiles": int(len(quantile_levels))}))
            channels = load_dataset_channels(proto, dataset)
            print(json.dumps({
                "event": "starting_pair", "model_id": model_spec["id"], "dataset": dataset["name"],
                "n_channels": len(channels), "at": utc_now(),
            }))
            per_pair_rows = []
            for channel, values in channels.items():
                endpoints, _ = build_test_windows_for_channel(
                    values, context_length,
                    float(proto["data"]["split"]["train"]),
                    float(proto["data"]["split"]["dev"]),
                    cap=cap,
                )
                mad = train_mean_absolute_deviation_for_channel(
                    values, context_length, float(proto["data"]["split"]["train"])
                )
                t0 = time.monotonic()
                channel_rows = evaluate_one_channel(
                    proto, pipeline, model_spec["family"], quantile_levels,
                    context_length, horizon, values, endpoints, B_in_labels, mad,
                    batch_size=int(proto["execution"].get("eval_batch_size", 64)),
                )
                for row in channel_rows:
                    row.update({
                        "model_id": model_spec["id"],
                        "dataset": dataset["name"],
                        "channel": channel,
                    })
                per_pair_rows.extend(channel_rows)
                print(json.dumps({
                    "event": "channel_done", "model_id": model_spec["id"],
                    "dataset": dataset["name"], "channel": channel,
                    "n_windows": int(len(endpoints)), "seconds": round(time.monotonic() - t0, 2),
                }))
            all_rows.extend(per_pair_rows)
            # Persist incrementally so we can resume after any interruption.
            pd.DataFrame(all_rows).to_csv(per_window_path, index=False)
            curve = compute_per_dataset_curve(pd.DataFrame(all_rows))
            curve.to_csv(per_dataset_path, index=False)
            print(json.dumps({
                "event": "pair_persisted", "model_id": model_spec["id"], "dataset": dataset["name"],
                "rows_written": int(len(all_rows)), "at": utc_now(),
            }))
    manifest["completed_at_utc"] = utc_now()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "run_complete", "at": manifest["completed_at_utc"]}))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["validate", "smoke", "run"],
    )
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-id")
    parser.add_argument("--smoke-windows", type=int, default=2)
    parser.add_argument("--smoke-dataset", default="ETTh1")
    parser.add_argument("--smoke-channel")
    args = parser.parse_args()
    proto = load_protocol(args.protocol.resolve())
    validate_protocol(proto)
    output = (args.output or Path(proto["execution"]["output_root"])).resolve()
    if args.command == "validate":
        print(json.dumps({"valid": True, "protocol_sha256": sha256(args.protocol.resolve())}, indent=2))
    elif args.command == "smoke":
        if not args.model_id:
            parser.error("smoke requires --model-id")
        smoke_test(
            proto, args.model_id, args.device,
            n_windows=int(args.smoke_windows),
            dataset_name=args.smoke_dataset,
            channel=args.smoke_channel,
        )
    elif args.command == "run":
        run_full(proto, output, args.device)


if __name__ == "__main__":
    main()
