#!/usr/bin/env python3
"""P19: external-arch input-resolution tolerance probe (descriptive-only).

Sibling of p17_crossarch.py. Same data-space QD input coarsening
operator, same eight datasets, same channels, same context length 128, same
test-window cap 2000, same normalization (train-split channel MAD), same
per-window pinball-loss metric averaged over the nine quantile levels
{0.1,...,0.9}. What differs is the *models*: this runner drives two external
time-series foundation models — Google TimesFM 2.0-500m-pytorch and
Salesforce Moirai 1.1-R-large — through the identical probe and reports
per-dataset relative-worsening curves only. No pass/fail line is emitted
by the runner.

The QD helpers (bin_boundaries / bin_centers / bin_index /
quantize_dequantize / clip_fraction) and split_indices are re-implemented
inline; a unit test (test_p19_external.py) asserts per-value equivalence
with the frozen run_e12_readout / run_e8_chronos versions.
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

PROTOCOL_PATH = HERE / "p19_external_arch.yaml"
VALUE_LOW, VALUE_HIGH = -15.0, 15.0
QUANTILE_LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)


# ---------------------------------------------------------------------------
# small utilities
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
# quantization operator (identical to frozen run_e12_readout; unit tested)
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
# split_indices (frozen-equivalent; unit tested against e8.split_indices)
# ---------------------------------------------------------------------------


def split_indices(length: int, split_train: float, split_dev: float) -> tuple[int, int]:
    train_end = int(math.floor(length * float(split_train)))
    dev_end = train_end + int(math.floor(length * float(split_dev)))
    return train_end, dev_end


# ---------------------------------------------------------------------------
# metric: pinball loss over the shared nine-level quantile grid
# ---------------------------------------------------------------------------


def pinball_loss(quantile_levels: np.ndarray, predictions: np.ndarray, target: float | np.ndarray) -> float:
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
        raise RuntimeError("P19 protocol status drifted")
    base = proto["base"]
    if sha256(HERE / base["e8_config_file"]) != base["e8_config_sha256"]:
        raise RuntimeError("frozen E-8 config drifted; refusing to run P19")
    if sha256(HERE / base["e8_runner_file"]) != base["e8_runner_sha256"]:
        raise RuntimeError("frozen E-8 runner drifted; refusing to run P19")
    if sha256(HERE / base["e12_runner_file"]) != base["e12_runner_sha256"]:
        raise RuntimeError("frozen E-12 runner drifted; refusing to run P19")
    design = proto["design"]
    b_grid = [str(v) for v in design["B_in_grid"]]
    if b_grid != ["8", "16", "32", "64", "128", "256", "512", "1024", "native"]:
        raise RuntimeError("B_in grid drifted")
    models = proto["interface"]["models"]
    if len(models) != 2:
        raise RuntimeError("expected exactly two models")
    ids = sorted(m["id"] for m in models)
    if ids != ["moirai_1_1_R_large", "timesfm_2_0_500m"]:
        raise RuntimeError(f"model set drifted: {ids}")
    q_levels = np.asarray(design["quantile_levels_for_pinball"], dtype=np.float64)
    if q_levels.shape[0] != 9 or not np.allclose(q_levels, QUANTILE_LEVELS):
        raise RuntimeError("quantile_levels_for_pinball drifted")


# ---------------------------------------------------------------------------
# data loading (per dataset) - channel-independent domains
# ---------------------------------------------------------------------------


def load_dataset_channels(proto: dict, dataset: dict) -> dict[str, np.ndarray]:
    path = Path(proto["data"]["authoritative_root"]) / dataset["file"]
    if not path.exists():
        raise FileNotFoundError(f"authoritative dataset missing: {path}")
    frame = pd.read_csv(path, encoding_errors="replace")
    rule = dataset["channel_rule"]
    if rule == "use_all_seven_target_columns":
        channels = list(dataset["channel_columns"])
    elif rule == "use_all_eight_currency_columns":
        channels = list(dataset["channel_columns"])
    elif rule == "use_all_twenty_one_weather_columns":
        candidate = [c for c in frame.columns if c.lower() not in {"date", "time", "timestamp"}]
        expected = int(dataset.get("channel_pool_expected_count", 21))
        # weather.csv column headers contain a stray non-UTF8 byte in some
        # column names; we do not try to match by exact name — we take the
        # first `expected` non-time columns in file order, matching P17.
        if len(candidate) < expected:
            raise RuntimeError(
                f"weather.csv exposes {len(candidate)} non-time columns; expected >= {expected}"
            )
        channels = candidate[:expected]
    elif rule == "rng_default_rng_seed_424242_choose_32_indices_without_replacement_then_sorted":
        prefix = str(dataset["channel_column_prefix"])
        pool_size = int(dataset["channel_pool_size"])
        n_channels = int(dataset["n_channels"])
        candidates = [f"{prefix}{i}" for i in range(pool_size)]
        rng = np.random.default_rng(int(dataset["channel_sampling_seed"]))
        picks = np.sort(rng.choice(pool_size, size=n_channels, replace=False))
        channels = [candidates[int(i)] for i in picks]
        missing = [c for c in channels if c not in frame.columns]
        if missing:
            raise RuntimeError(
                f"{dataset['name']} missing sampled pooled columns {missing}"
            )
    else:
        raise RuntimeError(f"unknown channel_rule for {dataset['name']}: {rule}")
    out: dict[str, np.ndarray] = {}
    for channel in channels:
        values = frame[channel].to_numpy(dtype=np.float32)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"non-finite values in {dataset['name']}/{channel}")
        out[channel] = values
    return out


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
# model loading and inference (two families)
# ---------------------------------------------------------------------------


class ExternalModel:
    """Thin wrapper unifying the two external model APIs.

    load_pipeline() picks the right family based on model_spec["family"] and
    returns a ExternalModel instance with .predict(context_batch) -> preds
    of shape (B, horizon, len(QUANTILE_LEVELS)).
    """

    def __init__(self, family: str, obj, meta: dict):
        self.family = family
        self.obj = obj
        self.meta = meta

    def predict(self, contexts_np: np.ndarray, horizon: int) -> np.ndarray:
        raise NotImplementedError


class TimesFMModel(ExternalModel):
    def predict(self, contexts_np: np.ndarray, horizon: int) -> np.ndarray:
        # timesfm expects a list of 1-D numpy arrays per series; the pytorch
        # backend returns (point_forecast, quantile_forecast) where the
        # quantile_forecast has shape (B, horizon, 10) with axis-2 layout
        # [mean, q0.1, q0.2, ..., q0.9].
        forecast_inputs = [np.asarray(row, dtype=np.float32) for row in contexts_np]
        # timesfm requires a per-series frequency indicator: 0=high frequency,
        # 1=medium, 2=low. Since every series in the eight datasets is
        # sub-daily to daily, we set 0 for all series (this is the
        # timesfm-recommended default for hourly-or-finer data).
        freq = [0] * len(forecast_inputs)
        point, quantile = self.obj.forecast(
            forecast_inputs, freq=freq,
        )
        quantile = np.asarray(quantile, dtype=np.float64)
        # Drop the mean channel at axis-2 index 0. The remaining nine entries
        # correspond to q0.1..q0.9 exactly matching QUANTILE_LEVELS.
        if quantile.shape[-1] == 10:
            quantile = quantile[..., 1:]
        # If the model returned a longer horizon than we asked for we just
        # slice — we only score horizon=1 so it doesn't matter.
        return quantile[:, :horizon, :].astype(np.float64, copy=False)


class MoiraiModel(ExternalModel):
    def predict(self, contexts_np: np.ndarray, horizon: int) -> np.ndarray:
        import torch
        import pandas as pd
        from gluonts.dataset.pandas import PandasDataset

        module = self.meta["module"]
        forecast_class = self.meta["forecast_class"]
        patch_size = self.meta["patch_size"]
        num_samples = self.meta["num_samples"]
        device = self.meta["device"]
        seed = self.meta["seed"]

        batch = contexts_np.shape[0]
        context_length = contexts_np.shape[1]
        # MoiraiForecast constructor requires context_length + prediction_length
        # of `past_target` data at forward time (when patch_size='auto' it
        # concatenates prediction placeholders internally through the gluonts
        # predictor). Using create_predictor() is the officially documented
        # path (see uni2ts README + create_predictor source), which sidesteps
        # the private forward()-tensor plumbing that has changed across
        # uni2ts versions.
        forecast_module = forecast_class(
            module=module,
            prediction_length=int(horizon),
            context_length=int(context_length),
            patch_size=patch_size,
            num_samples=int(num_samples),
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        )
        predictor = forecast_module.create_predictor(batch_size=batch, device=device)

        # Build a gluonts pandas dataset from the raw contexts. Each row is
        # one univariate series. The predictor internally applies the same
        # instance splitter that pretraining used.
        item_dfs = []
        anchor = pd.Timestamp("2020-01-01")
        for i, ctx in enumerate(contexts_np):
            item_dfs.append(pd.DataFrame({
                "target": ctx.astype(np.float32),
                "item_id": [f"i{i}"] * context_length,
            }, index=pd.date_range(anchor, periods=context_length, freq="h")))
        big = pd.concat(item_dfs, axis=0)
        dataset = PandasDataset.from_long_dataframe(big, target="target", item_id="item_id")

        torch.manual_seed(int(seed))
        forecasts = list(predictor.predict(dataset))
        # gluonts returns a SampleForecast per series; sample forecast shape is
        # (num_samples, prediction_length). item_id order matches insertion.
        # Sort by numeric suffix to guarantee row alignment.
        forecasts.sort(key=lambda f: int(f.item_id[1:]))
        samples = np.stack([f.samples for f in forecasts], axis=0)  # (B, S, H)
        # Empirical quantiles.
        quantiles = np.quantile(samples, QUANTILE_LEVELS, axis=1, method="linear")
        # shape: (Q, B, H) -> (B, H, Q)
        quantiles = np.transpose(quantiles, (1, 2, 0))
        return quantiles.astype(np.float64, copy=False)


def load_pipeline(model_spec: dict, device: str, num_samples: int, seed: int) -> ExternalModel:
    family = model_spec["family"]
    if family == "timesfm":
        # Lazy import so tests do not require timesfm installed.
        import timesfm

        # Pytorch backend (per timesfm README for the 2.0-500m checkpoint).
        # The concrete class name is TimesFm_2p0_500M_torch; verified via
        # `pip show timesfm` docs. We ask for horizon 1 forecasts and let the
        # backend pull weights from HF (respecting HF_ENDPOINT).
        # 2.0-500M requires num_layers=50 and use_positional_embedding=False
        # (see timesfm 1.3 README, section "Loading TimesFM 2.0"). The
        # timesfm-1.3 default hparams target the older 200M checkpoint and
        # would silently misload the 2.0-500M weights.
        # horizon_len must be a positive integer >=1; we only score horizon 1
        # but we ask for 128 (a divisor-of-1 constraint applies internally).
        hp = timesfm.TimesFmHparams(
            backend="gpu" if device == "cuda" else "cpu",
            per_core_batch_size=32,
            horizon_len=128,
            context_len=512,  # timesfm always internally pads to a multiple of input_patch_len
            input_patch_len=32,
            output_patch_len=128,
            num_layers=50,
            use_positional_embedding=False,
        )
        cp = timesfm.TimesFmCheckpoint(huggingface_repo_id=model_spec["hf_name"])
        tfm = timesfm.TimesFm(hparams=hp, checkpoint=cp)
        return TimesFMModel("timesfm", tfm, meta={})
    elif family == "moirai":
        import torch
        from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

        hf_name = model_spec["hf_name"]
        try:
            module = MoiraiModule.from_pretrained(hf_name)
        except Exception as exc:  # noqa: BLE001
            fallback = model_spec.get("hf_name_fallback")
            if not fallback:
                raise
            print(json.dumps({
                "event": "moirai_primary_failed_using_fallback",
                "primary": hf_name, "fallback": fallback, "error": str(exc),
            }))
            module = MoiraiModule.from_pretrained(fallback)
        module = module.to(device)
        module.eval()
        # patch_size='auto' lets MoiraiForecast pick the largest patch that
        # divides context_length; hard-coded 'auto' is the uni2ts default.
        patch = model_spec.get("patch_size", "auto")
        if isinstance(patch, str) and patch.lower() == "auto":
            patch = "auto"
        return MoiraiModel(
            "moirai", module,
            meta={
                "module": module,
                "forecast_class": MoiraiForecast,
                "patch_size": patch,
                "num_samples": int(num_samples),
                "device": device,
                "seed": int(seed),
            },
        )
    else:
        raise RuntimeError(f"unknown external model family: {family}")


# ---------------------------------------------------------------------------
# apply the QD input-coarsening operator
# ---------------------------------------------------------------------------


def apply_input_coarsening(context_np: np.ndarray, B_in_label: str) -> tuple[np.ndarray, float]:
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


# ---------------------------------------------------------------------------
# per-channel evaluation
# ---------------------------------------------------------------------------


def evaluate_one_channel(
    proto: dict,
    model: ExternalModel,
    context_length: int,
    horizon: int,
    values: np.ndarray,
    endpoints: np.ndarray,
    B_in_labels: list[str],
    mad_norm: float,
    batch_size: int = 32,
) -> list[dict]:
    n_windows = len(endpoints)
    n_bins = len(B_in_labels)
    total = n_windows * n_bins
    if total == 0:
        return []
    stacked = np.empty((total, context_length), dtype=np.float32)
    clip_fracs = np.empty(total, dtype=np.float64)
    endpoint_out = np.empty(total, dtype=np.int64)
    B_in_out: list[str] = [""] * total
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
    all_preds = np.empty((total, horizon, len(QUANTILE_LEVELS)), dtype=np.float64)
    for begin in range(0, total, batch_size):
        end = min(begin + batch_size, total)
        preds = model.predict(stacked[begin:end], horizon)
        if preds.shape != (end - begin, horizon, len(QUANTILE_LEVELS)):
            raise RuntimeError(
                f"unexpected prediction shape {preds.shape}; expected ({end - begin}, {horizon}, {len(QUANTILE_LEVELS)})"
            )
        all_preds[begin:end] = preds.astype(np.float64, copy=False)
    rows: list[dict] = []
    for idx in range(total):
        preds_row = all_preds[idx, 0]  # horizon 1 assumed
        pinball = pinball_loss(QUANTILE_LEVELS, preds_row, target_out[idx])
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


def smoke_test(proto: dict, model_id: str, device: str, n_windows: int = 3, dataset_name: str = "ETTh1", channel: str | None = None) -> dict:
    model_spec = next(m for m in proto["interface"]["models"] if m["id"] == model_id)
    dataset = next(d for d in proto["data"]["datasets"] if d["name"] == dataset_name)
    channels = load_dataset_channels(proto, dataset)
    if channel is None:
        channel = "OT" if "OT" in channels else next(iter(channels.keys()))
    values = channels[channel]
    context_length = int(proto["data"]["context_length"])
    endpoints, _ = build_test_windows_for_channel(
        values, context_length, float(proto["data"]["split"]["train"]),
        float(proto["data"]["split"]["dev"]), cap=int(proto["data"]["test_windows_per_channel_cap"]),
    )
    endpoints = endpoints[-int(n_windows):]
    model = load_pipeline(
        model_spec, device,
        num_samples=int(proto["design"].get("moirai_num_samples", 100)),
        seed=int(proto["design"].get("moirai_seed", 0)),
    )
    mad = train_mean_absolute_deviation_for_channel(values, context_length, float(proto["data"]["split"]["train"]))
    rows = evaluate_one_channel(
        proto, model, context_length,
        int(proto["data"]["prediction_length"]), values, endpoints,
        ["native", "8"], mad,
        batch_size=int(proto["execution"].get("eval_batch_size", 32)),
    )
    summary = {
        "model_id": model_id,
        "dataset": dataset_name,
        "channel": channel,
        "n_windows": int(n_windows),
        "device": device,
        "quantile_levels": [float(q) for q in QUANTILE_LEVELS.tolist()],
        "rows": rows,
    }
    print(json.dumps(summary, indent=2))
    return summary


def wait_for_optional_datasets(proto: dict) -> dict[str, bool]:
    presence: dict[str, bool] = {}
    for dataset in proto["data"]["datasets"]:
        path = Path(proto["data"]["authoritative_root"]) / dataset["file"]
        presence[dataset["name"]] = path.exists()
    return presence


def choose_active_datasets(proto: dict, presence: dict[str, bool]) -> list[dict]:
    active = []
    for dataset in proto["data"]["datasets"]:
        if not presence.get(dataset["name"], False):
            print(json.dumps({"event": "skip_missing_dataset", "dataset": dataset["name"], "at": utc_now()}))
            continue
        active.append(dataset)
    return active


def run_full(proto: dict, output: Path, device: str, only_model: str | None = None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    presence = wait_for_optional_datasets(proto)
    active_datasets = choose_active_datasets(proto, presence)
    context_length = int(proto["data"]["context_length"])
    horizon = int(proto["data"]["prediction_length"])
    cap = int(proto["data"]["test_windows_per_channel_cap"])
    B_in_labels = [str(v) for v in proto["design"]["B_in_grid"]]
    manifest_path = output / "p19_run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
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
            "moirai_seed": int(proto["design"].get("moirai_seed", 0)),
            "moirai_num_samples": int(proto["design"].get("moirai_num_samples", 100)),
            "quantile_levels_for_pinball": [float(q) for q in QUANTILE_LEVELS.tolist()],
        }
    manifest.setdefault("segments", []).append({
        "python": sys.version,
        "started_at_utc": utc_now(),
        "device": device,
        "only_model": only_model,
    })
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # Each concurrently-running model writes to its OWN per-model file to
    # avoid the classic multi-writer-overwrite race on a shared CSV. The
    # main per_window_metric.csv is derived by concatenating all per-model
    # files at the end of the run (also done at each per-pair persist so
    # the aggregate is always current when only one model is running).
    per_dataset_path = output / "per_dataset_curve.csv"

    def per_model_path(model_id: str) -> Path:
        return output / f"per_window_metric__{model_id}.csv"

    def merge_per_window(models_in_scope: list[str]) -> pd.DataFrame:
        frames = []
        for model_id in models_in_scope:
            path = per_model_path(model_id)
            if path.exists():
                frames.append(pd.read_csv(path))
        if not frames:
            return pd.DataFrame()
        merged = pd.concat(frames, axis=0, ignore_index=True)
        merged.to_csv(output / "per_window_metric.csv", index=False)
        return merged
    for model_spec in proto["interface"]["models"]:
        if only_model and model_spec["id"] != only_model:
            continue
        # Load THIS model's own row list (never touches the other model's
        # file, so two processes writing different only_model values cannot
        # step on each other).
        this_model_path = per_model_path(model_spec["id"])
        if this_model_path.exists():
            all_rows = pd.read_csv(this_model_path).to_dict("records")
            already_done = set(
                (r["model_id"], r["dataset"]) for r in all_rows
            )
        else:
            all_rows = []
            already_done = set()
        model = None
        for dataset in active_datasets:
            key = (model_spec["id"], dataset["name"])
            if key in already_done:
                print(json.dumps({"event": "skip_completed_pair", "model_id": key[0], "dataset": key[1]}))
                continue
            if model is None:
                print(json.dumps({"event": "loading_model", "model_id": model_spec["id"], "at": utc_now()}))
                model = load_pipeline(
                    model_spec, device,
                    num_samples=int(proto["design"].get("moirai_num_samples", 100)),
                    seed=int(proto["design"].get("moirai_seed", 0)),
                )
                print(json.dumps({"event": "model_loaded", "model_id": model_spec["id"]}))
            try:
                channels = load_dataset_channels(proto, dataset)
            except Exception as exc:  # noqa: BLE001
                required = bool(dataset.get("required", True))
                event = "load_channels_failed_skip" if not required else "load_channels_failed"
                print(json.dumps({
                    "event": event, "model_id": model_spec["id"],
                    "dataset": dataset["name"], "required": required,
                    "error": str(exc), "at": utc_now(),
                }))
                if required:
                    raise
                continue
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
                    proto, model, context_length, horizon, values, endpoints,
                    B_in_labels, mad,
                    batch_size=int(proto["execution"].get("eval_batch_size", 32)),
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
            # Persist this model's file first (safe: only this process writes
            # to it), then rebuild the aggregate + curve from all per-model
            # files currently on disk. If two processes race on the aggregate,
            # each write is atomic-per-write and the aggregate is derived
            # deterministically from the union of per-model files; a partial
            # write of the aggregate is not a data-loss event because the
            # per-model files are the ground truth.
            pd.DataFrame(all_rows).to_csv(this_model_path, index=False)
            all_ids = [m["id"] for m in proto["interface"]["models"]]
            aggregate = merge_per_window(all_ids)
            if not aggregate.empty:
                curve = compute_per_dataset_curve(aggregate)
                curve.to_csv(per_dataset_path, index=False)
            print(json.dumps({
                "event": "pair_persisted", "model_id": model_spec["id"], "dataset": dataset["name"],
                "rows_in_this_model_file": int(len(all_rows)), "at": utc_now(),
            }))
    manifest.setdefault("segments", [])[-1]["completed_at_utc"] = utc_now()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "run_complete", "at": utc_now()}))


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
    parser.add_argument("--smoke-windows", type=int, default=3)
    parser.add_argument("--smoke-dataset", default="ETTh1")
    parser.add_argument("--smoke-channel")
    parser.add_argument("--only-model")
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
        run_full(proto, output, args.device, only_model=args.only_model)


if __name__ == "__main__":
    main()
