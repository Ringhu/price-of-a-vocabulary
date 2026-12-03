#!/usr/bin/env python3
"""Preregistered p14: input-resolution tolerance probe on frozen Chronos backbones.

Experiment p14 (protocol p14_input_tolerance.yaml, fixed before the runs):
one-shot exact-CRPS sweep over B_in in {8,16,32,64,128,256,512,1024,native}
across three Chronos sizes (tiny, small, base) and eight datasets (ETTh1/2,
ETTm1/2, exchange_rate, weather, electricity, traffic). tiny is the judgment
arm with a fixed plateau (+10% at B_in=256) and cliff (+50% at B_in=8) rule
per dataset. small and base are descriptive-only.

Runner is intentionally single-purpose: no fine-tuning, no head training,
no MC sampling. For each (model, dataset, B_in, channel) we feed the
(optionally quantize-dequantized) context to the pretrained tokenizer,
extract horizon-1 value-token PMF from the pretrained LM head, and score
exact discrete CRPS against the raw next value. The local step is
dry-runnable through unit tests; the full sweep needs a GPU.

Reused (import-only, must not modify):
- run_e8_chronos: read_yaml, sha256, git_hash, utc_now, split_indices
- run_e12_readout: bin_boundaries, bin_centers, bin_index, quantize_dequantize,
                   clip_fraction, crps_pmf_rows, crps_pairwise_reference
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e8_chronos as e8  # frozen
import run_e12_readout as e12  # frozen

PROTOCOL_PATH = HERE / "p14_input_tolerance.yaml"


# ----------------------------------------------------------------------------
# protocol
# ----------------------------------------------------------------------------

def load_protocol(path: Path) -> dict:
    return e8.read_yaml(path)


def validate_protocol(proto: dict) -> None:
    if proto["status"] != "preregistered_frozen_before_any_result":
        raise RuntimeError("P14 protocol is not frozen before results")
    base = proto["base"]
    if e8.sha256(HERE / base["e8_config_file"]) != base["e8_config_sha256"]:
        raise RuntimeError("frozen E-8 base config drifted; refusing to run P14")
    if e8.sha256(HERE / base["e8_runner_file"]) != base["e8_runner_sha256"]:
        raise RuntimeError("frozen E-8 runner drifted; refusing to run P14")
    if e8.sha256(HERE / base["e12_runner_file"]) != base["e12_runner_sha256"]:
        raise RuntimeError("frozen E-12 runner drifted; refusing to run P14")
    design = proto["design"]
    expected_b_in = ["8", "16", "32", "64", "128", "256", "512", "1024", "native"]
    if [str(v) for v in design["B_in_grid"]] != expected_b_in:
        raise RuntimeError("B_in grid drifted from preregistration")
    models = proto["interface"]["models"]
    if list(models) != [
        "amazon/chronos-t5-tiny",
        "amazon/chronos-t5-small",
        "amazon/chronos-t5-base",
    ]:
        raise RuntimeError("model roster drifted from preregistration")
    judgment = proto["judgment"]
    if float(judgment["plateau"]["margin"]) != 0.10:
        raise RuntimeError("plateau margin drifted")
    if float(judgment["cliff"]["margin"]) != 0.50:
        raise RuntimeError("cliff margin drifted")
    if judgment["applies_only_to_model"] != "amazon/chronos-t5-tiny":
        raise RuntimeError("judgment arm drifted")
    if int(judgment["bootstrap"]["seed"]) != 918277:
        raise RuntimeError("bootstrap seed drifted")
    if int(judgment["bootstrap"]["replicates"]) != 10000:
        raise RuntimeError("bootstrap replicate count drifted")


def base_e8_config(proto: dict) -> dict:
    return e8.read_yaml(HERE / proto["base"]["e8_config_file"])


# ----------------------------------------------------------------------------
# channel selection
# ----------------------------------------------------------------------------

def resolve_channel_columns(proto: dict, dataset_spec: dict) -> list[str]:
    rule = dataset_spec["channel_rule"]
    if rule.startswith("use_all_"):
        return list(dataset_spec["channel_columns"])
    if rule.startswith("rng_default_rng_seed_"):
        seed = int(dataset_spec["channel_sampling_seed"])
        n_pick = int(dataset_spec["n_channels"])
        pool_size = int(dataset_spec["channel_pool_size"])
        prefix = str(dataset_spec.get("channel_column_prefix", ""))
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(pool_size, size=n_pick, replace=False))
        return [f"{prefix}{i}" for i in indices]
    raise RuntimeError(f"unknown channel selection rule: {rule}")


def _fold_non_ascii(name: str) -> str:
    return re.sub(r"[^\x00-\x7f]+", "�", name)


def load_channel_series(proto: dict, dataset_spec: dict) -> dict[str, np.ndarray]:
    root = Path(proto["data"]["authoritative_root"])
    path = root / dataset_spec["file"]
    if not path.exists():
        raise FileNotFoundError(f"missing dataset csv: {path}")
    frame = pd.read_csv(path)
    columns = resolve_channel_columns(proto, dataset_spec)
    # weather.csv arrives with mojibake (U+FFFD) where Latin-1 superscripts
    # were, so exact-name lookup fails; match modulo non-ASCII runs instead.
    folded: dict[str, str | None] = {}
    for actual_name in frame.columns:
        key = _fold_non_ascii(actual_name)
        folded[key] = None if key in folded else actual_name
    series: dict[str, np.ndarray] = {}
    for column in columns:
        actual = column
        if actual not in frame.columns:
            candidate = folded.get(_fold_non_ascii(column))
            if candidate is None:
                raise RuntimeError(
                    f"channel {dataset_spec['name']}/{column} missing or "
                    "ambiguous after non-ASCII folding"
                )
            actual = candidate
        values = frame[actual].to_numpy(dtype=np.float32)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(
                f"non-finite values in {dataset_spec['name']}/{column}"
            )
        series[column] = values
    return series


# ----------------------------------------------------------------------------
# window construction (test split only, capped)
# ----------------------------------------------------------------------------

def channel_windows(proto: dict, base_cfg: dict, values: np.ndarray) -> dict:
    context_length = int(proto["data"]["context_length"])
    _, dev_end = e8.split_indices(len(values), base_cfg)
    start = max(context_length, dev_end)
    stop = len(values)
    endpoints_all = np.arange(start, stop, dtype=np.int64)
    cap = int(proto["data"]["test_windows_per_channel_cap"])
    if len(endpoints_all) > cap:
        # deterministic evenly-spaced coverage
        idx = np.linspace(0, len(endpoints_all) - 1, cap, dtype=int)
        endpoints = endpoints_all[idx]
    else:
        endpoints = endpoints_all
    contexts = np.stack([values[e - context_length:e] for e in endpoints]).astype(np.float32)
    y_raw = values[endpoints].astype(np.float64)
    scale = np.mean(np.abs(contexts.astype(np.float64)), axis=1)
    scale[~(scale > 0)] = 1.0
    return {
        "endpoint": endpoints,
        "contexts": contexts,
        "y_raw": y_raw,
        "scale": scale,
        "n_windows_available": int(len(endpoints_all)),
        "n_windows_used": int(len(endpoints)),
    }


def normalizer_for_channel(base_cfg: dict, values: np.ndarray) -> float:
    train_end, _ = e8.split_indices(len(values), base_cfg)
    train_values = values[:train_end]
    center = float(np.mean(train_values))
    mad = float(np.mean(np.abs(train_values - center)))
    return mad if mad > 0 else 1.0


# ----------------------------------------------------------------------------
# frozen chronos pipeline (no head training, no MC)
# ----------------------------------------------------------------------------

def load_frozen_pipeline_by_name(name: str, device: str):
    import torch  # noqa: F401
    from chronos import ChronosPipeline

    pipeline = ChronosPipeline.from_pretrained(
        name,
        device_map="cpu",
        local_files_only=True,
    )
    hf = pipeline.model.model
    hf.to(device)
    hf.eval()
    centers = pipeline.tokenizer.centers.detach().cpu().numpy().astype(np.float64)
    return pipeline, hf, centers


def _prepare_context(contexts: np.ndarray, scale: np.ndarray, b_in: str) -> np.ndarray:
    """Return contexts fed to the tokenizer, applying quantize-dequantize when needed."""
    if b_in == "native":
        return contexts
    B_in = int(b_in)
    scaled = contexts.astype(np.float64) / scale[:, None]
    qd = e12.quantize_dequantize(scaled, B_in) * scale[:, None]
    return qd.astype(np.float32)


def _horizon_one_value_pmf(
    hf, pipeline, contexts_batch, device: str, n_special: int, n_value_tokens: int
) -> np.ndarray:
    """Return PMF over 4093 value tokens for horizon=1 predictions.

    - Feeds the (possibly quantized) contexts through Chronos' native tokenizer.
    - Runs one decoder step from the decoder_start position.
    - Drops special-token logits and renormalizes softmax on the value tokens only.
    """
    import torch

    input_ids, attention_mask, _ = pipeline.tokenizer.context_input_transform(
        torch.as_tensor(contexts_batch)
    )
    decoder_start = int(hf.config.decoder_start_token_id)
    decoder_input_ids = torch.full(
        (len(contexts_batch), 1), decoder_start, dtype=torch.long
    )
    with torch.no_grad():
        outputs = hf(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            decoder_input_ids=decoder_input_ids.to(device),
            return_dict=True,
        )
        logits = outputs.logits[:, 0, :].to(torch.float32)
    # keep only value-token slice
    value_logits = logits[:, n_special:n_special + n_value_tokens]
    value_logits = value_logits - value_logits.max(dim=1, keepdim=True).values
    exp = torch.exp(value_logits)
    pmf = exp / exp.sum(dim=1, keepdim=True)
    return pmf.detach().cpu().numpy().astype(np.float64)


def evaluate_channel(
    proto: dict,
    base_cfg: dict,
    pipeline,
    hf,
    centers: np.ndarray,
    b_in: str,
    contexts: np.ndarray,
    y_raw: np.ndarray,
    scale: np.ndarray,
    device: str,
    batch_size: int,
) -> dict:
    n_special = int(proto["interface"]["n_special_tokens"])
    n_value_tokens = int(proto["interface"]["n_value_tokens"])
    if len(centers) != n_value_tokens:
        raise RuntimeError(
            f"center count {len(centers)} != expected {n_value_tokens}"
        )
    prepared = _prepare_context(contexts, scale, b_in)
    n = len(prepared)
    crps = np.empty(n, dtype=np.float64)
    # clip fraction is computed on the *scaled* (pre-tokenizer) representation,
    # identical to the E-12 convention so cross-experiment comparisons stay
    # honest. For b_in=native this equals the raw-scaled clip; for finite b_in
    # it equals the quantize-dequantize output clip (bucket centers stay inside
    # the range, so this is 0 whenever the quantizer's own boundary probe passes).
    scaled_for_clip = (
        contexts.astype(np.float64) / scale[:, None]
        if b_in == "native"
        else prepared.astype(np.float64) / scale[:, None]
    )
    context_clip = e12.clip_fraction(scaled_for_clip)
    max_rowsum_dev = 0.0
    start = time.monotonic()
    for begin in range(0, n, batch_size):
        end = min(begin + batch_size, n)
        pmf = _horizon_one_value_pmf(
            hf, pipeline, prepared[begin:end], device, n_special, n_value_tokens
        )
        max_rowsum_dev = max(
            max_rowsum_dev, float(np.abs(pmf.sum(axis=1) - 1.0).max())
        )
        support = centers[None, :] * scale[begin:end, None]
        crps[begin:end] = e12.crps_pmf_rows(support, pmf, y_raw[begin:end])
    wallclock = time.monotonic() - start
    if not np.all(np.isfinite(crps)):
        raise RuntimeError("EXECUTION_FAILURE: non-finite CRPS in evaluate_channel")
    return {
        "crps_per_window": crps,
        "n_windows": n,
        "context_clip_fraction_after_quantization": context_clip,
        "max_pmf_rowsum_abs_deviation": max_rowsum_dev,
        "wallclock_seconds": float(wallclock),
    }


# ----------------------------------------------------------------------------
# run driver
# ----------------------------------------------------------------------------

def _default_output(proto: dict) -> Path:
    return Path(proto["execution"]["output_root"]).resolve()


def _model_short(name: str) -> str:
    return name.rsplit("/", 1)[-1].replace("chronos-t5-", "")


def _dataset_out_dir(output: Path, model_name: str, dataset_name: str) -> Path:
    return output / _model_short(model_name) / dataset_name


def _row_path(output: Path, model_name: str, dataset_name: str) -> Path:
    return _dataset_out_dir(output, model_name, dataset_name) / "metrics.csv"


def _done_path(output: Path, model_name: str, dataset_name: str, b_in: str) -> Path:
    return _dataset_out_dir(output, model_name, dataset_name) / f"DONE_bin{b_in}"


def _existing_rows(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


def _append_rows(path: Path, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    if path.exists():
        existing = pd.read_csv(path)
        combined = pd.concat([existing, frame], ignore_index=True)
    else:
        combined = frame
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(path, index=False)


def run_cell(
    proto: dict,
    base_cfg: dict,
    output: Path,
    model_name: str,
    dataset_name: str,
    b_in_list: list[str],
    device: str,
) -> dict:
    dataset_spec = next(
        d for d in proto["data"]["datasets"] if d["name"] == dataset_name
    )
    channels = resolve_channel_columns(proto, dataset_spec)
    all_series = load_channel_series(proto, dataset_spec)
    windows_by_channel = {c: channel_windows(proto, base_cfg, all_series[c]) for c in channels}
    normalizers = {c: normalizer_for_channel(base_cfg, all_series[c]) for c in channels}
    pipeline, hf, centers = load_frozen_pipeline_by_name(model_name, device)
    metrics_path = _row_path(output, model_name, dataset_name)
    for b_in in b_in_list:
        done_marker = _done_path(output, model_name, dataset_name, b_in)
        if done_marker.exists():
            continue
        rows = []
        started_at = e8.utc_now()
        for channel in channels:
            windows = windows_by_channel[channel]
            record = evaluate_channel(
                proto,
                base_cfg,
                pipeline,
                hf,
                centers,
                b_in,
                windows["contexts"],
                windows["y_raw"],
                windows["scale"],
                device,
                int(proto["execution"]["eval_batch_size"]),
            )
            mean_crps = float(np.mean(record["crps_per_window"]))
            normalizer = float(normalizers[channel])
            rows.append(
                {
                    "model": model_name,
                    "model_short": _model_short(model_name),
                    "dataset": dataset_name,
                    "channel": channel,
                    "b_in": str(b_in),
                    "n_windows_available": windows["n_windows_available"],
                    "n_windows_used": windows["n_windows_used"],
                    "mean_CRPS_raw": mean_crps,
                    "train_channel_MAD": normalizer,
                    "normalized_CRPS": mean_crps / normalizer,
                    "context_clip_fraction_after_quantization": record[
                        "context_clip_fraction_after_quantization"
                    ],
                    "max_pmf_rowsum_abs_deviation": record["max_pmf_rowsum_abs_deviation"],
                    "wallclock_seconds": record["wallclock_seconds"],
                    "device": device,
                    "started_at_utc": started_at,
                    "completed_at_utc": e8.utc_now(),
                    "source_git_hash": e8.git_hash(),
                    "protocol_sha256": e8.sha256(PROTOCOL_PATH),
                }
            )
        _append_rows(metrics_path, rows)
        done_marker.parent.mkdir(parents=True, exist_ok=True)
        done_marker.write_text("COMPLETE\n", encoding="ascii")
        print(
            json.dumps(
                {
                    "model": model_name,
                    "dataset": dataset_name,
                    "b_in": b_in,
                    "rows": len(rows),
                    "sample_normalized_CRPS": rows[0]["normalized_CRPS"] if rows else None,
                }
            )
        )
    return {"metrics_path": str(metrics_path)}


def run_model_dataset_full(
    proto: dict, base_cfg: dict, output: Path, model_name: str, dataset_name: str, device: str
) -> dict:
    b_in_list = [str(v) for v in proto["design"]["B_in_grid"]]
    return run_cell(proto, base_cfg, output, model_name, dataset_name, b_in_list, device)


def preflight(proto: dict, base_cfg: dict, output: Path, device: str) -> dict:
    pf = proto["preflight"]
    model_name = str(pf["model"])
    dataset_name = str(pf["dataset"])
    b_in_list = [str(v) for v in pf["B_in_grid"]]
    dataset_spec = next(
        d for d in proto["data"]["datasets"] if d["name"] == dataset_name
    )
    channels = resolve_channel_columns(proto, dataset_spec)
    if pf["channel"] not in channels:
        raise RuntimeError(f"preflight channel {pf['channel']} not in {channels}")
    all_series = load_channel_series(proto, dataset_spec)
    values = all_series[pf["channel"]]
    windows = channel_windows(proto, base_cfg, values)
    normalizer = normalizer_for_channel(base_cfg, values)
    pipeline, hf, centers = load_frozen_pipeline_by_name(model_name, device)
    diag = {"model": model_name, "dataset": dataset_name, "channel": pf["channel"]}
    for b_in in b_in_list:
        rec = evaluate_channel(
            proto,
            base_cfg,
            pipeline,
            hf,
            centers,
            b_in,
            windows["contexts"],
            windows["y_raw"],
            windows["scale"],
            device,
            int(proto["execution"]["eval_batch_size"]),
        )
        mean_crps = float(np.mean(rec["crps_per_window"]))
        diag[f"bin{b_in}"] = {
            "mean_CRPS_raw": mean_crps,
            "normalized_CRPS": mean_crps / float(normalizer),
            "context_clip_fraction_after_quantization": rec[
                "context_clip_fraction_after_quantization"
            ],
            "max_pmf_rowsum_abs_deviation": rec["max_pmf_rowsum_abs_deviation"],
            "wallclock_seconds": rec["wallclock_seconds"],
            "n_windows_used": rec["n_windows"],
        }
    rowsum_gate = float(proto["preflight"]["gates"]["pmf_row_sum_max_abs_deviation"])
    report = {
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
        "source_git_hash": e8.git_hash(),
        "created_at_utc": e8.utc_now(),
        "device": device,
        "host": socket.gethostname(),
        "python": sys.version,
        "platform": platform.platform(),
        "gates": {
            "crps_all_finite": True,
            "rowsum_gate_threshold": rowsum_gate,
            "rowsum_gate_pass": all(
                float(diag[f"bin{b}"]["max_pmf_rowsum_abs_deviation"]) <= rowsum_gate
                for b in b_in_list
            ),
        },
        "diagnostics": diag,
        "n_windows_available": windows["n_windows_available"],
        "n_windows_used": windows["n_windows_used"],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "preflight_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"preflight_gates": report["gates"], "diag": diag}, indent=2))
    return report


# ----------------------------------------------------------------------------
# adjudication
# ----------------------------------------------------------------------------

def _collect_tiny(proto: dict, output: Path) -> pd.DataFrame:
    frames = []
    tiny_short = _model_short("amazon/chronos-t5-tiny")
    root = output / tiny_short
    for dataset_spec in proto["data"]["datasets"]:
        path = root / dataset_spec["name"] / "metrics.csv"
        if not path.exists():
            raise RuntimeError(f"missing tiny metrics: {path}")
        frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True)


def _median_ci_by_channel(deltas: np.ndarray, seed: int, replicates: int, confidence: float) -> tuple[float, float, float]:
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, len(deltas), size=(int(replicates), len(deltas)))
    bootstrap = np.median(deltas[indices], axis=1)
    alpha = 1.0 - confidence
    lower, upper = np.quantile(bootstrap, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(np.median(deltas)), float(lower), float(upper)


def adjudicate(proto: dict, output: Path) -> dict:
    if proto["judgment"]["applies_only_to_model"] != "amazon/chronos-t5-tiny":
        raise RuntimeError("only tiny is judgeable in this protocol")
    metrics = _collect_tiny(proto, output)
    metrics["b_in"] = metrics["b_in"].astype(str)
    boot = proto["judgment"]["bootstrap"]
    plateau = proto["judgment"]["plateau"]
    cliff = proto["judgment"]["cliff"]
    seed = int(boot["seed"])
    replicates = int(boot["replicates"])
    confidence = float(boot["confidence"])
    per_dataset = {}
    for dataset in metrics["dataset"].unique():
        sub = metrics[metrics["dataset"] == dataset].copy()
        native = sub[sub["b_in"] == "native"].set_index("channel")["normalized_CRPS"]
        if native.empty:
            raise RuntimeError(f"no native rows for dataset {dataset}")
        plateau_rows = sub[sub["b_in"] == str(plateau["B_in"])].set_index("channel")["normalized_CRPS"]
        cliff_rows = sub[sub["b_in"] == str(cliff["B_in"])].set_index("channel")["normalized_CRPS"]
        common_p = plateau_rows.index.intersection(native.index)
        common_c = cliff_rows.index.intersection(native.index)
        if len(common_p) != len(native) or len(common_c) != len(native):
            raise RuntimeError(
                f"channel coverage drift for {dataset} (plateau/cliff)"
            )
        deltas_plateau = ((plateau_rows.loc[common_p] - native.loc[common_p]) / native.loc[common_p]).to_numpy(dtype=float)
        deltas_cliff = ((cliff_rows.loc[common_c] - native.loc[common_c]) / native.loc[common_c]).to_numpy(dtype=float)
        med_p, lo_p, hi_p = _median_ci_by_channel(deltas_plateau, seed, replicates, confidence)
        med_c, lo_c, hi_c = _median_ci_by_channel(deltas_cliff, seed, replicates, confidence)
        plateau_pass = bool(hi_p < float(plateau["margin"]))
        cliff_pass = bool(lo_c > float(cliff["margin"]))
        per_dataset[dataset] = {
            "n_channels": int(len(common_p)),
            "plateau": {
                "B_in": int(plateau["B_in"]),
                "reference": "native",
                "median_delta": med_p,
                "ci95_median_delta": [lo_p, hi_p],
                "margin": float(plateau["margin"]),
                "status": "CONFIRMED" if plateau_pass else "NOT_CONFIRMED",
                "criterion": plateau["pass_rule"],
            },
            "cliff": {
                "B_in": int(cliff["B_in"]),
                "reference": "native",
                "median_delta": med_c,
                "ci95_median_delta": [lo_c, hi_c],
                "margin": float(cliff["margin"]),
                "status": "CONFIRMED" if cliff_pass else "NOT_CONFIRMED",
                "criterion": cliff["pass_rule"],
            },
        }
    descriptive = (
        metrics.groupby(["dataset", "b_in"], as_index=False)["normalized_CRPS"]
        .agg(["median", "mean", "min", "max", "count"])
        .reset_index()
    )
    descriptive.to_csv(output / "p14_tiny_per_dataset_bin_summary.csv", index=False)
    verdict = {
        "signal": proto["signal"],
        "experiment": proto["experiment"],
        "model_arm": "amazon/chronos-t5-tiny",
        "n_datasets_judged": len(per_dataset),
        "per_dataset": per_dataset,
        "bootstrap": {
            "seed": seed,
            "replicates": replicates,
            "confidence": confidence,
            "unit": "channel_within_dataset",
        },
        "no_cross_dataset_aggregation": True,
        "created_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
    }
    (output / "p14_tiny_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    return verdict


def descriptive_summary(proto: dict, output: Path) -> None:
    frames = []
    for model_name in proto["interface"]["models"]:
        short = _model_short(model_name)
        for dataset_spec in proto["data"]["datasets"]:
            path = output / short / dataset_spec["name"] / "metrics.csv"
            if path.exists():
                frames.append(pd.read_csv(path))
    if not frames:
        raise RuntimeError("no metrics available for descriptive summary")
    metrics = pd.concat(frames, ignore_index=True)
    summary = (
        metrics.groupby(["model", "dataset", "b_in"], as_index=False)["normalized_CRPS"]
        .agg(["median", "mean", "min", "max", "count"])
        .reset_index()
    )
    summary.to_csv(output / "p14_descriptive_summary_all_models.csv", index=False)
    print(json.dumps({"rows": int(len(summary))}))


# ----------------------------------------------------------------------------
# cli
# ----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "validate",
            "preflight",
            "run-cell",
            "run-full",
            "adjudicate",
            "descriptive-summary",
        ],
    )
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model")
    parser.add_argument("--dataset")
    parser.add_argument("--b-in")
    args = parser.parse_args()
    proto = load_protocol(args.protocol.resolve())
    validate_protocol(proto)
    base_cfg = base_e8_config(proto)
    e8.validate_config(base_cfg)
    output = (args.output or _default_output(proto)).resolve()
    if args.command == "validate":
        print(json.dumps({"valid": True, "protocol_sha256": e8.sha256(args.protocol.resolve())}, indent=2))
    elif args.command == "preflight":
        output.mkdir(parents=True, exist_ok=True)
        preflight(proto, base_cfg, output, args.device)
    elif args.command == "run-cell":
        if not args.model or not args.dataset:
            parser.error("run-cell requires --model and --dataset")
        b_in_list = [str(args.b_in)] if args.b_in else [str(v) for v in proto["design"]["B_in_grid"]]
        run_cell(proto, base_cfg, output, str(args.model), str(args.dataset), b_in_list, args.device)
    elif args.command == "run-full":
        for model_name in proto["interface"]["models"]:
            if args.model and args.model != model_name:
                continue
            for dataset_spec in proto["data"]["datasets"]:
                if args.dataset and args.dataset != dataset_spec["name"]:
                    continue
                run_model_dataset_full(proto, base_cfg, output, model_name, dataset_spec["name"], args.device)
    elif args.command == "adjudicate":
        adjudicate(proto, output)
    elif args.command == "descriptive-summary":
        descriptive_summary(proto, output)


if __name__ == "__main__":
    main()
