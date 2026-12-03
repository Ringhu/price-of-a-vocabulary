#!/usr/bin/env python3
"""Frozen E-9 GIFT-Eval external protocol for E-8 Stage-3 winners."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_CONFIG = HERE / "e9_gift_eval.yaml"
E8_CONFIG = HERE / "e8_preregistered.yaml"
E8_STAGE3 = HERE / "e8_stage3.yaml"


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
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_yaml(path: Path, value: dict) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def validate_config(cfg_path: Path, cfg: dict) -> None:
    if cfg_path.name != "e9_gift_eval.yaml":
        raise RuntimeError("unexpected E-9 config filename")
    if cfg["status"] != "protocol_frozen_before_any_e9_model_result":
        raise RuntimeError("E-9 protocol is not frozen before model results")
    if cfg["classification"] != "LAYER3_EXTERNAL_PROTOCOL_DESCRIPTIVE":
        raise RuntimeError("E-9 must remain an external descriptive protocol")
    data = cfg["data"]
    if data["code_revision"] != "6fdb10df9c17411f0aef5ff862afbec23627c12f":
        raise RuntimeError("GIFT-Eval code revision drifted")
    if data["dataset_revision"] != "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0":
        raise RuntimeError("GIFT-Eval dataset revision drifted")
    if int(data["expected_full_test_configurations"]) != 97:
        raise RuntimeError("GIFT-Eval must have 97 frozen configurations")
    if len(data["development_configurations"]) != 10:
        raise RuntimeError("E-9 development subset must have exactly ten frozen configurations")
    expected_winners = {
        "scratch": 1024,
        "original_checkpoint": 4096,
        "surgery_finetune": 1024,
        "reset_finetune": 256,
    }
    if {arm: int(V) for arm, V in cfg["configuration"]["arms"].items()} != expected_winners:
        raise RuntimeError("E-9 arms drifted from E-8 Stage-3 winners")
    if int(cfg["configuration"]["expected_full_test_jobs"]) != 388:
        raise RuntimeError("E-9 full-test job count drifted")
    if not cfg["configuration"]["no_test_driven_arm_or_vocabulary_selection"]:
        raise RuntimeError("E-9 must forbid test-driven selection")
    training = cfg["training"]
    if float(training["train_fraction"]) != 0.10 or int(training["steps"]) != 1200:
        raise RuntimeError("E-9 training protocol drifted")
    evaluation = cfg["evaluation"]
    if not evaluation["official_gluonts_evaluate_model"] or not evaluation["native_horizon"]:
        raise RuntimeError("E-9 must use official native-horizon evaluation")
    inference = cfg["inference"]
    if inference["primary_role"] != "descriptive_external_coverage" or not inference["cannot_reverse_e8_transfer_verdict"]:
        raise RuntimeError("E-9 cannot add a new E-8 transfer conclusion")


def external_code_hash(cfg: dict) -> str:
    code_root = Path(cfg["execution"]["code_root"])
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=code_root, text=True,
        stderr=subprocess.DEVNULL,
    ).strip()


def validate_assets(cfg: dict) -> dict:
    code_root = Path(cfg["execution"]["code_root"])
    dataset_root = Path(cfg["execution"]["dataset_root"])
    if not code_root.exists() or not dataset_root.exists():
        raise FileNotFoundError("pinned GIFT-Eval code or dataset root is missing")
    observed_code = external_code_hash(cfg)
    if observed_code != cfg["data"]["code_revision"]:
        raise RuntimeError("GIFT-Eval code checkout revision drifted")
    naive = code_root / "results/naive/all_results.csv"
    if not naive.exists():
        raise FileNotFoundError("pinned GIFT-Eval configuration source is missing")
    arrow_files = sorted(dataset_root.glob("**/*.arrow"))
    if not arrow_files:
        raise RuntimeError("GIFT-Eval dataset materialization contains no Arrow files")
    return {
        "code_revision": observed_code,
        "configuration_source": str(naive),
        "configuration_source_sha256": sha256(naive),
        "dataset_root": str(dataset_root),
        "arrow_files": len(arrow_files),
        "materialized_bytes": sum(path.stat().st_size for path in dataset_root.rglob("*") if path.is_file()),
    }


def frozen_configurations(cfg: dict) -> pd.DataFrame:
    path = Path(cfg["execution"]["code_root"]) / "results/naive/all_results.csv"
    frame = pd.read_csv(path)
    required = {"dataset", "domain", "num_variates"}
    if not required.issubset(frame.columns):
        raise RuntimeError("official GIFT-Eval configuration source schema drifted")
    configs = frame[["dataset", "domain", "num_variates"]].drop_duplicates().copy()
    if len(configs) != int(cfg["data"]["expected_full_test_configurations"]):
        raise RuntimeError(f"expected 97 GIFT-Eval configurations, found {len(configs)}")
    if set(cfg["data"]["development_configurations"]) - set(configs["dataset"]):
        raise RuntimeError("frozen development subset is not contained in the full configuration set")
    configs = configs.rename(columns={"dataset": "dataset_config"}).reset_index(drop=True)
    configs.insert(0, "configuration_index", np.arange(len(configs), dtype=int))
    return configs


def enumerate_jobs(cfg: dict, split: str) -> list[dict]:
    configurations = frozen_configurations(cfg)
    if split == "validation":
        selected = set(cfg["data"]["development_configurations"])
        configurations = configurations[configurations["dataset_config"].isin(selected)]
    elif split != "test":
        raise RuntimeError(f"unknown E-9 split: {split}")
    jobs = []
    for row in configurations.itertuples(index=False):
        for arm, V in cfg["configuration"]["arms"].items():
            safe = str(row.dataset_config).replace("/", "__")
            jobs.append(
                {
                    "job_id": f"e9__{split}__{safe}__{arm}__V{int(V)}__seed{int(cfg['configuration']['seed'])}",
                    "split": split,
                    "configuration_index": int(row.configuration_index),
                    "dataset_config": str(row.dataset_config),
                    "domain": str(row.domain),
                    "num_variates": int(row.num_variates),
                    "arm": arm,
                    "V": int(V),
                    "seed": int(cfg["configuration"]["seed"]),
                }
            )
    return jobs


def preregister(cfg_path: Path, cfg: dict, output: Path) -> None:
    validate_config(cfg_path, cfg)
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("jobs/*/metrics.json")) or (output / "manifest.yaml").exists():
        raise RuntimeError("cannot preregister E-9 after results or a prior manifest exist")
    assets = validate_assets(cfg)
    configs = frozen_configurations(cfg)
    validation_jobs = enumerate_jobs(cfg, "validation")
    test_jobs = enumerate_jobs(cfg, "test")
    if len(validation_jobs) != 40 or len(test_jobs) != 388:
        raise RuntimeError("E-9 frozen job cardinality drifted")
    configs.to_csv(output / "frozen_configurations.csv", index=False)
    pd.DataFrame(validation_jobs).to_csv(output / "validation_jobs.csv", index=False)
    pd.DataFrame(test_jobs).to_csv(output / "test_jobs.csv", index=False)
    manifest = {
        "schema_version": 1,
        "run_id": cfg["run_id"],
        "experiment": cfg["experiment"],
        "status": "PREREGISTERED_BEFORE_E9_MODEL_RESULTS",
        "classification": cfg["classification"],
        "registered_at_utc": utc_now(),
        "source_git_hash": git_hash(),
        "config_sha256": sha256(cfg_path),
        "runner_sha256": sha256(Path(__file__)),
        "E8_config_sha256": sha256(E8_CONFIG),
        "E8_stage3_protocol_sha256": sha256(E8_STAGE3),
        "assets": assets,
        "resolved": {
            "configurations": len(configs),
            "validation_jobs": len(validation_jobs),
            "test_jobs": len(test_jobs),
            "arms": cfg["configuration"]["arms"],
            "seed": int(cfg["configuration"]["seed"]),
        },
        "environment": {
            "host": socket.gethostname(), "platform": platform.platform(),
            "python": sys.version, "executable": sys.executable,
        },
        "registered_config": cfg,
    }
    write_yaml(output / "manifest.yaml", manifest)
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"output": str(output), **manifest["resolved"]}, indent=2))


def verify_registration(cfg_path: Path, output: Path) -> dict:
    path = output / "manifest.json"
    if not path.exists():
        raise RuntimeError("run E-9 preregister first")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["config_sha256"] != sha256(cfg_path):
        raise RuntimeError("E-9 config hash drifted")
    if manifest["runner_sha256"] != sha256(Path(__file__)):
        raise RuntimeError("E-9 runner hash drifted")
    if manifest["source_git_hash"] != git_hash():
        raise RuntimeError("E-9 source hash drifted")
    validate_assets(read_yaml(cfg_path))
    return manifest


PRETTY_TO_RAW = {
    "saugeen": "saugeenday",
    "temperature_rain": "temperature_rain_with_missing",
    "kdd_cup_2018": "kdd_cup_2018_with_missing",
    "car_parts": "car_parts_with_missing",
    "loop_seattle": "LOOP_SEATTLE",
    "sz_taxi": "SZ_TAXI",
    "m_dense": "M_DENSE",
}


def resolve_dataset_name(dataset_config: str, data_root: Path) -> tuple[str, str]:
    pretty, frequency, term = dataset_config.split("/")
    raw = PRETTY_TO_RAW.get(pretty, pretty)
    with_frequency = data_root / raw / frequency
    if with_frequency.exists():
        name = f"{raw}/{frequency}"
    elif (data_root / raw).exists():
        name = raw
    else:
        raise FileNotFoundError(f"cannot map frozen config to dataset materialization: {dataset_config}")
    return name, term


def load_gift_dataset(cfg: dict, dataset_config: str):
    from gift_eval.data import Dataset

    name, term = resolve_dataset_name(dataset_config, Path(cfg["execution"]["dataset_root"]))
    initial = Dataset(name=name, term=term, to_univariate=False)
    return Dataset(name=name, term=term, to_univariate=initial.target_dim > 1)


def validation_test_data(dataset):
    from gluonts.dataset.split import split

    offset = -dataset.prediction_length * (dataset.windows + 1)
    _, template = split(dataset.gluonts_dataset, offset=offset)
    return template.generate_instances(
        prediction_length=dataset.prediction_length,
        windows=1,
        distance=dataset.prediction_length,
    )


def training_window_reservoir(dataset, cfg: dict, seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
    context_length = int(cfg["training"]["context_length"])
    fraction = float(cfg["training"]["train_fraction"])
    entries = []
    counts = []
    raw_points = 0
    for entry in dataset.training_dataset:
        values = np.asarray(entry["target"], dtype=np.float32).reshape(-1)
        raw_points += len(values)
        endpoints = np.flatnonzero(np.isfinite(values))[1:]
        count = max(1, int(math.floor(len(endpoints) * fraction))) if len(endpoints) else 0
        selected = endpoints[:count]
        entries.append((values, selected))
        counts.append(len(selected))
    total = int(sum(counts))
    if total <= 0:
        raise RuntimeError("GIFT-Eval configuration has no finite training windows")
    reservoir_size = min(total, int(cfg["training"]["maximum_window_reservoir_per_configuration"]))
    rng = np.random.default_rng(seed)
    global_indices = np.sort(rng.choice(total, size=reservoir_size, replace=False))
    cumulative = np.cumsum(counts)
    contexts = np.full((reservoir_size, context_length), np.nan, dtype=np.float32)
    targets = np.empty((reservoir_size, 1), dtype=np.float32)
    for row, global_index in enumerate(global_indices):
        entry_index = int(np.searchsorted(cumulative, global_index, side="right"))
        start = 0 if entry_index == 0 else int(cumulative[entry_index - 1])
        values, endpoints = entries[entry_index]
        endpoint = int(endpoints[int(global_index - start)])
        history = values[max(0, endpoint - context_length):endpoint]
        contexts[row, -len(history):] = history
        targets[row, 0] = values[endpoint]
    return contexts, targets, {
        "n_sliding_windows": total,
        "reservoir_size": reservoir_size,
        "raw_training_points_summed_over_series": raw_points,
        "n_series": len(entries),
    }


def configured_pipeline(cfg: dict, job: dict, dataset):
    sys.path.insert(0, str(ROOT))
    from chronos_integration import run_e8_chronos as e8

    e8_cfg = read_yaml(E8_CONFIG)
    pipeline = e8.configure_pipeline(e8_cfg, job["arm"], int(job["V"]), int(job["seed"]), "cuda")
    if e8_cfg["arms"][job["arm"]]["finetune"]:
        contexts, targets, training_meta = training_window_reservoir(dataset, cfg, int(job["seed"]))
        e8_cfg = dict(e8_cfg)
        e8_cfg["training"] = dict(e8_cfg["training"])
        e8_cfg["training"].update(
            {
                "stage3_steps": int(cfg["training"]["steps"]),
                "learning_rate": float(cfg["training"]["learning_rate"]),
                "weight_decay": float(cfg["training"]["weight_decay"]),
                "batch_size": int(cfg["training"]["batch_size"]),
                "gradient_clip_norm": float(cfg["training"]["gradient_clip_norm"]),
            }
        )
        losses = e8.train_pipeline(
            pipeline, contexts, targets, e8_cfg, stage=3, seed=int(job["seed"]), arm=job["arm"]
        )
    else:
        losses = []
        training_meta = {
            "n_sliding_windows": None,
            "reservoir_size": 0,
            "raw_training_points_summed_over_series": None,
            "n_series": None,
        }
    return pipeline, losses, training_meta


@dataclass
class ChronosGluonTSPredictor:
    pipeline: object
    prediction_length: int
    num_samples: int

    def predict(self, test_data_input, batch_size: int = 64):
        import torch
        from gluonts.itertools import batcher
        from gluonts.model.forecast import SampleForecast

        forecasts = []
        for batch in batcher(test_data_input, batch_size=batch_size):
            contexts = [torch.as_tensor(entry["target"], dtype=torch.float32) for entry in batch]
            with torch.no_grad():
                samples = self.pipeline.predict(
                    contexts,
                    prediction_length=self.prediction_length,
                    num_samples=self.num_samples,
                    limit_prediction_length=False,
                ).numpy()
            for item, entry in zip(samples, batch):
                forecasts.append(
                    SampleForecast(samples=item, start_date=entry["start"] + len(entry["target"]))
                )
        return forecasts


def official_metrics():
    from gluonts.ev.metrics import (
        MAE,
        MAPE,
        MASE,
        MSE,
        MSIS,
        ND,
        NRMSE,
        RMSE,
        SMAPE,
        MeanWeightedSumQuantileLoss,
    )

    return [
        MSE(forecast_type="mean"),
        MSE(forecast_type=0.5),
        MAE(),
        MASE(),
        MAPE(),
        SMAPE(),
        MSIS(),
        RMSE(),
        NRMSE(),
        ND(),
        MeanWeightedSumQuantileLoss(
            quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        ),
    ]


def evaluate_job(cfg: dict, job: dict, dataset, pipeline, split: str) -> dict:
    from gluonts.model import evaluate_model
    from gluonts.time_feature import get_seasonality

    test_data = validation_test_data(dataset) if split == "validation" else dataset.test_data
    n_test_instances = len(test_data)
    predictor = ChronosGluonTSPredictor(
        pipeline=pipeline,
        prediction_length=int(dataset.prediction_length),
        num_samples=int(cfg["evaluation"]["forecast_samples"]),
    )
    started = time.perf_counter()
    result = evaluate_model(
        predictor,
        test_data=test_data,
        metrics=official_metrics(),
        batch_size=int(cfg["evaluation"]["batch_size"]),
        axis=None,
        mask_invalid_label=bool(cfg["evaluation"]["mask_invalid_label"]),
        allow_nan_forecast=bool(cfg["evaluation"]["allow_nan_forecast"]),
        seasonality=get_seasonality(dataset.freq),
    )
    metrics = {key: float(np.asarray(value).reshape(-1)[0]) for key, value in result.items()}
    primary_key = "mean_weighted_sum_quantile_loss"
    if primary_key not in metrics or not np.isfinite(metrics[primary_key]):
        raise RuntimeError("official GIFT-Eval primary metric is missing or non-finite")
    return {
        **metrics,
        "prediction_length": int(dataset.prediction_length),
        "windows": int(dataset.windows if split == "test" else 1),
        "source_target_dim": int(dataset.target_dim),
        "n_test_instances": int(n_test_instances),
        "evaluation_seconds": time.perf_counter() - started,
    }


def run_job(cfg_path: Path, cfg: dict, output: Path, job_id: str) -> None:
    verify_registration(cfg_path, output)
    jobs = pd.concat(
        [pd.read_csv(output / "validation_jobs.csv"), pd.read_csv(output / "test_jobs.csv")],
        ignore_index=True,
    )
    selected = jobs[jobs["job_id"] == job_id]
    if len(selected) != 1:
        raise RuntimeError(f"unknown or ambiguous E-9 job: {job_id}")
    job = selected.iloc[0].to_dict()
    split = str(job["split"])
    if split == "test" and not (output / "test_authorization_manifest.yaml").exists():
        raise RuntimeError("authorize the full test only after validation completes")
    job_output = output / "jobs" / job_id
    if (job_output / "DONE").exists():
        print(f"already complete: {job_id}")
        return
    job_output.mkdir(parents=True, exist_ok=True)
    dataset = load_gift_dataset(cfg, str(job["dataset_config"]))
    pipeline, losses, training_meta = configured_pipeline(cfg, job, dataset)
    metrics = evaluate_job(cfg, job, dataset, pipeline, split)
    result = {**job, **metrics, **training_meta}
    write_json(job_output / "metrics.json", result)
    pd.DataFrame({"step": np.arange(len(losses)), "loss": losses}).to_csv(
        job_output / "training_loss.csv", index=False
    )
    metadata = {
        **job,
        "status": "COMPLETE",
        "completed_at_utc": utc_now(),
        "source_git_hash": git_hash(),
        "config_sha256": sha256(cfg_path),
        "runner_sha256": sha256(Path(__file__)),
        "gift_eval_code_revision": cfg["data"]["code_revision"],
        "gift_eval_dataset_revision": cfg["data"]["dataset_revision"],
        "judgment_eligible": False,
        "cannot_reverse_e8_transfer_verdict": True,
    }
    write_json(job_output / "metadata.json", metadata)
    (job_output / "DONE").write_text("COMPLETE\n", encoding="ascii")
    print(json.dumps(result, indent=2))


def run_shard(cfg_path: Path, cfg: dict, output: Path, split: str, shard_index: int, num_shards: int) -> None:
    jobs = pd.read_csv(output / f"{'validation' if split == 'validation' else 'test'}_jobs.csv")
    for job_id in jobs.iloc[shard_index::num_shards]["job_id"]:
        run_job(cfg_path, cfg, output, str(job_id))


def collect_split(cfg: dict, output: Path, split: str) -> pd.DataFrame:
    jobs = pd.read_csv(output / f"{'validation' if split == 'validation' else 'test'}_jobs.csv")
    rows = []
    for job in jobs.itertuples(index=False):
        job_output = output / "jobs" / str(job.job_id)
        if not (job_output / "DONE").exists() or not (job_output / "metrics.json").exists():
            raise RuntimeError(f"incomplete E-9 {split} job: {job.job_id}")
        metrics = json.loads((job_output / "metrics.json").read_text(encoding="utf-8"))
        metadata = json.loads((job_output / "metadata.json").read_text(encoding="utf-8"))
        if metrics["split"] != split or metadata["split"] != split:
            raise RuntimeError(f"E-9 split metadata drifted: {job.job_id}")
        if metadata["gift_eval_dataset_revision"] != cfg["data"]["dataset_revision"]:
            raise RuntimeError(f"E-9 dataset revision drifted: {job.job_id}")
        rows.append(metrics)
    return pd.DataFrame(rows)


def authorize_test(cfg_path: Path, cfg: dict, output: Path) -> None:
    verify_registration(cfg_path, output)
    if list(output.glob("jobs/e9__test__*/metrics.json")):
        raise RuntimeError("cannot authorize E-9 test after test results exist")
    validation = collect_split(cfg, output, "validation")
    if len(validation) != 40:
        raise RuntimeError("E-9 validation coverage is incomplete")
    validation.to_csv(output / "validation_metrics.csv", index=False)
    manifest = {
        "schema_version": 1,
        "status": "AUTHORIZED_AFTER_VALIDATION_BEFORE_TEST_RESULTS",
        "authorized_at_utc": utc_now(),
        "validation_jobs": len(validation),
        "test_jobs": 388,
        "selection_from_validation": False,
        "arms_and_V_unchanged": cfg["configuration"]["arms"],
        "source_git_hash": git_hash(),
        "config_sha256": sha256(cfg_path),
        "cannot_reverse_e8_transfer_verdict": True,
    }
    write_yaml(output / "test_authorization_manifest.yaml", manifest)
    print(json.dumps(manifest, indent=2))


def summarize_test(cfg_path: Path, cfg: dict, output: Path) -> dict:
    manifest = verify_registration(cfg_path, output)
    test = collect_split(cfg, output, "test")
    if len(test) != 388:
        raise RuntimeError("E-9 full-test coverage is incomplete")
    test.to_csv(output / "test_metrics.csv", index=False)
    primary = "mean_weighted_sum_quantile_loss"
    summary = test.groupby(["arm", "V"], as_index=False)[primary].agg(["median", "mean"]).reset_index()
    summary.to_csv(output / "test_summary.csv", index=False)
    pivot = test.pivot(index="dataset_config", columns="arm", values=primary)
    if set(pivot.columns) != set(cfg["configuration"]["arms"]):
        raise RuntimeError("E-9 paired arm coverage is incomplete")
    paired = pd.DataFrame({"dataset_config": pivot.index})
    for arm in ("scratch", "surgery_finetune", "reset_finetune"):
        paired[f"{arm}_relative_delta_vs_original"] = (
            pivot[arm] - pivot["original_checkpoint"]
        ) / pivot["original_checkpoint"]
    paired.to_csv(output / "paired_deltas_vs_original.csv", index=False)
    result = {
        "status": "COMPLETED_DESCRIPTIVE",
        "judgment_eligible": False,
        "cannot_reverse_e8_transfer_verdict": True,
        "configurations": int(test["dataset_config"].nunique()),
        "jobs": len(test),
        "error_jobs": 0,
        "arms": cfg["configuration"]["arms"],
        "primary_metric": primary,
        "median_relative_delta_vs_original": {
            arm: float(np.median(paired[f"{arm}_relative_delta_vs_original"]))
            for arm in ("scratch", "surgery_finetune", "reset_finetune")
        },
        "created_at_utc": utc_now(),
    }
    write_json(output / "completion.json", result)
    manifest.update({"status": "COMPLETE", "completed_at_utc": utc_now(), "result": result})
    write_yaml(output / "manifest.yaml", manifest)
    write_json(output / "manifest.json", manifest)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "validate", "preregister", "list-validation", "list-test", "run-job",
            "run-validation-shard", "authorize-test", "run-test-shard", "summarize-test",
        ],
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--job-id")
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
    elif args.command == "list-validation":
        print(pd.DataFrame(enumerate_jobs(cfg, "validation")).to_csv(index=False), end="")
    elif args.command == "list-test":
        print(pd.DataFrame(enumerate_jobs(cfg, "test")).to_csv(index=False), end="")
    elif args.command == "run-job":
        if not args.job_id:
            parser.error("run-job requires --job-id")
        run_job(cfg_path, cfg, output, args.job_id)
    elif args.command in {"run-validation-shard", "run-test-shard"}:
        if args.shard_index is None or args.num_shards is None:
            parser.error("shard commands require --shard-index and --num-shards")
        if not 0 <= args.shard_index < args.num_shards:
            parser.error("shard index must be in [0, num-shards)")
        split = "validation" if args.command == "run-validation-shard" else "test"
        run_shard(cfg_path, cfg, output, split, args.shard_index, args.num_shards)
    elif args.command == "authorize-test":
        authorize_test(cfg_path, cfg, output)
    elif args.command == "summarize-test":
        print(json.dumps(summarize_test(cfg_path, cfg, output), indent=2))


if __name__ == "__main__":
    main()
