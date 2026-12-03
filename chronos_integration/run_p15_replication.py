#!/usr/bin/env python3
"""P15 replication: does Chronos-t5-tiny scratch V=1024 vs V=4096 (the p12
confirmed contrast on ETTh1) survive on seven new datasets?

The runner reuses the frozen e8 module (``run_e8_chronos``) for every load,
window, tokenizer, training, and evaluation step. It never modifies that
module. For each dataset it builds an in-memory copy of the frozen e8 base
config with the dataset-specific ``data.datasets`` block and the dataset-specific
``evaluation.stage3_test_windows_per_domain`` cap. Judgment is done per dataset
(no aggregation across datasets); the p12 result is not touched.
"""
from __future__ import annotations

import argparse
import copy
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e8_chronos as e8  # frozen module: imported, never modified

PROTOCOL_PATH = HERE / "p15_replication.yaml"

DATASET_ORDER_SMALL_FIRST = [
    "exchange_rate",  # smallest by n_sliding_windows
    "ETTh1",  # placeholder if ever included (kept out by default)
    "ETTh2",
    "traffic",
    "electricity",
    "weather",
    "ETTm1",
    "ETTm2",
]


def load_protocol(path: Path) -> dict:
    return e8.read_yaml(path)


def validate_protocol(proto: dict, base_cfg: dict) -> None:
    if proto["status"] != "preregistered_frozen_before_any_result":
        raise RuntimeError("P15 protocol is not frozen before results")
    base = proto["base"]
    observed_cfg_sha = e8.sha256(HERE / base["config_file"])
    if observed_cfg_sha != base["config_sha256"]:
        raise RuntimeError("frozen E-8 base config drifted; refusing to run P15")
    observed_runner_sha = e8.sha256(HERE / base["runner_file"])
    if observed_runner_sha != base["runner_sha256"]:
        raise RuntimeError("frozen E-8 runner drifted; refusing to run P15")
    e8.validate_config(base_cfg)
    design = proto["design"]
    if int(base_cfg["training"]["stage3_steps"]) != int(design["steps_must_equal"]):
        raise RuntimeError("P15 must reuse the frozen 1200-step stage-3 budget")
    if design["family"] != "scratch":
        raise RuntimeError("P15 family must be scratch (mirrors P12 primary)")
    if not base_cfg["arms"]["scratch"]["finetune"]:
        raise RuntimeError("scratch family must be trainable in E-8 base config")
    if list(map(int, design["V_pair"])) != [1024, 4096]:
        raise RuntimeError("P15 contrast must be exactly V=1024 vs V=4096")
    if int(design["V_star"]) != 1024 or int(design["baseline_V"]) != 4096:
        raise RuntimeError("P15 V_star/baseline drifted from P12 confirmed pair")
    seeds = list(map(int, design["seeds"]))
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise RuntimeError("P15 requires exactly five distinct seeds")
    p12_seeds = set(range(6201, 6206))
    if set(seeds) & p12_seeds:
        raise RuntimeError("P15 seeds must be disjoint from P12 (6201..6205)")
    boot = proto["judgment"]["bootstrap"]
    if int(boot["replicates"]) != 10000 or int(boot["seed"]) != 918278:
        raise RuntimeError("bootstrap parameters drifted from the preregistration")
    if float(boot["confidence"]) != 0.95:
        raise RuntimeError("confidence level drifted from the preregistration")
    for dataset in proto["datasets"]["target_full"]:
        if dataset not in proto["dataset_spec"]["per_dataset"]:
            raise RuntimeError(f"target dataset {dataset} missing dataset_spec")


# --- Dataset resolution ---------------------------------------------------

def _channel_sort(cols: Iterable[str]) -> list[str]:
    """Deterministic ordering used only when we do not have a preregistered
    explicit column list: numeric-indexed columns (either ``col_<int>`` or
    bare ``<int>``) come first sorted numerically, and other names come after
    in lexicographic order. This ensures subsampled column lists are stable
    across processes and hosts, and keeps electricity (``col_0..``) and
    traffic (``0,1,..``) on the same intuitive numeric ordering."""

    def key(name: str) -> tuple[int, int, str]:
        if name.startswith("col_") and name[len("col_"):].isdigit():
            return (0, int(name[len("col_"):]), name)
        if name.isdigit():
            return (0, int(name), name)
        return (1, 0, name)

    return sorted(cols, key=key)


def resolve_domain_columns(proto: dict, dataset: str, csv_path: Path) -> list[str]:
    """Return the preregistered channel list for ``dataset``.

    For explicitly-listed datasets the frozen list wins.
    For subsample_32 datasets the columns are drawn on the fly via
    ``numpy.default_rng(channel_subsample_rng_seed).choice`` from the CSV
    header, ``replace=False``. Both branches sort the result deterministically
    so the manifest is stable.
    """
    spec = proto["dataset_spec"]["per_dataset"][dataset]
    if "domain_columns_all" in spec:
        # Preregistered column order (e.g. ETT HUFL..OT) is preserved as-is.
        return list(spec["domain_columns_all"])
    # No hard-coded list: read header from disk and apply the frozen rule.
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    excluded = set(spec.get("exclude_columns") or [])
    candidate = [c for c in header if c not in excluded]
    candidate = _channel_sort(candidate)
    policy = spec["channel_policy"]
    n_used = int(spec["n_channels_used"])
    if policy.startswith("subsample_32_via_default_rng"):
        rng_seed = int(proto["dataset_spec"]["channel_subsample_rng_seed"])
        rng = np.random.default_rng(rng_seed)
        if n_used > len(candidate):
            raise RuntimeError(
                f"{dataset}: cannot subsample {n_used} channels from {len(candidate)}"
            )
        chosen_idx = rng.choice(len(candidate), size=n_used, replace=False)
        chosen = [candidate[int(i)] for i in chosen_idx]
        return _channel_sort(chosen)
    if policy.startswith("use_all"):
        if len(candidate) != n_used:
            raise RuntimeError(
                f"{dataset}: n_channels_used={n_used} but candidate len={len(candidate)}"
            )
        return candidate
    raise RuntimeError(f"{dataset}: unrecognized channel_policy {policy}")


def dataset_present(proto: dict, dataset: str) -> bool:
    root = Path(proto["dataset_spec"]["authoritative_root"])
    filename = proto["dataset_spec"]["per_dataset"][dataset]["file"]
    return (root / filename).is_file()


def build_dataset_cfg(proto: dict, base_cfg: dict, dataset: str) -> dict:
    """Return an in-memory cfg with the frozen E-8 base *plus* a dataset-specific
    ``data`` block and per-dataset eval cap. Frozen files stay untouched."""
    spec = proto["dataset_spec"]["per_dataset"][dataset]
    root = Path(proto["dataset_spec"]["authoritative_root"])
    csv_path = root / spec["file"]
    if not csv_path.exists():
        raise FileNotFoundError(f"authoritative dataset missing: {csv_path}")
    cols = resolve_domain_columns(proto, dataset, csv_path)
    cfg = copy.deepcopy(base_cfg)
    cfg["data"]["authoritative_root"] = str(root)
    cfg["data"]["datasets"] = [
        {"name": dataset, "file": spec["file"], "domain_columns": cols}
    ]
    limit = spec["eval_windows_per_channel"]
    cfg["evaluation"]["stage3_test_windows_per_domain"] = (
        "all" if str(limit).lower() == "all" else int(limit)
    )
    return cfg


# --- Job enumeration ------------------------------------------------------

def available_datasets(proto: dict) -> list[str]:
    all_targets = list(proto["datasets"]["target_full"])
    return [d for d in all_targets if dataset_present(proto, d)]


def _dataset_sort_key(dataset: str) -> tuple[int, str]:
    """Small-first queue order. ``exchange_rate`` is the tiniest, then ETT
    hourly (17k rows), then traffic (~17k × wider), then electricity, then
    weather, then ETTm (69k)."""
    order = {
        "exchange_rate": 0,
        "ETTh1": 1,
        "ETTh2": 2,
        "traffic": 3,
        "electricity": 4,
        "weather": 5,
        "ETTm1": 6,
        "ETTm2": 7,
    }
    return (order.get(dataset, 99), dataset)


def all_jobs(proto: dict, datasets: list[str] | None = None) -> list[dict]:
    design = proto["design"]
    if datasets is None:
        datasets = available_datasets(proto)
    datasets = sorted(datasets, key=_dataset_sort_key)
    jobs = []
    for dataset in datasets:
        for V in map(int, design["V_pair"]):
            for seed in map(int, design["seeds"]):
                jobs.append(
                    {
                        "job_id": f"p15__{dataset}__scratch__V{V}__seed{seed}",
                        "dataset": dataset,
                        "family": "scratch",
                        "V": V,
                        "seed": seed,
                    }
                )
    return jobs


# --- Preregister ----------------------------------------------------------

def preregister(proto: dict, base_cfg: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("jobs/*/metrics.csv")):
        raise RuntimeError("cannot preregister after P15 results exist")
    available = available_datasets(proto)
    jobs = all_jobs(proto, available)
    pd.DataFrame(jobs).to_csv(output / "p15_jobs.csv", index=False)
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
        "expected_jobs_full": int(proto["design"]["expected_jobs_full"]),
        "expected_jobs_min": int(proto["design"]["expected_jobs_min"]),
        "available_datasets_at_preregister": available,
        "pending_datasets_at_preregister": [
            d for d in proto["datasets"]["target_full"] if d not in available
        ],
        "host": socket.gethostname(),
        "python": sys.version,
    }
    (output / "p15_manifest.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "jobs": len(jobs), "available": available}, indent=2))


def refresh_jobs(proto: dict, output: Path) -> dict:
    """Re-scan for pending datasets that now exist and extend the job manifest.

    Existing jobs on disk are preserved. Emits an ``append_log.json`` entry
    each time a dataset flips from pending to available so the enqueue history
    is auditable.
    """
    jobs_path = output / "p15_jobs.csv"
    if not jobs_path.exists():
        raise RuntimeError("run preregister before refresh-jobs")
    existing = pd.read_csv(jobs_path)
    existing_ds = set(existing["dataset"].astype(str))
    all_available = set(available_datasets(proto))
    new_datasets = sorted(all_available - existing_ds, key=_dataset_sort_key)
    if not new_datasets:
        report = {"refreshed_at_utc": e8.utc_now(), "new_datasets": [], "total_jobs": int(len(existing))}
    else:
        new_jobs = all_jobs(proto, new_datasets)
        merged = pd.concat([existing, pd.DataFrame(new_jobs)], ignore_index=True)
        merged.to_csv(jobs_path, index=False)
        report = {
            "refreshed_at_utc": e8.utc_now(),
            "new_datasets": new_datasets,
            "added_jobs": int(len(new_jobs)),
            "total_jobs": int(len(merged)),
        }
    log_path = output / "append_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    log.append(report)
    log_path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


# --- Phase 1: train ------------------------------------------------------

def train_dataset_model(
    proto: dict, base_cfg: dict, dataset: str, V: int, seed: int, device: str
):
    cfg = build_dataset_cfg(proto, base_cfg, dataset)
    domains = e8.load_domains(cfg)
    contexts, targets, _ = e8.make_windows(domains, cfg)
    pipeline = e8.configure_pipeline(cfg, "scratch", V, seed, device)
    start = time.monotonic()
    losses = e8.train_pipeline(pipeline, contexts, targets, cfg, 3, seed, "scratch")
    wallclock = time.monotonic() - start
    return cfg, pipeline, losses, wallclock, len(contexts), domains


def phase1_diagnostics(pipeline, losses: list[float], V: int) -> dict:
    model = pipeline.model.model
    embedding = model.get_input_embeddings().weight
    output_head = model.get_output_embeddings().weight
    losses_arr = np.asarray(losses, dtype=float)
    diag = {
        "n_steps": int(len(losses_arr)),
        "losses_all_finite": bool(np.all(np.isfinite(losses_arr))),
        "initial_loss": float(losses_arr[0]),
        "final_loss": float(losses_arr[-1]),
        "final_leq_initial": bool(losses_arr[-1] <= losses_arr[0]),
        "embedding_rows": int(embedding.shape[0]),
        "embedding_rows_match_V": bool(int(embedding.shape[0]) == int(V)),
        "output_head_rows": int(output_head.shape[0]),
        "output_head_rows_match_V": bool(int(output_head.shape[0]) == int(V)),
        "tied_embeddings": bool(embedding.data_ptr() == output_head.data_ptr()),
        "embedding_parameters": int(embedding.numel()),
        "total_parameters": int(sum(p.numel() for p in model.parameters())),
    }
    diag["gates_pass"] = bool(
        diag["losses_all_finite"]
        and diag["final_leq_initial"]
        and diag["embedding_rows_match_V"]
        and diag["output_head_rows_match_V"]
        and diag["n_steps"] == 1200
    )
    return diag


def run_phase1_job(proto: dict, base_cfg: dict, output: Path, job: dict, device: str) -> None:
    import torch

    job_dir = output / "jobs" / job["job_id"]
    if (job_dir / "DONE_PHASE1").exists():
        print(f"phase1 already complete: {job['job_id']}")
        return
    job_dir.mkdir(parents=True, exist_ok=True)
    _cfg, pipeline, losses, wallclock, n_windows, _domains = train_dataset_model(
        proto, base_cfg, job["dataset"], int(job["V"]), int(job["seed"]), device
    )
    diag = phase1_diagnostics(pipeline, losses, int(job["V"]))
    diag.update(
        {
            "job_id": job["job_id"],
            "dataset": job["dataset"],
            "family": job["family"],
            "V": int(job["V"]),
            "seed": int(job["seed"]),
            "train_wallclock_seconds": float(wallclock),
            "n_sliding_windows": int(n_windows),
            "device": device,
            "completed_at_utc": e8.utc_now(),
            "source_git_hash": e8.git_hash(),
            "protocol_sha256": e8.sha256(PROTOCOL_PATH),
        }
    )
    state = {k: v.detach().cpu() for k, v in pipeline.model.model.state_dict().items()}
    torch.save(state, job_dir / "model_state.pt")
    pd.DataFrame({"step": np.arange(len(losses)), "loss": losses}).to_csv(
        job_dir / "training_loss.csv", index=False
    )
    (job_dir / "phase1_diag.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
    (job_dir / "DONE_PHASE1").write_text("COMPLETE\n", encoding="ascii")
    print(json.dumps({"job_id": job["job_id"], "gates_pass": diag["gates_pass"], "seconds": round(wallclock, 1)}))


# --- Phase 1 gate ---------------------------------------------------------

def check_phase1(proto: dict, output: Path, datasets: list[str] | None = None) -> dict:
    jobs = pd.read_csv(output / "p15_jobs.csv")
    if datasets is not None:
        jobs = jobs[jobs["dataset"].isin(datasets)]
    rows = []
    for job in jobs.itertuples(index=False):
        diag_path = output / "jobs" / str(job.job_id) / "phase1_diag.json"
        done_path = output / "jobs" / str(job.job_id) / "DONE_PHASE1"
        if not diag_path.exists() or not done_path.exists():
            raise RuntimeError(f"EXECUTION_FAILURE: incomplete phase-1 job {job.job_id}")
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        rows.append({"job_id": str(job.job_id), "dataset": str(job.dataset), "gates_pass": bool(diag["gates_pass"])})
    report = {
        "all_pass": bool(all(row["gates_pass"] for row in rows)),
        "n_jobs": len(rows),
        "failed_jobs": [row["job_id"] for row in rows if not row["gates_pass"]],
        "scope_datasets": sorted(set(row["dataset"] for row in rows)),
        "checked_at_utc": e8.utc_now(),
    }
    (output / "phase1_gate_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["all_pass"]:
        raise RuntimeError(f"EXECUTION_FAILURE: phase-1 gates failed for {report['failed_jobs']}")
    print(json.dumps(report, indent=2))
    return report


# --- Phase 2: evaluate ----------------------------------------------------

def run_phase2_job(proto: dict, base_cfg: dict, output: Path, job: dict, device: str) -> None:
    import torch

    gate_path = output / "phase1_gate_report.json"
    if not gate_path.exists():
        raise RuntimeError("run check-phase1 before any phase-2 evaluation")
    gate_report = json.loads(gate_path.read_text(encoding="utf-8"))
    if not gate_report["all_pass"]:
        raise RuntimeError("phase-1 gates did not pass; phase 2 is forbidden")
    if job["dataset"] not in gate_report.get("scope_datasets", []):
        raise RuntimeError(
            f"phase1 gate report does not cover dataset {job['dataset']}; re-run check-phase1"
        )
    job_dir = output / "jobs" / job["job_id"]
    if (job_dir / "DONE_PHASE2").exists():
        print(f"phase2 already complete: {job['job_id']}")
        return
    cfg = build_dataset_cfg(proto, base_cfg, job["dataset"])
    domains = e8.load_domains(cfg)
    pipeline = e8.configure_pipeline(cfg, "scratch", int(job["V"]), int(job["seed"]), device)
    state = torch.load(job_dir / "model_state.pt", map_location=device, weights_only=True)
    pipeline.model.model.load_state_dict(state, strict=True)
    eval_seed = 700000 + int(job["seed"])
    torch.manual_seed(eval_seed)
    start = time.monotonic()
    metrics = e8.evaluate_pipeline(pipeline, domains, cfg, 3)
    wallclock = time.monotonic() - start
    # e8.evaluate_pipeline already emits a "dataset" column derived from the
    # domain key; drop it so the job-level dataset name is the single source.
    metrics = metrics.drop(columns=["dataset"])
    metrics.insert(0, "job_id", job["job_id"])
    metrics.insert(1, "dataset", job["dataset"])
    metrics.insert(2, "family", job["family"])
    metrics.insert(3, "V", int(job["V"]))
    metrics.insert(4, "B", int(job["V"]) - int(base_cfg["checkpoint"]["n_special_tokens"]) - 1)
    metrics.insert(5, "seed", int(job["seed"]))
    metrics.to_csv(job_dir / "metrics.csv", index=False)
    metadata = {
        "job_id": job["job_id"],
        "dataset": job["dataset"],
        "eval_sampling_seed": eval_seed,
        "eval_wallclock_seconds": float(wallclock),
        "completed_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
    }
    (job_dir / "phase2_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (job_dir / "DONE_PHASE2").write_text("COMPLETE\n", encoding="ascii")
    print(json.dumps({"job_id": job["job_id"], "seconds": round(wallclock, 1)}))


# --- Shards ---------------------------------------------------------------

def run_shard(
    proto: dict,
    base_cfg: dict,
    output: Path,
    phase: int,
    shard_index: int,
    num_shards: int,
    device: str,
    datasets: list[str] | None = None,
) -> None:
    jobs = pd.read_csv(output / "p15_jobs.csv")
    if datasets is not None:
        jobs = jobs[jobs["dataset"].isin(datasets)]
    # Preserve small-first ordering, then shard by stride so early workers
    # complete easy datasets first.
    jobs = jobs.reset_index(drop=True)
    selected = jobs.iloc[shard_index::num_shards]
    for job in selected.to_dict("records"):
        if phase == 1:
            run_phase1_job(proto, base_cfg, output, job, device)
        else:
            run_phase2_job(proto, base_cfg, output, job, device)


# --- Preflight ------------------------------------------------------------

def preflight(proto: dict, base_cfg: dict, output: Path, device: str) -> dict:
    pf = proto["preflight"]
    pf_dir = output / "preflight"
    pf_dir.mkdir(parents=True, exist_ok=True)
    dataset = str(pf["dataset"])
    V = int(pf["V"])
    seed = int(pf["seed"])
    family = str(pf["family"])
    if family != "scratch":
        raise RuntimeError("preflight family must be scratch")
    cfg, pipeline, losses, train_wallclock, n_windows, domains = train_dataset_model(
        proto, base_cfg, dataset, V, seed, device
    )
    diag = phase1_diagnostics(pipeline, losses, V)
    diag.update(
        {
            "dataset": dataset,
            "family": family,
            "V": V,
            "seed": seed,
            "train_wallclock_seconds": float(train_wallclock),
            "n_sliding_windows": int(n_windows),
        }
    )
    if not diag["gates_pass"]:
        (pf_dir / "preflight_diag.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError("EXECUTION_FAILURE: preflight loss gates failed")
    import torch

    eval_seed = 700000 + seed
    torch.manual_seed(eval_seed)
    eval_start = time.monotonic()
    metrics = e8.evaluate_pipeline(pipeline, domains, cfg, 3)
    eval_wallclock = time.monotonic() - eval_start
    n_channels = len(cfg["data"]["datasets"][0]["domain_columns"])
    if len(metrics) != n_channels:
        raise RuntimeError(
            f"EXECUTION_FAILURE: expected {n_channels} metrics rows, found {len(metrics)}"
        )
    crps = metrics["normalized_CRPS"].to_numpy(dtype=float)
    if not np.all(np.isfinite(crps)) or not np.all(crps > 0):
        raise RuntimeError("EXECUTION_FAILURE: non-finite or non-positive CRPS in preflight")
    pd.DataFrame({"step": np.arange(len(losses)), "loss": losses}).to_csv(
        pf_dir / "training_loss.csv", index=False
    )
    metrics.to_csv(pf_dir / "preflight_metrics.csv", index=False)
    per_job_seconds = float(train_wallclock + eval_wallclock)
    # ETA on 2 GPUs, all 7 datasets in the target set.
    n_datasets_full = len(proto["datasets"]["target_full"])
    n_jobs_full = n_datasets_full * 10
    eta_two_gpu = per_job_seconds * n_jobs_full / 2.0
    report = {
        "dataset": dataset,
        "V": V,
        "seed": seed,
        "n_channels_expected": n_channels,
        "n_metrics_rows": int(len(metrics)),
        "loss_gates_pass": bool(diag["gates_pass"]),
        "train_wallclock_seconds": float(train_wallclock),
        "eval_wallclock_seconds": float(eval_wallclock),
        "per_job_seconds_estimate": per_job_seconds,
        "expected_full_jobs": int(n_jobs_full),
        "eta_two_gpu_seconds": eta_two_gpu,
        "eta_two_gpu_hours": eta_two_gpu / 3600.0,
        "eta_notes": (
            "ETTh1-scale train time only. Eval time scales with test-window count; "
            "ETTm has ~4x eval, exchange ~0.5x, weather/electricity/traffic capped at "
            "1000 windows per channel."
        ),
        "device": device,
        "n_sliding_windows": int(n_windows),
        "created_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
    }
    (pf_dir / "preflight_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "dataset", "V", "loss_gates_pass", "n_metrics_rows",
        "train_wallclock_seconds", "eval_wallclock_seconds",
        "eta_two_gpu_hours",
    )}, indent=2))
    return report


# --- Adjudicate -----------------------------------------------------------

def collect_metrics(proto: dict, output: Path, datasets: Iterable[str]) -> pd.DataFrame:
    jobs = pd.read_csv(output / "p15_jobs.csv")
    frames = []
    for dataset in datasets:
        sub = jobs[jobs["dataset"] == dataset]
        for job in sub.itertuples(index=False):
            metrics_path = output / "jobs" / str(job.job_id) / "metrics.csv"
            done_path = output / "jobs" / str(job.job_id) / "DONE_PHASE2"
            if not metrics_path.exists() or not done_path.exists():
                raise RuntimeError(f"EXECUTION_FAILURE: incomplete phase-2 job {job.job_id}")
            frame = pd.read_csv(metrics_path)
            expected = {"dataset": str(job.dataset), "V": int(job.V), "seed": int(job.seed)}
            for column, value in expected.items():
                if set(frame[column]) != {value}:
                    raise RuntimeError(f"{column} metadata drifted for {job.job_id}")
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def bootstrap_ci(values: np.ndarray, replicates: int, seed: int, confidence: float) -> tuple[float, float, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    bootstrap = np.median(values[indices], axis=1)
    alpha = 1.0 - confidence
    lower, upper = np.quantile(bootstrap, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lower), float(upper), bootstrap


def adjudicate(proto: dict, base_cfg: dict, output: Path) -> dict:
    design = proto["design"]
    judgment = proto["judgment"]
    boot = judgment["bootstrap"]
    v_star, v_base = int(design["V_star"]), int(design["baseline_V"])
    seeds_expected = set(map(int, design["seeds"]))
    # Only adjudicate datasets that have all 10 jobs complete.
    jobs = pd.read_csv(output / "p15_jobs.csv")
    per_dataset_results = {}
    delta_frames = []
    descriptive_rows = []
    for dataset, sub in jobs.groupby("dataset"):
        n_jobs = len(sub)
        if n_jobs != 10:
            per_dataset_results[dataset] = {
                "status": "SKIPPED_INCOMPLETE",
                "n_jobs_found": int(n_jobs),
                "reason": "expected 10 jobs (2 V x 5 seeds) but found different count",
            }
            continue
        try:
            metrics = collect_metrics(proto, output, [dataset])
        except RuntimeError as exc:
            per_dataset_results[dataset] = {
                "status": "SKIPPED_INCOMPLETE",
                "reason": str(exc),
            }
            continue
        if not np.all(np.isfinite(metrics["normalized_CRPS"])) or not np.all(metrics["normalized_CRPS"] > 0):
            raise RuntimeError(f"non-finite or non-positive CRPS in {dataset}")
        for (V, cluster), group in metrics.groupby(["V", "cluster_id"]):
            if set(map(int, group["seed"])) != seeds_expected:
                raise RuntimeError(f"seed coverage drifted for {dataset}/V{V}/{cluster}")
            if group["normalized_CRPS"].nunique() < 2:
                raise RuntimeError(
                    f"identical CRPS across seeds for {dataset}/V{V}/{cluster} (semantic invariant violated)"
                )
        seed_mean = (
            metrics.groupby(["V", "cluster_id"], as_index=False)["normalized_CRPS"]
            .mean()
            .rename(columns={"normalized_CRPS": "mean_normalized_CRPS_over_seeds"})
        )
        # descriptive per (V) across channels
        summary = (
            seed_mean.groupby("V", as_index=False)["mean_normalized_CRPS_over_seeds"]
            .agg(["median", "mean"])
            .reset_index()
        )
        summary.insert(0, "dataset", dataset)
        descriptive_rows.append(summary)
        pivot = seed_mean.pivot(index="cluster_id", columns="V", values="mean_normalized_CRPS_over_seeds").sort_index()
        if v_star not in pivot.columns or v_base not in pivot.columns:
            raise RuntimeError(f"missing V columns in pivot for {dataset}")
        deltas = ((pivot[v_star] - pivot[v_base]) / pivot[v_base]).sort_index()
        delta_frame = deltas.rename("delta").reset_index()
        delta_frame.insert(0, "dataset", dataset)
        delta_frame["V_star"] = v_star
        delta_frame["baseline_V"] = v_base
        delta_frames.append(delta_frame)
        values = deltas.to_numpy(dtype=float)
        lower, upper, bootstrap = bootstrap_ci(
            values, int(boot["replicates"]), int(boot["seed"]), float(boot["confidence"])
        )
        pd.DataFrame({"replicate": np.arange(len(bootstrap)), "median_delta": bootstrap}).to_csv(
            output / f"p15_bootstrap_{dataset}.csv", index=False
        )
        per_dataset_results[dataset] = {
            "status": "CONFIRMED" if bool(upper < 0.0) else "NOT_CONFIRMED",
            "n_channels": int(len(values)),
            "median_delta": float(np.median(values)),
            "mean_delta": float(np.mean(values)),
            "ci95_median_delta": [lower, upper],
            "ci_upper_lt_zero": bool(upper < 0.0),
            "criterion": judgment["primary"]["pass_rule"],
        }
    if delta_frames:
        pd.concat(delta_frames, ignore_index=True).to_csv(
            output / "p15_cluster_deltas.csv", index=False
        )
    if descriptive_rows:
        pd.concat(descriptive_rows, ignore_index=True).to_csv(
            output / "p15_descriptive_summary.csv", index=False
        )
    verdict = {
        "signal": proto["signal"],
        "experiment": proto["experiment"],
        "judgment_scope": "per_dataset_independent",
        "V_star": v_star,
        "baseline_V": v_base,
        "seeds": sorted(seeds_expected),
        "family": design["family"],
        "n_datasets_targeted": len(proto["datasets"]["target_full"]),
        "n_datasets_adjudicated": sum(
            1 for r in per_dataset_results.values() if r.get("status") in {"CONFIRMED", "NOT_CONFIRMED"}
        ),
        "n_datasets_confirmed": sum(
            1 for r in per_dataset_results.values() if r.get("status") == "CONFIRMED"
        ),
        "n_datasets_not_confirmed": sum(
            1 for r in per_dataset_results.values() if r.get("status") == "NOT_CONFIRMED"
        ),
        "per_dataset": per_dataset_results,
        "interpretation": judgment["interpretation"],
        "frozen_verdicts_untouched": judgment["frozen_verdicts_untouched"],
        "bootstrap": {"replicates": int(boot["replicates"]), "seed": int(boot["seed"]), "confidence": float(boot["confidence"])},
        "created_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
    }
    (output / "p15_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    return verdict


# --- CLI ------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "validate", "preregister", "refresh-jobs", "list-jobs", "preflight",
            "run-phase1-shard", "check-phase1", "run-phase2-shard", "adjudicate",
        ],
    )
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    parser.add_argument(
        "--datasets", type=str, default=None,
        help="comma-separated dataset names to restrict this shard/check to",
    )
    args = parser.parse_args()
    proto = load_protocol(args.protocol.resolve())
    base_cfg = e8.read_yaml(HERE / proto["base"]["config_file"])
    validate_protocol(proto, base_cfg)
    output = (args.output or Path(proto["execution"]["output_root"])).resolve()
    datasets_arg = None
    if args.datasets:
        datasets_arg = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if args.command == "validate":
        print(json.dumps({"valid": True, "protocol_sha256": e8.sha256(args.protocol.resolve())}, indent=2))
    elif args.command == "preregister":
        preregister(proto, base_cfg, output)
    elif args.command == "refresh-jobs":
        refresh_jobs(proto, output)
    elif args.command == "list-jobs":
        print(pd.DataFrame(all_jobs(proto, datasets_arg)).to_csv(index=False), end="")
    elif args.command == "preflight":
        preflight(proto, base_cfg, output, args.device)
    elif args.command in {"run-phase1-shard", "run-phase2-shard"}:
        if args.shard_index is None or args.num_shards is None:
            parser.error(f"{args.command} requires --shard-index and --num-shards")
        if not 0 <= args.shard_index < args.num_shards:
            parser.error("shard index must be in [0, num-shards)")
        phase = 1 if args.command == "run-phase1-shard" else 2
        run_shard(proto, base_cfg, output, phase, args.shard_index, args.num_shards, args.device, datasets_arg)
    elif args.command == "check-phase1":
        check_phase1(proto, output, datasets_arg)
    elif args.command == "adjudicate":
        adjudicate(proto, base_cfg, output)


if __name__ == "__main__":
    main()
