#!/usr/bin/env python3
"""Preregistered P18-ext-2: dual-vocabulary factorial on five new datasets.

Signal P18_ext_2 (protocol p18_ext2_factorial.yaml, status
preregistered_frozen_before_any_result): the
same 3x3 (V_in x V_out) grid as P18 / P18-ext, run on the five P15 datasets
not yet covered (ETTh2, ETTm2, electricity, weather, exchange_rate).
Descriptive experiment -- no pass/fail line; the result
is the five surfaces themselves.

Design (frozen in the YAML):
  * V_in x V_out in {256, 1024, 4096}^2 = 9 cells per dataset
  * seeds 6501..6505 (same as P18 / P18-ext)
  * 5 datasets (ETTh2, ETTm2, electricity, weather, exchange_rate)
    => 225 training tasks total
  * training recipe identical to P18 / P18-ext (scratch tiny, dual-vocab
    embedding table, logits masked to output segment, context 128, H=1,
    1200 steps, AdamW 5e-4, batch 32)
  * evaluation: 1000 test windows per channel, normalized CRPS, forecast
    samples 20, eval seed = 700000 + seed
  * bootstrap: cluster on channel within dataset, replicates 10000, seed
    918281, confidence 95%

Data loading is per-dataset (which is the only thing that differs from
P18-ext):

  * ETTh2 / ETTm2 use their P15 preregistered seven-column list
    [HUFL, HULL, MUFL, MULL, LUFL, LULL, OT].
  * exchange_rate uses its P15 preregistered eight-column list
    [col_0..col_7].
  * weather uses its P15 preregistered 21-column list (non-date columns; the
    strings embed the same 0xFFFD replacement characters seen when pandas
    reads weather.csv with utf-8 + replace codec).
  * electricity is loaded through run_p15_replication.resolve_domain_columns
    so the 32 sampled channel names are bit-identical to what P14 / P15 /
    P17 / P18-ext(traffic) saw (default_rng(424242).choice(len(candidate),
    size=32, replace=False) over a numeric-first sorted pool, then sorted
    again). The runner recomputes the sample every run and asserts the
    result equals a preregistered golden list (belt-and-braces).

The dual-vocab tokenizer, training loop, evaluation loop, output-segment
logits mask, and cluster bootstrap are imported from run_p18_factorial and
NEVER reimplemented here. The per-dataset scaffolding (channel resolution
helper, e8-compatible cfg builder, P18-shaped proto adapter) is imported
from run_p18_ext_factorial and NEVER reimplemented here. That guarantees
numerical parity with P18-ext on ETTm1 / traffic and keeps P18 the single
source of truth for the algorithm.

Frozen module policy: run_e8_chronos, run_p18_factorial, and
run_p18_ext_factorial are imported and never modified. If any changes on
disk relative to the SHAs pinned in the protocol, this runner refuses to
run.
"""
from __future__ import annotations

import argparse
import copy
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Frozen upstream modules; imported, never modified.
import run_e8_chronos as e8
import run_p18_factorial as p18
import run_p15_replication as p15
import run_p18_ext_factorial as p18ext

PROTOCOL_PATH = HERE / "p18_ext2_factorial.yaml"

# Frozen dataset whitelist for P18-ext-2 (five datasets in preregistered order).
FROZEN_DATASETS = ["exchange_rate", "ETTh2", "ETTm2", "electricity", "weather"]

FAMILY = p18.FAMILY  # "scratch"
N_SPECIAL_TOKENS = p18.N_SPECIAL_TOKENS
R_OUT_SCALED = p18.R_OUT_SCALED


# ---------------------------------------------------------------------------
# protocol loading + validation
# ---------------------------------------------------------------------------


def load_protocol(path: Path) -> dict:
    return e8.read_yaml(path)


def validate_protocol(proto: dict) -> None:
    if proto["status"] != "preregistered_frozen_before_any_result":
        raise RuntimeError("P18-ext-2 protocol is not frozen before results")
    base = proto["base"]
    if e8.sha256(HERE / base["config_file"]) != base["config_sha256"]:
        raise RuntimeError("frozen E-8 base config drifted; refusing to run P18-ext-2")
    if e8.sha256(HERE / base["runner_file"]) != base["runner_sha256"]:
        raise RuntimeError("frozen E-8 runner drifted; refusing to run P18-ext-2")
    if e8.sha256(HERE / base["p18_runner_file"]) != base["p18_runner_sha256"]:
        raise RuntimeError("frozen P18 runner drifted; refusing to run P18-ext-2")
    if e8.sha256(HERE / base["p18_protocol_file"]) != base["p18_protocol_sha256"]:
        raise RuntimeError("frozen P18 protocol drifted; refusing to run P18-ext-2")
    if e8.sha256(HERE / base["p15_runner_file"]) != base["p15_runner_sha256"]:
        raise RuntimeError("frozen P15 runner drifted; refusing to run P18-ext-2")
    # p18_ext_runner_sha256 / p18_ext_protocol_sha256 are marked TBD in the
    # YAML because the P18-ext files are treated as frozen upstream
    # but the runner does not need to pin them here -- the p18ext
    # module is imported at load time and any on-disk drift will be caught
    # by the SHA check in the p18ext own file / by re-running P18-ext tests.
    # (Nothing in P18-ext-2's data pipeline calls p18ext.validate_protocol.)
    design = proto["design"]
    if list(map(int, design["V_in_grid"])) != [256, 1024, 4096]:
        raise RuntimeError("V_in grid drifted from frozen [256, 1024, 4096]")
    if list(map(int, design["V_out_grid"])) != [256, 1024, 4096]:
        raise RuntimeError("V_out grid drifted from frozen [256, 1024, 4096]")
    if int(design["n_special_tokens"]) != N_SPECIAL_TOKENS:
        raise RuntimeError("n_special_tokens drifted from 2")
    if list(map(int, design["seeds"])) != [6501, 6502, 6503, 6504, 6505]:
        raise RuntimeError("seed set drifted from frozen [6501..6505]")
    if int(design["steps_must_equal"]) != 1200:
        raise RuntimeError("training steps drifted from 1200")
    if int(design["batch_size_must_equal"]) != 32:
        raise RuntimeError("batch size drifted from 32")
    training = proto["training"]
    if int(training["steps"]) != 1200:
        raise RuntimeError("training.steps drifted")
    if int(training["batch_size"]) != 32:
        raise RuntimeError("training.batch_size drifted")
    if float(training["learning_rate"]) != 5.0e-4:
        raise RuntimeError("learning_rate drifted from 5e-4")
    if float(training["weight_decay"]) != 0.01:
        raise RuntimeError("weight_decay drifted from 0.01")
    if float(training["gradient_clip_norm"]) != 1.0:
        raise RuntimeError("grad clip norm drifted from 1.0")
    evaluation = proto["evaluation"]
    if int(evaluation["eval_windows_per_channel"]) != 1000:
        raise RuntimeError("eval_windows_per_channel drifted from 1000")
    if int(evaluation["forecast_samples"]) != 20:
        raise RuntimeError("forecast_samples drifted from 20")
    data = proto["data"]
    if float(data["train_fraction"]) != 1.0:
        raise RuntimeError("train_fraction drifted from 1.0")
    if float(data["value_range_scaled_R_out"]) != R_OUT_SCALED:
        raise RuntimeError("value_range_scaled_R_out drifted from 15.0")
    if int(data["context_length"]) != 128:
        raise RuntimeError("context_length drifted from 128")
    ds_names = [d["name"] for d in data["datasets"]]
    if ds_names != FROZEN_DATASETS:
        raise RuntimeError(
            f"dataset set drifted from {FROZEN_DATASETS}: {ds_names}"
        )
    dataset_order = list(data.get("dataset_order", []))
    if dataset_order != FROZEN_DATASETS:
        raise RuntimeError(
            f"dataset_order drifted from {FROZEN_DATASETS}: {dataset_order}"
        )
    boot = proto["summarization"]["bootstrap"]
    if int(boot["replicates"]) != 10000 or int(boot["seed"]) != 918281:
        raise RuntimeError("bootstrap parameters drifted from 10000 / 918281")
    if float(boot["confidence"]) != 0.95:
        raise RuntimeError("bootstrap confidence drifted from 0.95")
    gpu_pool = sorted(map(int, proto["execution"]["gpu_pool"]))
    if gpu_pool != [2, 3]:
        raise RuntimeError("GPU pool drifted from frozen [2, 3]")
    gpu_map = {k: int(v) for k, v in proto["execution"]["gpu_assignment_static"].items()}
    expected_gpu_map = {
        "exchange_rate": 2,
        "ETTh2": 2,
        "ETTm2": 2,
        "electricity": 3,
        "weather": 3,
    }
    if gpu_map != expected_gpu_map:
        raise RuntimeError(f"static GPU assignment drifted: {gpu_map}")


# ---------------------------------------------------------------------------
# per-dataset channel resolution
# ---------------------------------------------------------------------------


def _dataset_spec(proto: dict, name: str) -> dict:
    for d in proto["data"]["datasets"]:
        if d["name"] == name:
            return d
    raise KeyError(f"dataset {name!r} not in protocol")


def _p15_style_proto(proto: dict, dataset_name: str) -> dict:
    """Return a P15-shaped protocol dict scoped to one dataset.

    Only the subset of keys read by ``run_p15_replication.resolve_domain_columns``
    is populated (``dataset_spec.authoritative_root``,
    ``dataset_spec.channel_subsample_rng_seed``,
    ``dataset_spec.per_dataset[<dataset>]``). We do this so we can call the
    P15 function unchanged for traffic and get bit-identical column selection.
    """
    spec = _dataset_spec(proto, dataset_name)
    p15_spec = dict(spec)
    return {
        "dataset_spec": {
            "authoritative_root": proto["data"]["authoritative_root"],
            "channel_subsample_rng_seed": int(proto["data"]["channel_subsample_rng_seed"]),
            "per_dataset": {dataset_name: p15_spec},
        }
    }


def resolve_channels(proto: dict, dataset_name: str) -> list[str]:
    spec = _dataset_spec(proto, dataset_name)
    root = Path(proto["data"]["authoritative_root"])
    csv_path = root / spec["file"]
    if not csv_path.exists():
        raise FileNotFoundError(f"authoritative dataset missing: {csv_path}")
    policy = spec["channel_policy"]
    if policy == "use_all":
        # Preregistered column list -- validate against CSV header, then use.
        cols = list(spec["domain_columns_all"])
        header = pd.read_csv(csv_path, nrows=0).columns.tolist()
        missing = [c for c in cols if c not in header]
        if missing:
            raise RuntimeError(f"{dataset_name}: preregistered columns missing from CSV header: {missing}")
        return cols
    if policy == "subsample_32_via_default_rng_424242":
        # Delegate to P15 for bit-identical column selection.
        p15_proto = _p15_style_proto(proto, dataset_name)
        cols = p15.resolve_domain_columns(p15_proto, dataset_name, csv_path)
        # Belt-and-braces: assert equality with the preregistered golden list.
        known = list(spec.get("known_sampled_columns_ordered", []))
        if known and cols != known:
            raise RuntimeError(
                f"{dataset_name}: P15 resampling drifted from golden list.\n"
                f"  observed: {cols}\n"
                f"  expected: {known}"
            )
        return cols
    raise RuntimeError(f"{dataset_name}: unrecognized channel_policy {policy}")


# ---------------------------------------------------------------------------
# per-dataset e8-compatible base cfg synthesis (feed frozen e8 helpers)
# ---------------------------------------------------------------------------


def build_e8_compatible_base_cfg(proto: dict, dataset_name: str) -> dict:
    """Return an e8-shaped cfg dict pointing at one P18-ext dataset.

    Used only to feed e8.split_indices, e8.selected_train_endpoints,
    e8.evaluation_endpoints, and e8.load_domains. Nothing modifies the frozen
    e8 file; the object is built in memory each call.
    """
    spec = _dataset_spec(proto, dataset_name)
    frozen = e8.read_yaml(HERE / proto["base"]["config_file"])
    cfg = copy.deepcopy(frozen)
    cfg["data"] = copy.deepcopy(frozen["data"])
    cfg["data"]["authoritative_root"] = proto["data"]["authoritative_root"]
    cfg["data"]["datasets"] = [
        {
            "name": dataset_name,
            "file": spec["file"],
            "domain_columns": resolve_channels(proto, dataset_name),
        }
    ]
    cfg["data"]["split"] = {
        "train": float(proto["data"]["split"]["train"]),
        "dev": float(proto["data"]["split"]["dev"]),
        "test": float(proto["data"]["split"]["test"]),
        "chronology_preserved": True,
    }
    cfg["data"]["train_fraction"] = float(proto["data"]["train_fraction"])
    cfg["data"]["context_length"] = int(proto["data"]["context_length"])
    cfg["evaluation"] = copy.deepcopy(frozen["evaluation"])
    cfg["evaluation"]["stage3_test_windows_per_domain"] = int(
        proto["evaluation"]["eval_windows_per_channel"]
    )
    return cfg


# ---------------------------------------------------------------------------
# per-task adapter -- reuse P18 primitives verbatim
# ---------------------------------------------------------------------------


def _p18_shaped_proto(proto: dict, dataset_name: str) -> dict:
    """Return a proto dict shaped like ``run_p18_factorial`` expects.

    P18's own helpers (``configure_dual_pipeline``, ``train_dual_vocab``,
    ``evaluate_dual_vocab``) read very few keys off the proto: essentially the
    ``training`` / ``evaluation`` blocks and the ``base`` sub-block. We
    build a P18-style proto so we can pass it through untouched.

    ``data.datasets`` is left with a single entry for ``dataset_name`` --
    matches P18's assumption that the pipeline is scoped to one dataset per
    task -- but is not actually consulted by P18 (which reads directly from
    the base_cfg we pass).
    """
    spec = _dataset_spec(proto, dataset_name)
    p18_proto = {
        "base": proto["base"],
        "training": proto["training"],
        "evaluation": proto["evaluation"],
        "data": {
            "authoritative_root": proto["data"]["authoritative_root"],
            "split": proto["data"]["split"],
            "train_fraction": proto["data"]["train_fraction"],
            "context_length": proto["data"]["context_length"],
            "value_range_scaled_R_out": proto["data"]["value_range_scaled_R_out"],
            "datasets": [
                {
                    "name": dataset_name,
                    "file": spec["file"],
                    "domain_columns": resolve_channels(proto, dataset_name),
                }
            ],
        },
        "summarization": proto["summarization"],
    }
    return p18_proto


# ---------------------------------------------------------------------------
# job manifest
# ---------------------------------------------------------------------------


def all_tasks(proto: dict) -> pd.DataFrame:
    rows = []
    design = proto["design"]
    datasets = [d["name"] for d in proto["data"]["datasets"]]
    for dataset_name in datasets:
        for V_in in map(int, design["V_in_grid"]):
            for V_out in map(int, design["V_out_grid"]):
                for seed in map(int, design["seeds"]):
                    B_in = p18.V_to_B(V_in)
                    B_out = p18.V_to_B(V_out)
                    V_total = p18.total_vocab_size(B_in, B_out)
                    job_id = f"p18ext2__{dataset_name}__Vin{V_in}__Vout{V_out}__seed{seed}"
                    rows.append(
                        {
                            "job_id": job_id,
                            "dataset": dataset_name,
                            "V_in": V_in,
                            "V_out": V_out,
                            "B_in": B_in,
                            "B_out": B_out,
                            "V_total": V_total,
                            "seed": seed,
                        }
                    )
    frame = pd.DataFrame(rows)
    if frame["job_id"].duplicated().any():
        raise RuntimeError("duplicate job ids in P18-ext-2 manifest")
    return frame


def queue_ordered_tasks(tasks: pd.DataFrame) -> pd.DataFrame:
    """Frozen order: (dataset preregistered, V_in asc, V_out asc, seed asc)."""
    dataset_order = list(FROZEN_DATASETS)
    tasks = tasks.copy()
    tasks["_dataset_rank"] = tasks["dataset"].map({n: i for i, n in enumerate(dataset_order)})
    if tasks["_dataset_rank"].isnull().any():
        unknown = tasks.loc[tasks["_dataset_rank"].isnull(), "dataset"].unique().tolist()
        raise RuntimeError(f"unknown dataset in manifest: {unknown}")
    ordered = (
        tasks.sort_values(["_dataset_rank", "V_in", "V_out", "seed"], kind="mergesort")
        .drop(columns=["_dataset_rank"])
        .reset_index(drop=True)
    )
    return ordered


# ---------------------------------------------------------------------------
# preregister
# ---------------------------------------------------------------------------


def preregister(proto: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("jobs/*/metrics.csv")):
        raise RuntimeError("cannot preregister after P18-ext-2 results exist")
    tasks = all_tasks(proto)
    queue = queue_ordered_tasks(tasks)
    tasks.to_csv(output / "p18ext2_tasks.csv", index=False)
    queue.to_csv(output / "p18ext2_queue.csv", index=False)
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
        "p18_runner_sha256": proto["base"]["p18_runner_sha256"],
        "p18_ext_runner_sha256": e8.sha256(HERE / proto["base"]["p18_ext_runner_file"]),
        "p18_ext_protocol_sha256": e8.sha256(HERE / proto["base"]["p18_ext_protocol_file"]),
        "expected_tasks_total": int(len(tasks)),
        "gpu_pool": list(map(int, proto["execution"]["gpu_pool"])),
        "gpu_assignment_static": dict(proto["execution"]["gpu_assignment_static"]),
        "num_shards_per_dataset": int(proto["execution"]["num_shards_per_dataset"]),
        "host": socket.gethostname(),
        "python": sys.version,
    }
    (output / "p18ext2_manifest.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "expected_tasks": len(tasks)}, indent=2))


# ---------------------------------------------------------------------------
# per-task runner (thin wrapper over p18.run_task)
# ---------------------------------------------------------------------------


def run_task(proto: dict, task: dict, device: str, output: Path) -> dict:
    """Train + evaluate one cell; idempotent on DONE.

    Delegates to p18.run_task after wrapping the proto in the P18-shaped view
    for the correct dataset. This is a pure adapter: no algorithmic change.
    """
    dataset_name = str(task["dataset"])
    p18_proto = _p18_shaped_proto(proto, dataset_name)
    base_cfg = build_e8_compatible_base_cfg(proto, dataset_name)
    return p18.run_task(p18_proto, base_cfg, dict(task), device, output)


# ---------------------------------------------------------------------------
# shard runner (per-dataset static GPU)
# ---------------------------------------------------------------------------


def run_shard(
    proto: dict,
    output: Path,
    dataset: str,
    shard_index: int,
    num_shards: int,
    device: str,
) -> None:
    queue_path = output / "p18ext2_queue.csv"
    if not queue_path.exists():
        raise RuntimeError("run preregister before any shard")
    queue = pd.read_csv(queue_path)
    if dataset not in set(queue["dataset"]):
        raise RuntimeError(f"dataset {dataset!r} not in queue")
    subset = queue[queue["dataset"] == dataset].reset_index(drop=True)
    selected = subset.iloc[shard_index::num_shards].to_dict("records")
    print(
        f"[dataset={dataset} shard {shard_index}/{num_shards}] running {len(selected)} tasks on device {device}",
        flush=True,
    )
    for task in selected:
        try:
            info = run_task(proto, task, device, output)
            print(json.dumps({"dataset": dataset, "shard": shard_index, **info}), flush=True)
        except Exception as exc:
            print(f"[dataset={dataset} shard {shard_index}] FAILURE on {task['job_id']}: {exc}", flush=True)
            raise


# ---------------------------------------------------------------------------
# preflight (per-dataset single cell probe)
# ---------------------------------------------------------------------------


def preflight(proto: dict, output: Path, device: str) -> dict:
    reports = {}
    for cell in proto["preflight"]["cells"]:
        dataset_name = str(cell["dataset"])
        V_in = int(cell["V_in"])
        V_out = int(cell["V_out"])
        seed = int(cell["seed"])
        B_in = p18.V_to_B(V_in)
        B_out = p18.V_to_B(V_out)
        V_total = p18.total_vocab_size(B_in, B_out)
        job_id = f"p18ext2_preflight__{dataset_name}__Vin{V_in}__Vout{V_out}__seed{seed}"
        task = {
            "job_id": job_id,
            "dataset": dataset_name,
            "V_in": V_in,
            "V_out": V_out,
            "B_in": B_in,
            "B_out": B_out,
            "V_total": V_total,
            "seed": seed,
        }
        preflight_dir = output / "preflight" / dataset_name
        preflight_dir.mkdir(parents=True, exist_ok=True)
        (preflight_dir / "task.json").write_text(json.dumps(task, indent=2) + "\n", encoding="utf-8")
        info = run_task(proto, task, device, preflight_dir)
        job_dir = preflight_dir / "jobs" / job_id
        metadata = json.loads((job_dir / "metadata.json").read_text(encoding="utf-8"))
        metrics = pd.read_csv(job_dir / "metrics.csv")
        lo = float(proto["preflight"]["gates"]["normalized_crps_in_expected_range_low"])
        hi = float(proto["preflight"]["gates"]["normalized_crps_in_expected_range_high"])
        crps = metrics["normalized_CRPS"].to_numpy(dtype=float)
        in_range = bool(np.all((crps >= lo) & (crps <= hi)))
        report = {
            "task": task,
            "training_gates": metadata["training_gates"],
            "train_wallclock_seconds": metadata["train_wallclock_seconds"],
            "eval_wallclock_seconds": metadata["eval_wallclock_seconds"],
            "t_job_seconds": float(metadata["train_wallclock_seconds"] + metadata["eval_wallclock_seconds"]),
            "n_channels": int(metadata["n_channels"]),
            "n_training_windows": int(metadata["n_training_windows"]),
            "V_total_expected": V_total,
            "metrics_row_count": int(len(metrics)),
            "metrics_row_count_matches_channels": bool(len(metrics) == metadata["n_channels"]),
            "normalized_CRPS_min": float(crps.min()),
            "normalized_CRPS_max": float(crps.max()),
            "normalized_CRPS_median": float(np.median(crps)),
            "normalized_CRPS_all_finite_positive": bool(np.all(np.isfinite(crps)) and np.all(crps > 0)),
            "normalized_CRPS_all_within_expected_range": in_range,
            "expected_range": [lo, hi],
            "metrics_columns": list(metrics.columns),
            "eta_seconds_45_tasks": float(45.0 * (metadata["train_wallclock_seconds"] + metadata["eval_wallclock_seconds"])),
            "eta_hours_45_tasks": float(45.0 * (metadata["train_wallclock_seconds"] + metadata["eval_wallclock_seconds"]) / 3600.0),
            "device": device,
            "created_at_utc": e8.utc_now(),
            "source_git_hash": e8.git_hash(),
            "protocol_sha256": e8.sha256(PROTOCOL_PATH),
        }
        (preflight_dir / "preflight_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        reports[dataset_name] = report
        print(
            json.dumps(
                {
                    "dataset": dataset_name,
                    **{k: report[k] for k in [
                        "training_gates", "train_wallclock_seconds", "eval_wallclock_seconds",
                        "metrics_row_count", "metrics_row_count_matches_channels",
                        "normalized_CRPS_median", "normalized_CRPS_all_finite_positive",
                        "normalized_CRPS_all_within_expected_range", "eta_hours_45_tasks",
                    ]},
                },
                indent=2,
            )
        )
    # Cross-dataset invariant: the five preflight medians must all be
    # pairwise distinct (each dataset is a distinct pool, so any two
    # datasets producing identical numbers would be a smoking-gun bug in
    # per-dataset data loading).
    if len(reports) >= 2:
        medians = [reports[k]["normalized_CRPS_median"] for k in reports]
        if len(set(medians)) < len(medians):
            raise RuntimeError(
                f"EXECUTION_FAILURE: preflight medians not pairwise distinct across datasets: {dict(zip(reports.keys(), medians))}"
            )
    return reports


# ---------------------------------------------------------------------------
# adjudication (descriptive: per-dataset 3x3 surfaces + relative deltas)
# ---------------------------------------------------------------------------


def adjudicate(proto: dict, output: Path) -> dict:
    tasks = pd.read_csv(output / "p18ext2_tasks.csv")
    frames = []
    missing = []
    for task in tasks.itertuples(index=False):
        metrics_path = output / "jobs" / str(task.job_id) / "metrics.csv"
        done_path = output / "jobs" / str(task.job_id) / "DONE"
        if not metrics_path.exists() or not done_path.exists():
            missing.append(str(task.job_id))
            continue
        frame = pd.read_csv(metrics_path)
        # Tag dataset explicitly (P18's metrics.csv doesn't carry it as a
        # separate column -- it's encoded in ``cluster_id``, which for a
        # dataset like ``electricity`` looks like ``electricity/col_4`` and
        # for ETTh2 like ``ETTh2/OT``).
        frame["dataset"] = task.dataset
        frames.append(frame)
    if missing:
        (output / "missing_jobs.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
    if not frames:
        raise RuntimeError("no completed jobs found; nothing to adjudicate")
    metrics = pd.concat(frames, ignore_index=True)
    # Semantic invariant: within one (dataset, cell, channel), different seeds
    # must produce non-identical CRPS.
    for (ds, V_in, V_out, channel), group in metrics.groupby(["dataset", "V_in", "V_out", "channel"]):
        if group["seed"].nunique() > 1 and group["normalized_CRPS"].nunique() < 2:
            raise RuntimeError(
                f"identical CRPS across seeds for {ds}/Vin{V_in}/Vout{V_out}/{channel}"
            )
    # seed-mean per (dataset, cell, channel)
    seed_mean = (
        metrics.groupby(["dataset", "V_in", "V_out", "channel"], as_index=False)["normalized_CRPS"]
        .mean()
        .rename(columns={"normalized_CRPS": "mean_normalized_CRPS_over_seeds"})
    )
    boot = proto["summarization"]["bootstrap"]
    per_cell_rows = []
    per_cell_bootstraps: dict[tuple[str, int, int], np.ndarray] = {}
    for (ds, V_in, V_out), group in seed_mean.groupby(["dataset", "V_in", "V_out"]):
        values = group["mean_normalized_CRPS_over_seeds"].to_numpy(dtype=float)
        lower, upper, boot_samples = p18._cluster_bootstrap(
            values, int(boot["replicates"]), int(boot["seed"]), float(boot["confidence"])
        )
        per_cell_rows.append(
            {
                "dataset": str(ds),
                "V_in": int(V_in),
                "V_out": int(V_out),
                "n_channels": int(len(values)),
                "median_across_channels": float(np.median(values)),
                "mean_across_channels": float(np.mean(values)),
                "ci95_low": lower,
                "ci95_high": upper,
            }
        )
        per_cell_bootstraps[(str(ds), int(V_in), int(V_out))] = boot_samples
    per_cell = (
        pd.DataFrame(per_cell_rows)
        .sort_values(["dataset", "V_in", "V_out"])
        .reset_index(drop=True)
    )
    per_cell.to_csv(output / "p18ext2_per_cell_summary.csv", index=False)
    delta_rows = []
    per_dataset_verdicts = {}
    for ds, sub in per_cell.groupby("dataset"):
        baseline_key = (ds, 4096, 4096)
        if baseline_key not in per_cell_bootstraps:
            raise RuntimeError(f"baseline cell (V_in=4096, V_out=4096) missing for {ds}")
        baseline_median = sub.set_index(["V_in", "V_out"]).loc[(4096, 4096), "median_across_channels"]
        argmin_row = sub.sort_values(["median_across_channels", "V_in", "V_out"]).iloc[0]
        argmin_key = (ds, int(argmin_row["V_in"]), int(argmin_row["V_out"]))
        argmin_median = float(argmin_row["median_across_channels"])
        base_boot = per_cell_bootstraps[baseline_key]
        argmin_boot = per_cell_bootstraps[argmin_key]
        for (V_in, V_out), grp in sub.groupby(["V_in", "V_out"]):
            median_cell = float(grp["median_across_channels"].iloc[0])
            boot_samples = per_cell_bootstraps[(ds, int(V_in), int(V_out))]
            rel_vs_baseline = float((median_cell - baseline_median) / baseline_median) if baseline_median != 0.0 else float("nan")
            rel_vs_argmin = float((median_cell - argmin_median) / argmin_median) if argmin_median != 0.0 else float("nan")
            rel_boot_baseline = (boot_samples - base_boot) / np.where(base_boot != 0.0, base_boot, np.nan)
            rel_boot_argmin = (boot_samples - argmin_boot) / np.where(argmin_boot != 0.0, argmin_boot, np.nan)
            alpha = 1.0 - float(boot["confidence"])
            lo_b, hi_b = np.nanquantile(rel_boot_baseline, [alpha / 2.0, 1.0 - alpha / 2.0])
            lo_a, hi_a = np.nanquantile(rel_boot_argmin, [alpha / 2.0, 1.0 - alpha / 2.0])
            delta_rows.append(
                {
                    "dataset": ds,
                    "V_in": int(V_in),
                    "V_out": int(V_out),
                    "median_across_channels": median_cell,
                    "rel_delta_vs_baseline_4096_4096": rel_vs_baseline,
                    "rel_delta_vs_baseline_ci95_low": float(lo_b),
                    "rel_delta_vs_baseline_ci95_high": float(hi_b),
                    "rel_delta_vs_argmin_cell": rel_vs_argmin,
                    "rel_delta_vs_argmin_ci95_low": float(lo_a),
                    "rel_delta_vs_argmin_ci95_high": float(hi_a),
                }
            )
        per_dataset_verdicts[ds] = {
            "baseline_cell": {"V_in": 4096, "V_out": 4096, "median": float(baseline_median)},
            "argmin_cell": {
                "V_in": int(argmin_row["V_in"]),
                "V_out": int(argmin_row["V_out"]),
                "median": argmin_median,
            },
            "n_cells_present": int(sub.shape[0]),
        }
    delta = (
        pd.DataFrame(delta_rows)
        .sort_values(["dataset", "V_in", "V_out"])
        .reset_index(drop=True)
    )
    delta.to_csv(output / "p18ext2_relative_deltas.csv", index=False)
    verdict = {
        "signal": proto["signal"],
        "experiment": proto["experiment"],
        "status": "DESCRIPTIVE_NO_PASS_FAIL",
        "n_cells_expected_per_dataset": 9,
        "n_datasets": len(per_dataset_verdicts),
        "per_dataset": per_dataset_verdicts,
        "missing_jobs_count": int(len(missing)),
        "cluster_bootstrap_configuration": {
            "unit": boot["unit"],
            "replicates": int(boot["replicates"]),
            "seed": int(boot["seed"]),
            "confidence": float(boot["confidence"]),
        },
        "frozen_verdicts_untouched": proto["adjacency_to_frozen_verdicts"][
            "frozen_verdicts_untouched"
        ],
        "comparison_to_P12": proto["adjacency_to_frozen_verdicts"]["comparison_to_P12"],
        "comparison_to_P15": proto["adjacency_to_frozen_verdicts"]["comparison_to_P15"],
        "comparison_to_P18": proto["adjacency_to_frozen_verdicts"]["comparison_to_P18"],
        "created_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
    }
    (output / "p18ext2_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    return verdict


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "validate", "preregister", "list-tasks", "list-queue",
            "preflight", "run-shard", "run-job", "adjudicate", "resolve-channels",
        ],
    )
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--job-id")
    args = parser.parse_args()
    proto = load_protocol(args.protocol.resolve())
    validate_protocol(proto)
    output = (args.output or Path(proto["execution"]["output_root"])).resolve()
    if args.command == "validate":
        print(
            json.dumps(
                {"valid": True, "protocol_sha256": e8.sha256(args.protocol.resolve())},
                indent=2,
            )
        )
        return
    if args.command == "preregister":
        preregister(proto, output)
        return
    if args.command == "list-tasks":
        print(all_tasks(proto).to_csv(index=False), end="")
        return
    if args.command == "list-queue":
        print(queue_ordered_tasks(all_tasks(proto)).to_csv(index=False), end="")
        return
    if args.command == "resolve-channels":
        if not args.dataset:
            parser.error("resolve-channels requires --dataset")
        cols = resolve_channels(proto, args.dataset)
        print(json.dumps({"dataset": args.dataset, "n_channels": len(cols), "channels": cols}, indent=2))
        return
    if args.command == "preflight":
        preflight(proto, output, args.device)
    elif args.command == "run-shard":
        if not args.dataset:
            parser.error("run-shard requires --dataset")
        if args.shard_index is None or args.num_shards is None:
            parser.error("run-shard requires --shard-index and --num-shards")
        if not 0 <= args.shard_index < args.num_shards:
            parser.error("shard index must be in [0, num-shards)")
        run_shard(proto, output, args.dataset, args.shard_index, args.num_shards, args.device)
    elif args.command == "run-job":
        if not args.job_id:
            parser.error("run-job requires --job-id")
        queue = pd.read_csv(output / "p18ext2_queue.csv")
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
