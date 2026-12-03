#!/usr/bin/env python3
"""Preregistered p12: family-internal vocabulary holdout on the full test split.

Experiment p12: budget-shift holdout of the vocabulary V*=1024 selected on the
development windows in E-8 Stage 2, against V=4096, inside each family, at
1200 training steps on all test windows. The protocol was fixed before the runs.

The runner imports the fixed E-8 module (never modifies it) and adds a
two-phase protocol: phase 1 trains and stores checkpoints with engineering
diagnostics only (no CRPS code path executes); phase 2 evaluates every
checkpoint after all phase-1 gates pass.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e8_chronos as e8  # frozen module: imported, never modified

PROTOCOL_PATH = HERE / "e8_ext_family.yaml"


def load_protocol(path: Path) -> dict:
    return e8.read_yaml(path)


def validate_protocol(proto: dict, base_cfg: dict) -> None:
    if proto["status"] != "preregistered_frozen_before_any_p12_result":
        raise RuntimeError("P12 protocol is not frozen before results")
    base = proto["base"]
    observed_cfg_sha = e8.sha256(HERE / base["config_file"])
    if observed_cfg_sha != base["config_sha256"]:
        raise RuntimeError("frozen E-8 base config drifted; refusing to run p12")
    observed_runner_sha = e8.sha256(HERE / base["runner_file"])
    if observed_runner_sha != base["runner_sha256"]:
        raise RuntimeError("frozen E-8 runner drifted; refusing to run p12")
    e8.validate_config(base_cfg)
    design = proto["design"]
    if int(base_cfg["training"]["stage3_steps"]) != int(design["steps_must_equal"]):
        raise RuntimeError("P12 must reuse the frozen 1200-step stage-3 budget")
    if base_cfg["evaluation"]["stage3_test_windows_per_domain"] != "all":
        raise RuntimeError("P12 must evaluate on all test windows")
    for family, spec in design["families"].items():
        if family not in base_cfg["arms"]:
            raise RuntimeError(f"unknown family {family}")
        if not base_cfg["arms"][family]["finetune"]:
            raise RuntimeError(f"family {family} must be trainable")
        if spec["role"] not in {"primary", "secondary_gatekept"}:
            raise RuntimeError(f"family {family} has a role not listed in the protocol")
    grid = list(map(int, design["V_grid"]))
    if int(design["V_star"]) not in grid or int(design["baseline_V"]) not in grid:
        raise RuntimeError("judgment vocabularies must live on the frozen grid")
    if int(design["V_star"]) != 1024 or int(design["baseline_V"]) != 4096:
        raise RuntimeError("P12 contrast drifted from the frozen 1024-vs-4096 pair")
    seeds = list(map(int, design["seeds"]))
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise RuntimeError("P12 requires exactly five distinct judgment seeds")
    expected = len(design["families"]) * len(grid) * len(seeds)
    if expected != int(design["expected_jobs"]):
        raise RuntimeError("job-count arithmetic drifted")
    boot = proto["judgment"]["bootstrap"]
    if int(boot["replicates"]) != 10000 or int(boot["seed"]) != 918275:
        raise RuntimeError("bootstrap parameters drifted")
    if float(boot["confidence"]) != 0.95:
        raise RuntimeError("confidence level drifted")


def all_jobs(proto: dict) -> list[dict]:
    design = proto["design"]
    jobs = []
    for family in design["families"]:
        for V in map(int, design["V_grid"]):
            for seed in map(int, design["seeds"]):
                jobs.append(
                    {
                        "job_id": f"p12__{family}__V{V}__seed{seed}",
                        "family": family,
                        "V": V,
                        "seed": seed,
                    }
                )
    return jobs


def preregister(proto: dict, base_cfg: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("jobs/*/metrics.csv")):
        raise RuntimeError("cannot preregister after P12 results exist")
    jobs = all_jobs(proto)
    pd.DataFrame(jobs).to_csv(output / "p12_jobs.csv", index=False)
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
        "expected_jobs": len(jobs),
        "host": socket.gethostname(),
        "python": sys.version,
    }
    (output / "p12_manifest.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "jobs": len(jobs)}, indent=2))


def train_family_model(base_cfg: dict, family: str, V: int, seed: int, device: str):
    domains = e8.load_domains(base_cfg)
    contexts, targets, _ = e8.make_windows(domains, base_cfg)
    pipeline = e8.configure_pipeline(base_cfg, family, V, seed, device)
    start = time.monotonic()
    losses = e8.train_pipeline(pipeline, contexts, targets, base_cfg, 3, seed, family)
    wallclock = time.monotonic() - start
    return pipeline, losses, wallclock, len(contexts), domains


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
    pipeline, losses, wallclock, n_windows, _ = train_family_model(
        base_cfg, job["family"], int(job["V"]), int(job["seed"]), device
    )
    diag = phase1_diagnostics(pipeline, losses, int(job["V"]))
    diag.update(
        {
            "job_id": job["job_id"],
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


def check_phase1(proto: dict, output: Path) -> dict:
    jobs = pd.read_csv(output / "p12_jobs.csv")
    rows = []
    for job in jobs.itertuples(index=False):
        diag_path = output / "jobs" / str(job.job_id) / "phase1_diag.json"
        done_path = output / "jobs" / str(job.job_id) / "DONE_PHASE1"
        if not diag_path.exists() or not done_path.exists():
            raise RuntimeError(f"EXECUTION_FAILURE: incomplete phase-1 job {job.job_id}")
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        rows.append({"job_id": str(job.job_id), "gates_pass": bool(diag["gates_pass"])})
    report = {
        "all_pass": bool(all(row["gates_pass"] for row in rows)),
        "n_jobs": len(rows),
        "failed_jobs": [row["job_id"] for row in rows if not row["gates_pass"]],
        "checked_at_utc": e8.utc_now(),
    }
    (output / "phase1_gate_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["all_pass"]:
        raise RuntimeError(f"EXECUTION_FAILURE: phase-1 gates failed for {report['failed_jobs']}")
    print(json.dumps(report, indent=2))
    return report


def run_phase2_job(proto: dict, base_cfg: dict, output: Path, job: dict, device: str) -> None:
    import torch

    gate_path = output / "phase1_gate_report.json"
    if not gate_path.exists():
        raise RuntimeError("run check-phase1 before any phase-2 evaluation")
    if not json.loads(gate_path.read_text(encoding="utf-8"))["all_pass"]:
        raise RuntimeError("phase-1 gates did not pass; phase 2 is forbidden")
    job_dir = output / "jobs" / job["job_id"]
    if (job_dir / "DONE_PHASE2").exists():
        print(f"phase2 already complete: {job['job_id']}")
        return
    domains = e8.load_domains(base_cfg)
    pipeline = e8.configure_pipeline(base_cfg, job["family"], int(job["V"]), int(job["seed"]), device)
    state = torch.load(job_dir / "model_state.pt", map_location=device, weights_only=True)
    pipeline.model.model.load_state_dict(state, strict=True)
    eval_seed = 700000 + int(job["seed"])
    torch.manual_seed(eval_seed)
    start = time.monotonic()
    metrics = e8.evaluate_pipeline(pipeline, domains, base_cfg, 3)
    wallclock = time.monotonic() - start
    metrics.insert(0, "job_id", job["job_id"])
    metrics.insert(1, "family", job["family"])
    metrics.insert(2, "V", int(job["V"]))
    metrics.insert(3, "B", int(job["V"]) - int(base_cfg["checkpoint"]["n_special_tokens"]) - 1)
    metrics.insert(4, "seed", int(job["seed"]))
    metrics.to_csv(job_dir / "metrics.csv", index=False)
    metadata = {
        "job_id": job["job_id"],
        "eval_sampling_seed": eval_seed,
        "eval_wallclock_seconds": float(wallclock),
        "completed_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
    }
    (job_dir / "phase2_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (job_dir / "DONE_PHASE2").write_text("COMPLETE\n", encoding="ascii")
    print(json.dumps({"job_id": job["job_id"], "seconds": round(wallclock, 1)}))


def run_shard(proto: dict, base_cfg: dict, output: Path, phase: int, shard_index: int, num_shards: int, device: str) -> None:
    jobs = pd.read_csv(output / "p12_jobs.csv")
    selected = jobs.iloc[shard_index::num_shards]
    for job in selected.to_dict("records"):
        if phase == 1:
            run_phase1_job(proto, base_cfg, output, job, device)
        else:
            run_phase2_job(proto, base_cfg, output, job, device)


def count_free_gpus() -> tuple[int, str]:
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


def preflight(proto: dict, base_cfg: dict, output: Path, device: str) -> None:
    pf = proto["preflight"]
    pf_dir = output / "preflight"
    pf_dir.mkdir(parents=True, exist_ok=True)
    seed = int(pf["seed"])
    job_reports = []
    train_wallclocks = []
    probe_report = None
    for family, V in [(str(f), int(v)) for f, v in pf["jobs"]]:
        pipeline, losses, wallclock, n_windows, domains = train_family_model(
            base_cfg, family, V, seed, device
        )
        diag = phase1_diagnostics(pipeline, losses, V)
        diag.update(
            {
                "family": family,
                "V": V,
                "seed": seed,
                "train_wallclock_seconds": float(wallclock),
                "n_sliding_windows": int(n_windows),
            }
        )
        job_reports.append(diag)
        train_wallclocks.append(float(wallclock))
        pd.DataFrame({"step": np.arange(len(losses)), "loss": losses}).to_csv(
            pf_dir / f"training_loss__{family}__V{V}.csv", index=False
        )
        probe_cfg = pf["mc_probe"]
        if [family, V] == [str(probe_cfg["job"][0]), int(probe_cfg["job"][1])]:
            import torch

            passes = []
            eval_wallclocks = []
            for sampling_seed in map(int, probe_cfg["eval_sampling_seeds"]):
                torch.manual_seed(sampling_seed)
                start = time.monotonic()
                frame = e8.evaluate_pipeline(pipeline, domains, base_cfg, 3)
                eval_wallclocks.append(time.monotonic() - start)
                passes.append(frame.set_index("cluster_id")["normalized_CRPS"])
            rel = ((passes[0] - passes[1]).abs() / (0.5 * (passes[0] + passes[1]))).to_dict()
            probe_report = {
                "job": [family, V],
                "eval_sampling_seeds": list(map(int, probe_cfg["eval_sampling_seeds"])),
                "per_domain_relative_difference": {k: float(v) for k, v in rel.items()},
                "max_relative_difference": float(max(rel.values())),
                "mean_relative_difference": float(np.mean(list(rel.values()))),
                "eval_pass_wallclock_seconds": [float(w) for w in eval_wallclocks],
                "note": "relative differences only; CRPS levels are not persisted (results-blind preflight)",
            }
    G, nvidia_raw = count_free_gpus()
    try:
        free_g = subprocess.check_output(["free", "-g"], text=True)
    except (OSError, subprocess.CalledProcessError):
        free_g = "unavailable"
    t_train_max = max(train_wallclocks)
    t_eval_max = max(probe_report["eval_pass_wallclock_seconds"]) if probe_report else 0.0
    t_job_max = t_train_max + t_eval_max
    eta = math.ceil(int(proto["design"]["expected_jobs"]) / G) * t_job_max + 600.0
    report = {
        "seed": seed,
        "jobs": job_reports,
        "mc_probe": probe_report,
        "loss_gates_all_pass": bool(all(job["gates_pass"] for job in job_reports)),
        "G_free_gpus": int(G),
        "nvidia_smi_raw": nvidia_raw,
        "free_g_raw": free_g,
        "t_train_max_seconds": float(t_train_max),
        "t_eval_max_seconds": float(t_eval_max),
        "t_job_max_seconds": float(t_job_max),
        "eta_seconds": float(eta),
        "eta_budget_seconds": float(pf["eta_gate_seconds"]),
        "eta_pass": bool(eta <= float(pf["eta_gate_seconds"])),
        "created_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
    }
    (pf_dir / "preflight_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("loss_gates_all_pass", "G_free_gpus", "t_job_max_seconds", "eta_seconds", "eta_pass")}, indent=2))
    if not report["loss_gates_all_pass"]:
        raise RuntimeError("EXECUTION_FAILURE: preflight loss gates failed")
    if not report["eta_pass"]:
        raise RuntimeError("estimated run time exceeds the budget; stop (grid and seeds must not be trimmed)")


def collect_metrics(proto: dict, output: Path) -> pd.DataFrame:
    jobs = pd.read_csv(output / "p12_jobs.csv")
    frames = []
    for job in jobs.itertuples(index=False):
        metrics_path = output / "jobs" / str(job.job_id) / "metrics.csv"
        done_path = output / "jobs" / str(job.job_id) / "DONE_PHASE2"
        if not metrics_path.exists() or not done_path.exists():
            raise RuntimeError(f"EXECUTION_FAILURE: incomplete phase-2 job {job.job_id}")
        frame = pd.read_csv(metrics_path)
        expected = {"family": str(job.family), "V": int(job.V), "seed": int(job.seed)}
        for column, value in expected.items():
            if set(frame[column]) != {value}:
                raise RuntimeError(f"{column} metadata drifted for {job.job_id}")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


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
    metrics = collect_metrics(proto, output)
    n_expected = int(design["expected_jobs"]) * 7
    if len(metrics) != n_expected:
        raise RuntimeError(f"expected {n_expected} aggregate rows, found {len(metrics)}")
    if not np.all(np.isfinite(metrics["normalized_CRPS"])) or not np.all(metrics["normalized_CRPS"] > 0):
        raise RuntimeError("non-finite or non-positive CRPS aggregate encountered")
    for (family, V, cluster), group in metrics.groupby(["family", "V", "cluster_id"]):
        if len(group) != 5 or group["seed"].nunique() != 5:
            raise RuntimeError(f"seed coverage drifted for {family}/V{V}/{cluster}")
        if group["normalized_CRPS"].nunique() != 5:
            raise RuntimeError(f"identical CRPS across seeds for {family}/V{V}/{cluster} (semantic invariant violated)")
    seed_mean = (
        metrics.groupby(["family", "V", "cluster_id"], as_index=False)["normalized_CRPS"]
        .mean()
        .rename(columns={"normalized_CRPS": "mean_normalized_CRPS_over_seeds"})
    )
    descriptive = (
        seed_mean.groupby(["family", "V"], as_index=False)["mean_normalized_CRPS_over_seeds"]
        .agg(["median", "mean"])
        .reset_index()
        .rename(
            columns={
                "median": "median_normalized_CRPS_across_domains",
                "mean": "mean_normalized_CRPS_across_domains",
            }
        )
    )
    descriptive.to_csv(output / "p12_descriptive_summary.csv", index=False)
    boot = judgment["bootstrap"]
    v_star, v_base = int(design["V_star"]), int(design["baseline_V"])
    family_results = {}
    delta_frames = []
    for family in design["families"]:
        pivot = seed_mean[seed_mean["family"] == family].pivot(
            index="cluster_id", columns="V", values="mean_normalized_CRPS_over_seeds"
        )
        deltas = ((pivot[v_star] - pivot[v_base]) / pivot[v_base]).sort_index()
        delta_frame = deltas.rename("delta").reset_index()
        delta_frame.insert(0, "family", family)
        delta_frame["V_star"] = v_star
        delta_frame["baseline_V"] = v_base
        delta_frames.append(delta_frame)
        values = deltas.to_numpy(dtype=float)
        lower, upper, bootstrap = bootstrap_ci(
            values, int(boot["replicates"]), int(boot["seed"]), float(boot["confidence"])
        )
        pd.DataFrame({"replicate": np.arange(len(bootstrap)), "median_delta": bootstrap}).to_csv(
            output / f"p12_bootstrap_{family}.csv", index=False
        )
        family_results[family] = {
            "n_clusters": int(len(values)),
            "median_delta": float(np.median(values)),
            "mean_delta": float(np.mean(values)),
            "ci95_median_delta": [lower, upper],
            "ci_upper_lt_zero": bool(upper < 0.0),
        }
    pd.concat(delta_frames, ignore_index=True).to_csv(output / "p12_cluster_deltas.csv", index=False)
    primary_family = judgment["primary"]["family"]
    secondary_family = judgment["secondary"]["family"]
    primary_pass = family_results[primary_family]["ci_upper_lt_zero"]
    secondary_eligible = bool(primary_pass)
    verdict = {
        "signal": proto["signal"],
        "experiment": proto["experiment"],
        "judgment_eligible": True,
        "post_hoc_planning_disclosed": True,
        "budget_shift_disclosure": design["budget_shift_disclosure"],
        "V_star": v_star,
        "baseline_V": v_base,
        "seeds": list(map(int, design["seeds"])),
        "primary": {
            "family": primary_family,
            "status": "CONFIRMED" if primary_pass else "NOT_CONFIRMED",
            **family_results[primary_family],
            "criterion": judgment["primary"]["pass_rule"],
        },
        "secondary": {
            "family": secondary_family,
            "judgment_eligible": secondary_eligible,
            "status": (
                ("CONFIRMED" if family_results[secondary_family]["ci_upper_lt_zero"] else "NOT_CONFIRMED")
                if secondary_eligible
                else "DESCRIPTIVE_ONLY"
            ),
            **family_results[secondary_family],
        },
        "gatekeeping": "fixed sequence: scratch primary first; surgery judgment-eligible only if primary passes",
        "interpretation": judgment["interpretation"],
        "frozen_verdicts_untouched": judgment["frozen_verdicts_untouched"],
        "bootstrap": {"replicates": int(boot["replicates"]), "seed": int(boot["seed"]), "confidence": float(boot["confidence"])},
        "created_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
    }
    (output / "p12_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "validate", "preregister", "list-jobs", "preflight",
            "run-phase1-shard", "check-phase1", "run-phase2-shard", "adjudicate",
        ],
    )
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    args = parser.parse_args()
    proto = load_protocol(args.protocol.resolve())
    base_cfg = e8.read_yaml(HERE / proto["base"]["config_file"])
    validate_protocol(proto, base_cfg)
    output = (args.output or Path(proto["execution"]["output_root"])).resolve()
    if args.command == "validate":
        print(json.dumps({"valid": True, "protocol_sha256": e8.sha256(args.protocol.resolve())}, indent=2))
    elif args.command == "preregister":
        preregister(proto, base_cfg, output)
    elif args.command == "list-jobs":
        print(pd.DataFrame(all_jobs(proto)).to_csv(index=False), end="")
    elif args.command == "preflight":
        preflight(proto, base_cfg, output, args.device)
    elif args.command in {"run-phase1-shard", "run-phase2-shard"}:
        if args.shard_index is None or args.num_shards is None:
            parser.error(f"{args.command} requires --shard-index and --num-shards")
        if not 0 <= args.shard_index < args.num_shards:
            parser.error("shard index must be in [0, num-shards)")
        phase = 1 if args.command == "run-phase1-shard" else 2
        run_shard(proto, base_cfg, output, phase, args.shard_index, args.num_shards, args.device)
    elif args.command == "check-phase1":
        check_phase1(proto, output)
    elif args.command == "adjudicate":
        adjudicate(proto, base_cfg, output)


if __name__ == "__main__":
    main()
