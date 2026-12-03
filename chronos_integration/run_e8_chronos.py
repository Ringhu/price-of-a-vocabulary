#!/usr/bin/env python3
"""Preregistered E-8 Chronos vocabulary-surgery experiment.

The runner deliberately keeps theory selection separate from development-set
ranking.  ``theory-select`` writes B_theory before any model result exists;
``run-job`` executes one successive-halving job and never changes that choice.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TSRD_LAB = ROOT / "tsrd_lab"
sys.path.insert(0, str(TSRD_LAB))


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


def validate_config(cfg: dict) -> None:
    if cfg["status"] != "preregistered_frozen_before_any_e8_result":
        raise RuntimeError("E-8 config was not fixed before the runs")
    if cfg["checkpoint"]["theory_B_formula"] != "V_minus_n_special_tokens_minus_one":
        raise RuntimeError("Chronos V/B mapping is not the preregistered V=B+3 mapping")
    if cfg["data"]["n_definition"] != "number_of_selected_context_target_sliding_windows_summed_over_domains":
        raise RuntimeError("E-8 transfer n definition drifted")
    theory = cfg["theory_selection"]
    if theory["risk_formula"] != "D_out_plus_C_calibrated_times_R_out_times_cross_fit_Psi":
        raise RuntimeError("B_theory rule drifted")
    if theory["forbidden_input"] != "dev_CRPS":
        raise RuntimeError("B_theory must not use dev CRPS")
    if cfg["cluster_inference"]["hierarchy"] != "dataset/domain":
        raise RuntimeError("E-8 transfer cluster hierarchy drifted")
    endpoint = cfg["primary_endpoint"]
    if endpoint["fraction"] != 0.10 or endpoint["horizon"] != 1:
        raise RuntimeError("E-8 transfer primary endpoint must be 10% fraction at H=1")
    if endpoint["pass_rule"] != "upper_endpoint_of_cluster_bootstrap_CI_strictly_less_than_zero":
        raise RuntimeError("E-8 transfer pass rule drifted")


def resolve_dataset_path(cfg: dict, dataset: dict) -> Path:
    return Path(cfg["data"]["authoritative_root"]) / dataset["file"]


def load_domains(cfg: dict) -> dict[str, np.ndarray]:
    domains: dict[str, np.ndarray] = {}
    for dataset in cfg["data"]["datasets"]:
        path = resolve_dataset_path(cfg, dataset)
        if not path.exists():
            raise FileNotFoundError(f"authoritative dataset missing: {path}")
        frame = pd.read_csv(path)
        for column in dataset["domain_columns"]:
            if column not in frame:
                raise RuntimeError(f"missing preregistered domain {dataset['name']}/{column}")
            values = frame[column].to_numpy(dtype=np.float32)
            if not np.all(np.isfinite(values)):
                raise RuntimeError(f"non-finite values in {dataset['name']}/{column}")
            domains[f"{dataset['name']}/{column}"] = values
    return domains


def split_indices(length: int, cfg: dict) -> tuple[int, int]:
    train_end = int(math.floor(length * float(cfg["data"]["split"]["train"])))
    dev_end = train_end + int(math.floor(length * float(cfg["data"]["split"]["dev"])))
    return train_end, dev_end


def selected_train_endpoints(values: np.ndarray, cfg: dict) -> np.ndarray:
    context = int(cfg["data"]["context_length"])
    train_end, _ = split_indices(len(values), cfg)
    available = np.arange(context, train_end, dtype=np.int64)
    count = max(1, int(math.floor(len(available) * float(cfg["data"]["train_fraction"]))))
    return available[:count]


def evaluation_endpoints(values: np.ndarray, cfg: dict, split: str, limit: int | str) -> np.ndarray:
    context = int(cfg["data"]["context_length"])
    train_end, dev_end = split_indices(len(values), cfg)
    start, stop = (max(context, train_end), dev_end) if split == "dev" else (max(context, dev_end), len(values))
    endpoints = np.arange(start, stop, dtype=np.int64)
    if limit != "all" and len(endpoints) > int(limit):
        # Fixed evenly-spaced coverage; no result-dependent subsampling.
        endpoints = endpoints[np.linspace(0, len(endpoints) - 1, int(limit), dtype=int)]
    return endpoints


def scaled_last_context_tokens(values: np.ndarray, endpoints: np.ndarray, B: int, cfg: dict) -> np.ndarray:
    context_length = int(cfg["data"]["context_length"])
    radius = float(cfg["theory_selection"]["R_out_scaled"])
    tokens = np.empty(len(endpoints), dtype=np.int64)
    for i, endpoint in enumerate(endpoints):
        context = values[endpoint - context_length:endpoint]
        scale = float(np.mean(np.abs(context)))
        if not scale > 0:
            scale = 1.0
        last = float(context[-1] / scale)
        # B ordered value bins with centers spanning [-radius, radius].
        boundaries = np.linspace(-radius, radius, B)
        tokens[i] = int(np.searchsorted((boundaries[:-1] + boundaries[1:]) / 2.0, last, side="right"))
    return tokens


def cross_fit_psi(tokens: np.ndarray, K: int) -> tuple[float, int]:
    usable = len(tokens) - len(tokens) % K
    if usable <= 0:
        raise RuntimeError("not enough sliding windows for cross-fit Psi")
    tokens = np.asarray(tokens[:usable])
    _, encoded = np.unique(tokens, return_inverse=True)
    total = np.bincount(encoded)
    fold_size = usable // K
    estimates = []
    for fold in range(K):
        held = np.bincount(encoded[fold * fold_size:(fold + 1) * fold_size], minlength=len(total))
        train = total - held
        estimates.append(float(np.sum((held / fold_size) / np.sqrt(train + 1.0))))
    return float(np.mean(estimates)), usable


def theory_select(cfg: dict, output: Path) -> dict:
    domains = load_domains(cfg)
    K = int(cfg["theory_selection"]["cross_fit_K"])
    radius = float(cfg["theory_selection"]["R_out_scaled"])
    c_cal = float(cfg["theory_selection"]["C_calibrated"])
    n_special = int(cfg["checkpoint"]["n_special_tokens"])
    rows = []
    raw_points = 0
    n_windows = 0
    for V in map(int, cfg["theory_selection"]["eligible_V"]):
        B = V - n_special - 1
        domain_tokens = []
        per_domain_n = {}
        for domain, values in domains.items():
            endpoints = selected_train_endpoints(values, cfg)
            tokens = scaled_last_context_tokens(values, endpoints, B, cfg)
            domain_tokens.append(tokens)
            per_domain_n[domain] = len(tokens)
            if V == int(cfg["theory_selection"]["eligible_V"][0]):
                raw_points += int(split_indices(len(values), cfg)[0])
                n_windows += len(tokens)
        all_tokens = np.concatenate(domain_tokens)
        psi, cross_fit_n = cross_fit_psi(all_tokens, K)
        distortion = radius / B
        risk = distortion + c_cal * radius * psi
        rows.append(
            {
                "V": V,
                "B": B,
                "n_sliding_windows": len(all_tokens),
                "cross_fit_n_used": cross_fit_n,
                "raw_train_points_summed_over_domains": raw_points if V == int(cfg["theory_selection"]["eligible_V"][0]) else np.nan,
                "token_count_context_plus_target": len(all_tokens) * (int(cfg["data"]["context_length"]) + 1),
                "n_eff_thinning_diagnostic": len(all_tokens) / (int(cfg["theory_selection"]["context_order_k"]) + 2),
                "cross_fit_psi": psi,
                "D_out": distortion,
                "theory_risk": risk,
                "domain_window_counts": json.dumps(per_domain_n, sort_keys=True),
            }
        )
    frame = pd.DataFrame(rows).sort_values(["theory_risk", "V"], ascending=[True, True])
    selected = frame.iloc[0]
    result = {
        "selected_V": int(selected["V"]),
        "selected_B": int(selected["B"]),
        "selection_rule": cfg["theory_selection"]["risk_formula"],
        "uses_dev_CRPS": False,
        "n_definition": cfg["data"]["n_definition"],
        "n_sliding_windows": int(selected["n_sliding_windows"]),
        "created_at_utc": utc_now(),
    }
    output.mkdir(parents=True, exist_ok=True)
    frame.sort_values("V", ascending=False).to_csv(output / "theory_selection.csv", index=False)
    (output / "theory_selection.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def all_stage1_jobs(cfg: dict) -> list[dict]:
    jobs = []
    for arm, spec in cfg["arms"].items():
        for V in spec["V"]:
            jobs.append({"job_id": f"stage1__{arm}__V{int(V)}__seed{int(cfg['training']['stage1_seed'])}", "stage": 1, "arm": arm, "V": int(V), "seed": int(cfg["training"]["stage1_seed"])})
    return jobs


def validate_stage2_amendment(cfg_path: Path, cfg: dict, amendment: dict) -> None:
    if amendment["status"] != "post_stage1_amendment":
        raise RuntimeError("Stage-2 amendment lacks the expected status")
    if not amendment["stage1_results_observed_before_amendment"]:
        raise RuntimeError("Stage-2 amendment must disclose that Stage-1 results were observed")
    if not amendment["must_not_be_described_as_preregistered_before_stage1"]:
        raise RuntimeError("Stage-2 amendment disclosure guard is missing")
    if amendment["base_config_sha256"] != sha256(cfg_path):
        raise RuntimeError("Stage-2 amendment refers to a different base config")
    if amendment["p10_contrast"]["pair_selected_from_stage1_dev_crps"]:
        raise RuntimeError("E-8 transfer pair must remain independent of Stage-1 dev CRPS")
    stage2 = amendment["stage2"]
    if list(map(int, stage2["seeds"])) != list(map(int, cfg["training"]["stage2_seeds"])):
        raise RuntimeError("Stage-2 seeds drifted from the base preregistration")
    if int(stage2["steps"]) != int(cfg["training"]["stage2_steps"]):
        raise RuntimeError("Stage-2 training steps drifted")
    if int(stage2["windows_per_domain"]) != int(cfg["evaluation"]["stage2_dev_windows_per_domain"]):
        raise RuntimeError("Stage-2 evaluation window count drifted")
    contrast = amendment["p10_contrast"]
    if contrast["arm"] != cfg["primary_endpoint"]["arm"]:
        raise RuntimeError("E-8 transfer arm drifted")
    if int(contrast["baseline_V"]) != int(cfg["primary_endpoint"]["baseline_V"]):
        raise RuntimeError("E-8 transfer baseline drifted")
    inference = amendment["inference"]
    if inference["cluster_unit"] != cfg["cluster_inference"]["hierarchy"]:
        raise RuntimeError("E-8 transfer cluster hierarchy drifted")
    if int(inference["bootstrap_replicates"]) != int(cfg["cluster_inference"]["replicates"]):
        raise RuntimeError("E-8 transfer bootstrap replicate count drifted")
    if int(inference["bootstrap_seed"]) != int(cfg["cluster_inference"]["seed"]):
        raise RuntimeError("E-8 transfer bootstrap seed drifted")
    if float(inference["confidence"]) != float(cfg["cluster_inference"]["confidence"]):
        raise RuntimeError("E-8 transfer confidence level drifted")
    if inference["pass_rule"] != cfg["primary_endpoint"]["pass_rule"]:
        raise RuntimeError("E-8 transfer pass rule drifted")


def stage1_ranking(output: Path) -> pd.DataFrame:
    jobs_path = output / "stage1_jobs.csv"
    if not jobs_path.exists():
        raise RuntimeError("missing Stage-1 job manifest")
    rows = []
    for job in pd.read_csv(jobs_path).itertuples(index=False):
        metrics_path = output / "jobs" / str(job.job_id) / "metrics.csv"
        done_path = output / "jobs" / str(job.job_id) / "DONE"
        if not metrics_path.exists() or not done_path.exists():
            raise RuntimeError(f"incomplete Stage-1 job: {job.job_id}")
        metrics = pd.read_csv(metrics_path)
        rows.append(
            {
                "arm": str(job.arm),
                "V": int(job.V),
                "median_normalized_CRPS": float(metrics["normalized_CRPS"].median()),
            }
        )
    ranking = pd.DataFrame(rows).sort_values(
        ["arm", "median_normalized_CRPS", "V"], ascending=[True, True, True]
    )
    ranking["within_arm_rank"] = ranking.groupby("arm").cumcount() + 1
    return ranking.reset_index(drop=True)


def all_stage2_jobs(amendment: dict) -> list[dict]:
    jobs = []
    for arm, vocabularies in amendment["amended_promotions"].items():
        for V in vocabularies:
            for seed in amendment["stage2"]["seeds"]:
                jobs.append(
                    {
                        "job_id": f"stage2__{arm}__V{int(V)}__seed{int(seed)}",
                        "stage": 2,
                        "arm": arm,
                        "V": int(V),
                        "seed": int(seed),
                        "promotion_role": (
                            "p10_required"
                            if arm == amendment["p10_contrast"]["arm"]
                            and int(V) in {
                                int(amendment["p10_contrast"]["theory_V"]),
                                int(amendment["p10_contrast"]["baseline_V"]),
                            }
                            else "mechanical_stage1_top2"
                        ),
                    }
                )
    return jobs


def validate_stage3_spec(
    cfg_path: Path,
    cfg: dict,
    amendment_path: Path,
    amendment: dict,
    stage3_path: Path,
    stage3: dict,
) -> None:
    if stage3["status"] != "preregistered_before_any_stage3_test_result":
        raise RuntimeError("Stage-3 protocol was not fixed before the test results")
    if stage3["base_config_sha256"] != sha256(cfg_path):
        raise RuntimeError("Stage-3 protocol refers to a different base config")
    if stage3["stage2_amendment_sha256"] != sha256(amendment_path):
        raise RuntimeError("Stage-3 protocol refers to a different Stage-2 amendment")
    if not stage3["stage2_dev_results_observed_before_freeze"]:
        raise RuntimeError("Stage-3 protocol must disclose use of Stage-2 dev results")
    if stage3["stage3_test_results_observed_before_freeze"]:
        raise RuntimeError("Stage-3 protocol cannot be fixed after test results")
    if not stage3["selection_is_mechanical_from_stage2_dev_only"]:
        raise RuntimeError("Stage-3 winners must be mechanical Stage-2 dev selections")
    selection = stage3["selection"]
    if selection["metric"] != "median_normalized_CRPS_across_preregistered_domains_after_mean_over_stage2_seeds":
        raise RuntimeError("Stage-3 ranking metric drifted")
    if selection["direction"] != "minimize" or selection["tie_break"] != "smaller_V":
        raise RuntimeError("Stage-3 ranking direction or tie break drifted")
    expected_arms = set(cfg["arms"])
    if set(selection["winners"]) != expected_arms:
        raise RuntimeError("Stage-3 protocol must freeze exactly one winner per arm")
    for arm, V in selection["winners"].items():
        if int(V) not in set(map(int, amendment["amended_promotions"][arm])):
            raise RuntimeError(f"Stage-3 winner was not evaluated in Stage 2: {arm}/V{V}")
    protocol = stage3["stage3"]
    if list(map(int, protocol["seeds"])) != list(map(int, cfg["training"]["stage3_seeds"])):
        raise RuntimeError("Stage-3 seeds drifted from the base preregistration")
    if int(protocol["steps"]) != int(cfg["training"]["stage3_steps"]):
        raise RuntimeError("Stage-3 training steps drifted")
    if protocol["split"] != "test" or protocol["windows_per_domain"] != "all":
        raise RuntimeError("Stage-3 must use the complete frozen test split")
    if int(protocol["horizon"]) != 1:
        raise RuntimeError("Stage-3 must retain the H=1 theorem-aligned endpoint")
    if protocol["windows_per_domain"] != cfg["evaluation"]["stage3_test_windows_per_domain"]:
        raise RuntimeError("Stage-3 evaluation coverage drifted from the base preregistration")
    reporting = stage3["reporting"]
    if reporting["status"] != "descriptive_supplement_only":
        raise RuntimeError("Stage-3 cannot be promoted to a new judgment")
    if not reporting["cannot_reverse_stage2_verdict"]:
        raise RuntimeError("Stage-3 must preserve the Stage-2 verdict")
    jobs = all_stage3_jobs(stage3)
    if len(jobs) != int(protocol["expected_jobs"]):
        raise RuntimeError("unexpected Stage-3 job count")
    if len({job["job_id"] for job in jobs}) != len(jobs):
        raise RuntimeError("duplicate Stage-3 job IDs")


def all_stage3_jobs(stage3: dict) -> list[dict]:
    jobs = []
    for arm, V in stage3["selection"]["winners"].items():
        for seed in stage3["stage3"]["seeds"]:
            jobs.append(
                {
                    "job_id": f"stage3__{arm}__V{int(V)}__seed{int(seed)}",
                    "stage": 3,
                    "arm": arm,
                    "V": int(V),
                    "seed": int(seed),
                    "promotion_role": "mechanical_stage2_winner",
                }
            )
    return jobs


def stage2_ranking(output: Path) -> pd.DataFrame:
    jobs = pd.read_csv(output / "stage2_jobs.csv")
    frames = []
    for job in jobs.itertuples(index=False):
        job_output = output / "jobs" / str(job.job_id)
        if not (job_output / "metrics.csv").exists() or not (job_output / "DONE").exists():
            raise RuntimeError(f"incomplete Stage-2 job: {job.job_id}")
        metrics = pd.read_csv(job_output / "metrics.csv")
        expected = {"stage": 2, "arm": str(job.arm), "V": int(job.V), "seed": int(job.seed)}
        for column, value in expected.items():
            if set(metrics[column]) != {value}:
                raise RuntimeError(f"{column} metadata drifted for {job.job_id}")
        frames.append(metrics)
    metrics = pd.concat(frames, ignore_index=True)
    within_cluster = (
        metrics.groupby(["arm", "V", "cluster_id"], as_index=False)["normalized_CRPS"]
        .mean()
        .rename(columns={"normalized_CRPS": "mean_normalized_CRPS_over_seeds"})
    )
    ranking = (
        within_cluster.groupby(["arm", "V"], as_index=False)["mean_normalized_CRPS_over_seeds"]
        .agg(["median", "mean"])
        .reset_index()
        .rename(
            columns={
                "median": "median_normalized_CRPS_across_domains",
                "mean": "mean_normalized_CRPS_across_domains",
            }
        )
        .sort_values(
            ["arm", "median_normalized_CRPS_across_domains", "V"],
            ascending=[True, True, True],
        )
        .reset_index(drop=True)
    )
    ranking["within_arm_rank"] = ranking.groupby("arm").cumcount() + 1
    return ranking


def authorize_stage3(
    cfg_path: Path,
    cfg: dict,
    amendment_path: Path,
    amendment: dict,
    stage3_path: Path,
    stage3: dict,
    output: Path,
) -> None:
    validate_stage3_spec(cfg_path, cfg, amendment_path, amendment, stage3_path, stage3)
    if list(output.glob("jobs/stage3__*/metrics.csv")):
        raise RuntimeError("cannot start Stage 3 after Stage-3 test results exist")
    ranking = stage2_ranking(output)
    observed = {
        str(row.arm): int(row.V)
        for row in ranking[ranking["within_arm_rank"] == 1].itertuples(index=False)
    }
    expected = {arm: int(V) for arm, V in stage3["selection"]["winners"].items()}
    if observed != expected:
        raise RuntimeError(f"Stage-3 winner drift: expected {expected}, observed {observed}")
    jobs = all_stage3_jobs(stage3)
    ranking.to_csv(output / "stage2_ranking_recomputed_for_stage3.csv", index=False)
    pd.DataFrame(jobs).to_csv(output / "stage3_jobs.csv", index=False)
    manifest = {
        "schema_version": 1,
        "run_id": stage3["run_id"],
        "signal": stage3["signal"],
        "status": "PREREGISTERED_BEFORE_STAGE3_TEST_RESULTS",
        "judgment_eligible": False,
        "authorized_at_utc": utc_now(),
        "source_git_hash": git_hash(),
        "base_config_sha256": sha256(cfg_path),
        "stage2_amendment_sha256": sha256(amendment_path),
        "stage3_protocol_path": str(stage3_path),
        "stage3_protocol_sha256": sha256(stage3_path),
        "selection": stage3["selection"],
        "stage3": stage3["stage3"],
        "reporting": stage3["reporting"],
    }
    (output / "stage3_preregistration_manifest.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "stage3_jobs": len(jobs)}, indent=2))


def authorize_stage2(
    cfg_path: Path, cfg: dict, amendment_path: Path, amendment: dict, output: Path
) -> None:
    validate_stage2_amendment(cfg_path, cfg, amendment)
    if list(output.glob("jobs/stage2__*/metrics.csv")):
        raise RuntimeError("cannot start Stage 2 after Stage-2 results exist")
    ranking = stage1_ranking(output)
    for arm, expected in amendment["mechanical_stage1_top2"].items():
        observed = (
            ranking[ranking["arm"] == arm]
            .sort_values("within_arm_rank")["V"]
            .head(len(expected))
            .astype(int)
            .tolist()
        )
        if observed != list(map(int, expected)):
            raise RuntimeError(
                f"Stage-1 ranking drift for {arm}: expected {expected}, observed {observed}"
            )
    theory = json.loads((output / "theory_selection.json").read_text(encoding="utf-8"))
    if int(theory["selected_V"]) != int(amendment["p10_contrast"]["theory_V"]):
        raise RuntimeError("E-8 transfer theory-selected V drifted")
    jobs = all_stage2_jobs(amendment)
    if len(jobs) != int(amendment["stage2"]["expected_jobs"]):
        raise RuntimeError("unexpected Stage-2 job count")
    ranking.to_csv(output / "stage1_ranking_recomputed_for_stage2.csv", index=False)
    pd.DataFrame(jobs).to_csv(output / "stage2_jobs.csv", index=False)
    manifest = {
        "schema_version": 1,
        "run_id": amendment["run_id"],
        "signal": amendment["signal"],
        "status": "AUTHORIZED_POST_STAGE1_BY_USER",
        "judgment_eligible": True,
        "not_preregistered_before_stage1": True,
        "authorized_at_utc": utc_now(),
        "source_git_hash": git_hash(),
        "base_config_sha256": sha256(cfg_path),
        "amendment_path": str(amendment_path),
        "amendment_sha256": sha256(amendment_path),
        "mechanical_stage1_top2": amendment["mechanical_stage1_top2"],
        "amended_promotions": amendment["amended_promotions"],
        "p10_contrast": amendment["p10_contrast"],
        "stage2": amendment["stage2"],
        "inference": amendment["inference"],
    }
    (output / "stage2_amendment_manifest.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "stage2_jobs": len(jobs)}, indent=2))


def preregister(cfg_path: Path, cfg: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    existing_results = list(output.glob("jobs/*/metrics.csv"))
    if existing_results:
        raise RuntimeError("cannot preregister after E-8 model results exist")
    jobs = all_stage1_jobs(cfg)
    pd.DataFrame(jobs).to_csv(output / "stage1_jobs.csv", index=False)
    manifest = {
        "schema_version": 1,
        "run_id": cfg["run_id"],
        "signal": cfg["signal"],
        "status": "PREREGISTERED",
        "judgment_eligible": False,
        "preregistered_at_utc": utc_now(),
        "source_git_hash": git_hash(),
        "config_path": str(cfg_path),
        "config_sha256": sha256(cfg_path),
        "cluster_hierarchy": cfg["cluster_inference"]["hierarchy"],
        "n_definition": cfg["data"]["n_definition"],
        "B_theory_rule": cfg["theory_selection"],
        "successive_halving": cfg["successive_halving"],
        "primary_endpoint": cfg["primary_endpoint"],
        "environment": {"host": socket.gethostname(), "python": sys.version, "platform": platform.platform()},
    }
    (output / "preregistration_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    print(json.dumps({"output": str(output), "jobs": len(jobs)}, indent=2))


def make_windows(domains: dict[str, np.ndarray], cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    context_length = int(cfg["data"]["context_length"])
    contexts, targets, domain_ids = [], [], []
    for domain, values in domains.items():
        for endpoint in selected_train_endpoints(values, cfg):
            contexts.append(values[endpoint - context_length:endpoint])
            targets.append(values[endpoint:endpoint + 1])
            domain_ids.append(domain)
    return np.asarray(contexts, np.float32), np.asarray(targets, np.float32), np.asarray(domain_ids)


def configure_pipeline(cfg: dict, arm: str, V: int, seed: int, device: str):
    import torch
    import torch.nn.functional as F
    from chronos import ChronosPipeline, MeanScaleUniformBins

    torch.manual_seed(seed)
    pipeline = ChronosPipeline.from_pretrained(
        cfg["checkpoint"]["name"], device_map="cpu", local_files_only=bool(cfg["checkpoint"]["local_files_only"])
    )
    wrapper = pipeline.model
    hf_model = wrapper.model
    old_weight = hf_model.shared.weight.detach().clone()
    old_V = old_weight.shape[0]
    if arm == "scratch":
        hf_config = type(hf_model.config).from_dict(hf_model.config.to_dict())
        hf_config.vocab_size = V
        hf_model = type(hf_model)(hf_config)
    else:
        hf_model.resize_token_embeddings(V)
        with torch.no_grad():
            if arm == "surgery_finetune" and V != old_V:
                hf_model.shared.weight[:3].copy_(old_weight[:3])
                interpolated = F.interpolate(old_weight[3:].T[None], size=V - 3, mode="linear", align_corners=True)[0].T
                hf_model.shared.weight[3:].copy_(interpolated)
            elif arm == "reset_finetune":
                std = float(getattr(hf_model.config, "initializer_factor", 1.0)) * float(hf_model.config.d_model) ** -0.5
                hf_model.shared.weight.normal_(mean=0.0, std=std)
                hf_model.shared.weight[int(cfg["checkpoint"]["n_special_tokens"]) - 2].zero_()
    chronos_config = dataclasses.replace(wrapper.config, n_tokens=V, prediction_length=1)
    wrapper.model = hf_model.to(device)
    wrapper.config = chronos_config
    pipeline.tokenizer = MeanScaleUniformBins(
        low_limit=-float(cfg["theory_selection"]["R_out_scaled"]),
        high_limit=float(cfg["theory_selection"]["R_out_scaled"]),
        config=chronos_config,
    )
    pipeline.model = wrapper
    return pipeline


def train_pipeline(pipeline, contexts: np.ndarray, targets: np.ndarray, cfg: dict, stage: int, seed: int, arm: str) -> list[float]:
    if not cfg["arms"][arm]["finetune"]:
        return []
    import torch

    model = pipeline.model.model
    device = next(model.parameters()).device
    steps = int(cfg["training"][f"stage{stage}_steps"])
    generator = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["training"]["learning_rate"]), weight_decay=float(cfg["training"]["weight_decay"])
    )
    batch_size = int(cfg["training"]["batch_size"])
    losses = []
    model.train()
    for _ in range(steps):
        indices = generator.integers(0, len(contexts), size=batch_size)
        # Chronos tokenizer boundaries live on CPU; move token IDs, not raw values.
        context_t = torch.as_tensor(contexts[indices])
        target_t = torch.as_tensor(targets[indices])
        input_ids, attention_mask, scale = pipeline.tokenizer.context_input_transform(context_t)
        label_ids, label_mask = pipeline.tokenizer.label_input_transform(target_t, scale)
        labels = label_ids.to(device)
        labels = labels.masked_fill(~label_mask.to(device), -100)
        output = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device), labels=labels)
        optimizer.zero_grad()
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["gradient_clip_norm"]))
        optimizer.step()
        losses.append(float(output.loss.detach().cpu()))
    return losses


def sample_crps(samples: np.ndarray, target: float) -> float:
    values = np.asarray(samples, dtype=float)
    return float(np.mean(np.abs(values - target)) - 0.5 * np.mean(np.abs(values[:, None] - values[None, :])))


def evaluate_pipeline(pipeline, domains: dict[str, np.ndarray], cfg: dict, stage: int) -> pd.DataFrame:
    import torch

    split = "dev" if stage < 3 else "test"
    limit = cfg["evaluation"][f"stage{stage}_{split}_windows_per_domain"]
    rows = []
    model = pipeline.model.model
    model.eval()
    for domain, values in domains.items():
        train_end, _ = split_indices(len(values), cfg)
        train_values = values[:train_end]
        center = float(np.mean(train_values))
        normalizer = float(np.mean(np.abs(train_values - center)))
        if not normalizer > 0:
            normalizer = 1.0
        endpoints = evaluation_endpoints(values, cfg, split, limit)
        crps_values = []
        eval_batch_size = 16
        for start in range(0, len(endpoints), eval_batch_size):
            batch_endpoints = endpoints[start:start + eval_batch_size]
            contexts = [
                torch.as_tensor(values[endpoint - int(cfg["data"]["context_length"]):endpoint])
                for endpoint in batch_endpoints
            ]
            with torch.no_grad():
                samples = pipeline.predict(
                    contexts, prediction_length=1,
                    num_samples=int(cfg["evaluation"]["forecast_samples"]),
                    limit_prediction_length=True,
                ).detach().cpu().numpy()
            for row, endpoint in enumerate(batch_endpoints):
                crps_values.append(
                    sample_crps(samples[row, :, 0], float(values[endpoint])) / normalizer
                )
        rows.append(
            {
                "cluster_id": domain,
                "dataset": domain.split("/", 1)[0],
                "domain": domain.split("/", 1)[1],
                "split": split,
                "horizon": 1,
                "n_eval_windows": len(endpoints),
                "normalized_CRPS": float(np.mean(crps_values)),
            }
        )
    return pd.DataFrame(rows)


def run_job(
    cfg: dict,
    output: Path,
    job_id: str,
    device: str,
    amendment_path: Path | None = None,
    stage3_path: Path | None = None,
) -> None:
    if not (output / "theory_selection.json").exists():
        raise RuntimeError("run preregister and theory-select before any model job")
    manifests = [
        path
        for path in (output / "stage1_jobs.csv", output / "stage2_jobs.csv", output / "stage3_jobs.csv")
        if path.exists()
    ]
    if not manifests:
        raise RuntimeError("no job manifest exists")
    jobs = pd.concat([pd.read_csv(path) for path in manifests], ignore_index=True)
    selected = jobs[jobs["job_id"] == job_id]
    if len(selected) != 1:
        raise RuntimeError(f"unknown or ambiguous job_id: {job_id}")
    job = selected.iloc[0]
    stage, arm, V, seed = int(job["stage"]), str(job["arm"]), int(job["V"]), int(job["seed"])
    job_output = output / "jobs" / job_id
    if (job_output / "DONE").exists():
        print(f"already complete: {job_id}")
        return
    job_output.mkdir(parents=True, exist_ok=True)
    domains = load_domains(cfg)
    contexts, targets, domain_ids = make_windows(domains, cfg)
    pipeline = configure_pipeline(cfg, arm, V, seed, device)
    losses = train_pipeline(pipeline, contexts, targets, cfg, stage, seed, arm)
    metrics = evaluate_pipeline(pipeline, domains, cfg, stage)
    metrics.insert(0, "job_id", job_id)
    metrics.insert(1, "stage", stage)
    metrics.insert(2, "arm", arm)
    metrics.insert(3, "V", V)
    metrics.insert(4, "B", V - int(cfg["checkpoint"]["n_special_tokens"]) - 1)
    metrics.insert(5, "seed", seed)
    metrics.to_csv(job_output / "metrics.csv", index=False)
    pd.DataFrame({"step": np.arange(len(losses)), "loss": losses}).to_csv(job_output / "training_loss.csv", index=False)
    metadata = {
        **{key: (value.item() if hasattr(value, "item") else value) for key, value in job.to_dict().items()},
        "status": "COMPLETE",
        "completed_at_utc": utc_now(),
        "n_sliding_windows": len(contexts),
        "domain_window_counts": {domain: int(np.sum(domain_ids == domain)) for domain in domains},
        "device": device,
        "source_git_hash": git_hash(),
        "config_sha256": sha256(HERE / "e8_preregistered.yaml"),
    }
    if stage == 2:
        if amendment_path is None:
            raise RuntimeError("Stage-2 jobs require --stage2-amendment")
        metadata["stage2_amendment_sha256"] = sha256(amendment_path)
    elif stage == 3:
        if stage3_path is None:
            raise RuntimeError("Stage-3 jobs require --stage3-protocol")
        metadata["stage3_protocol_sha256"] = sha256(stage3_path)
        metadata["judgment_eligible"] = False
        metadata["interpretation"] = "descriptive supplement; cannot reverse Stage-2 verdict"
    (job_output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (job_output / "DONE").write_text("COMPLETE\n", encoding="ascii")
    print(metrics.to_string(index=False))


def run_stage2_shard(
    cfg: dict, output: Path, amendment_path: Path, shard_index: int, num_shards: int, device: str
) -> None:
    jobs_path = output / "stage2_jobs.csv"
    if not jobs_path.exists():
        raise RuntimeError("run authorize-stage2 before Stage-2 workers")
    jobs = pd.read_csv(jobs_path)
    selected = jobs.iloc[shard_index::num_shards]
    for job_id in selected["job_id"]:
        run_job(cfg, output, str(job_id), device, amendment_path)


def run_stage3_shard(
    cfg: dict,
    output: Path,
    amendment_path: Path,
    stage3_path: Path,
    shard_index: int,
    num_shards: int,
    device: str,
) -> None:
    jobs_path = output / "stage3_jobs.csv"
    if not jobs_path.exists():
        raise RuntimeError("run authorize-stage3 before Stage-3 workers")
    jobs = pd.read_csv(jobs_path)
    selected = jobs.iloc[shard_index::num_shards]
    for job_id in selected["job_id"]:
        run_job(cfg, output, str(job_id), device, amendment_path, stage3_path)


def adjudicate_stage2(cfg: dict, amendment: dict, output: Path) -> dict:
    jobs = pd.read_csv(output / "stage2_jobs.csv")
    registered_clusters = set(load_domains(cfg))
    frames = []
    for job in jobs.itertuples(index=False):
        metrics_path = output / "jobs" / str(job.job_id) / "metrics.csv"
        done_path = output / "jobs" / str(job.job_id) / "DONE"
        if not metrics_path.exists() or not done_path.exists():
            raise RuntimeError(f"incomplete Stage-2 job: {job.job_id}")
        job_metrics = pd.read_csv(metrics_path)
        if set(job_metrics["cluster_id"]) != registered_clusters or len(job_metrics) != len(registered_clusters):
            raise RuntimeError(f"registered cluster coverage drifted for {job.job_id}")
        expected = {"stage": int(job.stage), "arm": str(job.arm), "V": int(job.V), "seed": int(job.seed)}
        for column, value in expected.items():
            if set(job_metrics[column]) != {value}:
                raise RuntimeError(f"{column} metadata drifted for {job.job_id}")
        frames.append(job_metrics)
    metrics = pd.concat(frames, ignore_index=True)
    contrast = amendment["p10_contrast"]
    arm = contrast["arm"]
    theory_V = int(contrast["theory_V"])
    baseline_V = int(contrast["baseline_V"])
    primary = metrics[(metrics["arm"] == arm) & metrics["V"].isin([theory_V, baseline_V])].copy()
    expected_seeds = set(map(int, amendment["stage2"]["seeds"]))
    counts = primary.groupby(["cluster_id", "V"])["seed"].agg(lambda values: set(map(int, values)))
    expected_clusters = len(registered_clusters)
    if len(counts) != expected_clusters * 2:
        raise RuntimeError("E-8 transfer contrast lacks the preregistered cluster-by-V coverage")
    if not all(seeds == expected_seeds for seeds in counts):
        raise RuntimeError("E-8 transfer contrast lacks the preregistered seed coverage")
    aggregated = (
        primary.groupby(["cluster_id", "dataset", "domain", "V"], as_index=False)["normalized_CRPS"]
        .mean()
        .rename(columns={"normalized_CRPS": "mean_normalized_CRPS_over_seeds"})
    )
    pivot = aggregated.pivot(index=["cluster_id", "dataset", "domain"], columns="V", values="mean_normalized_CRPS_over_seeds")
    deltas = pivot.reset_index()
    deltas["theory_V"] = theory_V
    deltas["baseline_V"] = baseline_V
    deltas["theory_mean_normalized_CRPS"] = deltas[theory_V]
    deltas["baseline_mean_normalized_CRPS"] = deltas[baseline_V]
    deltas["delta"] = (deltas[theory_V] - deltas[baseline_V]) / deltas[baseline_V]
    deltas = deltas[
        ["cluster_id", "dataset", "domain", "theory_V", "baseline_V", "theory_mean_normalized_CRPS", "baseline_mean_normalized_CRPS", "delta"]
    ]
    values = deltas["delta"].to_numpy(dtype=float)
    inference = amendment["inference"]
    rng = np.random.default_rng(int(inference["bootstrap_seed"]))
    indices = rng.integers(0, len(values), size=(int(inference["bootstrap_replicates"]), len(values)))
    bootstrap = np.median(values[indices], axis=1)
    alpha = 1.0 - float(inference["confidence"])
    ci_lower, ci_upper = np.quantile(bootstrap, [alpha / 2.0, 1.0 - alpha / 2.0])
    passed = bool(ci_upper < 0.0)
    verdict = {
        "signal": cfg["signal"],
        "status": "CONFIRMED" if passed else "NOT_CONFIRMED",
        "judgment_eligible": True,
        "post_stage1_amendment_disclosed": True,
        "theory_V": theory_V,
        "baseline_V": baseline_V,
        "n_clusters": len(values),
        "seeds": sorted(expected_seeds),
        "median_delta": float(np.median(values)),
        "mean_delta": float(np.mean(values)),
        "ci95_median_delta": [float(ci_lower), float(ci_upper)],
        "criterion": inference["pass_rule"],
        "passed": passed,
        "interpretation": "directional transfer, not a direct theorem test",
        "created_at_utc": utc_now(),
    }
    deltas.to_csv(output / "stage2_cluster_deltas.csv", index=False)
    pd.DataFrame({"replicate": np.arange(len(bootstrap)), "median_delta": bootstrap}).to_csv(
        output / "stage2_bootstrap_median_delta.csv", index=False
    )
    (output / "stage2_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    return verdict


def summarize_stage3(cfg: dict, stage3: dict, output: Path) -> dict:
    jobs = pd.read_csv(output / "stage3_jobs.csv")
    registered_domains = load_domains(cfg)
    registered_clusters = set(registered_domains)
    frames = []
    for job in jobs.itertuples(index=False):
        job_output = output / "jobs" / str(job.job_id)
        metrics_path = job_output / "metrics.csv"
        done_path = job_output / "DONE"
        if not metrics_path.exists() or not done_path.exists():
            raise RuntimeError(f"incomplete Stage-3 job: {job.job_id}")
        metrics = pd.read_csv(metrics_path)
        if set(metrics["cluster_id"]) != registered_clusters or len(metrics) != len(registered_clusters):
            raise RuntimeError(f"registered cluster coverage drifted for {job.job_id}")
        expected = {
            "stage": int(job.stage),
            "arm": str(job.arm),
            "V": int(job.V),
            "seed": int(job.seed),
            "split": "test",
            "horizon": 1,
        }
        for column, value in expected.items():
            if set(metrics[column]) != {value}:
                raise RuntimeError(f"{column} metadata drifted for {job.job_id}")
        for row in metrics.itertuples(index=False):
            expected_windows = len(evaluation_endpoints(registered_domains[row.cluster_id], cfg, "test", "all"))
            if int(row.n_eval_windows) != expected_windows:
                raise RuntimeError(f"full-test coverage drifted for {job.job_id}/{row.cluster_id}")
        frames.append(metrics)
    metrics = pd.concat(frames, ignore_index=True)
    metrics.to_csv(output / "stage3_metrics.csv", index=False)
    within_cluster = (
        metrics.groupby(["arm", "V", "cluster_id", "dataset", "domain"], as_index=False)["normalized_CRPS"]
        .mean()
        .rename(columns={"normalized_CRPS": "mean_normalized_CRPS_over_seeds"})
    )
    summary = (
        within_cluster.groupby(["arm", "V"], as_index=False)["mean_normalized_CRPS_over_seeds"]
        .agg(["median", "mean"])
        .reset_index()
        .rename(
            columns={
                "median": "median_normalized_CRPS_across_domains",
                "mean": "mean_normalized_CRPS_across_domains",
            }
        )
        .sort_values(["median_normalized_CRPS_across_domains", "arm"])
    )
    summary.to_csv(output / "stage3_summary.csv", index=False)
    winners = {arm: int(V) for arm, V in stage3["selection"]["winners"].items()}
    surgery = within_cluster[
        (within_cluster["arm"] == "surgery_finetune")
        & (within_cluster["V"] == winners["surgery_finetune"])
    ][["cluster_id", "dataset", "domain", "mean_normalized_CRPS_over_seeds"]].rename(
        columns={"mean_normalized_CRPS_over_seeds": "surgery_mean_normalized_CRPS"}
    )
    original = within_cluster[
        (within_cluster["arm"] == "original_checkpoint")
        & (within_cluster["V"] == winners["original_checkpoint"])
    ][["cluster_id", "mean_normalized_CRPS_over_seeds"]].rename(
        columns={"mean_normalized_CRPS_over_seeds": "original_mean_normalized_CRPS"}
    )
    paired = surgery.merge(original, on="cluster_id", validate="one_to_one")
    paired["delta"] = (
        paired["surgery_mean_normalized_CRPS"] - paired["original_mean_normalized_CRPS"]
    ) / paired["original_mean_normalized_CRPS"]
    paired.to_csv(output / "stage3_surgery_vs_original_cluster_deltas.csv", index=False)
    values = paired["delta"].to_numpy(dtype=float)
    reporting = stage3["reporting"]
    rng = np.random.default_rng(int(reporting["bootstrap_seed"]))
    indices = rng.integers(0, len(values), size=(int(reporting["bootstrap_replicates"]), len(values)))
    bootstrap = np.median(values[indices], axis=1)
    alpha = 1.0 - float(reporting["confidence"])
    ci_lower, ci_upper = np.quantile(bootstrap, [alpha / 2.0, 1.0 - alpha / 2.0])
    pd.DataFrame({"replicate": np.arange(len(bootstrap)), "median_delta": bootstrap}).to_csv(
        output / "stage3_bootstrap_median_delta.csv", index=False
    )
    result = {
        "signal": cfg["signal"],
        "status": "COMPLETED_DESCRIPTIVE",
        "judgment_eligible": False,
        "cannot_reverse_stage2_verdict": True,
        "split": "test",
        "horizon": 1,
        "n_clusters": len(registered_clusters),
        "n_jobs": len(jobs),
        "seeds": list(map(int, stage3["stage3"]["seeds"])),
        "winners": winners,
        "surgery_vs_original_median_delta": float(np.median(values)),
        "surgery_vs_original_mean_delta": float(np.mean(values)),
        "surgery_vs_original_ci95_median_delta": [float(ci_lower), float(ci_upper)],
        "interpretation": "descriptive supplement; the Stage-2 verdict is not revised",
        "created_at_utc": utc_now(),
    }
    (output / "stage3_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    manifest_path = output / "stage3_preregistration_manifest.yaml"
    manifest = read_yaml(manifest_path)
    manifest.update({"status": "COMPLETE", "completed_at_utc": utc_now(), "result": result})
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "validate", "preregister", "theory-select", "list-stage1", "run-job",
            "authorize-stage2", "list-stage2", "run-stage2-shard", "adjudicate-stage2",
            "authorize-stage3", "list-stage3", "run-stage3-shard", "summarize-stage3",
        ],
    )
    parser.add_argument("--config", type=Path, default=HERE / "e8_preregistered.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--job-id")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage2-amendment", type=Path, default=HERE / "e8_stage2_amendment.yaml")
    parser.add_argument("--stage3-protocol", type=Path, default=HERE / "e8_stage3.yaml")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    args = parser.parse_args()
    cfg_path = args.config.resolve()
    cfg = read_yaml(cfg_path)
    validate_config(cfg)
    amendment_path = args.stage2_amendment.resolve()
    amendment = read_yaml(amendment_path)
    stage3_path = args.stage3_protocol.resolve()
    stage3 = read_yaml(stage3_path)
    if args.command in {"authorize-stage2", "list-stage2", "run-job", "run-stage2-shard", "adjudicate-stage2"}:
        validate_stage2_amendment(cfg_path, cfg, amendment)
    if args.command in {"authorize-stage3", "list-stage3", "run-job", "run-stage3-shard", "summarize-stage3"}:
        validate_stage3_spec(cfg_path, cfg, amendment_path, amendment, stage3_path, stage3)
    output = (args.output or Path(cfg["execution"]["output_root"])).resolve()
    if args.command == "validate":
        print(json.dumps({"valid": True, "config_sha256": sha256(cfg_path)}, indent=2))
    elif args.command == "preregister":
        preregister(cfg_path, cfg, output)
    elif args.command == "theory-select":
        print(json.dumps(theory_select(cfg, output), indent=2))
    elif args.command == "list-stage1":
        print(pd.DataFrame(all_stage1_jobs(cfg)).to_csv(index=False), end="")
    elif args.command == "authorize-stage2":
        authorize_stage2(cfg_path, cfg, amendment_path, amendment, output)
    elif args.command == "list-stage2":
        print(pd.DataFrame(all_stage2_jobs(amendment)).to_csv(index=False), end="")
    elif args.command == "run-job":
        if not args.job_id:
            parser.error("run-job requires --job-id")
        run_job(cfg, output, args.job_id, args.device, amendment_path, stage3_path)
    elif args.command == "run-stage2-shard":
        if args.shard_index is None or args.num_shards is None:
            parser.error("run-stage2-shard requires --shard-index and --num-shards")
        if not 0 <= args.shard_index < args.num_shards:
            parser.error("shard index must be in [0, num-shards)")
        run_stage2_shard(cfg, output, amendment_path, args.shard_index, args.num_shards, args.device)
    elif args.command == "adjudicate-stage2":
        print(json.dumps(adjudicate_stage2(cfg, amendment, output), indent=2))
    elif args.command == "authorize-stage3":
        authorize_stage3(cfg_path, cfg, amendment_path, amendment, stage3_path, stage3, output)
    elif args.command == "list-stage3":
        print(pd.DataFrame(all_stage3_jobs(stage3)).to_csv(index=False), end="")
    elif args.command == "run-stage3-shard":
        if args.shard_index is None or args.num_shards is None:
            parser.error("run-stage3-shard requires --shard-index and --num-shards")
        if not 0 <= args.shard_index < args.num_shards:
            parser.error("shard index must be in [0, num-shards)")
        run_stage3_shard(
            cfg, output, amendment_path, stage3_path,
            args.shard_index, args.num_shards, args.device,
        )
    elif args.command == "summarize-stage3":
        print(json.dumps(summarize_stage3(cfg, stage3, output), indent=2))


if __name__ == "__main__":
    main()
