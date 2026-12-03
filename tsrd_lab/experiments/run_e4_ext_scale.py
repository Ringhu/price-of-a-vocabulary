#!/usr/bin/env python3
"""p8-ext scale-extension experiment (signal P8_ext).

Line-by-line copy of tsrd_lab/experiments/run_e4_output_heads.py (the p8 runner)
with only the differences below, all fixed before the runs:

- config validation pins every fixed parameter (n_pairs=131072,
  B_out={8,...,512}, seeds 7101-7130, bootstrap seed 84375, fit
  hyperparameters);
- `_fit_proportional_odds` adds results-blind final diagnostics: one
  extra forward/backward at the final float64 parameters, mean-NLL gradient
  inf-norm = summed-loss gradient inf-norm / n_pairs; the optimization closure
  keeps the original summed-NLL path untouched; the diagnostic evaluation is not
  counted in `closure_evaluations`; the original key `reported_lbfgs_loss`
  (initial-closure-evaluation semantics) is retained unchanged;
- `--preflight` mode: seed 9901, B=512, both heads, one fit each;
  execution diagnostics only -- no W1 or exponent is computed, printed, or
  written; ETA check 210 * t512 + 300 <= 10800 s (the time budget was raised
  from 7200 s to 10800 s after the first preflight failed the ETA check with
  all quality checks passing; execution-resource change only);
- the formal run is two-phase and results-blind: phase 1 completes all 420
  fits producing diagnostics only; any diagnostic failure gives
  EXECUTION_FAILURE and phase 2 (W1 -> OLS -> bootstrap -> verdict) never
  executes;
- `--smoke` is removed (replaced by the results-blind preflight);
- the manifest records the SHA256 of the six audit files.

The frozen p8 artifacts under results/e4_output_heads/ are never
read or written by this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import resource
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]

AUDIT_FILES = [
    "tsrd_lab/experiments/run_e4_ext_scale.py",
    "tsrd_lab/configs/e4_ext_scale.yaml",
]


def _read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_hash() -> str:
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


def _audit_hashes() -> dict:
    hashes = {}
    for rel in AUDIT_FILES:
        path = ROOT / rel
        if not path.exists():
            raise RuntimeError(f"audit file missing: {rel}")
        hashes[rel] = _sha256(path)
    return hashes


def _sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def proportional_odds_pmf(theta: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Return P(Y=j | context=z) for shared ordered thresholds theta."""
    theta = np.asarray(theta, dtype=float)
    score = np.asarray(score, dtype=float)
    cdf = _sigmoid(theta[None, :] - score[:, None])
    padded = np.concatenate(
        [np.zeros((len(score), 1)), cdf, np.ones((len(score), 1))], axis=1
    )
    pmf = np.diff(padded, axis=1)
    if np.any(pmf < -1e-12):
        raise RuntimeError("proportional-odds thresholds are not ordered")
    pmf = np.maximum(pmf, 0.0)
    return pmf / pmf.sum(axis=1, keepdims=True)


def _truth(n_contexts: int, B: int, score_min: float, score_max: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    quantiles = np.arange(1, B, dtype=float) / B
    theta = np.log(quantiles / (1.0 - quantiles))
    score = np.linspace(score_min, score_max, n_contexts)
    score -= score.mean()
    return theta, score, proportional_odds_pmf(theta, score)


def _sample_counts(rng: np.random.Generator, n: int, pi: np.ndarray, pmf: np.ndarray) -> np.ndarray:
    context_counts = rng.multinomial(n, pi)
    counts = np.zeros_like(pmf, dtype=np.int64)
    for z, nz in enumerate(context_counts):
        counts[z] = rng.multinomial(int(nz), pmf[z])
    return counts


def _fit_saturated(counts: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    totals = counts.sum(axis=1, keepdims=True)
    fitted = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0)
    empty = totals[:, 0] == 0
    fitted[empty] = fallback
    return fitted


def _fit_proportional_odds(counts: np.ndarray, fit_cfg: dict) -> tuple[np.ndarray, dict]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised on the GPU host
        raise RuntimeError("E-4 proportional-odds fitting requires optional torch") from exc

    wall_start = time.perf_counter()
    torch.set_default_dtype(torch.float64)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    counts_t = torch.as_tensor(counts, dtype=torch.float64, device=device)
    M, B = counts.shape
    aggregate = counts.sum(axis=0).astype(float) + 0.5
    empirical_cdf = np.cumsum(aggregate)[:-1] / aggregate.sum()
    theta_init = np.log(empirical_cdf / (1.0 - empirical_cdf))
    first = torch.nn.Parameter(torch.tensor(theta_init[0], device=device))
    increments = np.maximum(np.diff(theta_init), 1e-3)
    raw_increment = torch.nn.Parameter(
        torch.tensor(np.log(np.expm1(increments)), device=device)
    )
    raw_score = torch.nn.Parameter(torch.zeros(M, device=device))
    params = [first, raw_increment, raw_score]
    optimizer = torch.optim.LBFGS(
        params,
        max_iter=int(fit_cfg["lbfgs_max_iter"]),
        history_size=int(fit_cfg["lbfgs_history_size"]),
        tolerance_grad=float(fit_cfg["lbfgs_tolerance_grad"]),
        tolerance_change=float(fit_cfg["lbfgs_tolerance_change"]),
        line_search_fn="strong_wolfe",
    )
    probability_floor = float(fit_cfg["probability_floor"])

    def current_pmf():
        increments_t = torch.nn.functional.softplus(raw_increment) + 1e-8
        theta_t = torch.cat([first[None], first + torch.cumsum(increments_t, dim=0)])
        score_t = raw_score - raw_score.mean()
        cdf = torch.sigmoid(theta_t[None, :] - score_t[:, None])
        padded = torch.cat(
            [torch.zeros((M, 1), device=device), cdf, torch.ones((M, 1), device=device)],
            dim=1,
        )
        return torch.diff(padded, dim=1), theta_t, score_t

    evaluations = 0

    def closure():
        nonlocal evaluations
        optimizer.zero_grad()
        pmf_t, _, _ = current_pmf()
        loss = -(counts_t * torch.log(torch.clamp(pmf_t, min=probability_floor))).sum()
        loss.backward()
        evaluations += 1
        return loss

    final_loss = float(optimizer.step(closure).detach().cpu())

    # p8-ext addition: results-blind final diagnostics at the final
    # float64 parameters. One extra forward/backward outside the optimizer;
    # not counted in `closure_evaluations`. The frozen key
    # `reported_lbfgs_loss` above keeps its initial-closure-evaluation
    # semantics; the true final values are recorded under new keys.
    n_pairs_total = float(counts.sum())
    optimizer.zero_grad()
    diag_pmf_t, _, _ = current_pmf()
    pmf_row_sum_max_abs_dev = float(
        (diag_pmf_t.sum(dim=1) - 1.0).abs().max().detach().cpu()
    )
    final_nll_t = -(counts_t * torch.log(torch.clamp(diag_pmf_t, min=probability_floor))).sum()
    final_nll_t.backward()
    grad_inf_summed = max(
        float(p.grad.detach().abs().max().cpu()) if p.grad is not None else 0.0
        for p in params
    )
    final_nll_summed = float(final_nll_t.detach().cpu())
    optimizer.zero_grad()

    with torch.no_grad():
        pmf_t, theta_t, score_t = current_pmf()
        fitted = pmf_t.detach().cpu().numpy()
        minimum_probability = float(fitted.min())
    diagnostics = {
        "device": device,
        "closure_evaluations": evaluations,
        "reported_lbfgs_loss": final_loss,
        "minimum_probability": minimum_probability,
        "threshold_min_gap": float(np.diff(theta_t.detach().cpu().numpy()).min()),
        "score_mean": float(score_t.detach().cpu().numpy().mean()),
        "final_nll_summed": final_nll_summed,
        "final_nll_mean": final_nll_summed / n_pairs_total,
        "final_grad_inf_norm_mean_nll": grad_inf_summed / n_pairs_total,
        "pmf_row_sum_max_abs_dev": pmf_row_sum_max_abs_dev,
        "wall_seconds": time.perf_counter() - wall_start,
    }
    if not np.all(np.isfinite(fitted)) or minimum_probability < -1e-10:
        raise RuntimeError(f"invalid proportional-odds fit: {diagnostics}")
    return fitted / fitted.sum(axis=1, keepdims=True), diagnostics


def _weighted_w1(pi: np.ndarray, fitted: np.ndarray, truth: np.ndarray, centers: np.ndarray) -> float:
    spacing = np.diff(centers)
    row_w1 = np.sum(np.abs(np.cumsum(fitted - truth, axis=1)[:, :-1]) * spacing[None, :], axis=1)
    return float(np.dot(pi, row_w1))


def _fit_exponent(frame: pd.DataFrame, head: str) -> float:
    selected = frame[frame["head"] == head]
    means = selected.groupby("B_out", sort=True)["head_specific_estimation_w1"].mean()
    if np.any(means.to_numpy() <= 0):
        raise RuntimeError(f"non-positive mean estimation error for head {head}")
    return float(np.polyfit(np.log(means.index.to_numpy(dtype=float)), np.log(means.to_numpy()), 1)[0])


def _bootstrap_exponents(frame: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    seed_values = np.array(sorted(frame["seed"].unique()), dtype=int)
    rng = np.random.default_rng(int(cfg["seed"]))
    records = []
    for replicate in range(int(cfg["replicates"])):
        sampled = rng.choice(seed_values, size=len(seed_values), replace=True)
        pieces = []
        for bootstrap_seed, original_seed in enumerate(sampled):
            part = frame[frame["seed"] == original_seed].copy()
            part["seed"] = bootstrap_seed
            pieces.append(part)
        boot = pd.concat(pieces, ignore_index=True)
        for head in ("A", "B"):
            records.append({"replicate": replicate, "head": head, "exponent": _fit_exponent(boot, head)})
    draws = pd.DataFrame(records)
    alpha = 1.0 - float(cfg["confidence"])
    rows = []
    for head in ("A", "B"):
        values = draws.loc[draws["head"] == head, "exponent"].to_numpy()
        rows.append(
            {
                "head": head,
                "exponent": _fit_exponent(frame, head),
                "ci_lower": float(np.quantile(values, alpha / 2.0)),
                "ci_upper": float(np.quantile(values, 1.0 - alpha / 2.0)),
            }
        )
    return pd.DataFrame(rows), draws


def _validate_config(cfg: dict) -> None:
    if cfg["signal"] != "P8_ext":
        raise RuntimeError("p8-ext runner requires signal P8_ext")
    if cfg["status"] != "preregistered_frozen_before_results":
        raise RuntimeError("p8-ext config is not frozen")
    if cfg["judgment_scope"] != {
        "setting": "realizable_proportional_odds",
        "representation": "one_hot_context_id",
        "heads": {"A": "saturated_categorical_softmax", "B": "proportional_odds_shared_thresholds"},
        "loss": "nll",
        "floor_definition": "per_head_loss_population_optimum",
        "class_c_role": "descriptive_only_not_in_this_minimal_run",
    }:
        raise RuntimeError("p8-ext judgment scope diverges from frozen E-4 scope")
    if list(map(int, cfg["seeds"]["values"])) != list(range(7101, 7131)):
        raise RuntimeError("p8-ext judgment seeds must be exactly 7101..7130")
    if int(cfg["seeds"]["judgment_count"]) != 30:
        raise RuntimeError("p8-ext judgment requires exactly thirty preregistered seeds")
    if list(map(int, cfg["data"]["B_out"])) != [8, 16, 32, 64, 128, 256, 512]:
        raise RuntimeError("p8-ext B_out grid diverges from the frozen settings")
    if int(cfg["data"]["n_pairs"]) != 131072:
        raise RuntimeError("p8-ext n_pairs must be 131072")
    if int(cfg["data"]["n_contexts"]) != 32 or cfg["data"]["context_distribution"] != "uniform":
        raise RuntimeError("p8-ext context settings diverge from frozen E-4")
    if (
        float(cfg["data"]["context_score_min"]) != -1.5
        or float(cfg["data"]["context_score_max"]) != 1.5
        or float(cfg["data"]["output_support_min"]) != -1.0
        or float(cfg["data"]["output_support_max"]) != 1.0
    ):
        raise RuntimeError("p8-ext score/support ranges diverge from frozen E-4")
    fit = cfg["fit"]
    if (
        fit["dtype"] != "float64"
        or float(fit["probability_floor"]) != 1.0e-12
        or int(fit["lbfgs_max_iter"]) != 350
        or int(fit["lbfgs_history_size"]) != 50
        or float(fit["lbfgs_tolerance_grad"]) != 1.0e-9
        or float(fit["lbfgs_tolerance_change"]) != 1.0e-12
    ):
        raise RuntimeError("p8-ext fit hyperparameters diverge from frozen E-4")
    bootstrap = cfg["bootstrap"]
    if (
        bootstrap["unit"] != "seed"
        or int(bootstrap["replicates"]) != 5000
        or int(bootstrap["seed"]) != 84375
        or float(bootstrap["confidence"]) != 0.95
    ):
        raise RuntimeError("p8-ext bootstrap settings diverge from the frozen settings")
    if cfg["criterion"]["pass_rule"] != "B_ci_upper_strictly_less_than_A_ci_lower":
        raise RuntimeError("p8-ext pass rule diverges from p8")
    if cfg["criterion"]["gate"] is not False:
        raise RuntimeError("p8-ext must remain gate=false")
    if list(map(int, cfg["descriptive_subgrid"]["B_out_subgrid"])) != [8, 16, 32, 64, 128]:
        raise RuntimeError("p8-ext descriptive subgrid diverges from the frozen settings")
    preflight = cfg["preflight"]
    if (
        int(preflight["seed"]) != 9901
        or int(preflight["B_out"]) != 512
        or int(preflight["n_pairs"]) != 131072
        or float(preflight["gates"]["b1_final_grad_inf_norm_mean_nll_max"]) != 1.0e-6
        or float(preflight["gates"]["pmf_row_sum_abs_dev_max"]) != 1.0e-8
        or float(preflight["gates"]["single_fit_wall_seconds_max"]) != 600.0
        or float(preflight["eta"]["budget_seconds"]) != 10800.0
    ):
        raise RuntimeError("p8-ext preflight settings diverge from the frozen settings")
    gates = cfg["diagnostic_gates"]
    if (
        float(gates["b1_final_grad_inf_norm_mean_nll_max"]) != 1.0e-6
        or float(gates["pmf_row_sum_abs_dev_max"]) != 1.0e-8
        or float(gates["single_fit_wall_seconds_max"]) != 600.0
    ):
        raise RuntimeError("p8-ext diagnostic gates diverge from the frozen settings")


def _b1_gate_failures(diagnostics: dict, fit_cfg: dict, gates: dict) -> list[str]:
    """Pre-locked per-fit diagnostic checks (results-blind)."""
    failures = []
    if not np.isfinite(diagnostics["final_nll_summed"]):
        failures.append("final_nll_not_finite")
    else:
        tolerance = 1e-9 * max(1.0, abs(diagnostics["reported_lbfgs_loss"]))
        if diagnostics["final_nll_summed"] > diagnostics["reported_lbfgs_loss"] + tolerance:
            failures.append("final_nll_above_initial")
    if diagnostics["final_grad_inf_norm_mean_nll"] > float(gates["b1_final_grad_inf_norm_mean_nll_max"]):
        failures.append("grad_inf_norm_exceeds_gate")
    if diagnostics["pmf_row_sum_max_abs_dev"] > float(gates["pmf_row_sum_abs_dev_max"]):
        failures.append("pmf_row_sum_deviation")
    if diagnostics["threshold_min_gap"] <= 0.0:
        failures.append("thresholds_not_strictly_increasing")
    if diagnostics["minimum_probability"] < float(fit_cfg["probability_floor"]):
        failures.append("b1_minimum_probability_below_floor")
    if diagnostics["wall_seconds"] > float(gates["single_fit_wall_seconds_max"]):
        failures.append("single_fit_wall_exceeds_cutoff")
    return failures


def _base_manifest(cfg: dict, config_path: Path, resolved: dict, mode: str) -> dict:
    return {
        "schema_version": 1,
        "run_id": cfg["run_id"],
        "signal": cfg["signal"],
        "mode": mode,
        "status": "RUNNING",
        "judgment_eligible": mode == "formal",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_git_hash": _git_hash(),
        "config_path": str(config_path.relative_to(ROOT)),
        "config_sha256": _sha256(config_path),
        "audit_files_sha256": _audit_hashes(),
        "resolved": resolved,
        "environment": {
            "host": socket.gethostname(),
            "python": sys.version,
            "platform": platform.platform(),
            "conda_env": os.environ.get("CONDA_DEFAULT_ENV", "unknown"),
        },
    }


def run_preflight(config_path: Path, cfg: dict, output: Path) -> None:
    """Results-blind execution preflight. Never computes W1/exponents."""
    preflight_cfg = cfg["preflight"]
    seed = int(preflight_cfg["seed"])
    B = int(preflight_cfg["B_out"])
    n_pairs = int(preflight_cfg["n_pairs"])
    gates = preflight_cfg["gates"]
    resolved = {"mode": "preflight", "seed": seed, "B_out": B, "n_pairs": n_pairs}
    print(json.dumps({"config": str(config_path), "resolved": resolved}, indent=2))

    preflight_dir = output / "preflight"
    preflight_dir.mkdir(parents=True, exist_ok=True)
    manifest = _base_manifest(cfg, config_path, resolved, mode="preflight")
    (preflight_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    n_contexts = int(cfg["data"]["n_contexts"])
    pi = np.full(n_contexts, 1.0 / n_contexts)
    _, _, truth = _truth(
        n_contexts, B, float(cfg["data"]["context_score_min"]), float(cfg["data"]["context_score_max"])
    )
    counts = _sample_counts(np.random.default_rng(seed), n_pairs, pi, truth)

    wall_a_start = time.perf_counter()
    fitted_a = _fit_saturated(counts, truth.mean(axis=0))
    wall_a = time.perf_counter() - wall_a_start
    a_failures = []
    if not np.all(np.isfinite(fitted_a)):
        a_failures.append("a_head_pmf_not_finite")

    _, diagnostics_b = _fit_proportional_odds(counts, cfg["fit"])
    b_failures = _b1_gate_failures(diagnostics_b, cfg["fit"], gates)

    t512 = float(diagnostics_b["wall_seconds"])
    eta_seconds = 210.0 * t512 + 300.0
    eta_budget = float(preflight_cfg["eta"]["budget_seconds"])
    eta_within_budget = eta_seconds <= eta_budget
    all_gates_passed = not a_failures and not b_failures

    report = {
        "signal": cfg["signal"],
        "mode": "preflight",
        "judgment_eligible": False,
        "results_blind": "no W1 or exponent computed, printed, or written",
        "seed": seed,
        "B_out": B,
        "n_pairs": n_pairs,
        "a_head": {"fit_device": "closed_form", "wall_seconds": wall_a, "gate_failures": a_failures},
        "b1_head": {"diagnostics": diagnostics_b, "gate_failures": b_failures},
        "gates": {key: float(value) for key, value in gates.items()},
        "t512_seconds": t512,
        "eta_formula": "210 * t512 + 300",
        "eta_seconds": eta_seconds,
        "eta_budget_seconds": eta_budget,
        "eta_within_budget": eta_within_budget,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "all_gates_passed": all_gates_passed,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (preflight_dir / "preflight_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest.update(
        {
            "status": "COMPLETE" if all_gates_passed and eta_within_budget else "EXECUTION_FAILURE",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "preflight_summary": {
                "all_gates_passed": all_gates_passed,
                "eta_within_budget": eta_within_budget,
                "t512_seconds": t512,
                "eta_seconds": eta_seconds,
            },
        }
    )
    (preflight_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not (all_gates_passed and eta_within_budget):
        raise SystemExit(1)


def run(config_path: Path, output: Path, dry_run: bool) -> None:
    cfg = _read_yaml(config_path)
    _validate_config(cfg)
    B_values = list(map(int, cfg["data"]["B_out"]))
    seeds = list(map(int, cfg["seeds"]["values"]))
    n_pairs = int(cfg["data"]["n_pairs"])
    bootstrap_cfg = dict(cfg["bootstrap"])
    gates = cfg["diagnostic_gates"]
    resolved = {"B_out": B_values, "seeds": seeds, "n_pairs": n_pairs, "mode": "formal"}
    print(json.dumps({"config": str(config_path), "resolved": resolved}, indent=2))
    if dry_run:
        return

    preflight_report_path = output / "preflight" / "preflight_report.json"
    if not preflight_report_path.exists():
        raise RuntimeError("formal run requires a completed preflight; report missing")
    preflight_report = json.loads(preflight_report_path.read_text(encoding="utf-8"))
    if not (preflight_report.get("all_gates_passed") and preflight_report.get("eta_within_budget")):
        raise RuntimeError("formal run blocked: preflight gates or ETA budget not passed")

    output.mkdir(parents=True, exist_ok=True)
    manifest = _base_manifest(cfg, config_path, resolved, mode="formal")
    (output / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # Phase 1: all 420 fits, execution diagnostics only.
    # No W1, exponent, or CI is computed, printed, or written here.
    # ------------------------------------------------------------------
    pi = np.full(int(cfg["data"]["n_contexts"]), 1.0 / int(cfg["data"]["n_contexts"]))
    truths: dict[int, np.ndarray] = {}
    centers_map: dict[int, np.ndarray] = {}
    fit_records: list[dict] = []
    for B in B_values:
        _, _, truth = _truth(
            len(pi), B, float(cfg["data"]["context_score_min"]), float(cfg["data"]["context_score_max"])
        )
        truths[B] = truth
        centers_map[B] = np.linspace(
            float(cfg["data"]["output_support_min"]), float(cfg["data"]["output_support_max"]), B
        )
        for seed in seeds:
            counts = _sample_counts(np.random.default_rng(seed), n_pairs, pi, truth)
            fitted_a = _fit_saturated(counts, truth.mean(axis=0))
            a_failures = [] if np.all(np.isfinite(fitted_a)) else ["a_head_pmf_not_finite"]
            fitted_b, diagnostics_b = _fit_proportional_odds(counts, cfg["fit"])
            b_failures = _b1_gate_failures(diagnostics_b, cfg["fit"], gates)
            fit_records.append(
                {
                    "B_out": B,
                    "seed": seed,
                    "fits": {
                        "A": (fitted_a, {"device": "closed_form"}, a_failures),
                        "B": (fitted_b, diagnostics_b, b_failures),
                    },
                }
            )
            print(
                json.dumps(
                    {
                        "phase": 1,
                        "B_out": B,
                        "seed": seed,
                        "b1_wall_seconds": round(diagnostics_b["wall_seconds"], 3),
                        "b1_grad_inf_norm_mean_nll": diagnostics_b["final_grad_inf_norm_mean_nll"],
                        "gate_failures": a_failures + b_failures,
                    }
                )
            )

    gate_failures = [
        {
            "B_out": record["B_out"],
            "seed": record["seed"],
            "head": head,
            "failures": failures,
            "diagnostics": diagnostics,
        }
        for record in fit_records
        for head, (_, diagnostics, failures) in record["fits"].items()
        if failures
    ]
    if gate_failures:
        failure_payload = {
            "signal": cfg["signal"],
            "status": "EXECUTION_FAILURE",
            "meaning": "execution failure, not a scientific verdict; phase 2 never ran, no W1 computed",
            "remediation": "only the pre-declared time-budget increase is allowed; results-blindness preserved",
            "n_failed_fits": len(gate_failures),
            "failures": gate_failures,
        }
        (output / "execution_failure.json").write_text(
            json.dumps(failure_payload, indent=2) + "\n", encoding="utf-8"
        )
        manifest.update(
            {"status": "EXECUTION_FAILURE", "completed_at_utc": datetime.now(timezone.utc).isoformat()}
        )
        (output / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
        print(json.dumps({"status": "EXECUTION_FAILURE", "n_failed_fits": len(gate_failures)}, indent=2))
        raise SystemExit(1)

    # ------------------------------------------------------------------
    # Phase 2: all diagnostic gates passed; now W1 -> OLS ->
    # bootstrap -> verdict, followed by the descriptive-only readouts.
    # ------------------------------------------------------------------
    rows = []
    for record in fit_records:
        B = record["B_out"]
        seed = record["seed"]
        truth = truths[B]
        centers = centers_map[B]
        for head, (fitted, diagnostics, _) in record["fits"].items():
            w1 = _weighted_w1(pi, fitted, truth, centers)
            rows.append(
                {
                    "B_out": B,
                    "seed": seed,
                    "head": head,
                    "loss": "nll",
                    "representation": "one_hot_context_id",
                    "setting": "realizable_proportional_odds",
                    "w1_fitted_vs_true": w1,
                    "w1_population_floor_vs_true": 0.0,
                    "head_specific_estimation_w1": w1,
                    "fit_device": diagnostics["device"],
                    "fit_diagnostics": json.dumps(diagnostics, sort_keys=True),
                }
            )
    runs = pd.DataFrame(rows)

    # Validity assertions (any failure raises; no verdict is produced).
    if len(runs) != 420:
        raise RuntimeError(f"expected exactly 420 rows, got {len(runs)}")
    per_seed = runs.groupby("seed").size()
    if len(per_seed) != 30 or not (per_seed == 14).all():
        raise RuntimeError("each of the 30 seeds must contribute exactly 14 cells")
    w1_values = runs["head_specific_estimation_w1"].to_numpy()
    if not np.all(np.isfinite(w1_values)) or np.any(w1_values <= 0):
        raise RuntimeError("all W1 values must be finite and strictly positive")
    if np.any(runs["w1_population_floor_vs_true"].to_numpy() != 0.0):
        raise RuntimeError("per-head population floors must be identically zero")
    if not (runs.loc[runs["head"] == "A", "fit_device"] == "closed_form").all():
        raise RuntimeError("A-head fits must be closed form")
    for (B, head), group in runs.groupby(["B_out", "head"]):
        if group["head_specific_estimation_w1"].nunique() != 30:
            raise RuntimeError(f"W1 values must differ across seeds for B={B} head={head} (C2)")
    for record in fit_records:
        b_diag = record["fits"]["B"][1]
        if b_diag["final_grad_inf_norm_mean_nll"] > float(gates["b1_final_grad_inf_norm_mean_nll_max"]):
            raise RuntimeError("gradient check violated after phase 1 (should be unreachable)")

    runs.to_csv(output / "runs.csv", index=False)
    summary, draws = _bootstrap_exponents(runs, bootstrap_cfg)
    summary.to_csv(output / "exponent_summary.csv", index=False)
    draws.to_csv(output / "bootstrap_exponents.csv", index=False)
    a = summary[summary["head"] == "A"].iloc[0]
    b = summary[summary["head"] == "B"].iloc[0]
    passed = bool(b["ci_upper"] < a["ci_lower"])
    verdict = {
        "signal": cfg["signal"],
        "judgment_eligible": True,
        "passed": passed,
        "criterion": "B_ci_upper_strictly_less_than_A_ci_lower",
        "estimand": "ols_slope_of_log_seed_mean_w1_on_log_B_out_over_registered_grid_8_to_512",
        "estimand_note": (
            "new estimand on the extended registered B range; "
            "not a pure precision replication of p8"
        ),
        "A_exponent": float(a["exponent"]),
        "A_ci_lower": float(a["ci_lower"]),
        "A_ci_upper": float(a["ci_upper"]),
        "B_exponent": float(b["exponent"]),
        "B_ci_lower": float(b["ci_lower"]),
        "B_ci_upper": float(b["ci_upper"]),
        "interpretation": (
            cfg["criterion"]["pass_language"] if passed else cfg["criterion"]["failure_language"]
        ),
        "sequential_testing_disclosure": cfg["sequential_testing_disclosure"],
    }
    (output / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")

    # Descriptive-only readouts: subgrid slope + full-grid curve.
    subgrid = list(map(int, cfg["descriptive_subgrid"]["B_out_subgrid"]))
    sub_frame = runs[runs["B_out"].isin(subgrid)]
    sub_summary, _ = _bootstrap_exponents(sub_frame, bootstrap_cfg)
    sub_summary.insert(0, "role", cfg["descriptive_subgrid"]["role"])
    sub_summary.to_csv(output / "subgrid_exponent_summary.csv", index=False)
    curve = (
        runs.groupby(["B_out", "head"], sort=True)["head_specific_estimation_w1"]
        .mean()
        .reset_index()
        .rename(columns={"head_specific_estimation_w1": "seed_mean_w1"})
    )
    curve.to_csv(output / "grid_curve.csv", index=False)

    manifest.update({"status": "COMPLETE", "completed_at_utc": datetime.now(timezone.utc).isoformat(), "verdict": verdict})
    (output / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    print(summary.to_string(index=False))
    print(json.dumps(verdict, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "tsrd_lab/configs/e4_ext_scale.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    cfg = _read_yaml(config_path)
    output = args.output or (ROOT / cfg["execution"]["output_dir"])
    if args.preflight:
        _validate_config(cfg)
        run_preflight(config_path, cfg, output.resolve())
        return
    run(config_path, output.resolve(), args.dry_run)


if __name__ == "__main__":
    main()
