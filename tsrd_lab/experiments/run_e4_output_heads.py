#!/usr/bin/env python3
"""Minimal p8 judgment experiment (E-4).

The representation is the exact one-hot context ID.  The realizable truth is a
proportional-odds family, so both the saturated categorical head and the
proportional-odds head have a per-(head, NLL) population W1 floor of zero.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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

ROOT = Path(__file__).resolve().parents[2]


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
    if cfg["status"] != "preregistered_frozen_before_results":
        raise RuntimeError("E-4 config is not frozen")
    if cfg["judgment_scope"] != {
        "setting": "realizable_proportional_odds",
        "representation": "one_hot_context_id",
        "heads": {"A": "saturated_categorical_softmax", "B": "proportional_odds_shared_thresholds"},
        "loss": "nll",
        "floor_definition": "per_head_loss_population_optimum",
        "class_c_role": "descriptive_only_not_in_this_minimal_run",
    }:
        raise RuntimeError("E-4 judgment scope diverges from p8")
    if len(cfg["seeds"]["values"]) != 5 or cfg["seeds"]["judgment_count"] != 5:
        raise RuntimeError("p8 judgment requires exactly five preregistered seeds")
    if cfg["criterion"]["pass_rule"] != "B_ci_upper_strictly_less_than_A_ci_lower":
        raise RuntimeError("E-4 pass rule diverges from p8")


def run(config_path: Path, output: Path, smoke: bool, dry_run: bool) -> None:
    cfg = _read_yaml(config_path)
    _validate_config(cfg)
    B_values = list(map(int, cfg["data"]["B_out"]))
    seeds = list(map(int, cfg["seeds"]["values"]))
    n_pairs = int(cfg["data"]["n_pairs"])
    bootstrap_cfg = dict(cfg["bootstrap"])
    if smoke:
        B_values = B_values[:2]
        seeds = seeds[:2]
        n_pairs = min(n_pairs, 512)
        bootstrap_cfg["replicates"] = 50
    resolved = {"B_out": B_values, "seeds": seeds, "n_pairs": n_pairs, "smoke": smoke}
    print(json.dumps({"config": str(config_path), "resolved": resolved}, indent=2))
    if dry_run:
        return

    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "run_id": cfg["run_id"],
        "signal": cfg["signal"],
        "status": "RUNNING",
        "judgment_eligible": not smoke,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_git_hash": _git_hash(),
        "config_path": str(config_path.relative_to(ROOT)),
        "config_sha256": _sha256(config_path),
        "resolved": resolved,
        "environment": {"host": socket.gethostname(), "python": sys.version, "platform": platform.platform()},
    }
    (output / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    rows = []
    pi = np.full(int(cfg["data"]["n_contexts"]), 1.0 / int(cfg["data"]["n_contexts"]))
    for B in B_values:
        _, _, truth = _truth(
            len(pi), B, float(cfg["data"]["context_score_min"]), float(cfg["data"]["context_score_max"])
        )
        centers = np.linspace(float(cfg["data"]["output_support_min"]), float(cfg["data"]["output_support_max"]), B)
        for seed in seeds:
            counts = _sample_counts(np.random.default_rng(seed), n_pairs, pi, truth)
            fits = {"A": (_fit_saturated(counts, truth.mean(axis=0)), {"device": "closed_form"})}
            fits["B"] = _fit_proportional_odds(counts, cfg["fit"])
            for head, (fitted, diagnostics) in fits.items():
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
    runs.to_csv(output / "runs.csv", index=False)
    summary, draws = _bootstrap_exponents(runs, bootstrap_cfg)
    summary.to_csv(output / "exponent_summary.csv", index=False)
    draws.to_csv(output / "bootstrap_exponents.csv", index=False)
    a = summary[summary["head"] == "A"].iloc[0]
    b = summary[summary["head"] == "B"].iloc[0]
    passed = bool(b["ci_upper"] < a["ci_lower"])
    verdict = {
        "signal": cfg["signal"],
        "judgment_eligible": not smoke,
        "passed": passed if not smoke else None,
        "criterion": "B_ci_upper_strictly_less_than_A_ci_lower",
        "A_ci_lower": float(a["ci_lower"]),
        "B_ci_upper": float(b["ci_upper"]),
        "interpretation": (
            "smoke_only_no_scientific_interpretation"
            if smoke
            else (
                "low-dimensional-head mechanism confirmed"
                if passed
                else cfg["criterion"]["failure_language"]
            )
        ),
    }
    (output / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    manifest.update({"status": "COMPLETE", "completed_at_utc": datetime.now(timezone.utc).isoformat(), "verdict": verdict})
    (output / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    print(summary.to_string(index=False))
    print(json.dumps(verdict, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "tsrd_lab/configs/e4_output_heads.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    cfg = _read_yaml(config_path)
    output = args.output or (ROOT / cfg["execution"]["output_dir"])
    run(config_path, output.resolve(), args.smoke, args.dry_run)


if __name__ == "__main__":
    main()
