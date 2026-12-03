#!/usr/bin/env python3
"""E-4 Class-C and misspecification supplement."""
from __future__ import annotations

import argparse
import hashlib
import inspect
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
import scipy
from scipy import interpolate, linalg, stats
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "tsrd_lab/configs/e4_supplement.yaml"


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


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_yaml(path: Path, value: dict) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def validate_config(cfg_path: Path, cfg: dict) -> None:
    if cfg_path.name != "e4_supplement.yaml":
        raise RuntimeError("unexpected E-4 supplement config filename")
    if cfg["status"] != "preregistered_frozen_before_any_e4_supplement_result":
        raise RuntimeError("E-4 supplement protocol is not frozen")
    if cfg["classification"] != "DESCRIPTIVE_SUPPLEMENT_ONLY":
        raise RuntimeError("E-4 supplement must remain descriptive")
    if not cfg["cannot_reverse_minimal_P8_verdict"]:
        raise RuntimeError("E-4 supplement cannot reverse the minimal P8 verdict")
    disclosure = cfg["legacy_disclosure"]
    if not disclosure["minimal_A_B_results_observed"] or disclosure["minimal_result"] != "NOT_CONFIRMED":
        raise RuntimeError("minimal E-4 result disclosure drifted")
    if disclosure["class_c_or_misspecification_results_observed_before_freeze"]:
        raise RuntimeError("E-4 supplement protocol claims prior supplement results")
    common = cfg["common"]
    if common["representation"] != "one_hot_context_id" or not common["train_only_head"]:
        raise RuntimeError("E-4 supplement must isolate head estimation")
    if list(map(int, common["B_out"])) != [8, 16, 32, 64, 128]:
        raise RuntimeError("E-4 supplement B_out grid drifted")
    if list(map(int, common["seeds"])) != [4201, 4202, 4203]:
        raise RuntimeError("E-4 descriptive seed set drifted")
    if common["losses"] != ["nll", "discrete_crps"]:
        raise RuntimeError("E-4 legal losses drifted")
    class_c = cfg["class_c_realizable"]
    if class_c["basis_families"] != ["fourier", "cubic_bspline"] or int(class_c["coefficient_rank"]) != 4:
        raise RuntimeError("E-4 Class-C basis protocol drifted")
    processes = cfg["misspecification"]["processes"]
    if [process["name"] for process in processes] != ["AR1", "AR2"]:
        raise RuntimeError("E-4 misspecification process grid drifted")
    if cfg["parameter_regimes"]["executed"] != ["native"] or cfg["parameter_regimes"]["strong_claim_allowed"]:
        raise RuntimeError("E-4 supplement may not acquire a strong matched-regime claim")


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=-1, keepdims=True)


def basis_matrix(family: str, B: int, rank: int) -> np.ndarray:
    x = np.linspace(-1.0, 1.0, B)
    if family == "fourier":
        raw = []
        for harmonic in range(1, rank // 2 + 1):
            raw.extend([np.sin(np.pi * harmonic * x), np.cos(np.pi * harmonic * x)])
        design = np.column_stack(raw[:rank])
    elif family == "cubic_bspline":
        degree = 3
        n_raw = rank + 1
        n_internal = n_raw - degree - 1
        internal = np.linspace(-1.0, 1.0, n_internal + 2)[1:-1]
        knots = np.concatenate((np.repeat(-1.0, degree + 1), internal, np.repeat(1.0, degree + 1)))
        design = interpolate.BSpline.design_matrix(x, knots, degree, extrapolate=False).toarray()
        design -= design.mean(axis=0, keepdims=True)
    else:
        raise RuntimeError(f"unknown fixed basis family: {family}")
    design -= design.mean(axis=0, keepdims=True)
    u, singular, _ = np.linalg.svd(design, full_matrices=False)
    if np.sum(singular > 1.0e-10) < rank:
        raise RuntimeError(f"basis {family}/B{B} lacks frozen rank {rank}")
    return (u[:, :rank] * np.sqrt(B)).T


def class_c_truth(n_contexts: int, B: int, family: str, rank: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    basis = basis_matrix(family, B, rank)
    context = np.linspace(-1.0, 1.0, n_contexts)
    coefficients = np.empty((n_contexts, rank), dtype=float)
    for index in range(rank):
        coefficients[:, index] = (
            0.7 / np.sqrt(index + 1.0)
            * np.sin((index + 1.0) * np.pi * (context + 1.0) / 2.0 + 0.31 * index)
        )
    truth = stable_softmax(coefficients @ basis)
    return np.full(n_contexts, 1.0 / n_contexts), truth, np.linspace(-1.0, 1.0, B)


def finite_token_grid(B: int, radius: float) -> tuple[np.ndarray, np.ndarray]:
    boundaries = np.linspace(-radius, radius, B - 1)
    edges = np.concatenate(([-np.inf], boundaries, [np.inf]))
    centers = np.concatenate(([-radius], 0.5 * (boundaries[:-1] + boundaries[1:]), [radius]))
    if len(edges) != B + 1 or len(centers) != B:
        raise RuntimeError("token grid cardinality drifted")
    return edges, centers


def gaussian_rectangle(lower: np.ndarray, upper: np.ndarray, covariance: np.ndarray, cfg: dict, rng: np.random.Generator) -> float:
    kwargs = {
        "mean": np.zeros(len(upper)),
        "cov": covariance,
        "lower_limit": lower,
        "maxpts": int(cfg.get("oracle_cdf_maxpts", 100000)),
        "abseps": float(cfg.get("oracle_cdf_abseps", 1.0e-8)),
        "releps": float(cfg.get("oracle_cdf_releps", 1.0e-8)),
    }
    if "rng" in inspect.signature(stats.multivariate_normal.cdf).parameters:
        value = stats.multivariate_normal.cdf(upper, rng=rng, **kwargs)
    else:
        # SciPy 1.15 and earlier draw from NumPy's global RNG inside mvndst.
        state = np.random.get_state()
        try:
            np.random.seed(int(rng.integers(0, 2**32 - 1)))
            value = stats.multivariate_normal.cdf(upper, **kwargs)
        finally:
            np.random.set_state(state)
    return float(np.clip(value, 0.0, 1.0))


def ar1_truth(spec: dict, B_out: int, output_support_std: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    phi = float(spec["phi"][0])
    sigma = float(spec["sigma"])
    stationary_std = sigma / np.sqrt(1.0 - phi * phi)
    in_edges, _ = finite_token_grid(int(spec["B_in"]), output_support_std * stationary_std)
    out_edges, centers = finite_token_grid(B_out, output_support_std * stationary_std)
    pi = np.diff(stats.norm.cdf(in_edges, scale=stationary_std))
    covariance = stationary_std ** 2 * np.array([[1.0, phi], [phi, 1.0]])
    joint = np.empty((len(pi), B_out), dtype=float)
    rng = np.random.default_rng(71401 + B_out)
    for context in range(len(pi)):
        for output in range(B_out):
            joint[context, output] = gaussian_rectangle(
                np.array([in_edges[context], out_edges[output]]),
                np.array([in_edges[context + 1], out_edges[output + 1]]),
                covariance,
                spec,
                rng,
            )
    raw_error = float(np.max(np.abs(joint.sum(axis=1) - pi)))
    transition = np.divide(joint, pi[:, None], out=np.zeros_like(joint), where=pi[:, None] > 0)
    transition = np.clip(transition, 0.0, None)
    transition /= transition.sum(axis=1, keepdims=True)
    return pi / pi.sum(), transition, centers, {"raw_max_joint_row_error": raw_error}


def ar2_truth(spec: dict, B_out: int, output_support_std: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    phi = np.asarray(spec["phi"], dtype=float)
    sigma = float(spec["sigma"])
    companion = np.array([[phi[0], phi[1]], [1.0, 0.0]])
    noise = np.array([[sigma * sigma, 0.0], [0.0, 0.0]])
    state_cov = linalg.solve_discrete_lyapunov(companion, noise)
    stationary_std = float(np.sqrt(state_cov[0, 0]))
    in_edges, _ = finite_token_grid(int(spec["B_in"]), output_support_std * stationary_std)
    out_edges, centers = finite_token_grid(B_out, output_support_std * stationary_std)
    # Base vector is [X_t, X_{t-1}, epsilon_{t+1}].
    base_cov = linalg.block_diag(state_cov, sigma * sigma)
    transform = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [phi[0], phi[1], 1.0]])
    joint_cov = transform @ base_cov @ transform.T
    context_cov = joint_cov[:2, :2]
    B_in = int(spec["B_in"])
    pi_matrix = np.empty((B_in, B_in), dtype=float)
    rng = np.random.default_rng(71402 + B_out)
    for left in range(B_in):
        for right in range(B_in):
            pi_matrix[left, right] = gaussian_rectangle(
                np.array([in_edges[left], in_edges[right]]),
                np.array([in_edges[left + 1], in_edges[right + 1]]),
                context_cov,
                spec,
                rng,
            )
    pi = pi_matrix.reshape(-1)
    joint = np.empty((B_in * B_in, B_out), dtype=float)
    for left in range(B_in):
        for right in range(B_in):
            context = left * B_in + right
            for output in range(B_out):
                joint[context, output] = gaussian_rectangle(
                    np.array([in_edges[left], in_edges[right], out_edges[output]]),
                    np.array([in_edges[left + 1], in_edges[right + 1], out_edges[output + 1]]),
                    joint_cov,
                    spec,
                    rng,
                )
    raw_error = float(np.max(np.abs(joint.sum(axis=1) - pi)))
    transition = np.divide(joint, pi[:, None], out=np.zeros_like(joint), where=pi[:, None] > 0)
    transition = np.clip(transition, 0.0, None)
    transition /= transition.sum(axis=1, keepdims=True)
    return pi / pi.sum(), transition, centers, {"raw_max_joint_row_error": raw_error}


def sample_counts(rng: np.random.Generator, n: int, pi: np.ndarray, truth: np.ndarray) -> np.ndarray:
    context_counts = rng.multinomial(n, pi)
    counts = np.zeros_like(truth, dtype=np.int64)
    for context, count in enumerate(context_counts):
        counts[context] = rng.multinomial(int(count), truth[context])
    return counts


def weighted_w1(pi: np.ndarray, fitted: np.ndarray, truth: np.ndarray, centers: np.ndarray) -> float:
    spacing = np.diff(centers)
    rows = np.sum(np.abs(np.cumsum(fitted - truth, axis=1)[:, :-1]) * spacing[None, :], axis=1)
    return float(np.dot(pi, rows))


def parameter_count(head: str, n_contexts: int, B: int, rank: int) -> int:
    if head == "A":
        return n_contexts * (B - 1)
    if head == "B1":
        return (B - 1) + (n_contexts - 1)
    if head.startswith("C_"):
        return n_contexts * rank
    raise RuntimeError(f"unknown head: {head}")


def saturated_fit(target: np.ndarray, weights: np.ndarray) -> np.ndarray:
    fallback = np.average(target, axis=0, weights=np.maximum(weights, 1.0e-15))
    fitted = target.copy()
    fitted[weights <= 0] = fallback
    return fitted / fitted.sum(axis=1, keepdims=True)


def structured_fit(
    head: str,
    loss: str,
    target: np.ndarray,
    weights: np.ndarray,
    centers: np.ndarray,
    rank: int,
    fit_cfg: dict,
    restarts: int,
    seeds: list[int],
) -> tuple[np.ndarray, dict]:
    import torch

    torch.set_default_dtype(torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q = torch.as_tensor(target, dtype=torch.float64, device=device)
    w = torch.as_tensor(weights / weights.sum(), dtype=torch.float64, device=device)
    center_t = torch.as_tensor(centers, dtype=torch.float64, device=device)
    distance = torch.abs(center_t[:, None] - center_t[None, :])
    M, B = target.shape
    probability_floor = 1.0e-12
    best = None
    best_diagnostics = None
    basis = None
    if head.startswith("C_"):
        family = "fourier" if head == "C_fourier" else "cubic_bspline"
        basis = torch.as_tensor(basis_matrix(family, B, rank), dtype=torch.float64, device=device)

    for restart in range(restarts):
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seeds[restart]))
        if head == "B1":
            marginal = np.average(target, axis=0, weights=weights)
            cdf = np.clip(np.cumsum(marginal)[:-1], 1.0e-6, 1.0 - 1.0e-6)
            threshold_init = np.log(cdf / (1.0 - cdf))
            first = torch.nn.Parameter(torch.tensor(threshold_init[0], device=device))
            increments = np.maximum(np.diff(threshold_init), 1.0e-3)
            raw_increment = torch.nn.Parameter(torch.tensor(np.log(np.expm1(increments)), device=device))
            raw_score = torch.nn.Parameter(0.01 * torch.randn(M, generator=generator, device=device))
            parameters = [first, raw_increment, raw_score]

            def current_pmf():
                increments_t = torch.nn.functional.softplus(raw_increment) + 1.0e-8
                thresholds = torch.cat([first[None], first + torch.cumsum(increments_t, dim=0)])
                scores = raw_score - torch.sum(w * raw_score)
                cdf_t = torch.sigmoid(thresholds[None, :] - scores[:, None])
                padded = torch.cat(
                    [torch.zeros((M, 1), device=device), cdf_t, torch.ones((M, 1), device=device)], dim=1
                )
                return torch.diff(padded, dim=1)

        elif head.startswith("C_"):
            coefficients = torch.nn.Parameter(0.01 * torch.randn((M, rank), generator=generator, device=device))
            parameters = [coefficients]

            def current_pmf():
                return torch.softmax(coefficients @ basis, dim=1)

        else:
            raise RuntimeError(f"unsupported structured head: {head}")

        optimizer = torch.optim.LBFGS(
            parameters,
            max_iter=int(fit_cfg["max_iter"]),
            history_size=int(fit_cfg["history_size"]),
            tolerance_grad=float(fit_cfg["tolerance_grad"]),
            tolerance_change=float(fit_cfg["tolerance_change"]),
            line_search_fn=str(fit_cfg["line_search"]),
        )
        evaluations = 0

        def objective(pmf):
            if loss == "nll":
                per_context = -torch.sum(q * torch.log(torch.clamp(pmf, min=probability_floor)), dim=1)
            elif loss == "discrete_crps":
                term1 = torch.sum(pmf * (q @ distance.T), dim=1)
                term2 = 0.5 * torch.einsum("mb,bc,mc->m", pmf, distance, pmf)
                per_context = term1 - term2
            else:
                raise RuntimeError(f"unsupported loss: {loss}")
            return torch.sum(w * per_context)

        def closure():
            nonlocal evaluations
            optimizer.zero_grad()
            value = objective(current_pmf())
            value.backward()
            evaluations += 1
            return value

        optimizer.step(closure)
        with torch.no_grad():
            pmf = current_pmf()
            value = float(objective(pmf).cpu())
            fitted = pmf.cpu().numpy()
        if best is None or value < best[0]:
            best = (value, fitted)
            best_diagnostics = {
                "device": str(device), "restart": restart,
                "objective": value, "closure_evaluations": evaluations,
                "minimum_probability": float(fitted.min()),
            }
    return best[1] / best[1].sum(axis=1, keepdims=True), best_diagnostics


def fit_head(
    head: str,
    loss: str,
    target: np.ndarray,
    weights: np.ndarray,
    centers: np.ndarray,
    cfg: dict,
    population: bool,
) -> tuple[np.ndarray, dict]:
    if head == "A":
        return saturated_fit(target, weights), {"device": "closed_form", "objective": "proper_loss_empirical_distribution"}
    floor = cfg["misspecification"]["floor"]
    if population:
        restarts = int(floor["optimizer_restarts"])
        seeds = list(map(int, floor["optimizer_seeds"]))
    else:
        restarts = int(cfg["fit"]["sample_fit_restarts"])
        seeds = [8701]
    return structured_fit(
        head, loss, target, weights, centers,
        int(cfg["class_c_realizable"]["coefficient_rank"]), cfg["fit"], restarts, seeds,
    )


def counts_target(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    totals = counts.sum(axis=1).astype(float)
    marginal = counts.sum(axis=0).astype(float) + 0.5
    marginal /= marginal.sum()
    target = np.divide(
        counts, totals[:, None], out=np.tile(marginal, (len(totals), 1)), where=totals[:, None] > 0
    )
    return target, totals / totals.sum()


def calibration_diagnostics(counts: np.ndarray, fitted: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    pits = []
    covered = 0
    total = int(counts.sum())
    for context in range(len(counts)):
        cumulative = np.cumsum(fitted[context])
        lower_index = int(np.searchsorted(cumulative, 0.05, side="left"))
        upper_index = int(np.searchsorted(cumulative, 0.95, side="left"))
        for output, count in enumerate(counts[context]):
            if count <= 0:
                continue
            left = cumulative[output - 1] if output else 0.0
            pits.extend(left + rng.random(int(count)) * fitted[context, output])
            if lower_index <= output <= upper_index:
                covered += int(count)
    statistic, pvalue = stats.kstest(np.asarray(pits), "uniform")
    return {
        "randomized_PIT_KS": float(statistic),
        "randomized_PIT_KS_pvalue": float(pvalue),
        "central_90_interval_coverage": covered / total,
    }


def setting_specs(cfg: dict, smoke: bool) -> list[dict]:
    B_values = list(map(int, cfg["common"]["B_out"]))
    if smoke:
        B_values = B_values[:2]
    settings = []
    class_c = cfg["class_c_realizable"]
    for family in class_c["basis_families"]:
        for B in B_values:
            pi, truth, centers = class_c_truth(
                int(class_c["n_contexts"]), B, family, int(class_c["coefficient_rank"])
            )
            settings.append(
                {
                    "setting": f"class_c_realizable_{family}", "truth_family": family,
                    "B": B, "pi": pi, "truth": truth, "centers": centers,
                    "heads": [f"C_{'fourier' if family == 'fourier' else 'bspline'}"],
                    "oracle_diagnostics": {"floor_is_exactly_zero": True},
                }
            )
    for process in cfg["misspecification"]["processes"]:
        for B in B_values:
            if process["name"] == "AR1":
                pi, truth, centers, diagnostics = ar1_truth(
                    process, B, float(cfg["common"]["output_support_std"])
                )
            else:
                pi, truth, centers, diagnostics = ar2_truth(
                    process, B, float(cfg["common"]["output_support_std"])
                )
            settings.append(
                {
                    "setting": f"misspecified_{process['name']}", "truth_family": process["name"],
                    "B": B, "pi": pi, "truth": truth, "centers": centers,
                    "heads": list(cfg["misspecification"]["heads"]),
                    "oracle_diagnostics": diagnostics,
                }
            )
    return settings


def preregister(cfg_path: Path, cfg: dict, output: Path) -> None:
    validate_config(cfg_path, cfg)
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("*.csv")) or (output / "manifest.yaml").exists():
        raise RuntimeError("cannot preregister E-4 supplement after results or a prior manifest exist")
    manifest = {
        "schema_version": 1,
        "run_id": cfg["run_id"],
        "experiment": cfg["experiment"],
        "status": "PREREGISTERED_BEFORE_E4_SUPPLEMENT_RESULTS",
        "classification": cfg["classification"],
        "judgment_eligible": False,
        "registered_at_utc": utc_now(),
        "source_git_hash": git_hash(),
        "config_path": str(cfg_path.relative_to(ROOT)),
        "config_sha256": sha256(cfg_path),
        "runner_sha256": sha256(Path(__file__)),
        "resolved": {
            "B_out": list(map(int, cfg["common"]["B_out"])),
            "seeds": list(map(int, cfg["common"]["seeds"])),
            "losses": cfg["common"]["losses"],
            "class_c_basis_families": cfg["class_c_realizable"]["basis_families"],
            "misspecified_processes": [item["name"] for item in cfg["misspecification"]["processes"]],
        },
        "environment": {
            "host": socket.gethostname(), "platform": platform.platform(),
            "python": sys.version, "executable": sys.executable,
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        },
        "registered_config": cfg,
    }
    write_yaml(output / "manifest.yaml", manifest)
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"output": str(output), "status": manifest["status"]}, indent=2))


def verify_registration(cfg_path: Path, output: Path) -> dict:
    path = output / "manifest.json"
    if not path.exists():
        raise RuntimeError("run preregister before E-4 supplement")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["config_sha256"] != sha256(cfg_path):
        raise RuntimeError("E-4 supplement config hash drifted")
    if manifest["runner_sha256"] != sha256(Path(__file__)):
        raise RuntimeError("E-4 supplement runner hash drifted")
    if manifest["source_git_hash"] != git_hash():
        raise RuntimeError("E-4 supplement source hash drifted")
    return manifest


def bootstrap_exponents(runs: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["setting", "head", "loss"]
    records = []
    summaries = []
    bootstrap = cfg["bootstrap"]
    rng = np.random.default_rng(int(bootstrap["seed"]))
    for key, frame in runs.groupby(keys, sort=False):
        seed_values = np.array(sorted(frame["seed"].unique()), dtype=int)

        def exponent(selected: pd.DataFrame) -> float | None:
            means = selected.groupby("B", sort=True)["head_specific_estimation_W1"].mean()
            if len(means) < 2 or np.any(means.to_numpy() <= 0):
                return None
            return float(np.polyfit(np.log(means.index.to_numpy(dtype=float)), np.log(means.to_numpy()), 1)[0])

        point = exponent(frame)
        draws = []
        if point is not None:
            for replicate in range(int(bootstrap["replicates"])):
                sampled = rng.choice(seed_values, size=len(seed_values), replace=True)
                pieces = []
                for bootstrap_seed, original_seed in enumerate(sampled):
                    piece = frame[frame["seed"] == original_seed].copy()
                    piece["seed"] = bootstrap_seed
                    pieces.append(piece)
                value = exponent(pd.concat(pieces, ignore_index=True))
                if value is not None:
                    draws.append(value)
                    records.append({**dict(zip(keys, key)), "replicate": replicate, "exponent": value})
        alpha = 1.0 - float(bootstrap["confidence"])
        summaries.append(
            {
                **dict(zip(keys, key)), "exponent": point,
                "ci_lower": float(np.quantile(draws, alpha / 2.0)) if draws else None,
                "ci_upper": float(np.quantile(draws, 1.0 - alpha / 2.0)) if draws else None,
                "status": "estimated" if draws else "not_estimated_nonpositive_mean_error",
            }
        )
    return pd.DataFrame(summaries), pd.DataFrame(records)


def run(cfg_path: Path, cfg: dict, output: Path, smoke: bool) -> dict:
    manifest = verify_registration(cfg_path, output)
    if (output / "completion.json").exists():
        raise RuntimeError("E-4 supplement is already complete")
    seeds = list(map(int, cfg["common"]["seeds"]))
    n_pairs = int(cfg["common"]["n_pairs"])
    if smoke:
        seeds = seeds[:1]
        n_pairs = min(n_pairs, 512)
    rows = []
    floors = []
    for setting in setting_specs(cfg, smoke):
        pi = setting["pi"]
        truth = setting["truth"]
        centers = setting["centers"]
        B = int(setting["B"])
        for head in setting["heads"]:
            for loss in cfg["common"]["losses"]:
                if setting["setting"].startswith("class_c_realizable"):
                    floor_pmf = truth
                    floor_diag = {"objective": "realizable_exact", "device": "closed_form"}
                else:
                    floor_pmf, floor_diag = fit_head(
                        head, loss, truth, pi, centers, cfg, population=True
                    )
                floor_w1 = weighted_w1(pi, floor_pmf, truth, centers)
                floors.append(
                    {
                        "setting": setting["setting"], "truth_family": setting["truth_family"],
                        "B": B, "head": head, "loss": loss,
                        "population_floor_W1": floor_w1,
                        "fit_diagnostics": json.dumps(floor_diag, sort_keys=True),
                        "oracle_diagnostics": json.dumps(setting["oracle_diagnostics"], sort_keys=True),
                    }
                )
                for seed in seeds:
                    counts = sample_counts(np.random.default_rng(seed), n_pairs, pi, truth)
                    empirical, weights = counts_target(counts)
                    fitted, fit_diag = fit_head(
                        head, loss, empirical, weights, centers, cfg, population=False
                    )
                    fitted_w1 = weighted_w1(pi, fitted, truth, centers)
                    calibration = calibration_diagnostics(counts, fitted, seed + B)
                    rows.append(
                        {
                            "setting": setting["setting"], "truth_family": setting["truth_family"],
                            "B": B, "seed": seed, "head": head, "loss": loss,
                            "n_contexts": len(pi), "n_pairs": n_pairs,
                            "parameter_regime": "native",
                            "trainable_parameter_count": parameter_count(
                                head, len(pi), B, int(cfg["class_c_realizable"]["coefficient_rank"])
                            ),
                            "fitted_W1": fitted_w1,
                            "population_floor_W1": floor_w1,
                            "head_specific_estimation_W1": fitted_w1 - floor_w1,
                            **calibration,
                            "fit_diagnostics": json.dumps(fit_diag, sort_keys=True),
                        }
                    )
    runs = pd.DataFrame(rows)
    floor_frame = pd.DataFrame(floors).drop_duplicates(["setting", "B", "head", "loss"])
    runs.to_csv(output / ("smoke_runs.csv" if smoke else "runs.csv"), index=False)
    floor_frame.to_csv(output / ("smoke_population_floors.csv" if smoke else "population_floors.csv"), index=False)
    if smoke:
        result = {
            "status": "SMOKE_COMPLETE", "judgment_eligible": False,
            "rows": len(runs), "finite_rows": int(np.isfinite(runs["fitted_W1"]).sum()),
        }
        write_json(output / "smoke_result.json", result)
        return result
    summary, draws = bootstrap_exponents(runs, cfg)
    summary.to_csv(output / "exponent_summary.csv", index=False)
    draws.to_csv(output / "bootstrap_exponents.csv", index=False)
    parameter_table = (
        runs[["setting", "B", "head", "trainable_parameter_count"]]
        .drop_duplicates()
        .sort_values(["setting", "head", "B"])
    )
    parameter_table.to_csv(output / "parameter_counts.csv", index=False)
    result = {
        "status": "COMPLETED_DESCRIPTIVE",
        "judgment_eligible": False,
        "cannot_reverse_minimal_P8_verdict": True,
        "rows": len(runs),
        "population_floor_rows": len(floor_frame),
        "error_rows": int((~np.isfinite(runs["fitted_W1"])).sum()),
        "settings": sorted(runs["setting"].unique()),
        "B_out": sorted(map(int, runs["B"].unique())),
        "seeds": sorted(map(int, runs["seed"].unique())),
        "losses": sorted(runs["loss"].unique()),
        "parameter_regimes_executed": cfg["parameter_regimes"]["executed"],
        "strong_claim_allowed": False,
        "created_at_utc": utc_now(),
    }
    write_json(output / "completion.json", result)
    manifest.update({"status": "COMPLETE", "completed_at_utc": utc_now(), "result": result})
    write_yaml(output / "manifest.yaml", manifest)
    write_json(output / "manifest.json", manifest)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["validate", "preregister", "smoke", "run"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg_path = args.config.resolve()
    cfg = read_yaml(cfg_path)
    validate_config(cfg_path, cfg)
    output = (args.output or Path(cfg["execution"]["output_root"])).resolve()
    if args.command == "validate":
        print(json.dumps({"valid": True, "config_sha256": sha256(cfg_path)}, indent=2))
    elif args.command == "preregister":
        preregister(cfg_path, cfg, output)
    elif args.command == "smoke":
        print(json.dumps(run(cfg_path, cfg, output, smoke=True), indent=2))
    elif args.command == "run":
        print(json.dumps(run(cfg_path, cfg, output, smoke=False), indent=2))


if __name__ == "__main__":
    main()
