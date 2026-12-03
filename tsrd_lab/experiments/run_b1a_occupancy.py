#!/usr/bin/env python3
"""B1a: occupancy geometry, distortion exponents, and plug-in Psi curves."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import socket
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tsrd_lab"))

from tsrd.theory import _binomial_expectation  # noqa: E402

DEFAULT_CONFIG = ROOT / "tsrd_lab/configs/b1a_occupancy.yaml"
B1B_N = np.array([2**p for p in range(10, 25, 2)], dtype=np.int64)
B1B_RISK_N = np.array([8000, 32000, 128000], dtype=np.int64)
PSI_N = np.unique(np.concatenate([B1B_N, B1B_RISK_N]))


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def validate_config(cfg: dict) -> None:
    if cfg["status"] != "frozen":
        raise RuntimeError("B1a config is not frozen")
    if int(cfg["execution"]["seeds"]) != 30:
        raise RuntimeError("B1a requires exactly 30 seeds")
    if cfg["grids"]["B_common"] != [8, 12, 16, 24, 32, 48, 64, 96, 128]:
        raise RuntimeError("B1a common B grid drifted")
    if int(cfg["grids"]["n_pairs"]) != 2**20:
        raise RuntimeError("B1a pair count drifted")
    if float(cfg["diagnostics"]["singleton_fraction_threshold"]) != 0.10:
        raise RuntimeError("B1a singleton threshold drifted")
    if float(cfg["diagnostics"]["half_sample_local_slope_drift_threshold"]) != 0.10:
        raise RuntimeError("B1a local-slope drift threshold drifted")


def raw_radius(kind: str, B: int, std: float = 1.0) -> float:
    if kind == "fixed":
        return float(std * stats.norm.ppf(0.9995))
    if kind == "tail_1_over_B":
        return float(std * stats.norm.ppf(1.0 - 1.0 / (2.0 * B)))
    raise ValueError(kind)


def sine_radius(kind: str, B: int) -> float:
    if kind == "fixed":
        q = 0.999
    elif kind == "tail_1_over_B":
        q = 1.0 - 1.0 / B
    else:
        raise ValueError(kind)
    return float(math.sin(0.5 * math.pi * q))


def encode_uniform(x: np.ndarray, B: int, radius: float) -> np.ndarray:
    interior = np.linspace(-radius, radius, B + 1)[1:-1]
    return np.searchsorted(interior, x, side="right").astype(np.int64)


def centers_uniform(B: int, radius: float) -> np.ndarray:
    edges = np.linspace(-radius, radius, B + 1)
    return 0.5 * (edges[:-1] + edges[1:])


def packed_context_counts(encoded: np.ndarray, B: int) -> np.ndarray:
    encoded = np.asarray(encoded, dtype=np.int64)
    packed = encoded[:, 0].copy()
    for column in range(1, encoded.shape[1]):
        packed = packed * B + encoded[:, column]
    return np.unique(packed, return_counts=True)[1].astype(np.int64)


def occupancy_stats(counts: np.ndarray) -> tuple[float, float, int]:
    total = int(counts.sum())
    pi = counts.astype(float) / total
    k_half = float(np.square(np.sqrt(pi).sum()))
    singleton = float(np.mean(counts == 1))
    return k_half, singleton, len(counts)


def exact_plugin_psi_from_counts(counts: np.ndarray, target_n: int) -> float:
    total = int(counts.sum())
    values, multiplicities = np.unique(counts, return_counts=True)
    result = 0.0
    for count, multiplicity in zip(values, multiplicities):
        p = float(count) / total
        expectation = _binomial_expectation(
            int(target_n), p, lambda x: 1.0 / np.sqrt(x + 1.0), 1.0e-12
        )
        result += float(multiplicity) * p * expectation
    return float(result)


def gaussian_bin_masses(B: int, radius: float, std: float = 1.0) -> np.ndarray:
    bounds = np.concatenate(([-np.inf], np.linspace(-radius, radius, B + 1)[1:-1], [np.inf]))
    return np.diff(stats.norm.cdf(bounds / std))


def gaussian_l1_distortion(B: int, radius: float, std: float = 1.0) -> float:
    bounds = np.concatenate(([-np.inf], np.linspace(-radius, radius, B + 1)[1:-1], [np.inf]))
    centers = centers_uniform(B, radius)

    def integral_x(a: float, b: float) -> float:
        pa = 0.0 if np.isneginf(a) else stats.norm.pdf(a / std)
        pb = 0.0 if np.isposinf(b) else stats.norm.pdf(b / std)
        return std * (pa - pb)

    total = 0.0
    for a, b, center in zip(bounds[:-1], bounds[1:], centers):
        split = min(max(center, a), b)
        mass_left = stats.norm.cdf(split / std) - stats.norm.cdf(a / std)
        mass_right = stats.norm.cdf(b / std) - stats.norm.cdf(split / std)
        x_left = integral_x(a, split)
        x_right = integral_x(split, b)
        total += center * mass_left - x_left + x_right - center * mass_right
    return float(total)


def analytic_context_mass_qmc(masses: np.ndarray, k: int) -> np.ndarray:
    """Deterministic outer integration; each binomial expectation is exact/interpolated.

    Exact enumeration is impossible for 512^5 contexts. The context-mass law is
    integrated by a fixed Sobol rule and the exact-binomial function is interpolated
    on a dense log-p grid. Both numerical resolutions are recorded in every row.
    """
    from scipy.stats import qmc

    qmc_power = 17
    sampler = qmc.Sobol(d=k, scramble=False)
    uniforms = sampler.random_base2(qmc_power)
    cdf = np.cumsum(masses)
    indices = np.searchsorted(cdf, uniforms, side="right")
    return np.prod(masses[np.clip(indices, 0, len(masses) - 1)], axis=1)


def exact_expectation_interpolator(target_n: int) -> tuple[np.ndarray, np.ndarray]:
    interpolation_nodes = 640
    log_grid = np.linspace(-48.0, 0.0, interpolation_nodes)
    values = np.array([
        _binomial_expectation(
            int(target_n), float(np.exp(logp)),
            lambda x: 1.0 / np.sqrt(x + 1.0), 1.0e-12,
        )
        for logp in log_grid
    ])
    return log_grid, values


def analytic_psi_qmc(
    products: np.ndarray, target_n: int, interpolator: tuple[np.ndarray, np.ndarray]
) -> tuple[float, dict]:
    log_grid, exact_grid = interpolator
    expectations = np.interp(np.log(products), log_grid, exact_grid)
    return float(np.mean(expectations)), {
        "psi_method": "exact_binomial_logp_interp_sobol_context_mass",
        "psi_qmc_samples": int(len(products)),
        "psi_interpolation_nodes": int(len(log_grid)),
    }


def analytic_rows(cfg: dict) -> tuple[list[dict], list[dict]]:
    rows, psi_rows = [], []
    interpolators = {int(n): exact_expectation_interpolator(int(n)) for n in PSI_N}
    for k in cfg["arms"]["analytic_white_noise"]["k"]:
        for B in cfg["grids"]["B_analytic"]:
            radius = raw_radius("fixed", int(B))
            masses = gaussian_bin_masses(int(B), radius)
            products = analytic_context_mass_qmc(masses, int(k))
            k_half_1 = float(np.square(np.sqrt(masses).sum()))
            rows.append({
                "arm": "white_noise", "process": "white_noise", "k": int(k),
                "phi": np.nan, "seed": -1, "range_mode": "fixed",
                "B": int(B), "n_pairs": 0, "K_half": k_half_1**int(k),
                "K_half_half_sample": k_half_1**int(k),
                "singleton_fraction": 0.0, "n_occupied": int(B)**int(k),
                "distortion_l1_raw": gaussian_l1_distortion(int(B), radius),
                "R_raw": radius, "analytic": True, "status": "ok", "error": "",
            })
            for target_n in PSI_N:
                value, diag = analytic_psi_qmc(
                    products, int(target_n), interpolators[int(target_n)]
                )
                psi_rows.append({
                    "arm": "white_noise", "process": "white_noise", "k": int(k),
                    "phi": np.nan, "seed": -1, "range_mode": "fixed", "B": int(B),
                    "target_n": int(target_n), "Psi_hat": value, **diag,
                    "status": "ok", "error": "",
                })
    return rows, psi_rows


def sine_curve_job(job: tuple[dict, int, int, str]) -> tuple[list[dict], list[dict]]:
    cfg, k, seed, range_mode = job
    started = time.perf_counter()
    n = int(cfg["grids"]["n_pairs"])
    rng = np.random.default_rng(100_000 + 1009 * seed + k)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    omega = float(cfg["arms"]["sine_manifold"]["omega"])
    contexts = np.column_stack([np.sin(theta - lag * omega) for lag in range(k - 1, -1, -1)])
    scalar = contexts[:, -1]
    rows, psi_rows = [], []
    for B in cfg["grids"]["B_common"]:
        radius = sine_radius(range_mode, int(B))
        encoded = np.column_stack([encode_uniform(contexts[:, j], int(B), radius) for j in range(k)])
        counts = packed_context_counts(encoded, int(B))
        counts_half = packed_context_counts(encoded[: n // 2], int(B))
        k_half, singleton, occupied = occupancy_stats(counts)
        k_half_half, _, _ = occupancy_stats(counts_half)
        centers = centers_uniform(int(B), radius)
        distortion = float(np.mean(np.abs(scalar - centers[encode_uniform(scalar, int(B), radius)])))
        elapsed = time.perf_counter() - started
        rows.append({
            "arm": "sine_manifold", "process": f"sine_k{k}", "k": int(k),
            "phi": np.nan, "seed": int(seed), "range_mode": range_mode,
            "B": int(B), "n_pairs": n, "K_half": k_half,
            "K_half_half_sample": k_half_half, "singleton_fraction": singleton,
            "n_occupied": occupied, "distortion_l1_raw": distortion,
            "R_raw": radius, "analytic": False, "status": "ok", "error": "",
            "elapsed_seconds_curve": elapsed,
            "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        })
        for target_n in PSI_N:
            psi_rows.append({
                "arm": "sine_manifold", "process": f"sine_k{k}", "k": int(k),
                "phi": np.nan, "seed": int(seed), "range_mode": range_mode,
                "B": int(B), "target_n": int(target_n),
                "Psi_hat": exact_plugin_psi_from_counts(counts, int(target_n)),
                "psi_method": "exact_binomial_plugin_empirical_pi",
                "psi_qmc_samples": 0, "psi_interpolation_nodes": 0,
                "status": "ok", "error": "",
            })
    return rows, psi_rows


def white_mc_curve_job(job: tuple[dict, int, int]) -> tuple[list[dict], list[dict]]:
    cfg, k, seed = job
    started = time.perf_counter()
    n = int(cfg["grids"]["n_pairs"])
    contexts = np.random.default_rng(50_000 + 1009 * seed + k).normal(size=(n, k))
    rows = []
    for B in cfg["grids"]["B_common"]:
        radius = raw_radius("fixed", int(B))
        encoded = np.column_stack([
            encode_uniform(contexts[:, j], int(B), radius) for j in range(k)
        ])
        counts = packed_context_counts(encoded, int(B))
        counts_half = packed_context_counts(encoded[: n // 2], int(B))
        k_half, singleton, occupied = occupancy_stats(counts)
        k_half_half, _, _ = occupancy_stats(counts_half)
        centers = centers_uniform(int(B), radius)
        scalar = contexts[:, -1]
        rows.append({
            "arm": "white_noise_mc_audit", "process": f"white_noise_mc_k{k}",
            "k": int(k), "phi": np.nan, "seed": int(seed), "range_mode": "fixed",
            "B": int(B), "n_pairs": n, "K_half": k_half,
            "K_half_half_sample": k_half_half, "singleton_fraction": singleton,
            "n_occupied": occupied,
            "distortion_l1_raw": float(np.mean(np.abs(
                scalar - centers[encode_uniform(scalar, int(B), radius)]
            ))),
            "R_raw": radius, "analytic": False, "status": "ok", "error": "",
            "elapsed_seconds_curve": time.perf_counter() - started,
            "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        })
    return rows, []


def ar1_sample(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    burn = 1000
    innovations = rng.normal(size=n + burn)
    values = np.empty(n + burn)
    values[0] = innovations[0] / math.sqrt(1.0 - phi * phi)
    for index in range(1, len(values)):
        values[index] = phi * values[index - 1] + innovations[index]
    return values[burn:]


def near_ar_curve_job(job: tuple[dict, float, int, str]) -> tuple[list[dict], list[dict]]:
    cfg, phi, seed, range_mode = job
    started = time.perf_counter()
    n = int(cfg["grids"]["n_pairs"])
    values = ar1_sample(n + 2, phi, np.random.default_rng(200_000 + 1009 * seed + round(phi * 1000)))
    contexts = np.column_stack([values[:-2], values[1:-1]])
    scalar = contexts[:, -1]
    std = 1.0 / math.sqrt(1.0 - phi * phi)
    rows, psi_rows = [], []
    for B in cfg["grids"]["B_common"]:
        radius = raw_radius(range_mode, int(B), std)
        encoded = np.column_stack([encode_uniform(contexts[:, j], int(B), radius) for j in range(2)])
        counts = packed_context_counts(encoded, int(B))
        counts_half = packed_context_counts(encoded[: n // 2], int(B))
        k_half, singleton, occupied = occupancy_stats(counts)
        k_half_half, _, _ = occupancy_stats(counts_half)
        centers = centers_uniform(int(B), radius)
        distortion = float(np.mean(np.abs(scalar - centers[encode_uniform(scalar, int(B), radius)])))
        rows.append({
            "arm": "near_manifold_ar1", "process": f"ar1_phi_{phi:g}", "k": 2,
            "phi": float(phi), "seed": int(seed), "range_mode": range_mode,
            "B": int(B), "n_pairs": n, "K_half": k_half,
            "K_half_half_sample": k_half_half, "singleton_fraction": singleton,
            "n_occupied": occupied, "distortion_l1_raw": distortion,
            "R_raw": radius, "analytic": False, "status": "ok", "error": "",
            "elapsed_seconds_curve": time.perf_counter() - started,
            "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        })
        for target_n in PSI_N:
            psi_rows.append({
                "arm": "near_manifold_ar1", "process": f"ar1_phi_{phi:g}", "k": 2,
                "phi": float(phi), "seed": int(seed), "range_mode": range_mode,
                "B": int(B), "target_n": int(target_n),
                "Psi_hat": exact_plugin_psi_from_counts(counts, int(target_n)),
                "psi_method": "exact_binomial_plugin_empirical_pi",
                "psi_qmc_samples": 0, "psi_interpolation_nodes": 0,
                "status": "ok", "error": "",
            })
    return rows, psi_rows


def add_resolution_labels(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    pieces = []
    keys = ["arm", "process", "k", "seed", "range_mode"]
    for _, group in frame.groupby(keys, dropna=False, sort=False):
        group = group.sort_values("B").copy()
        log_b = np.log(group["B"].to_numpy(float))
        full = np.log(group["K_half"].to_numpy(float))
        half = np.log(group["K_half_half_sample"].to_numpy(float))
        local = np.full(len(group), np.nan)
        local_half = np.full(len(group), np.nan)
        if len(group) > 1:
            local[1:] = np.diff(full) / np.diff(log_b)
            local_half[1:] = np.diff(half) / np.diff(log_b)
        drift = np.abs(local - local_half)
        singleton_bad = group["singleton_fraction"].to_numpy(float) > float(
            cfg["diagnostics"]["singleton_fraction_threshold"]
        )
        drift_bad = np.nan_to_num(drift, nan=0.0) > float(
            cfg["diagnostics"]["half_sample_local_slope_drift_threshold"]
        )
        group["local_slope_from_previous_B"] = local
        group["half_sample_local_slope_from_previous_B"] = local_half
        group["local_slope_drift"] = drift
        group["occupancy_underresolved"] = singleton_bad | drift_bad
        group["underresolved_reason"] = np.select(
            [singleton_bad & drift_bad, singleton_bad, drift_bad],
            ["singleton_and_slope_drift", "singleton", "slope_drift"], default="resolved"
        )
        pieces.append(group)
    return pd.concat(pieces, ignore_index=True)


def phase_audit(cfg: dict) -> pd.DataFrame:
    n = int(cfg["grids"]["phase_quadrature_points"])
    theta = (np.arange(n, dtype=float) + 0.5) * (2.0 * np.pi / n)
    omega = float(cfg["arms"]["sine_manifold"]["omega"])
    sin_theta = np.sin(theta)
    previous = np.sin(theta - omega)
    recovered_cos = (sin_theta * math.cos(omega) - previous) / math.sin(omega)
    recovered = np.mod(np.arctan2(sin_theta, recovered_cos), 2.0 * np.pi)
    circular_error = np.abs(np.angle(np.exp(1j * (recovered - theta))))
    alternate = np.mod(np.pi - theta, 2.0 * np.pi)
    alternate_previous = np.sin(alternate - omega)
    ambiguous = np.isclose(alternate_previous, previous, atol=1.0e-12, rtol=0.0)
    return pd.DataFrame([{
        "quadrature_points": n,
        "max_phase_recovery_error": float(circular_error.max()),
        "double_branch_ambiguity_count": int(ambiguous.sum()),
        "double_branch_ambiguity_rate": float(ambiguous.mean()),
        "passed_zero_ambiguity": bool(ambiguous.sum() == 0),
    }])


def write_manifest(output: Path, cfg_path: Path, cfg: dict, mode: str, timings: list[float], rows: int) -> None:
    timing = np.asarray(timings, dtype=float)
    manifest = {
        "schema_version": 1, "run_id": cfg["run_id"], "status": "COMPLETE",
        "mode": mode, "created_at_utc": utc_now(), "config_path": str(cfg_path),
        "config_sha256": sha256(cfg_path),
        "source_sha256": sha256(Path(__file__)), "rows": int(rows),
        "timing_seconds_curve": {
            "p50": float(np.quantile(timing, 0.5)) if len(timing) else 0.0,
            "p95": float(np.quantile(timing, 0.95)) if len(timing) else 0.0,
        },
        "environment": {
            "host": socket.gethostname(), "platform": platform.platform(),
            "python": sys.version, "executable": sys.executable,
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        },
        "registered_config": cfg,
    }
    (output / "b1a_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    (output / "b1a_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def run(cfg_path: Path, output: Path, workers: int, smoke: bool) -> None:
    cfg = read_yaml(cfg_path)
    validate_config(cfg)
    output.mkdir(parents=True, exist_ok=True)
    seeds = cfg["execution"]["seed_values"][:2] if smoke else cfg["execution"]["seed_values"]
    analytic, analytic_psi = analytic_rows(cfg)
    jobs = []
    for seed in cfg["arms"]["analytic_white_noise"]["monte_carlo_audit_seeds"]:
        for k in cfg["arms"]["analytic_white_noise"]["k"]:
            jobs.append(("white_mc", (cfg, int(k), int(seed))))
    for seed in seeds:
        for k in cfg["arms"]["sine_manifold"]["k"]:
            for range_mode in ["fixed", "tail_1_over_B"]:
                jobs.append(("sine", (cfg, int(k), int(seed), range_mode)))
        for phi in cfg["arms"]["near_manifold_ar1"]["phi"]:
            for range_mode in ["fixed", "tail_1_over_B"]:
                jobs.append(("ar", (cfg, float(phi), int(seed), range_mode)))
    rows, psi_rows, errors, timings = list(analytic), list(analytic_psi), [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                white_mc_curve_job if kind == "white_mc" else
                sine_curve_job if kind == "sine" else near_ar_curve_job,
                payload,
            ): (kind, payload)
            for kind, payload in jobs
        }
        for index, future in enumerate(as_completed(futures), start=1):
            kind, payload = futures[future]
            try:
                curve_rows, curve_psi = future.result()
                rows.extend(curve_rows)
                psi_rows.extend(curve_psi)
                timings.append(float(curve_rows[-1].get("elapsed_seconds_curve", 0.0)))
            except Exception as exc:
                errors.append({"kind": kind, "payload": repr(payload[1:]), "error": repr(exc), "traceback": traceback.format_exc()})
            print(f"[B1a] curves {index}/{len(futures)} errors={len(errors)}", flush=True)
    frame = add_resolution_labels(pd.DataFrame(rows), cfg)
    atomic_csv(frame, output / ("b1a_occupancy_smoke.csv" if smoke else "b1a_occupancy_raw.csv"))
    atomic_csv(pd.DataFrame(psi_rows), output / ("b1a_psi_smoke.csv" if smoke else "b1a_psi_raw.csv"))
    atomic_csv(phase_audit(cfg), output / ("b1a_phase_audit_smoke.csv" if smoke else "b1a_phase_audit.csv"))
    atomic_csv(pd.DataFrame(errors, columns=["kind", "payload", "error", "traceback"]), output / ("b1a_errors_smoke.csv" if smoke else "b1a_errors.csv"))
    write_manifest(output, cfg_path, cfg, "smoke" if smoke else "full", timings, len(frame))
    if errors:
        raise RuntimeError(f"B1a completed with {len(errors)} error curves")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["validate", "smoke", "run"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    cfg_path = args.config.resolve()
    cfg = read_yaml(cfg_path)
    validate_config(cfg)
    if args.command == "validate":
        print(json.dumps({"valid": True, "config_sha256": sha256(cfg_path)}, indent=2))
        return
    output = (args.output or Path(cfg["execution"]["output_root"])).resolve()
    run(cfg_path, output, int(args.workers or cfg["execution"]["workers"]), args.command == "smoke")


if __name__ == "__main__":
    main()
