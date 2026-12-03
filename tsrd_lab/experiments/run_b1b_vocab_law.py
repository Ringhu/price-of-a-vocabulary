#!/usr/bin/env python3
"""B1b: literal-bound minimizers and limited measured-risk illustrations."""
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
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tsrd_lab"))
sys.path.insert(0, str(SCRIPT_DIR))

from tsrd import metrics  # noqa: E402
from tsrd.estimators import CountEstimator  # noqa: E402
from tsrd.processes import build_process  # noqa: E402
from run_b1a_occupancy import (  # noqa: E402
    B1B_N,
    PSI_N,
    centers_uniform,
    encode_uniform,
    exact_plugin_psi_from_counts,
    gaussian_l1_distortion,
    occupancy_stats,
    packed_context_counts,
    raw_radius,
)

DEFAULT_CONFIG = ROOT / "tsrd_lab/configs/b1b_vocab_law.yaml"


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
        raise RuntimeError("B1b config is not frozen")
    if int(cfg["execution"]["seeds"]) != 30:
        raise RuntimeError("B1b requires 30 seeds")
    if list(map(int, cfg["bound_minimizer"]["n"])) != list(map(int, B1B_N)):
        raise RuntimeError("B1b bound n grid drifted")
    rules = cfg["selection_index_rules"]
    if float(rules["point_tie_relative_tolerance"]) != 1.0e-12:
        raise RuntimeError("B1b tie tolerance drifted")
    if float(rules["near_minimizer_relative_factor"]) != 1.01:
        raise RuntimeError("B1b near-minimizer factor drifted")
    if int(rules["minimum_interior_n_points"]) != 4:
        raise RuntimeError("B1b minimum slope points drifted")
    w1 = cfg["measured_risk"]["w1"]
    if float(w1["pad"]) != 8.0 or int(w1["n_grid"]) != 4000:
        raise RuntimeError("B1b W1 integration parameters drifted")


def curve_exponents(frame: pd.DataFrame) -> tuple[float, float]:
    resolved = frame[~frame["occupancy_underresolved"].astype(bool)]
    if len(resolved) < 2:
        resolved = frame
    d = float(np.polyfit(np.log(resolved["B"]), np.log(resolved["K_half"]), 1)[0])
    slope_d = float(np.polyfit(
        np.log(resolved["B"]), np.log(np.clip(resolved["distortion_l1_raw"], 1e-15, None)), 1
    )[0])
    return d, -slope_d


def gaussian_ar_sample(
    phi: np.ndarray, n: int, rng: np.random.Generator, burn: int = 1000
) -> np.ndarray:
    """Experiment-local generator; avoids relying on mutable core sampling code."""
    phi = np.asarray(phi, dtype=float)
    values = np.zeros(int(n) + burn, dtype=float)
    for index in range(len(phi), len(values)):
        values[index] = float(phi @ values[index - len(phi):index][::-1]) + rng.normal()
    return values[burn:]


def ar2_geometry_job(job: tuple[int, int, list[int]]) -> tuple[list[dict], list[dict]]:
    seed, n_pairs, B_grid = job
    started = time.perf_counter()
    proc = build_process({"kind": "gaussian_ar", "phi": [0.4, 0.2]})
    values = gaussian_ar_sample(
        np.array([0.4, 0.2]), n_pairs + 2, np.random.default_rng(310_000 + seed)
    )
    contexts = np.column_stack([values[:-2], values[1:-1]])
    std = float(proc.stat_std)
    rows, psi_rows = [], []
    for B in B_grid:
        radius = raw_radius("fixed", int(B), std)
        encoded = np.column_stack([
            encode_uniform(contexts[:, column], int(B), radius) for column in range(2)
        ])
        counts = packed_context_counts(encoded, int(B))
        counts_half = packed_context_counts(encoded[: n_pairs // 2], int(B))
        k_half, singleton, occupied = occupancy_stats(counts)
        k_half_half, _, _ = occupancy_stats(counts_half)
        rows.append({
            "arm": "b1b_ar2_geometry", "process": "ar2", "k": 2,
            "phi": "0.4,0.2", "seed": int(seed), "range_mode": "fixed",
            "B": int(B), "n_pairs": int(n_pairs), "K_half": k_half,
            "K_half_half_sample": k_half_half, "singleton_fraction": singleton,
            "n_occupied": occupied,
            "distortion_l1_raw": gaussian_l1_distortion(int(B), radius, std),
            "R_raw": radius, "analytic": False, "status": "ok", "error": "",
            "elapsed_seconds_curve": time.perf_counter() - started,
            "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        })
        for target_n in PSI_N:
            psi_rows.append({
                "arm": "b1b_ar2_geometry", "process": "ar2", "k": 2,
                "phi": "0.4,0.2", "seed": int(seed), "range_mode": "fixed",
                "B": int(B), "target_n": int(target_n),
                "Psi_hat": exact_plugin_psi_from_counts(counts, int(target_n)),
                "psi_method": "exact_binomial_plugin_empirical_pi",
                "status": "ok", "error": "",
            })
    return rows, psi_rows


def label_ar2_resolution(frame: pd.DataFrame) -> pd.DataFrame:
    pieces = []
    for _, group in frame.groupby(["process", "seed"], sort=False):
        group = group.sort_values("B").copy()
        logb = np.log(group["B"].to_numpy(float))
        local = np.r_[np.nan, np.diff(np.log(group["K_half"])) / np.diff(logb)]
        half = np.r_[np.nan, np.diff(np.log(group["K_half_half_sample"])) / np.diff(logb)]
        drift = np.abs(local - half)
        singleton_bad = group["singleton_fraction"].to_numpy(float) > 0.10
        drift_bad = np.nan_to_num(drift, nan=0.0) > 0.10
        group["local_slope_from_previous_B"] = local
        group["half_sample_local_slope_from_previous_B"] = half
        group["local_slope_drift"] = drift
        group["occupancy_underresolved"] = singleton_bad | drift_bad
        group["underresolved_reason"] = np.select(
            [singleton_bad & drift_bad, singleton_bad, drift_bad],
            ["singleton_and_slope_drift", "singleton", "slope_drift"], default="resolved"
        )
        pieces.append(group)
    return pd.concat(pieces, ignore_index=True)


def prepare_bound_sources(
    cfg: dict, b1a: pd.DataFrame, b1a_psi: pd.DataFrame,
    ar2: pd.DataFrame, ar2_psi: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected = []
    selected_psi = []
    arm_specs = {
        "white_noise": ("white_noise", [2, 3, 5]),
        "ar1_phi_0.98": ("ar1_phi_0.98", [2]),
        "ar1_phi_0.995": ("ar1_phi_0.995", [2]),
    }
    for process, (source_process, ks) in arm_specs.items():
        for k in ks:
            part = b1a[
                (b1a["process"] == source_process) & (b1a["k"] == k) &
                (b1a["range_mode"] == "fixed")
            ].copy()
            pp = b1a_psi[
                (b1a_psi["process"] == source_process) & (b1a_psi["k"] == k) &
                (b1a_psi["range_mode"] == "fixed")
            ].copy()
            part["bound_process"] = process
            pp["bound_process"] = process
            selected.append(part)
            selected_psi.append(pp)
    ar2 = ar2.copy()
    ar2_psi = ar2_psi.copy()
    ar2["bound_process"] = "ar2"
    ar2_psi["bound_process"] = "ar2"
    selected.append(ar2)
    selected_psi.append(ar2_psi)
    return pd.concat(selected, ignore_index=True), pd.concat(selected_psi, ignore_index=True)


def lambda_tot(process: str) -> float:
    return {
        "white_noise": 0.0, "ar1_phi_0.98": 0.98,
        "ar1_phi_0.995": 0.995, "ar2": 0.6,
    }[process]


def build_bound_raw(cfg: dict, source: pd.DataFrame, psi: pd.DataFrame) -> pd.DataFrame:
    output = []
    keys = ["bound_process", "k", "seed"]
    for key, curve in source.groupby(keys, sort=False):
        process, k, seed = key
        curve = curve.sort_values("B").copy()
        d_hat, s_hat = curve_exponents(curve)
        prediction = 1.0 / (d_hat + 2.0 * s_hat)
        B_grid = curve["B"].to_numpy(int)
        first_B, last_B = int(B_grid[0]), int(B_grid[-1])
        psi_curve = psi[
            (psi["bound_process"] == process) & (psi["k"] == k) & (psi["seed"] == seed)
        ]
        slope_n = set(map(int, cfg["bound_minimizer"]["n"]))
        discrimination_n = set(map(int, cfg["measured_risk"]["n"]["discrimination"]))
        for n in sorted(slope_n | discrimination_n):
            psi_n = psi_curve[psi_curve["target_n"] == n].set_index("B")["Psi_hat"]
            for envelope in cfg["bound_minimizer"]["envelopes"]:
                if envelope == "K_envelope":
                    env = np.sqrt(curve["K_half"].to_numpy(float) / (n + 1.0))
                elif envelope == "naive_dimension":
                    env = np.sqrt(curve["B"].to_numpy(float) ** int(k) / (n + 1.0))
                elif envelope == "exact_binomial_plugin":
                    env = curve["B"].map(psi_n).to_numpy(float)
                    if np.any(~np.isfinite(env)):
                        raise RuntimeError(f"missing Psi values for {key}, n={n}")
                else:
                    raise RuntimeError(f"unknown envelope {envelope}")
                g = (1.0 + 2.0 * lambda_tot(process)) * curve["distortion_l1_raw"].to_numpy(float)
                g += 4.0 * curve["R_raw"].to_numpy(float) * env
                minimum = float(g.min())
                tied = B_grid[g <= (1.0 + 1.0e-12) * minimum]
                selected_B = int(tied.min())
                near = B_grid[g <= 1.01 * minimum]
                boundary = selected_B in {first_B, last_B}
                near_touches = bool(np.any(np.isin(near, [first_B, last_B])))
                marker = "open" if boundary else "half_filled" if near_touches else "filled"
                for row_index, (_, base) in enumerate(curve.iterrows()):
                    output.append({
                        "process": process, "k": int(k), "seed": int(seed), "n": n,
                        "n_role": "bound_slope" if n in slope_n else "risk_discrimination",
                        "envelope": envelope, "B": int(base["B"]),
                        "D_hat": float(base["distortion_l1_raw"]),
                        "K_half": float(base["K_half"]), "R_raw": float(base["R_raw"]),
                        "envelope_value": float(env[row_index]), "g_n": float(g[row_index]),
                        "selected_B": selected_B, "near_min_B": int(near.min()),
                        "near_max_B": int(near.max()), "selected_is_boundary": boundary,
                        "near_minimizer_touches_boundary": near_touches,
                        "plot_marker": marker, "d_hat": d_hat, "s_hat": s_hat,
                        "predicted_slope": prediction,
                        "occupancy_underresolved": bool(base["occupancy_underresolved"]),
                        "status": "ok", "error": "",
                    })
    return pd.DataFrame(output)


def fit_selection_slopes(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, frame in raw.groupby(["process", "k", "seed", "envelope"], sort=False):
        choices = frame[frame["n_role"] == "bound_slope"].drop_duplicates("n").sort_values("n")
        interior = choices[~choices["selected_is_boundary"].astype(bool)]
        enough = len(interior) >= 4
        values = {"selected": "selected_B", "near_min": "near_min_B", "near_max": "near_max_B"}
        slopes = {}
        for label, column in values.items():
            slopes[label] = float(np.polyfit(np.log(interior["n"]), np.log(interior[column]), 1)[0]) if enough else np.nan
        first = choices.iloc[0]
        rows.append({
            "process": key[0], "k": int(key[1]), "seed": int(key[2]), "envelope": key[3],
            "n_interior": int(len(interior)), "insufficient_interior": not enough,
            "selected_slope": slopes["selected"], "near_min_slope": slopes["near_min"],
            "near_max_slope": slopes["near_max"], "d_hat": float(first["d_hat"]),
            "s_hat": float(first["s_hat"]), "predicted_slope": float(first["predicted_slope"]),
        })
    return pd.DataFrame(rows)


def pair_count_predictor(
    context_ids: np.ndarray, target_ids: np.ndarray, B: int, alpha: float = 1.0
) -> tuple[dict[tuple[int, ...], np.ndarray], np.ndarray]:
    marginal = np.bincount(target_ids, minlength=B).astype(float)
    table: dict[tuple[int, ...], np.ndarray] = {}
    for context, target in zip(context_ids, target_ids):
        key = tuple(map(int, context))
        if key not in table:
            table[key] = np.zeros(B, dtype=float)
        table[key][int(target)] += 1.0
    return table, marginal


def pair_predict_proba(
    table: dict[tuple[int, ...], np.ndarray], marginal: np.ndarray,
    contexts: np.ndarray, B: int, alpha: float = 1.0,
) -> np.ndarray:
    marginal_probability = (marginal + alpha) / (marginal.sum() + alpha * B)
    output = np.empty((len(contexts), B), dtype=float)
    for index, context in enumerate(contexts):
        counts = table.get(tuple(map(int, context)))
        if counts is None or counts.sum() == 0:
            output[index] = marginal_probability
        else:
            n_context = counts.sum()
            lam = n_context / (n_context + alpha * B)
            output[index] = lam * counts / n_context + (1.0 - lam) * marginal_probability
    return output


def measured_risk_job(job: tuple[dict, str, int, bool]) -> list[dict]:
    cfg, process_name, seed, smoke = job
    started = time.perf_counter()
    B_grid = list(map(int, cfg["measured_risk"]["B"]))
    appendix_n = list(map(int, cfg["measured_risk"]["n"]["oracle_appendix"]))
    discrimination_n = list(map(int, cfg["measured_risk"]["n"]["discrimination"]))
    if process_name in {"ar1_phi_0.98", "ar2"}:
        n_grid = sorted(set(appendix_n if process_name == "ar2" else []) | set(discrimination_n))
    else:
        n_grid = appendix_n
    if smoke:
        n_grid = [max(n_grid)]
        B_grid = [max(B_grid)]
    n_max = max(n_grid)
    n_eval = int(cfg["measured_risk"]["n_eval_histories"])
    rng_train = np.random.default_rng(410_000 + 1009 * seed + sum(map(ord, process_name)))
    rng_eval = np.random.default_rng(420_000 + 1009 * seed + sum(map(ord, process_name)))
    if process_name == "sine_manifold":
        omega = math.sqrt(2.0)
        theta_train = rng_train.uniform(0.0, 2.0 * np.pi, size=n_max)
        train_context_raw = np.column_stack([np.sin(theta_train - omega), np.sin(theta_train)])
        train_targets_raw = np.sin(theta_train + omega)
        theta_eval = rng_eval.uniform(0.0, 2.0 * np.pi, size=n_eval)
        eval_context_raw = np.column_stack([np.sin(theta_eval - omega), np.sin(theta_eval)])
        eval_targets = np.sin(theta_eval + omega)
        std, order, proc = 1.0, 2, None
    else:
        if process_name == "ar1_phi_0.6":
            spec, order = {"kind": "ar1", "phi": 0.6}, 1
        elif process_name == "ar1_phi_0.98":
            spec, order = {"kind": "ar1", "phi": 0.98}, 2
        elif process_name == "ar2":
            spec, order = {"kind": "gaussian_ar", "phi": [0.4, 0.2]}, 2
        else:
            raise RuntimeError(process_name)
        proc = build_process(spec)
        phi = np.array([0.4, 0.2]) if process_name == "ar2" else np.array([float(spec["phi"])])
        train_values = gaussian_ar_sample(phi, n_max + order, rng_train)
        eval_values = gaussian_ar_sample(phi, n_eval + order, rng_eval)
        std = float(proc.stat_std)
    rows = []
    for B in B_grid:
        radius = raw_radius("fixed", B, std)
        centers = centers_uniform(B, radius)
        if process_name == "sine_manifold":
            encoded_train_contexts = np.column_stack([
                encode_uniform(train_context_raw[:, column], B, radius) for column in range(order)
            ])
            encoded_train_targets = encode_uniform(train_targets_raw, B, radius)
            encoded_eval_contexts = np.column_stack([
                encode_uniform(eval_context_raw[:, column], B, radius) for column in range(order)
            ])
        else:
            encoded_train = encode_uniform(train_values, B, radius)
            encoded_eval = encode_uniform(eval_values, B, radius)
        for n in n_grid:
            if process_name == "sine_manifold":
                table, marginal = pair_count_predictor(
                    encoded_train_contexts[:n], encoded_train_targets[:n], B
                )
                probabilities = pair_predict_proba(table, marginal, encoded_eval_contexts, B)
                risks = np.sum(probabilities * np.abs(centers[None, :] - eval_targets[:, None]), axis=1)
                visited = len(table)
            else:
                estimator = CountEstimator(B, order=order, alpha=1.0, backoff=True).fit(encoded_train[: n + order])
                probabilities, _ = estimator.predict_proba(encoded_eval)
                risks = np.empty(len(probabilities), dtype=float)
                for index in range(len(probabilities)):
                    history = eval_values[index:index + order]
                    conditional = proc.true_conditional(history)
                    risks[index] = metrics.w1_discrete_vs_analytic(
                        centers, probabilities[index], conditional, pad=8.0, n_grid=4000
                    )
                visited = estimator.n_visited_contexts()
            row = {
                "process": process_name, "order": order, "n": int(n), "B": int(B),
                "seed": int(seed), "est_W1": float(np.mean(risks)),
                "est_W1_std_histories": float(np.std(risks)), "n_eval_histories": len(risks),
                "probability_sum_max_abs_error": float(np.max(np.abs(probabilities.sum(axis=1) - 1.0))),
                "visited_contexts": int(visited), "R_raw": radius,
                "elapsed_seconds_curve": time.perf_counter() - started,
                "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                "status": "ok", "error": "",
                "is_discrimination": process_name in {"ar1_phi_0.98", "ar2"} and n in discrimination_n,
                "is_oracle_appendix": process_name in {"ar1_phi_0.6", "ar2", "sine_manifold"} and n in appendix_n,
            }
            rows.append(row)
    return rows


def write_manifest(
    output: Path, cfg_path: Path, cfg: dict, mode: str,
    bound_rows: int, risk_rows: int, timings: list[float],
) -> None:
    values = np.asarray(timings, dtype=float)
    manifest = {
        "schema_version": 1, "run_id": cfg["run_id"], "status": "COMPLETE",
        "mode": mode, "created_at_utc": utc_now(), "config_sha256": sha256(cfg_path),
        "source_sha256": sha256(Path(__file__)), "bound_rows": int(bound_rows),
        "risk_rows": int(risk_rows),
        "timing_seconds_curve": {
            "p50": float(np.quantile(values, 0.5)) if len(values) else 0.0,
            "p95": float(np.quantile(values, 0.95)) if len(values) else 0.0,
        },
        "w1": {"pad": 8.0, "n_grid": 4000},
        "environment": {
            "host": socket.gethostname(), "platform": platform.platform(),
            "python": sys.version, "executable": sys.executable,
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        },
        "registered_config": cfg,
    }
    (output / "b1b_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    (output / "b1b_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def run(cfg_path: Path, output: Path, workers: int, smoke: bool) -> None:
    cfg = read_yaml(cfg_path)
    validate_config(cfg)
    output.mkdir(parents=True, exist_ok=True)
    b1a_name = "b1a_occupancy_smoke.csv" if smoke else "b1a_occupancy_raw.csv"
    psi_name = "b1a_psi_smoke.csv" if smoke else "b1a_psi_raw.csv"
    if not (output / b1a_name).exists() or not (output / psi_name).exists():
        raise FileNotFoundError("B1b requires the matching B1a raw and Psi CSV files")
    b1a = pd.read_csv(output / b1a_name)
    b1a_psi = pd.read_csv(output / psi_name)
    seeds = cfg["execution"]["seed_values"][:2] if smoke else cfg["execution"]["seed_values"]
    ar2_rows, ar2_psi_rows, errors, timings = [], [], [], []
    geometry_jobs = [(int(seed), 2**20, list(map(int, cfg["measured_risk"]["B"]))) for seed in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(ar2_geometry_job, job): job for job in geometry_jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            try:
                rows, psi_rows = future.result()
                ar2_rows.extend(rows)
                ar2_psi_rows.extend(psi_rows)
                timings.append(float(rows[-1]["elapsed_seconds_curve"]))
            except Exception as exc:
                errors.append({"stage": "geometry", "job": repr(futures[future]), "error": repr(exc), "traceback": traceback.format_exc()})
                print(errors[-1]["traceback"], flush=True)
            print(f"[B1b geometry] {index}/{len(futures)} errors={len(errors)}", flush=True)
    if errors:
        atomic_csv(pd.DataFrame(errors), output / ("b1b_errors_smoke.csv" if smoke else "b1b_errors.csv"))
        raise RuntimeError(f"B1b geometry completed with {len(errors)} errors")
    ar2 = label_ar2_resolution(pd.DataFrame(ar2_rows))
    ar2_psi = pd.DataFrame(ar2_psi_rows)
    source, psi = prepare_bound_sources(cfg, b1a, b1a_psi, ar2, ar2_psi)
    bound_raw = build_bound_raw(cfg, source, psi)
    slopes = fit_selection_slopes(bound_raw)
    atomic_csv(bound_raw, output / ("b1b_bound_smoke.csv" if smoke else "b1b_bound_raw.csv"))
    atomic_csv(slopes, output / ("b1b_slopes_smoke.csv" if smoke else "b1b_slopes_raw.csv"))
    atomic_csv(ar2, output / ("b1b_ar2_geometry_smoke.csv" if smoke else "b1b_ar2_geometry_raw.csv"))
    atomic_csv(ar2_psi, output / ("b1b_ar2_psi_smoke.csv" if smoke else "b1b_ar2_psi_raw.csv"))
    risk_jobs = [
        (cfg, process, int(seed), smoke)
        for process in ["ar1_phi_0.6", "ar1_phi_0.98", "ar2", "sine_manifold"]
        for seed in seeds
    ]
    risk_rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(measured_risk_job, job): job for job in risk_jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            try:
                rows = future.result()
                risk_rows.extend(rows)
                timings.append(float(rows[-1]["elapsed_seconds_curve"]))
            except Exception as exc:
                errors.append({"stage": "risk", "job": repr(futures[future][1:]), "error": repr(exc), "traceback": traceback.format_exc()})
            print(f"[B1b risk] {index}/{len(futures)} errors={len(errors)}", flush=True)
    risk = pd.DataFrame(risk_rows)
    atomic_csv(risk, output / ("b1b_risk_smoke.csv" if smoke else "b1b_risk_raw.csv"))
    atomic_csv(pd.DataFrame(errors, columns=["stage", "job", "error", "traceback"]), output / ("b1b_errors_smoke.csv" if smoke else "b1b_errors.csv"))
    write_manifest(output, cfg_path, cfg, "smoke" if smoke else "full", len(bound_raw), len(risk), timings)
    if errors:
        raise RuntimeError(f"B1b completed with {len(errors)} errors")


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
