#!/usr/bin/env python3
"""B3: paired heavy-tail companding with end-to-end W1 and CRPS."""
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

from tsrd import metrics  # noqa: E402
from tsrd.estimators import CountEstimator  # noqa: E402
from tsrd.processes import build_process  # noqa: E402
from tsrd.theory import psi_n_functional  # noqa: E402
from tsrd.tokenizers import (  # noqa: E402
    PowerCompandingBinner,
    QuantileBinner,
    UniformBinner,
    fit_scale,
)

DEFAULT_CONFIG = ROOT / "tsrd_lab/configs/b3_heavytail_e2e.yaml"
_ORACLE_KDE: dict[int, stats.gaussian_kde] = {}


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
        raise RuntimeError("B3 config is not frozen")
    if int(cfg["execution"]["seeds"]) != 30:
        raise RuntimeError("B3 requires 30 paired seeds")
    if cfg["grids"]["B"] != [32, 64, 128, 256]:
        raise RuntimeError("B3 B grid drifted")
    if cfg["grids"]["n"] != [8000, 32000, 128000]:
        raise RuntimeError("B3 n grid drifted")
    if int(cfg["grids"]["n_test"]) != 4096 or int(cfg["grids"]["n_eval_histories_w1"]) != 256:
        raise RuntimeError("B3 evaluation sizes drifted")
    w1 = cfg["metrics"]["w1"]
    if float(w1["pad"]) != 8.0 or int(w1["n_grid"]) != 4000:
        raise RuntimeError("B3 W1 defaults drifted")
    if float(cfg["metrics"]["crps"]["equivalence_absolute_tolerance"]) != 1.0e-8:
        raise RuntimeError("B3 CRPS equivalence tolerance drifted")


def ordered_crps_per_point(
    centers: np.ndarray, probabilities: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    centers = np.asarray(centers, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    targets = np.asarray(targets, dtype=float)
    order = np.argsort(centers)
    centers = centers[order]
    probabilities = probabilities[:, order]
    cumulative = np.cumsum(probabilities, axis=1)
    self_term = np.sum(
        probabilities * centers[None, :] * (2.0 * cumulative - probabilities - 1.0), axis=1
    )
    point_term = np.sum(probabilities * np.abs(centers[None, :] - targets[:, None]), axis=1)
    return point_term - self_term


def crps_equivalence_audit() -> dict:
    rng = np.random.default_rng(20260717)
    B, n = 8, 17
    centers = np.sort(rng.normal(size=B))
    probabilities = rng.dirichlet(np.ones(B), size=n)
    targets = rng.normal(size=n)
    fast = ordered_crps_per_point(centers, probabilities, targets)
    reference = np.array([
        metrics.crps_discrete(centers, probabilities[index], targets[index]) for index in range(n)
    ])
    maximum = float(np.max(np.abs(fast - reference)))
    return {"B": B, "n": n, "max_abs_difference": maximum, "passed": maximum <= 1.0e-8}


def oracle_kde(nu: int):
    if nu not in _ORACLE_KDE:
        proc = build_process({"kind": "heavytail_ar1", "phi": 0.6, "df": float(nu)})
        reference = proc.sample(200_000, np.random.default_rng(730_000 + int(nu)))
        _ORACLE_KDE[nu] = stats.gaussian_kde(reference[::20])
    return _ORACLE_KDE[nu]


def build_shared_binner(
    kind: str, x_train: np.ndarray, B: int, scale: float, R_raw: float, nu: int
):
    R_scaled = R_raw / scale
    if kind == "uniform":
        tokenizer = UniformBinner(B=B, R=R_scaled, scale_method="iqr").fit(x_train)
    elif kind == "quantile":
        tokenizer = QuantileBinner(B=B, R=R_scaled, scale_method="iqr").fit(x_train)
    elif kind == "kde_sqrt_f":
        tokenizer = PowerCompandingBinner(
            alpha=0.5, B=B, R=R_scaled, scale_method="iqr", n_grid=4000
        ).fit(x_train)
    elif kind == "oracle_sqrt_f":
        kde = oracle_kde(nu)
        tokenizer = PowerCompandingBinner(
            alpha=0.5, B=B, R=R_scaled, scale_method="iqr", n_grid=4000
        ).fit(x_train, pdf_scaled=lambda u: scale * kde(scale * np.asarray(u)))
    else:
        raise RuntimeError(f"unknown binner {kind}")
    if not np.isclose(tokenizer.scale, scale, rtol=0.0, atol=1.0e-12):
        raise RuntimeError("shared IQR scale was not preserved")
    if not np.isclose(tokenizer.R * tokenizer.scale, R_raw, rtol=0.0, atol=1.0e-10):
        raise RuntimeError("shared raw range was not preserved")
    return tokenizer


def t_conditional_with_std(proc, history: np.ndarray):
    conditional = proc.true_conditional(history)
    conditional.std = conditional.scale * math.sqrt(conditional.df / (conditional.df - 2.0))
    return conditional


def run_cell(job: tuple[dict, int, int, int, int]) -> tuple[list[dict], list[dict]]:
    cfg, nu, n, B, seed = job
    started = time.perf_counter()
    proc = build_process({"kind": "heavytail_ar1", "phi": 0.6, "df": float(nu)})
    x_train = proc.sample(int(n), np.random.default_rng(610_000 + seed + 1000 * nu + n))
    x_test = proc.sample(
        int(cfg["grids"]["n_test"]), np.random.default_rng(620_000 + seed + 1000 * nu + n)
    )
    scale = float(fit_scale(x_train, "iqr"))
    R_raw = float(np.quantile(np.abs(x_train), 0.999))
    kinds = ["uniform", "quantile", "kde_sqrt_f"]
    if nu == 3:
        kinds.append("oracle_sqrt_f")
    rows, audit_rows = [], []
    for kind in kinds:
        tokenizer = build_shared_binner(kind, x_train, B, scale, R_raw, nu)
        z_train = tokenizer.encode(x_train)
        z_test = tokenizer.encode(x_test)
        estimator = CountEstimator(B, order=1, alpha=1.0, backoff=True).fit(z_train)
        probabilities, _ = estimator.predict_proba(z_test)
        targets = x_test[1:1 + len(probabilities)]
        centers = tokenizer.centers * tokenizer.scale
        crps_points = ordered_crps_per_point(centers, probabilities, targets)
        eval_indices = np.linspace(0, len(probabilities) - 1, int(cfg["grids"]["n_eval_histories_w1"])).astype(int)
        w1_values = np.empty(len(eval_indices), dtype=float)
        for out_index, prediction_index in enumerate(eval_indices):
            conditional = t_conditional_with_std(proc, x_test[prediction_index:prediction_index + 1])
            w1_values[out_index] = metrics.w1_discrete_vs_analytic(
                centers, probabilities[prediction_index], conditional, pad=8.0, n_grid=4000
            )
        dq = float(np.mean(np.abs(x_test - tokenizer.decode(z_test))))
        context_counts = np.bincount(z_train[:-1], minlength=B).astype(float)
        occupied = context_counts > 0
        pi = context_counts[occupied] / context_counts.sum()
        k_half = float(np.square(np.sqrt(pi).sum()))
        psi = float(psi_n_functional(pi, len(z_train) - 1, method="exact"))
        row = {
            "nu": int(nu), "n": int(n), "B": int(B), "seed": int(seed), "binner": kind,
            "est_W1": float(np.mean(w1_values)), "est_W1_std_histories": float(np.std(w1_values)),
            "raw_CRPS": float(np.mean(crps_points)), "raw_CRPS_std_points": float(np.std(crps_points)),
            "D_q": dq, "K_half": k_half, "Psi_hat": psi,
            "overflow_fraction": float(np.mean(np.abs(x_test) > R_raw)),
            "visited_contexts": int(estimator.n_visited_contexts()),
            "scale_iqr": scale, "R_raw": R_raw, "R_scaled": R_raw / scale,
            "n_test": len(x_test), "n_eval_histories_w1": len(eval_indices),
            "probability_sum_max_abs_error": float(np.max(np.abs(probabilities.sum(axis=1) - 1.0))),
            "elapsed_seconds_cell": time.perf_counter() - started,
            "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "status": "ok", "error": "",
        }
        rows.append(row)
        robustness = cfg["metrics"]["w1"]["robustness_audit"]
        if (
            int(nu) == int(robustness["nu"]) and int(n) == int(robustness["n"])
            and int(B) == int(robustness["B"]) and int(seed) == int(robustness["seed"])
        ):
            robust_values = np.empty(len(eval_indices), dtype=float)
            for out_index, prediction_index in enumerate(eval_indices):
                conditional = t_conditional_with_std(proc, x_test[prediction_index:prediction_index + 1])
                robust_values[out_index] = metrics.w1_discrete_vs_analytic(
                    centers, probabilities[prediction_index], conditional,
                    pad=float(robustness["pad"]), n_grid=int(robustness["n_grid"]),
                )
            base = float(np.mean(w1_values))
            robust = float(np.mean(robust_values))
            relative = abs(robust - base) / max(base, np.finfo(float).tiny)
            audit_rows.append({
                "nu": nu, "n": n, "B": B, "seed": seed, "binner": kind,
                "base_pad": 8.0, "base_n_grid": 4000, "audit_pad": float(robustness["pad"]),
                "audit_n_grid": int(robustness["n_grid"]), "base_est_W1": base,
                "audit_est_W1": robust, "relative_delta": relative,
                "threshold": float(robustness["max_relative_delta"]),
                "passed": relative < float(robustness["max_relative_delta"]),
            })
    return rows, audit_rows


def write_manifest(
    output: Path, cfg_path: Path, cfg: dict, mode: str,
    frame: pd.DataFrame, crps_audit: dict,
) -> None:
    timings = frame.groupby(["nu", "n", "B", "seed"])["elapsed_seconds_cell"].max().to_numpy(float)
    rss = frame.groupby(["nu", "n", "B", "seed"])["max_rss_mb"].max().to_numpy(float)
    manifest = {
        "schema_version": 1, "run_id": cfg["run_id"], "status": "COMPLETE", "mode": mode,
        "created_at_utc": utc_now(), "config_sha256": sha256(cfg_path),
        "source_sha256": sha256(Path(__file__)), "rows": len(frame),
        "timing_seconds_cell": {"p50": float(np.quantile(timings, 0.5)), "p95": float(np.quantile(timings, 0.95))},
        "max_rss_mb": {"p50": float(np.quantile(rss, 0.5)), "p95": float(np.quantile(rss, 0.95))},
        "crps_equivalence_audit": crps_audit,
        "w1": {"pad": 8.0, "n_grid": 4000},
        "shared_scale": "training_IQR", "shared_range": "training_99.9pct_abs_raw",
        "scaled_density_transform": "f_scaled(u)=scale*f_raw(scale*u)",
        "environment": {
            "host": socket.gethostname(), "platform": platform.platform(),
            "python": sys.version, "executable": sys.executable,
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        },
        "registered_config": cfg,
    }
    (output / "b3_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    (output / "b3_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def run(cfg_path: Path, output: Path, workers: int, smoke: bool) -> None:
    cfg = read_yaml(cfg_path)
    validate_config(cfg)
    audit = crps_equivalence_audit()
    if not audit["passed"]:
        raise RuntimeError(f"ordered CRPS equivalence failed: {audit}")
    if smoke:
        jobs = [
            (cfg, 3, max(cfg["grids"]["n"]), max(cfg["grids"]["B"]), int(seed))
            for seed in cfg["execution"]["seed_values"][:2]
        ]
    else:
        jobs = [
            (cfg, int(nu), int(n), int(B), int(seed))
            for nu in cfg["process"]["nu"] for n in cfg["grids"]["n"]
            for B in cfg["grids"]["B"] for seed in cfg["execution"]["seed_values"]
        ]
    rows, audit_rows, errors = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_cell, job): job for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            try:
                cell_rows, cell_audits = future.result()
                rows.extend(cell_rows)
                audit_rows.extend(cell_audits)
            except Exception as exc:
                errors.append({"job": repr(futures[future][1:]), "error": repr(exc), "traceback": traceback.format_exc()})
            print(f"[B3] cells {index}/{len(futures)} errors={len(errors)}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if smoke else "_raw"
    frame = pd.DataFrame(rows)
    atomic_csv(frame, output / f"b3_runs{suffix}.csv")
    atomic_csv(pd.DataFrame(audit_rows), output / f"b3_w1_robustness{suffix}.csv")
    atomic_csv(pd.DataFrame([audit]), output / f"b3_crps_equivalence{suffix}.csv")
    atomic_csv(pd.DataFrame(errors, columns=["job", "error", "traceback"]), output / f"b3_errors{suffix}.csv")
    if len(frame):
        write_manifest(output, cfg_path, cfg, "smoke" if smoke else "full", frame, audit)
    if errors:
        raise RuntimeError(f"B3 completed with {len(errors)} cell errors")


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
        audit = crps_equivalence_audit()
        print(json.dumps({"valid": True, "config_sha256": sha256(cfg_path), "crps_audit": audit}, indent=2))
        if not audit["passed"]:
            raise SystemExit(1)
        return
    output = (args.output or Path(cfg["execution"]["output_root"])).resolve()
    run(cfg_path, output, int(args.workers or cfg["execution"]["workers"]), args.command == "smoke")


if __name__ == "__main__":
    main()
