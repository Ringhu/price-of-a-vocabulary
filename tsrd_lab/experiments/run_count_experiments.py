#!/usr/bin/env python3
"""Count-estimator experiments with preregistered manifests and checks."""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import platform
import re
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import signal, stats
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tsrd_lab"))

from tsrd import metrics, theory  # noqa: E402


def _read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_yaml(path: Path, value: dict) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def _atomic_to_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _path_from_root(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _eighth_octave_grid(min_B: int, max_B: int) -> list[int]:
    steps = int(np.ceil(8.0 * np.log2(max_B / min_B)))
    values = np.round(min_B * 2.0 ** (np.arange(steps + 1) / 8.0)).astype(int)
    return sorted(set(int(v) for v in values if min_B <= v <= max_B))


def _seed_grid(spec: dict) -> list[int]:
    return list(range(int(spec["start"]), int(spec["start"]) + int(spec["count"])))


def _token_grid(B: int, radius: float) -> tuple[np.ndarray, np.ndarray]:
    interior_edges = np.linspace(-radius, radius, int(B) + 1)
    edges = np.concatenate(([-np.inf], interior_edges, [np.inf]))
    centers = np.concatenate(([-radius], 0.5 * (interior_edges[:-1] + interior_edges[1:]),
                              [radius]))
    return edges, centers


def _weighted_tv(pi: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(pi, 0.5 * np.abs(left - right).sum(axis=1)))


def _weighted_w1(pi: np.ndarray, left: np.ndarray, right: np.ndarray,
                 centers: np.ndarray) -> float:
    return metrics.est_w1_vs_analytic_transition(left, right, pi, centers)


def _require_prerequisite(config: dict) -> dict | None:
    prerequisite = config.get("prerequisite")
    if not prerequisite:
        return None
    path = _path_from_root(prerequisite)
    if not path.exists():
        raise RuntimeError(f"missing prerequisite verdict: {path}")
    verdict = json.loads(path.read_text(encoding="utf-8"))
    if not verdict.get("passed", False):
        raise RuntimeError(f"prerequisite gate did not pass: {path}")
    return {"path": str(path), "sha256": _sha256(path), "verdict": verdict}


def _read_e2_verdict(config: dict) -> dict:
    path = _path_from_root(config["e2_verdict"])
    if not path.exists():
        raise RuntimeError(f"missing E-2 verdict: {path}")
    verdict = json.loads(path.read_text(encoding="utf-8"))
    if not verdict.get("passed", False):
        raise RuntimeError(f"E-2 did not pass: {path}")
    return verdict


def _resolved_grid(config: dict, constants: dict) -> dict:
    experiment = config["experiment"]
    if experiment == "e1a_tightness":
        return {
            "M": constants["e1a"]["M_grid"],
            "n": constants["e1a"]["n_grid"],
            "seeds": _seed_grid(config["seeds"]),
            "context_distributions": config["context_distributions"],
            "constructions": config["constructions"],
        }
    if experiment == "e3_output_vocab":
        spec = config["output_grid"]
        return {
            "B_in": [config["input_grid"]["B_in"]],
            "B_out": _eighth_octave_grid(spec["min_B"], spec["max_B"]),
            "B_out_reference": [spec["reference_B"]],
            "n": config["n_grid"],
            "seeds": _seed_grid(config["seeds"]),
        }
    if experiment == "e1b_ar_descriptive":
        e2 = _read_e2_verdict(config)
        grids = {}
        for process in config["processes"]:
            bspec = process["B_grid"]
            maximum = e2["ar2_B_in_cap"] if bspec.get("max_B_from_e2_cap") else bspec["max_B"]
            grids[process["name"]] = _eighth_octave_grid(bspec["min_B"], maximum)
        return {"B": grids, "n": config["n_grid"], "seeds": _seed_grid(config["seeds"])}
    if experiment == "e1c_selection_regret":
        e2 = _read_e2_verdict(config)
        sim = config["simulation"]
        return {
            "B": {
                "ar1": _eighth_octave_grid(sim["ar1_B_grid"]["min_B"],
                                             sim["ar1_B_grid"]["max_B"]),
                "ar2": _eighth_octave_grid(sim["ar2_B_grid"]["min_B"],
                                             e2["ar2_B_in_cap"]),
            },
            "n": sim["n_grid"],
            "seeds": _seed_grid(sim["seeds"]),
        }
    if experiment == "e2_oracle":
        return {
            "ar1": {key: config["ar1"][key] for key in
                    ("B_in", "B_out", "quadrature_orders")},
            "ar2": {key: config["ar2"][key] for key in
                    ("profile_B_in", "profile_B_out", "target_B_in", "target_B_out",
                     "rectangle_check_B_in", "rectangle_check_B_out", "qmc_samples")},
            "random_seeds": config["random_seeds"],
        }
    return {"configured": config}


def _source_file_hashes() -> dict:
    paths = [
        "tsrd_lab/experiments/run_count_experiments.py",
        "tsrd_lab/experiments/run_layer1.py",
        "tsrd_lab/tsrd/theory.py",
        "tsrd_lab/tsrd/metrics.py",
        "tsrd_lab/tsrd/processes.py",
    ]
    return {path: _sha256(ROOT / path) for path in paths}


def _validate_locked_criteria(config: dict, constants: dict) -> None:
    experiment = config["experiment"]
    if experiment == "e1a_tightness":
        criteria = config["criteria"]
        interval = constants["e1a"]["rho_proved_interval"]
        expected = {
            "rho_lower": interval["lower"],
            "rho_upper": interval["upper"],
            "assouad_delta_constant": constants["e1a"]["assouad_delta_constant"],
            "family_alpha": constants["e1a"]["mc_tolerance"]["family_alpha"],
            "family_size": constants["e1a"]["mc_tolerance"]["family_size"],
        }
        if any(criteria[key] != value for key, value in expected.items()):
            raise RuntimeError("E-1a criteria diverge from phase0_constants.yaml")
        if config["seeds"]["count"] != constants["e1a"]["mc_tolerance"]["seeds"]:
            raise RuntimeError("E-1a seed count diverges from the locked MC tolerance")
    elif experiment == "e3_output_vocab":
        criteria = config["criteria"]
        c_proved = constants["main_theorem"]["C_proved"]
        epsilon = constants["numerics"]["epsilon_num"]
        if not (
            criteria["C_proved"] == c_proved
            and criteria["epsilon_num"] == epsilon
            and criteria["Q_max"] == c_proved + epsilon
        ):
            raise RuntimeError("E-3 criteria diverge from phase0_constants.yaml")


def _begin_manifest(config_path: Path, registered_config: dict, config: dict,
                    constants_path: Path, constants: dict, output: Path,
                    source_git_hash: str, execution_mode: str,
                    prerequisite: dict | None) -> dict:
    manifest = {
        "schema_version": 1,
        "run_id": config["run_id"],
        "experiment": config["experiment"],
        "execution_mode": execution_mode,
        "judgment_eligible": execution_mode == "authoritative",
        "resumed_from_partial": any(
            path.name not in {".run.lock", "manifest.json", "manifest.yaml"}
            for path in output.iterdir()
        ),
        "status": "RUNNING",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_git_hash": source_git_hash,
        "source_file_sha256": _source_file_hashes(),
        "config_path": str(config_path.relative_to(ROOT)),
        "config_sha256": _sha256(config_path),
        "constants_path": str(constants_path.relative_to(ROOT)),
        "constants_sha256": _sha256(constants_path),
        "locked_constants": {
            "C_proved": constants["main_theorem"]["C_proved"],
            "rho_interval": constants["e1a"]["rho_proved_interval"],
            "epsilon_num": constants["numerics"]["epsilon_num"],
        },
        "resolved_grid": _resolved_grid(config, constants),
        "environment": {
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "executable": sys.executable,
            "pid": os.getpid(),
        },
        "registered_config": registered_config,
        "resolved_config": config,
        "prerequisite": prerequisite,
    }
    _write_yaml(output / "manifest.yaml", manifest)
    _write_json(output / "manifest.json", manifest)
    return manifest


def _finish_manifest(output: Path, manifest: dict, verdict: dict) -> None:
    manifest = dict(manifest)
    manifest["status"] = "COMPLETED" if verdict.get("completed") else "STOPPED"
    manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["verdict"] = verdict
    _write_yaml(output / "manifest.yaml", manifest)
    _write_json(output / "manifest.json", manifest)
    _write_json(output / "verdict.json", verdict)


def run_e2(config: dict, constants: dict, output: Path) -> dict:
    rows = []
    seeds = config["random_seeds"]
    ar1 = config["ar1"]
    std1 = ar1["sigma"] / np.sqrt(1.0 - ar1["phi"] ** 2)
    in_edges, _ = _token_grid(ar1["B_in"], ar1["range_std"] * std1)
    out_edges, out_centers = _token_grid(ar1["B_out"], ar1["range_std"] * std1)
    order_lo, order_hi = ar1["quadrature_orders"]
    start = time.perf_counter()
    pi_lo, table_lo, diag_ar1_lo = theory.analytic_token_transition_ar1(
        in_edges, out_edges, phi=ar1["phi"], sigma=ar1["sigma"],
        quadrature_order=order_lo, return_diagnostics=True,
    )
    elapsed_lo = time.perf_counter() - start
    start = time.perf_counter()
    pi_hi, table_hi, diag_ar1_hi = theory.analytic_token_transition_ar1(
        in_edges, out_edges, phi=ar1["phi"], sigma=ar1["sigma"],
        quadrature_order=order_hi, return_diagnostics=True,
    )
    elapsed_hi = time.perf_counter() - start
    ar1_tv = _weighted_tv(pi_hi, table_lo, table_hi)
    ar1_w1 = _weighted_w1(pi_hi, table_lo, table_hi, out_centers)
    rows.append({"oracle": "ar1", "variant": f"gl{order_lo}_vs_gl{order_hi}",
                 "seconds": elapsed_lo + elapsed_hi, "weighted_tv": ar1_tv,
                 "weighted_w1_over_R": ar1_w1 / (ar1["range_std"] * std1),
                 "pi_l1": float(np.abs(pi_lo - pi_hi).sum()),
                 "raw_max_row_error": max(diag_ar1_lo["raw_max_row_sum_error"],
                                            diag_ar1_hi["raw_max_row_sum_error"])})

    ar2 = config["ar2"]
    covariance = theory._ar2_stationary_covariance(ar2["phi"], ar2["sigma"])
    std2 = float(np.sqrt(covariance[0, 0]))
    radius2 = ar2["range_std"] * std2
    profile_in, _ = _token_grid(ar2["profile_B_in"], radius2)
    profile_out, profile_centers = _token_grid(ar2["profile_B_out"], radius2)
    standard = ar2["standard_cdf"]
    refined = ar2["refined_cdf"]
    start = time.perf_counter()
    pi_standard, table_standard, diag_standard = theory.analytic_token_transition_ar2(
        profile_in, profile_out, phi=ar2["phi"], sigma=ar2["sigma"],
        rng=np.random.default_rng(seeds["cdf_standard"]), method="cdf_grid",
        return_diagnostics=True,
        cdf_maxpts=standard["maxpts"], cdf_abseps=standard["abseps"],
        cdf_releps=standard["releps"], cdf_chunk_size=standard["chunk_size"],
    )
    profile_seconds = time.perf_counter() - start
    start = time.perf_counter()
    pi_refined, table_refined, diag_refined = theory.analytic_token_transition_ar2(
        profile_in, profile_out, phi=ar2["phi"], sigma=ar2["sigma"],
        rng=np.random.default_rng(seeds["cdf_refined"]), method="cdf_grid",
        return_diagnostics=True,
        cdf_maxpts=refined["maxpts"], cdf_abseps=refined["abseps"],
        cdf_releps=refined["releps"], cdf_chunk_size=refined["chunk_size"],
    )
    refined_seconds = time.perf_counter() - start
    refinement_tv = _weighted_tv(pi_refined, table_standard, table_refined)
    refinement_w1 = _weighted_w1(
        pi_refined, table_standard, table_refined, profile_centers
    ) / radius2

    tiny_in, _ = _token_grid(ar2["rectangle_check_B_in"], radius2)
    tiny_out, tiny_centers = _token_grid(ar2["rectangle_check_B_out"], radius2)
    pi_rect, table_rect = theory.analytic_token_transition_ar2(
        tiny_in, tiny_out, phi=ar2["phi"], sigma=ar2["sigma"],
        rng=np.random.default_rng(seeds["rectangle"]), method="rectangle",
    )
    pi_grid, table_grid = theory.analytic_token_transition_ar2(
        tiny_in, tiny_out, phi=ar2["phi"], sigma=ar2["sigma"],
        rng=np.random.default_rng(seeds["cdf_rectangle_grid"]), method="cdf_grid",
        cdf_maxpts=refined["maxpts"], cdf_abseps=refined["abseps"],
        cdf_releps=refined["releps"], cdf_chunk_size=refined["chunk_size"],
    )
    rectangle_tv = _weighted_tv(pi_rect, table_rect, table_grid)
    rectangle_w1 = _weighted_w1(pi_rect, table_rect, table_grid, tiny_centers) / radius2

    _, _, qmc_diag = theory.analytic_token_transition_ar2(
        profile_in, profile_out, phi=ar2["phi"], sigma=ar2["sigma"],
        qmc_samples=ar2["qmc_samples"], rng=np.random.default_rng(seeds["qmc"]),
        method="cdf_grid", return_diagnostics=True,
        cdf_maxpts=standard["maxpts"], cdf_abseps=standard["abseps"],
        cdf_releps=standard["releps"], cdf_chunk_size=standard["chunk_size"],
    )
    profile_corners = diag_standard["cdf_corner_count"]
    target_corners = ((ar2["target_B_in"] + 3) ** 2
                      * (ar2["target_B_out"] + 3))
    estimated_target_seconds = profile_seconds * target_corners / profile_corners
    target_seconds = None
    target_diag = None
    if estimated_target_seconds <= ar2["wallclock_limit_seconds"]:
        target_in, _ = _token_grid(ar2["target_B_in"], radius2)
        target_out, _ = _token_grid(ar2["target_B_out"], radius2)
        start = time.perf_counter()
        pi_target, table_target, target_diag = theory.analytic_token_transition_ar2(
            target_in, target_out, phi=ar2["phi"], sigma=ar2["sigma"],
            rng=np.random.default_rng(seeds["cdf_target"]), method="cdf_grid",
            return_diagnostics=True, cdf_maxpts=standard["maxpts"],
            cdf_abseps=standard["abseps"], cdf_releps=standard["releps"],
            cdf_chunk_size=standard["chunk_size"],
        )
        target_seconds = time.perf_counter() - start
        np.savez_compressed(
            output / "ar2_target_oracle.npz", pi=pi_target,
            transition=table_target, input_edges=target_in, output_edges=target_out,
        )

    wallclock_seconds = target_seconds if target_seconds is not None else estimated_target_seconds
    ar2_cap = (ar2["target_B_in"] if target_seconds is not None
               and target_seconds <= ar2["wallclock_limit_seconds"]
               else ar2["automatic_cap_B_in"])
    target_row_error = (target_diag or {}).get("raw_max_row_sum_error", 0.0)
    row_error = max(
        diag_standard["raw_max_row_sum_error"], diag_refined["raw_max_row_sum_error"],
        target_row_error,
    )
    numerical_budget = constants["numerics"]["budget"]
    if not np.isclose(sum(numerical_budget.values()), constants["numerics"]["epsilon_num"]):
        raise RuntimeError("epsilon_num sub-budgets do not sum to the locked total")
    finite_sum_q = float(np.finfo(float).eps * max(profile_corners, target_corners))
    cdf_row_q = max(rectangle_w1, row_error)
    checks = {
        "ar1_gauss_legendre": ar1_tv <= ar1["max_weighted_tv"],
        "ar2_refinement": refinement_w1 <= numerical_budget["oracle_refinement_Q"],
        "ar2_cdf_and_rows": cdf_row_q <= numerical_budget["cdf_w1_and_row_normalization_Q"],
        "ar2_finite_sum": finite_sum_q <= numerical_budget["finite_sum_and_floating_Q"],
        "ar2_rectangle_tv": rectangle_tv <= ar2["rectangle_crosscheck_weighted_tv_budget"],
        "ar2_qmc": qmc_diag["qmc_weighted_tv"] <= ar2["qmc_weighted_tv_report_threshold"],
    }
    accuracy_pass = all(checks.values())
    rows.append({
        "oracle": "ar2", "variant": "profile_standard_vs_refined",
        "seconds": profile_seconds, "refined_seconds": refined_seconds,
        "weighted_tv": refinement_tv, "weighted_w1_over_R": refinement_w1,
        "pi_l1": float(np.abs(pi_standard - pi_refined).sum()),
        "rectangle_weighted_tv": rectangle_tv,
        "rectangle_weighted_w1_over_R": rectangle_w1,
        "qmc_weighted_tv": qmc_diag["qmc_weighted_tv"],
        "estimated_target_seconds": estimated_target_seconds,
        "actual_target_seconds": target_seconds,
        "target_corner_count": target_corners,
        "target_ran": target_seconds is not None,
        "target_raw_max_row_error": target_row_error,
        "negative_mass_standard": diag_standard["cdf_grid_negative_mass"],
        "negative_mass_refined": diag_refined["cdf_grid_negative_mass"],
    })
    pd.DataFrame(rows).to_csv(output / "oracle_preflight.csv", index=False)
    np.savez_compressed(output / "ar2_profile_oracle.npz", pi=pi_refined,
                        transition=table_refined, input_edges=profile_in,
                        output_edges=profile_out)
    passed = bool(accuracy_pass)
    return {
        "experiment": "E-2''",
        "completed": True,
        "passed": passed,
        "classification": "PASS" if passed else "IMPLEMENTATION_BUG",
        "ar2_B_in_cap": int(ar2_cap),
        "automatic_downgrade_triggered": bool(ar2_cap < ar2["target_B_in"]),
        "target_B_in": int(ar2["target_B_in"]),
        "target_B_out": int(ar2["target_B_out"]),
        "estimated_target_seconds": float(estimated_target_seconds),
        "actual_target_seconds": target_seconds,
        "cap_decision_seconds": float(wallclock_seconds),
        "wallclock_limit_seconds": ar2["wallclock_limit_seconds"],
        "ar1_weighted_tv": ar1_tv,
        "ar2_refinement_w1_over_R": refinement_w1,
        "ar2_rectangle_weighted_tv": rectangle_tv,
        "ar2_qmc_weighted_tv": qmc_diag["qmc_weighted_tv"],
        "epsilon_num": constants["numerics"]["epsilon_num"],
        "epsilon_num_subbudgets": numerical_budget,
        "observed_numerical_Q": {
            "oracle_refinement_Q": refinement_w1,
            "cdf_w1_and_row_normalization_Q": cdf_row_q,
            "finite_sum_and_floating_Q": finite_sum_q,
        },
        "checks": checks,
    }


def _context_distribution(kind: str, M: int) -> np.ndarray:
    if kind == "uniform":
        return np.full(M, 1.0 / M)
    if kind == "zipf_s1":
        pi = 1.0 / np.arange(1, M + 1, dtype=float)
        return pi / pi.sum()
    raise ValueError(kind)


def _e1a_table(construction: str, M: int, n: int, delta_constant: float) -> tuple[np.ndarray, float]:
    if construction == "fixed_quarter":
        delta = 0.25
    elif construction == "assouad":
        delta = delta_constant * min(1.0, np.sqrt(M / n))
    else:
        raise ValueError(construction)
    p_right = 0.5 + delta * np.where(np.arange(M) % 2 == 0, -1.0, 1.0)
    return np.column_stack([1.0 - p_right, p_right]), float(delta)


def run_e1a(config: dict, constants: dict, output: Path) -> dict:
    criteria = config["criteria"]
    support = np.asarray(config["support"], dtype=float)
    seeds = _seed_grid(config["seeds"])
    summary_path = output / "summary.csv"
    raw_path = output / "runs.csv"
    if summary_path.exists() and summary_path.stat().st_size:
        summary_rows = pd.read_csv(summary_path).to_dict("records")
    else:
        summary_rows = []
    if raw_path.exists() and raw_path.stat().st_size:
        raw_rows = pd.read_csv(raw_path).to_dict("records")
    else:
        raw_rows = []
    done = {
        (int(row["M"]), int(row["n"]), row["pi"], row["construction"])
        for row in summary_rows
    }
    raw_rows = [
        row for row in raw_rows
        if (int(row["M"]), int(row["n"]), row["pi"], row["construction"]) in done
    ]
    failure = None
    for row in summary_rows:
        if not bool(row["simulation_pass"]):
            failure = {"classification": "IMPLEMENTATION_BUG", "point": row}
            break
        if not bool(row["proof_interval_pass"]):
            failure = {"classification": "PROOF_BUG", "point": row}
            break
    if failure and config.get("fail_fast", True):
        return {"experiment": "E-1a/P11''", "completed": False,
                "passed": False, **failure,
                "points_completed": len(summary_rows)}
    for M in constants["e1a"]["M_grid"]:
        for n in constants["e1a"]["n_grid"]:
            for pi_kind in config["context_distributions"]:
                pi = _context_distribution(pi_kind, M)
                for construction in config["constructions"]:
                    key = (int(M), int(n), pi_kind, construction)
                    if key in done:
                        continue
                    table, delta = _e1a_table(
                        construction, M, n, criteria["assouad_delta_constant"]
                    )
                    exact = theory.rho_exact(pi, table, n, support)
                    tolerance = theory.rho_mc_tolerance(
                        pi, table, n, support, seeds=len(seeds),
                        family_size=criteria["family_size"],
                        family_alpha=criteria["family_alpha"],
                    )
                    psi = theory.psi_n_functional(pi, n)
                    seed_rho = []
                    for seed_value in seeds:
                        rng = np.random.default_rng(
                            np.random.SeedSequence([seed_value, M, n,
                                                   0 if pi_kind == "uniform" else 1,
                                                   0 if construction == "fixed_quarter" else 1])
                        )
                        sim = theory.multinomial_sufficient_sim(pi, table, n, rng)
                        risk = metrics.est_w1_vs_analytic_transition(
                            sim["estimated_transition"], table, pi, support
                        )
                        rho = risk / psi
                        seed_rho.append(rho)
                        raw_rows.append({"M": M, "n": n, "pi": pi_kind,
                                         "construction": construction, "seed": seed_value,
                                         "delta": delta, "est_w1": risk, "rho_hat": rho})
                    rho_hat = float(np.mean(seed_rho))
                    simulation_pass = abs(rho_hat - exact) <= tolerance["rho_tolerance"]
                    proof_pass = criteria["rho_lower"] <= exact <= criteria["rho_upper"]
                    row = {
                        "M": M, "n": n, "pi": pi_kind,
                        "construction": construction, "delta": delta,
                        "rho_exact": exact, "rho_hat": rho_hat,
                        "rho_mc_tolerance": tolerance["rho_tolerance"],
                        "abs_error": abs(rho_hat - exact),
                        "simulation_pass": simulation_pass,
                        "proof_interval_pass": proof_pass,
                    }
                    summary_rows.append(row)
                    _atomic_to_csv(pd.DataFrame(raw_rows), raw_path)
                    _atomic_to_csv(pd.DataFrame(summary_rows), summary_path)
                    done.add(key)
                    if not simulation_pass:
                        failure = {"classification": "IMPLEMENTATION_BUG", "point": row}
                    elif not proof_pass:
                        failure = {"classification": "PROOF_BUG", "point": row}
                    if failure and config.get("fail_fast", True):
                        return {"experiment": "E-1a/P11''", "completed": False,
                                "passed": False, **failure,
                                "points_completed": len(summary_rows)}
    frame = pd.DataFrame(summary_rows)
    passed = bool(frame["simulation_pass"].all() and frame["proof_interval_pass"].all())
    return {
        "experiment": "E-1a/P11''", "completed": True, "passed": passed,
        "classification": "PASS" if passed else (failure or {}).get("classification", "FAIL"),
        "points": len(frame), "raw_runs": len(raw_rows),
        "rho_exact_min": float(frame["rho_exact"].min()),
        "rho_exact_max": float(frame["rho_exact"].max()),
        "max_abs_simulation_error": float(frame["abs_error"].max()),
        "min_tolerance_margin": float((frame["rho_mc_tolerance"] - frame["abs_error"]).min()),
    }


def _smoothed_transition(joint: np.ndarray) -> np.ndarray:
    counts = joint.sum(axis=1)
    vout = joint.shape[1]
    return (joint + 1.0 / vout) / (counts[:, None] + 1.0)


def run_e3(config: dict, output: Path) -> dict:
    process = config["process"]
    std = process["sigma"] / np.sqrt(1.0 - process["phi"] ** 2)
    radius = config["input_grid"]["range_std"] * std
    in_edges, _ = _token_grid(config["input_grid"]["B_in"], radius)
    bspec = config["output_grid"]
    b_grid = _eighth_octave_grid(bspec["min_B"], bspec["max_B"])
    all_b = b_grid + [bspec["reference_B"]]
    seeds = _seed_grid(config["seeds"])
    raw_rows = []
    oracle_cache = {}
    for B_out in all_b:
        out_edges, centers = _token_grid(B_out, radius)
        pi, table = theory.analytic_token_transition_ar1(
            in_edges, out_edges, phi=process["phi"], sigma=process["sigma"],
            quadrature_order=128,
        )
        oracle_cache[B_out] = (pi, table, centers)
        for n in config["n_grid"]:
            psi = theory.psi_n_functional(pi, n)
            for seed_value in seeds:
                rng = np.random.default_rng(np.random.SeedSequence([seed_value, B_out, n, 303]))
                sim = theory.multinomial_sufficient_sim(pi, table, n, rng)
                risk = metrics.est_w1_vs_analytic_transition(
                    sim["estimated_transition"], table, pi, centers
                )
                counts = sim["context_counts"]
                empirical = np.divide(
                    sim["joint_counts"], counts[:, None],
                    out=np.full_like(sim["joint_counts"], 1.0 / len(centers), dtype=float),
                    where=counts[:, None] > 0,
                )
                smoothing_shift = metrics.est_w1_vs_analytic_transition(
                    sim["estimated_transition"], empirical, pi, centers
                )
                raw_rows.append({"B_in": config["input_grid"]["B_in"],
                                 "B_out": B_out, "n": n, "seed": seed_value,
                                 "est_w1": risk, "psi_n": psi,
                                 "Q": risk / (radius * psi),
                                 "smoothing_shift_Q": smoothing_shift / (radius * psi),
                                 "unseen_context_mass": float(pi[counts == 0].sum()),
                                 "is_reference": B_out == bspec["reference_B"]})
        pd.DataFrame(raw_rows).to_csv(output / "runs.csv", index=False)
    frame = pd.DataFrame(raw_rows)
    summary = frame.groupby(["B_out", "n", "is_reference"], as_index=False).agg(
        est_w1_mean=("est_w1", "mean"), est_w1_std=("est_w1", "std"),
        Q_mean=("Q", "mean"), Q_max_seed=("Q", "max"), psi_n=("psi_n", "first"),
        smoothing_shift_Q_mean=("smoothing_shift_Q", "mean"),
        unseen_context_mass_mean=("unseen_context_mass", "mean"),
    )
    reference = summary[summary["is_reference"]][["n", "est_w1_mean"]].rename(
        columns={"est_w1_mean": "est_w1_reference"}
    )
    main = summary[~summary["is_reference"]].merge(reference, on="n", how="left")
    main["continuous_limit_gap"] = np.abs(
        main["est_w1_mean"] - main["est_w1_reference"]
    )
    main["envelope_pass"] = main["Q_mean"] <= config["criteria"]["Q_max"]
    main.to_csv(output / "summary.csv", index=False)
    slopes = []
    for n, sub in main.groupby("n"):
        valid = sub[sub["continuous_limit_gap"] > 1e-12]
        slope = (np.polyfit(np.log(valid["B_out"]),
                            np.log(valid["continuous_limit_gap"]), 1)[0]
                 if len(valid) >= 2 else np.nan)
        tolerance = config["continuous_limit"]["slope_tolerance"]
        slopes.append({"n": int(n), "continuous_limit_slope": float(slope),
                       "expected": config["continuous_limit"]["expected_order"],
                       "within_tolerance": bool(
                           np.isfinite(slope)
                           and abs(slope - config["continuous_limit"]["expected_order"])
                           <= tolerance
                       ),
                       "status": "structural_check_non_negative_gate"})
    pd.DataFrame(slopes).to_csv(output / "continuous_limit_slopes.csv", index=False)
    passed = bool(main["envelope_pass"].all())
    diagnostics = None
    if not passed:
        failed_b = sorted(main.loc[~main["envelope_pass"], "B_out"].unique())
        integration_rows = []
        for B_out in failed_b:
            out_edges, centers = _token_grid(int(B_out), radius)
            pi_lo, table_lo = oracle_cache[int(B_out)][:2]
            pi_hi, table_hi = theory.analytic_token_transition_ar1(
                in_edges, out_edges, phi=process["phi"], sigma=process["sigma"],
                quadrature_order=256,
            )
            integration_rows.append({
                "B_out": int(B_out),
                "pi_l1_128_vs_256": float(np.abs(pi_lo - pi_hi).sum()),
                "weighted_w1_128_vs_256_over_R": (
                    _weighted_w1(pi_hi, table_lo, table_hi, centers) / radius
                ),
            })
        pd.DataFrame(integration_rows).to_csv(
            output / "envelope_failure_integration_diagnostic.csv", index=False
        )
        failed_summary = main[~main["envelope_pass"]]
        diagnostics = {
            "integration_precision": integration_rows,
            "max_smoothing_shift_Q": float(failed_summary["smoothing_shift_Q_mean"].max()),
            "max_unseen_context_mass": float(
                failed_summary["unseen_context_mass_mean"].max()
            ),
            "checks_performed": [
                "integration_precision_128_vs_256",
                "smoothing_term_contribution",
                "occupancy_saturation_unseen_mass",
            ],
        }
    return {
        "experiment": "E-3''/P7'''", "completed": True, "passed": passed,
        "classification": ("PASS" if passed
                           else "ENVELOPE_GATE_FAILURE_AFTER_DIAGNOSTICS"),
        "Q_threshold": config["criteria"]["Q_max"],
        "Q_max_observed_mean": float(main["Q_mean"].max()),
        "failed_points": int((~main["envelope_pass"]).sum()),
        "continuous_limit": "STRUCTURAL_CHECK_REPORTED",
        "continuous_limit_slopes": slopes,
        "negative_gate_required": not passed,
        "failure_diagnostics": diagnostics,
    }


def _sample_ar(phi: list[float], sigma: float, n: int, rng: np.random.Generator,
               burn: int = 2000) -> np.ndarray:
    innovations = rng.normal(0.0, sigma, size=n + burn)
    denominator = np.concatenate(([1.0], -np.asarray(phi, dtype=float)))
    return signal.lfilter([1.0], denominator, innovations)[burn:]


def _stationary_std(phi: list[float], sigma: float) -> float:
    if len(phi) == 1:
        return float(sigma / np.sqrt(1.0 - phi[0] ** 2))
    return float(np.sqrt(theory._ar2_stationary_covariance(phi, sigma)[0, 0]))


def _normal_quantization_distortion(edges: np.ndarray, centers: np.ndarray,
                                    std: float, radius: float) -> float:
    grid = np.linspace(-radius, radius, 20001)
    ids = np.clip(np.digitize(grid, edges[1:-1]), 0, len(centers) - 1)
    interior = np.trapezoid(np.abs(grid - centers[ids]) * stats.norm.pdf(grid, scale=std), grid)
    a = radius / std
    tail = 2.0 * (std * stats.norm.pdf(a) - radius * stats.norm.sf(a))
    return float(interior + tail)


def _path_counts(tokens: np.ndarray, order: int, vocab: int) -> tuple[np.ndarray, np.ndarray]:
    if order == 1:
        contexts = tokens[:-1]
        targets = tokens[1:]
        n_contexts = vocab
    elif order == 2:
        contexts = tokens[:-2] * vocab + tokens[1:-1]
        targets = tokens[2:]
        n_contexts = vocab * vocab
    else:
        raise ValueError("only AR(1) and AR(2) are registered")
    flat = contexts * vocab + targets
    joint = np.bincount(flat, minlength=n_contexts * vocab).reshape(n_contexts, vocab)
    return joint, contexts


def _oracle_for_process(process: dict, B: int, radius: float) -> tuple:
    edges, centers = _token_grid(B, radius)
    if process["order"] == 1:
        pi, table = theory.analytic_token_transition_ar1(
            edges, phi=process["phi"][0], sigma=process["sigma"], quadrature_order=128
        )
    else:
        pi, table = theory.analytic_token_transition_ar2(
            edges, phi=process["phi"], sigma=process["sigma"], method="cdf_grid",
            rng=np.random.default_rng(7000 + B), cdf_abseps=1e-5, cdf_releps=1e-5,
        )
    return edges, centers, pi, table


def _uniform_tokens(path: np.ndarray, B: int, radius: float) -> np.ndarray:
    scaled = np.floor((path + radius) * B / (2.0 * radius)).astype(np.int64) + 1
    return np.where(path < -radius, 0,
                    np.where(path >= radius, B + 1, np.clip(scaled, 1, B))).astype(np.int32)


def _prepare_descriptive_oracles(process: dict, b_grid: list[int], n_grid: list[int],
                                 range_std: float, oracle_dir: Path) -> pd.DataFrame:
    oracle_dir.mkdir(parents=True, exist_ok=True)
    std = _stationary_std(process["phi"], process["sigma"])
    radius = range_std * std
    rows = []
    for B in b_grid:
        path = oracle_dir / f"{process['name']}_B{B}.npz"
        if path.exists():
            saved = np.load(path)
            edges, centers = saved["edges"], saved["centers"]
            pi, table = saved["pi"], saved["transition"]
        else:
            edges, centers, pi, table = _oracle_for_process(process, B, radius)
            np.savez_compressed(path, edges=edges, centers=centers, pi=pi,
                                transition=table)
        distortion = _normal_quantization_distortion(edges, centers, std, radius)
        input_term = 2.0 * sum(abs(v) for v in process["phi"]) * distortion
        for n in n_grid:
            psi = theory.psi_n_functional(pi, n)
            phi_n = theory.phi_n_functional(pi, table, n, centers)
            rows.append({
                "process": process["name"], "n": int(n), "B": int(B),
                "V": len(centers), "R": radius, "psi_n": psi,
                "psi_bound": 4.0 * radius * psi, "phi_n": phi_n,
                "quantization_distortion": distortion,
                "input_coarsening_bound": input_term,
                "legacy_shape_k_half": B ** (process["order"] / 2.0) / np.sqrt(n),
                "legacy_shape_k_plus_1_half": (
                    B ** ((process["order"] + 1) / 2.0) / np.sqrt(n)
                ),
            })
    return pd.DataFrame(rows)


def _descriptive_seed_task(process: dict, b_grid: list[int], n_grid: list[int],
                           seed_value: int, range_std: float,
                           oracle_dir: str) -> list[dict]:
    n_values = sorted(set(int(n) for n in n_grid))
    max_n = max(n_values)
    std = _stationary_std(process["phi"], process["sigma"])
    radius = range_std * std
    rng = np.random.default_rng(np.random.SeedSequence([
        seed_value, 811 if process["order"] == 1 else 822,
        int(round(1000 * sum(process["phi"]))), 10101,
    ]))
    path = _sample_ar(
        process["phi"], process["sigma"], max_n + process["order"], rng
    )
    rows = []
    for B in b_grid:
        saved = np.load(Path(oracle_dir) / f"{process['name']}_B{B}.npz")
        centers, pi, table = saved["centers"], saved["pi"], saved["transition"]
        tokens = _uniform_tokens(path, B, radius)
        vocab = B + 2
        if process["order"] == 1:
            flat = tokens[:max_n].astype(np.int64) * vocab + tokens[1:max_n + 1]
            n_contexts = vocab
        else:
            contexts = (tokens[:max_n].astype(np.int64) * vocab
                        + tokens[1:max_n + 1])
            flat = contexts * vocab + tokens[2:max_n + 2]
            n_contexts = vocab * vocab
        joint = np.zeros((n_contexts, vocab), dtype=np.int64)
        previous = 0
        for n in n_values:
            joint += np.bincount(
                flat[previous:n], minlength=n_contexts * vocab
            ).reshape(n_contexts, vocab)
            previous = n
            estimate = _smoothed_transition(joint)
            est_w1 = metrics.est_w1_vs_analytic_transition(
                estimate, table, pi, centers
            )
            rows.append({
                "process": process["name"], "order": process["order"],
                "phi": json.dumps(process["phi"]), "n": n, "B": B,
                "seed": seed_value, "est_w1": est_w1,
                "engine": "full_ar_path_nested_prefix",
                "claim_status": "descriptive_only",
            })
    return rows


def _descriptive_rows(process: dict, b_grid: list[int], n_grid: list[int],
                      seeds: list[int], range_std: float, output_csv: Path,
                      oracle_dir: Path, workers: int,
                      existing: pd.DataFrame | None = None) -> pd.DataFrame:
    static = _prepare_descriptive_oracles(
        process, b_grid, n_grid, range_std, oracle_dir
    )
    frame = pd.DataFrame() if existing is None else existing.copy()
    expected = {(int(n), int(B)) for n in n_grid for B in b_grid}
    pending = []
    for seed_value in seeds:
        if frame.empty:
            present = set()
        else:
            sub = frame[(frame["process"] == process["name"])
                        & (frame["seed"] == seed_value)]
            present = set(zip(sub["n"].astype(int), sub["B"].astype(int)))
        if present != expected:
            if not frame.empty and present:
                frame = frame[~((frame["process"] == process["name"])
                                & (frame["seed"] == seed_value))]
            pending.append(seed_value)

    tasks = []
    if workers <= 1:
        for seed_value in pending:
            tasks.append(_descriptive_seed_task(
                process, b_grid, n_grid, seed_value, range_std, str(oracle_dir)
            ))
            fresh = pd.DataFrame(tasks[-1]).merge(static, on=["process", "n", "B"])
            fresh["risk_proxy_descriptive"] = (
                fresh["quantization_distortion"] + fresh["input_coarsening_bound"]
                + fresh["est_w1"]
            )
            frame = pd.concat([frame, fresh], ignore_index=True)
            frame.to_csv(output_csv, index=False)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_descriptive_seed_task, process, b_grid, n_grid,
                            seed_value, range_std, str(oracle_dir)): seed_value
                for seed_value in pending
            }
            for future in as_completed(futures):
                fresh = pd.DataFrame(future.result()).merge(
                    static, on=["process", "n", "B"]
                )
                fresh["risk_proxy_descriptive"] = (
                    fresh["quantization_distortion"] + fresh["input_coarsening_bound"]
                    + fresh["est_w1"]
                )
                frame = pd.concat([frame, fresh], ignore_index=True)
                frame.to_csv(output_csv, index=False)
    return frame.sort_values(["process", "n", "B", "seed"]).reset_index(drop=True)


def _fit_nonnegative_scale(x: np.ndarray, y: np.ndarray) -> float:
    denominator = float(np.dot(x, x))
    return max(0.0, float(np.dot(x, y) / denominator)) if denominator > 0 else 0.0


def _shape_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    shapes = {
        "R_Psi_n": lambda frame: frame["R"] * frame["psi_n"],
        "B_k_half_n_half": lambda frame: frame["legacy_k"],
        "B_k_plus_1_half_n_half": lambda frame: frame["legacy_k1"],
    }
    for process_name, sub in summary.groupby("process"):
        n_rank = {value: i for i, value in enumerate(sorted(sub["n"].unique()))}
        b_rank = {value: i for i, value in enumerate(sorted(sub["B"].unique()))}
        train_mask = np.array([
            (n_rank[n] + b_rank[b]) % 2 == 0 for n, b in zip(sub["n"], sub["B"])
        ])
        train, test = sub[train_mask], sub[~train_mask]
        for name, shape in shapes.items():
            x_train = np.asarray(shape(train), dtype=float)
            x_test = np.asarray(shape(test), dtype=float)
            y_train = train["est_w1_mean"].to_numpy()
            y_test = test["est_w1_mean"].to_numpy()
            scale = _fit_nonnegative_scale(x_train, y_train)
            residual = scale * x_test - y_test
            rows.append({
                "process": process_name, "shape": name, "scale": scale,
                "train_points": len(train), "heldout_points": len(test),
                "heldout_rmse": float(np.sqrt(np.mean(residual ** 2))),
                "heldout_mae": float(np.mean(np.abs(residual))),
                "heldout_nrmse": float(
                    np.sqrt(np.mean(residual ** 2))
                    / max(np.sqrt(np.mean(y_test ** 2)), np.finfo(float).tiny)
                ),
                "claim_status": "descriptive_only",
            })
    return pd.DataFrame(rows)


def _continuous_bstar(B: np.ndarray, risk: np.ndarray) -> tuple[float, str]:
    order = np.argsort(B)
    B, risk = np.asarray(B)[order], np.asarray(risk)[order]
    center = int(np.argmin(risk))
    lo, hi = max(0, center - 2), min(len(B), center + 3)
    if hi - lo < 3:
        return float(B[center]), "grid_fallback"
    x = np.log(B[lo:hi])
    coefficient = np.polyfit(x, risk[lo:hi], 2)
    if coefficient[0] <= 0:
        return float(B[center]), "grid_fallback"
    optimum = float(np.exp(-coefficient[1] / (2.0 * coefficient[0])))
    if not B[lo] <= optimum <= B[hi - 1]:
        return float(B[center]), "grid_fallback"
    return optimum, "local_quadratic_logB"


def _bstar_analysis(runs: pd.DataFrame, bootstrap: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(bootstrap["seed"])
    replicates = int(bootstrap["replicates"])
    alpha = 1.0 - float(bootstrap["confidence"])
    rows = []
    for (process_name, n), sub in runs.groupby(["process", "n"]):
        means = sub.groupby("B", as_index=False)["risk_proxy_descriptive"].mean()
        estimate, method = _continuous_bstar(
            means["B"].to_numpy(), means["risk_proxy_descriptive"].to_numpy()
        )
        seeds = sorted(sub["seed"].unique())
        boot = []
        for _ in range(replicates):
            sampled = rng.choice(seeds, size=len(seeds), replace=True)
            pieces = [sub[sub["seed"] == seed] for seed in sampled]
            draw = pd.concat(pieces).groupby("B", as_index=False)[
                "risk_proxy_descriptive"
            ].mean()
            value, _ = _continuous_bstar(
                draw["B"].to_numpy(), draw["risk_proxy_descriptive"].to_numpy()
            )
            boot.append(value)
        rows.append({
            "process": process_name, "n": int(n), "B_hat": estimate,
            "B_hat_ci_lower": float(np.quantile(boot, alpha / 2.0)),
            "B_hat_ci_upper": float(np.quantile(boot, 1.0 - alpha / 2.0)),
            "method": method, "bootstrap_replicates": replicates,
            "claim_status": "descriptive_only",
        })
    bstars = pd.DataFrame(rows)
    scaling_rows = []
    order_by_process = runs.groupby("process")["order"].first().to_dict()
    for process_name, sub in bstars.groupby("process"):
        slope = float(np.polyfit(np.log(sub["n"]), np.log(sub["B_hat"]), 1)[0])
        order = int(order_by_process[process_name])
        scaling_rows.append({
            "process": process_name, "observed_log_slope": slope,
            "reference_1_over_d_plus_2": 1.0 / (order + 2.0),
            "claim_status": "descriptive_only",
        })
    return bstars, pd.DataFrame(scaling_rows)


def run_e1b(config: dict, output: Path) -> dict:
    e2 = _read_e2_verdict(config)
    seeds = _seed_grid(config["seeds"])
    all_rows = None
    output_csv = output / "runs.csv"
    if output_csv.exists():
        all_rows = pd.read_csv(output_csv)
    for process in config["processes"]:
        spec = process["B_grid"]
        maximum = e2["ar2_B_in_cap"] if spec.get("max_B_from_e2_cap") else spec["max_B"]
        b_grid = _eighth_octave_grid(spec["min_B"], maximum)
        all_rows = _descriptive_rows(
            process, b_grid, config["n_grid"], seeds, config["range_std"],
            output_csv, output / "oracles", int(config.get("workers", 1)),
            existing=all_rows,
        )
    summary = all_rows.groupby(["process", "n", "B"], as_index=False).agg(
        est_w1_mean=("est_w1", "mean"), est_w1_std=("est_w1", "std"),
        R=("R", "first"), psi_n=("psi_n", "first"),
        psi_bound=("psi_bound", "first"), phi_n=("phi_n", "first"),
        risk_proxy_mean=("risk_proxy_descriptive", "mean"),
        legacy_k=("legacy_shape_k_half", "first"),
        legacy_k1=("legacy_shape_k_plus_1_half", "first"),
    )
    summary.to_csv(output / "summary.csv", index=False)
    comparison = _shape_comparison(summary)
    comparison.to_csv(output / "shape_comparison_heldout.csv", index=False)
    bstars, scaling = _bstar_analysis(all_rows, config["bstar_analysis"])
    bstars.to_csv(output / "bstars_descriptive.csv", index=False)
    scaling.to_csv(output / "bstar_scaling_descriptive.csv", index=False)
    return {"experiment": "E-1b", "completed": True, "passed": True,
            "classification": "DESCRIPTIVE_COMPLETED", "raw_runs": len(all_rows),
            "summary_points": len(summary), "claims": "descriptive_only",
            "engine": "full_ar_path_nested_prefix",
            "shape_comparison": comparison.to_dict("records"),
            "bstar_scaling": scaling.to_dict("records")}


def run_e1c(config: dict, output: Path) -> dict:
    source = pd.read_csv(_path_from_root(config["source_e1b_csv"]))
    simulation = config["simulation"]
    e2 = _read_e2_verdict(config)
    test_csv = output / "test_process_runs.csv"
    test_rows = pd.read_csv(test_csv) if test_csv.exists() else None
    seeds = _seed_grid(simulation["seeds"])
    source_names = set(source["process"].unique())
    reused_test_processes = []
    for process in config["test_processes"]:
        if process["order"] == 1:
            spec = simulation["ar1_B_grid"]
            b_grid = _eighth_octave_grid(spec["min_B"], spec["max_B"])
        else:
            spec = simulation["ar2_B_grid"]
            b_grid = _eighth_octave_grid(spec["min_B"], e2["ar2_B_in_cap"])
        if process["name"] in source_names:
            reused_test_processes.append(process["name"])
            continue
        test_rows = _descriptive_rows(
            process, b_grid, simulation["n_grid"], seeds, simulation["range_std"],
            test_csv, output / "oracles", int(simulation.get("workers", 1)),
            existing=test_rows,
        )
    keep_names = {config["calibration"]["process"]}
    keep_names.update(p["name"] for p in config["test_processes"])
    pieces = [source[source["process"].isin(keep_names)]]
    if test_rows is not None and len(test_rows):
        pieces.append(test_rows)
    combined = pd.concat(pieces, ignore_index=True).drop_duplicates(
        ["process", "n", "B", "seed"], keep="last"
    )
    aggregate = combined.groupby(["process", "n", "B"], as_index=False).agg(
        est_w1=("est_w1", "mean"), psi_n=("psi_n", "first"), R=("R", "first"),
        quantization_distortion=("quantization_distortion", "first"),
        input_coarsening_bound=("input_coarsening_bound", "first"),
        observed_risk=("risk_proxy_descriptive", "mean"),
    )
    calibration = aggregate[aggregate["process"] == config["calibration"]["process"]].copy()
    n_values = sorted(calibration["n"].unique())
    fit_ns = set(n_values[::2])
    fit = calibration[calibration["n"].isin(fit_ns)]
    validation = calibration[~calibration["n"].isin(fit_ns)]
    x = fit["R"] * fit["psi_n"]
    y = fit["est_w1"]
    c_fit = _fit_nonnegative_scale(x.to_numpy(), y.to_numpy())
    validation_prediction = c_fit * validation["R"] * validation["psi_n"]
    validation_residual = validation_prediction - validation["est_w1"]
    validation_rmse = float(np.sqrt(np.mean(validation_residual ** 2)))
    validation_nrmse = float(
        validation_rmse
        / max(np.sqrt(np.mean(validation["est_w1"] ** 2)), np.finfo(float).tiny)
    )
    c_cal = _fit_nonnegative_scale(
        (calibration["R"] * calibration["psi_n"]).to_numpy(),
        calibration["est_w1"].to_numpy(),
    )
    calibration_report = pd.DataFrame([{
        "fit_form": config["calibration"]["form"], "C_fit_train": c_fit,
        "C_refit_all_calibration": c_cal,
        "fit_n": json.dumps([int(value) for value in sorted(fit_ns)]),
        "validation_n": json.dumps([
            int(value) for value in sorted(set(n_values) - fit_ns)
        ]),
        "validation_rmse": validation_rmse, "validation_nrmse": validation_nrmse,
        "claim_status": "descriptive_only",
    }])
    calibration_report.to_csv(output / "calibration_validation.csv", index=False)
    locked_c = _read_yaml(_path_from_root(config["constants"]))["main_theorem"]["C_proved"]
    if not np.isclose(4.0, locked_c):
        raise RuntimeError("C_proved changed during E-1c")
    aggregate["selector_bound"] = (
        aggregate["quantization_distortion"] + aggregate["input_coarsening_bound"]
        + c_cal * aggregate["R"] * aggregate["psi_n"]
    )
    selection_rows = []
    test_names = [p["name"] for p in config["test_processes"]]
    for (process_name, n), sub in aggregate.groupby(["process", "n"]):
        selected = sub.loc[sub["selector_bound"].idxmin()]
        oracle = sub.loc[sub["observed_risk"].idxmin()]
        regret = (selected["observed_risk"] - oracle["observed_risk"]) / oracle["observed_risk"]
        selection_rows.append({
            "process": process_name, "n": int(n), "B_selected": int(selected["B"]),
            "B_oracle": int(oracle["B"]), "regret": float(regret),
            "split": ("calibration" if process_name == config["calibration"]["process"]
                      else "test" if process_name in test_names else "validation"),
        })
    selections = pd.DataFrame(selection_rows)
    selections.to_csv(output / "regret.csv", index=False)
    aggregate.to_csv(output / "selection_curves.csv", index=False)
    test = selections[selections["split"] == "test"]
    limitation_rows = []
    for process_name, group in test.groupby("process"):
        fraction = float((group["regret"] > config["regret_limitation_threshold"]).mean())
        limitation_rows.append({
            "process": process_name, "fraction_n_above_threshold": fraction,
            "persistent": fraction >= config["persistent_fraction_for_limitation"],
        })
    limitation_frame = pd.DataFrame(limitation_rows)
    limitation_frame.to_csv(output / "limitation_check.csv", index=False)
    limitation = bool(len(limitation_frame) and limitation_frame["persistent"].any())
    return {
        "experiment": "E-1c", "completed": True, "passed": True,
        "classification": "DESCRIPTIVE_COMPLETED",
        "C_calibrated": c_cal, "C_proved_unchanged": float(locked_c),
        "validation_nrmse": validation_nrmse,
        "reused_e1b_test_processes": reused_test_processes,
        "test_mean_regret": float(test["regret"].mean()),
        "test_max_regret": float(test["regret"].max()),
        "limitation_required": limitation,
        "limitation_threshold": config["regret_limitation_threshold"],
    }


def _smoke_config(config: dict, constants: dict, smoke_root: Path,
                  workers: int | None) -> tuple[dict, dict]:
    config = copy.deepcopy(config)
    constants = copy.deepcopy(constants)
    config["run_id"] += "_smoke"
    config["status"] = "smoke_non_judgmental"
    experiment = config["experiment"]
    e2_verdict = smoke_root / "e2_oracle" / "verdict.json"
    if experiment == "e2_oracle":
        config["ar1"].update({"B_in": 4, "B_out": 8, "quadrature_orders": [128, 256]})
        config["ar2"].update({
            "profile_B_in": 4, "profile_B_out": 8,
            "rectangle_check_B_in": 2, "rectangle_check_B_out": 4,
            "target_B_in": 8, "target_B_out": 16, "qmc_samples": 16384,
        })
    elif experiment == "e1a_tightness":
        constants["e1a"]["M_grid"] = [16]
        constants["e1a"]["n_grid"] = [1024]
        config["seeds"]["count"] = 3
        config["context_distributions"] = ["uniform"]
        config["criteria"]["family_size"] = 2
        config["prerequisite"] = str(e2_verdict)
    elif experiment == "e3_output_vocab":
        config["input_grid"]["B_in"] = 4
        config["output_grid"].update({"min_B": 8, "max_B": 12, "reference_B": 16})
        config["n_grid"] = [256]
        config["seeds"]["count"] = 3
        config["prerequisite"] = str(smoke_root / "e1a_tightness" / "verdict.json")
    elif experiment == "e1b_ar_descriptive":
        config["n_grid"] = [256, 512]
        config["seeds"]["count"] = 2
        config["workers"] = workers or 1
        config["bstar_analysis"]["replicates"] = 20
        config["processes"][0]["B_grid"].update({"min_B": 8, "max_B": 12})
        config["processes"][1]["B_grid"]["min_B"] = 8
        config["prerequisite"] = str(smoke_root / "e3_output_vocab" / "verdict.json")
        config["e2_verdict"] = str(e2_verdict)
    elif experiment == "e1c_selection_regret":
        config["simulation"]["n_grid"] = [256, 512]
        config["simulation"]["seeds"]["count"] = 2
        config["simulation"]["workers"] = workers or 1
        config["simulation"]["ar1_B_grid"].update({"min_B": 8, "max_B": 12})
        config["simulation"]["ar2_B_grid"]["min_B"] = 8
        config["prerequisite"] = str(smoke_root / "e1b_ar_descriptive" / "verdict.json")
        config["source_e1b_csv"] = str(smoke_root / "e1b_ar_descriptive" / "runs.csv")
        config["e2_verdict"] = str(e2_verdict)
    return config, constants


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--source-git-hash", required=True)
    parser.add_argument("--output")
    parser.add_argument("--smoke", action="store_true",
                        help="run a reduced non-judgmental grid")
    parser.add_argument("--workers", type=int,
                        help="override descriptive full-path worker count")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_git_hash):
        raise ValueError("--source-git-hash must be a full 40-character Git SHA-1")
    config_path = (ROOT / args.config).resolve()
    registered_config = _read_yaml(config_path)
    config = copy.deepcopy(registered_config)
    constants_path = _path_from_root(config["constants"]).resolve()
    constants = _read_yaml(constants_path)
    _validate_locked_criteria(config, constants)
    if args.workers is not None:
        if args.workers <= 0:
            raise ValueError("--workers must be positive")
        if config["experiment"] == "e1b_ar_descriptive":
            config["workers"] = args.workers
        elif config["experiment"] == "e1c_selection_regret":
            config["simulation"]["workers"] = args.workers
    if args.smoke:
        smoke_names = {
            "e2_oracle": "e2_oracle", "e1a_tightness": "e1a_tightness",
            "e3_output_vocab": "e3_output_vocab", "e1b_ar_descriptive": "e1b_ar_descriptive",
            "e1c_selection_regret": "e1c_selection_regret",
        }
        default_output = ROOT / "runs" / "smoke" / smoke_names[config["experiment"]]
        output = Path(args.output).resolve() if args.output else default_output
        config, constants = _smoke_config(config, constants, output.parent, args.workers)
        execution_mode = "smoke"
    else:
        output = _path_from_root(args.output or config["output_dir"]).resolve()
        execution_mode = "authoritative"
    output.mkdir(parents=True, exist_ok=True)
    lock_handle = (output / ".run.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"another process owns the run directory lock: {output}") from exc
    if (output / "verdict.json").exists():
        raise RuntimeError(f"verdict already exists; refusing to overwrite {output}")
    prerequisite = _require_prerequisite(config)
    manifest = _begin_manifest(
        config_path, registered_config, config, constants_path, constants, output,
        args.source_git_hash, execution_mode, prerequisite,
    )
    try:
        if config["experiment"] == "e2_oracle":
            verdict = run_e2(config, constants, output)
        elif config["experiment"] == "e1a_tightness":
            verdict = run_e1a(config, constants, output)
        elif config["experiment"] == "e3_output_vocab":
            verdict = run_e3(config, output)
        elif config["experiment"] == "e1b_ar_descriptive":
            verdict = run_e1b(config, output)
        elif config["experiment"] == "e1c_selection_regret":
            verdict = run_e1c(config, output)
        else:
            raise ValueError(config["experiment"])
    except Exception as exc:
        verdict = {"experiment": config["experiment"], "completed": False,
                   "passed": False, "classification": "RUNTIME_ERROR",
                   "error": repr(exc)}
        _finish_manifest(output, manifest, verdict)
        raise
    _finish_manifest(output, manifest, verdict)
    print(json.dumps(verdict, indent=2, sort_keys=True))
    return 0 if verdict.get("passed", False) else 2


if __name__ == "__main__":
    raise SystemExit(main())
