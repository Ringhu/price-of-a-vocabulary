#!/usr/bin/env python3
"""B6 paired summaries, bootstrap intervals, and mechanical check on the primary contrast."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results/b6"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def bootstrap_stat(values: np.ndarray, statistic: str, rng: np.random.Generator, replicates: int = 10000) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    if statistic == "median":
        function = np.median
    elif statistic == "mean":
        function = np.mean
    elif statistic == "p90":
        function = lambda x: np.quantile(x, 0.9)
    else:
        raise RuntimeError(statistic)
    point = float(function(values))
    draws = np.empty(replicates, dtype=float)
    for index in range(replicates):
        draws[index] = function(values[rng.integers(0, len(values), size=len(values))])
    low, high = np.quantile(draws, [0.025, 0.975])
    return point, float(low), float(high)


def series_gate_values(psi: pd.DataFrame, selector: pd.DataFrame) -> pd.DataFrame:
    q1_psi = psi[psi["q"] == 1]
    blocked = q1_psi[q1_psi["scheme"] == "blocked"].set_index(["dataset", "series", "B"])["Psi_hat"]
    random = q1_psi[q1_psi["scheme"] == "random"].groupby(
        ["dataset", "series", "B"]
    )["Psi_hat"].median()
    ratios = (blocked / random).rename("ratio").reset_index()
    psi_ratio = ratios.groupby(["dataset", "series"])["ratio"].median().rename("psi_ratio_s")

    q1_selector = selector[selector["q"] == 1]
    blocked_selector = q1_selector[q1_selector["scheme"] == "blocked"].set_index(
        ["dataset", "series"]
    )[["selected_B", "relative_regret"]]
    random_selector = q1_selector[q1_selector["scheme"] == "random"].copy()
    random_selector = random_selector.join(
        blocked_selector.rename(columns={
            "selected_B": "blocked_B", "relative_regret": "blocked_regret",
        }), on=["dataset", "series"], validate="many_to_one",
    )
    random_selector["b_shift"] = np.log2(
        random_selector["selected_B"].to_numpy(float) / random_selector["blocked_B"].to_numpy(float)
    )
    random_selector["regret_gap"] = (
        random_selector["relative_regret"] - random_selector["blocked_regret"]
    )
    shifts = random_selector.groupby(["dataset", "series"])["b_shift"].median().rename("b_shift_s")
    gaps = random_selector.groupby(["dataset", "series"])["regret_gap"].median().rename("regret_gap_s")
    output = pd.concat([psi_ratio, shifts, gaps], axis=1).reset_index()
    if len(output) != 107:
        raise RuntimeError(f"expected 107 B6 series gate rows, found {len(output)}")
    return output


def dataset_gate_summary(series_values: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset, group in series_values.groupby("dataset", sort=True):
        rng = np.random.default_rng(20260717)
        results = {}
        for column in ["psi_ratio_s", "b_shift_s", "regret_gap_s"]:
            results[column] = bootstrap_stat(group[column].to_numpy(float), "median", rng)
        G1 = results["psi_ratio_s"][0] >= 1.25 and results["psi_ratio_s"][1] > 1.0
        G2 = results["b_shift_s"][0] >= 1.0 and results["b_shift_s"][1] > 0.0
        G3 = results["regret_gap_s"][0] > 0.0 and results["regret_gap_s"][1] > 0.0
        rows.append({
            "dataset": dataset, "n_series": int(len(group)),
            "psi_ratio_median": results["psi_ratio_s"][0],
            "psi_ratio_ci_low": results["psi_ratio_s"][1], "psi_ratio_ci_high": results["psi_ratio_s"][2],
            "b_shift_median": results["b_shift_s"][0],
            "b_shift_ci_low": results["b_shift_s"][1], "b_shift_ci_high": results["b_shift_s"][2],
            "regret_gap_median": results["regret_gap_s"][0],
            "regret_gap_ci_low": results["regret_gap_s"][1], "regret_gap_ci_high": results["regret_gap_s"][2],
            "G1": bool(G1), "G2": bool(G2), "G3": bool(G3),
            "all_G1_G2_G3": bool(G1 and G2 and G3),
            "ci_label": "exploratory" if dataset == "ETTh1" else "series_bootstrap",
        })
    output = pd.DataFrame(rows)
    followup_trigger = bool(int(output["all_G1_G2_G3"].sum()) >= 2)
    output["followup_trigger"] = followup_trigger
    return output


def sensitivity_summary(psi: pd.DataFrame, selector: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    selector_series = selector.groupby(["dataset", "series", "q", "scheme"], as_index=False).agg(
        relative_regret=("relative_regret", "median"), selected_B=("selected_B", "median"),
        oracle_increment=("q_oracle_relative_increment_vs_q1", "first"),
    )
    rows = []
    for (dataset, q, scheme), group in selector_series.groupby(["dataset", "q", "scheme"], sort=True):
        rng = np.random.default_rng(20260717 + int(q) + (0 if scheme == "random" else 100))
        for metric in ["relative_regret", "selected_B", "oracle_increment"]:
            for statistic in ["median", "mean", "p90"]:
                point, low, high = bootstrap_stat(group[metric].to_numpy(float), statistic, rng)
                rows.append({
                    "dataset": dataset, "q": int(q), "scheme": scheme, "metric": metric,
                    "statistic": statistic, "point": point, "ci_low": low, "ci_high": high,
                    "n_series": int(len(group)),
                })

    comparison_rows = []
    psi_offset_mean = psi.groupby(
        ["dataset", "series", "q", "B", "scheme", "fold_seed"], as_index=False
    )["Psi_hat"].mean()
    for (dataset, series, q), group in psi_offset_mean.groupby(["dataset", "series", "q"], sort=True):
        blocked = group[group["scheme"] == "blocked"].sort_values("B")
        random = group[group["scheme"] == "random"].groupby("B", as_index=False)["Psi_hat"].median().sort_values("B")
        correlation = float(stats.spearmanr(blocked["Psi_hat"], random["Psi_hat"]).statistic)
        selected = selector[
            (selector["dataset"] == dataset) & (selector["series"] == series) & (selector["q"] == q)
        ]
        blocked_B = int(selected[selected["scheme"] == "blocked"]["selected_B"].iloc[0])
        random_B = selected[selected["scheme"] == "random"]["selected_B"].to_numpy(int)
        comparison_rows.append({
            "dataset": dataset, "series": series, "q": int(q),
            "psi_rank_correlation": correlation,
            "blocked_selected_B": blocked_B,
            "selected_B_disagreement_rate": float(np.mean(random_B != blocked_B)),
        })
    return pd.DataFrame(rows), pd.DataFrame(comparison_rows)


def synth_summary(synth: pd.DataFrame) -> pd.DataFrame:
    population = synth[synth["kind"] == "population"].drop_duplicates(
        ["process", "n", "B", "q"]
    ).set_index(["process", "n", "B", "q"])["Psi_hat"]
    rows = []
    for key, group in synth.groupby(["process", "n", "B", "variant", "kind", "q"], sort=True):
        process, n, B, variant, kind, q = key
        values = group["Psi_hat"].to_numpy(float)
        reference = float(population.loc[(process, n, B, q)])
        ratios = values / reference
        low, high = np.quantile(ratios, [0.025, 0.975])
        rows.append({
            "process": process, "n": int(n), "B": int(B), "variant": variant,
            "kind": kind, "q": int(q), "n_rows": int(len(group)),
            "Psi_hat_median": float(np.median(values)),
            "ratio_to_population_median": float(np.median(ratios)),
            "ratio_to_population_ci_low": float(low), "ratio_to_population_ci_high": float(high),
        })
    return pd.DataFrame(rows)


def analyze(input_dir: Path) -> dict:
    paths = {
        "psi": input_dir / "b6_real_psi.csv", "risk": input_dir / "b6_real_risk_offset.csv",
        "selector": input_dir / "b6_real_selector.csv", "synth": input_dir / "b6_synth.csv",
        "manifest": input_dir / "b6_manifest.json",
    }
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(path)
    identity_types = {"dataset": str, "series": str}
    psi = pd.read_csv(paths["psi"], dtype={**identity_types, "scheme": str}, low_memory=False)
    risk = pd.read_csv(paths["risk"], dtype=identity_types, low_memory=False)
    selector = pd.read_csv(
        paths["selector"], dtype={**identity_types, "scheme": str}, low_memory=False
    )
    synth = pd.read_csv(paths["synth"], dtype={"process": str, "variant": str, "kind": str}, low_memory=False)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    actual = {
        "b6_real_psi.csv": len(psi), "b6_real_risk_offset.csv": len(risk),
        "b6_real_selector.csv": len(selector), "b6_synth.csv": len(synth),
    }
    expected = {"b6_real_psi.csv": 822616, "b6_real_risk_offset.csv": 26536, "b6_real_selector.csv": 16585, "b6_synth.csv": 6480}
    if actual != expected:
        raise RuntimeError(f"B6 raw row mismatch: {actual}")
    if (psi["status"] != "ok").any() or (risk["status"] != "ok").any() or (selector["status"] != "ok").any() or (synth["status"] != "ok").any():
        raise RuntimeError("B6 contains non-ok rows")

    series_values = series_gate_values(psi, selector)
    gate = dataset_gate_summary(series_values)
    sensitivity, comparisons = sensitivity_summary(psi, selector)
    synthetic = synth_summary(synth)
    atomic_csv(series_values, input_dir / "b6_series_gate_values.csv")
    atomic_csv(gate, input_dir / "b6_gate_summary.csv")
    atomic_csv(sensitivity, input_dir / "b6_dataset_summary.csv")
    atomic_csv(comparisons, input_dir / "b6_series_sensitivity.csv")
    atomic_csv(synthetic, input_dir / "b6_synth_summary.csv")

    pair_hash_ok = bool(
        psi.groupby(["dataset", "series", "q", "offset"])["pair_indices_sha256"].nunique().eq(1).all()
    )
    assignment_unique = bool(
        psi[psi["scheme"] == "random"].groupby(
            ["dataset", "series", "q", "offset", "B"]
        )["assignment_sha256"].nunique().eq(30).all()
    )
    test_hash_ok = bool(risk.groupby(["dataset", "series"])["test_set_sha256"].nunique().eq(1).all())
    n_pair_accounting = bool(
        risk.groupby(["dataset", "series", "q"])["n_pairs"].sum().groupby(level=[0, 1]).nunique().ge(1).all()
    )
    finite = bool(
        np.isfinite(psi["Psi_hat"]).all() and np.isfinite(risk["raw_CRPS"]).all() and
        np.isfinite(selector["relative_regret"]).all() and (psi["Psi_hat"] >= 0).all() and
        (risk["raw_CRPS"] >= 0).all()
    )
    checks = {
        "actual_rows": actual, "zero_error_rows": True,
        "pair_indices_shared_random_blocked": pair_hash_ok,
        "random_30_assignment_hashes_unique": assignment_unique,
        "test_set_hash_shared_across_q_scheme_B": test_hash_ok,
        "pair_count_accounting_present": n_pair_accounting,
        "probability_sum_max_abs_error": float(risk["probability_sum_max_abs_error"].max()),
        "finite_nonnegative_metrics": finite,
        "followup_trigger": bool(gate["followup_trigger"].iloc[0]),
        "bug_audit_ratio_outside_0.5_2": bool(
            ((series_values["psi_ratio_s"] < 0.5) | (series_values["psi_ratio_s"] > 2.0)).any()
        ),
    }
    manifest["sha256"]["analyzer"] = sha256(Path(__file__))
    manifest["analysis"] = checks
    manifest["analysis_outputs"] = {
        name: sha256(input_dir / name) for name in [
            "b6_series_gate_values.csv", "b6_gate_summary.csv", "b6_dataset_summary.csv",
            "b6_series_sensitivity.csv", "b6_synth_summary.csv",
        ]
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (input_dir / "b6_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    print(json.dumps(analyze(args.input.resolve()), indent=2))


if __name__ == "__main__":
    main()
