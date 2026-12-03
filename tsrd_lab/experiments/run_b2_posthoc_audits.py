#!/usr/bin/env python3
"""Post-hoc descriptive audits of the frozen TokenScore selector.

Audit 1 (c ablation).  Rescore the frozen E-5 full-prefix component table
score(B) = D_hat_out + c * R_hat * Psi_hat_n with
c in {0.1 (frozen calibrated), 4.0 (raw theorem constant),
4/(1+2*Lambda_hat) (theorem constant after normalizing the tied-grid
distortion coefficient 1+2*Lambda to one)}.  Lambda_hat = |lag-1
autocorrelation| of the E-5 training prefix: for a stationary AR(1) the
W1 contraction coefficient is lambda = |phi| = |rho_1|, which is the
coherent plug-in for the order-1 count estimator used throughout.

Audit 2 (cross-fit D_hat).  Replace the full-sample training
reconstruction error D_hat_out with a deterministic blocked five-fold
cross-fitted D_cf (tokenizer refit per fold on the concatenation of the
other four chronological blocks), keeping R_hat and Psi_hat_n at their
frozen full-sample values (primary arm), plus a fully out-of-fold
secondary arm that cross-fits all three score components.

Every reselection is priced on the frozen B2 outer CRPS surface, so the
regrets are directly comparable to the seven frozen B2 arms.  Both audits
are outside the frozen protocol and are reported as descriptive.
All frozen artifacts are read-only inputs.  Before any variant is
written, anchor checks require that (a) recomputed full-sample
components match the frozen real_runs.csv, (b) c=0.1 reproduces all 107
frozen full-prefix selections, and (c) the priced c=0.1 regrets match
the frozen B2 TokenScore arm.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tsrd_lab"))
sys.path.insert(0, str(ROOT / "tsrd_lab" / "experiments"))

import run_e5_e11_tokenscore as e5  # noqa: E402  (frozen E-5 machinery, reused verbatim)

DEFAULT_E5_CONFIG = ROOT / "tsrd_lab/configs/e5_e11_tokenscore.yaml"
DEFAULT_E5_OUTPUT = Path("/PATH/TO/WORKSPACE/e5_e11_tokenscore_v1")
DEFAULT_B2_OUTPUT = Path("/PATH/TO/WORKSPACE/b_experiments/b2")
DEFAULT_OUTPUT = Path("/PATH/TO/WORKSPACE/b_experiments/b2_posthoc_audits")
FOLDS = 5
C_FROZEN = 0.1
C_THEORY = 4.0
STRING_COLUMNS = {"dataset": str, "series": str}


def lag1_autocorr(values: np.ndarray) -> float:
    centered = values - values.mean()
    denominator = float(centered @ centered)
    if denominator <= 0:
        raise RuntimeError("degenerate series: zero variance training prefix")
    return float((centered[:-1] @ centered[1:]) / denominator)


def block_bounds(n: int, folds: int) -> list[int]:
    return [n * fold // folds for fold in range(folds + 1)]


def crossfit_components(x_train: np.ndarray, B: int) -> dict:
    bounds = block_bounds(len(x_train), FOLDS)
    d_cf = 0.0
    oof_score = 0.0
    fold_d = []
    for fold in range(FOLDS):
        low, high = bounds[fold], bounds[fold + 1]
        held = x_train[low:high]
        fit_values = np.concatenate([x_train[:low], x_train[high:]])
        tokenizer = e5.tail_binner(fit_values, B)
        tokens_held = tokenizer.encode(held)
        decoded = tokenizer.decode(tokens_held)
        d_fold = float(np.mean(np.abs(held - decoded)))
        psi_fold = e5.occupancy_psi(tokens_held, B, 1)
        r_fold = float(tokenizer.R * tokenizer.scale)
        weight = len(held) / len(x_train)
        d_cf += weight * d_fold
        oof_score += weight * (d_fold + C_FROZEN * r_fold * psi_fold)
        fold_d.append(d_fold)
    return {
        "D_cf5": d_cf,
        "score_oof": oof_score,
        "D_cf5_fold_min": float(min(fold_d)),
        "D_cf5_fold_max": float(max(fold_d)),
    }


def recompute_full_components(x_train: np.ndarray, B: int) -> dict:
    tokenizer = e5.tail_binner(x_train, B)
    tokens = tokenizer.encode(x_train)
    decoded = tokenizer.decode(tokens)
    return {
        "D_full_recomputed": float(np.mean(np.abs(x_train - decoded))),
        "R_full_recomputed": float(tokenizer.R * tokenizer.scale),
        "Psi_full_recomputed": e5.occupancy_psi(tokens, B, 1),
    }


def price_selection(surface: pd.DataFrame, selected_B: int) -> dict:
    oracle_B = e5.choose_B(surface, "raw_CRPS")
    selected = float(surface.loc[surface["B"] == selected_B, "raw_CRPS"].iloc[0])
    oracle = float(surface.loc[surface["B"] == oracle_B, "raw_CRPS"].iloc[0])
    return {
        "selected_B": int(selected_B),
        "oracle_B": int(oracle_B),
        "selected_CRPS": selected,
        "oracle_CRPS": oracle,
        "relative_CRPS_regret": float((selected - oracle) / oracle),
        "exact_oracle_selection": bool(selected_B == oracle_B),
    }


def summarize(frame: pd.DataFrame, audit: str, variant: str, dataset: str,
              extra: dict | None = None) -> dict:
    regrets = frame["relative_CRPS_regret"].to_numpy(dtype=float)
    row = {
        "audit": audit,
        "variant": variant,
        "dataset": dataset,
        "n_series": int(len(frame)),
        "median_regret": float(np.median(regrets)),
        "q25_regret": float(np.quantile(regrets, 0.25)),
        "q75_regret": float(np.quantile(regrets, 0.75)),
        "mean_regret": float(np.mean(regrets)),
        "max_regret": float(np.max(regrets)),
        "fraction_exact_oracle": float(frame["exact_oracle_selection"].mean()),
    }
    if "spearman_score_vs_outer" in frame.columns:
        row["median_spearman_score_vs_outer"] = float(
            frame["spearman_score_vs_outer"].median()
        )
    if extra:
        row.update(extra)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e5-config", type=Path, default=DEFAULT_E5_CONFIG)
    parser.add_argument("--e5-output", type=Path, default=DEFAULT_E5_OUTPUT)
    parser.add_argument("--b2-output", type=Path, default=DEFAULT_B2_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    cfg = e5.read_yaml(args.e5_config)
    holdout = float(cfg["evaluation"]["holdout_fraction"])
    B_grid = list(map(int, cfg["tokenizer_candidates"]["B"]))

    inputs = {
        "e5_config": args.e5_config,
        "e5_real_runs": args.e5_output / "real_runs.csv",
        "e5_real_decisions": args.e5_output / "real_decisions.csv",
        "e5_calibrated_c": args.e5_output / "calibrated_c.json",
        "b2_outer_raw": args.b2_output / "b2_outer_raw.csv",
        "b2_decisions_raw": args.b2_output / "b2_decisions_raw.csv",
    }
    for name, path in inputs.items():
        if not path.exists():
            raise FileNotFoundError(f"missing frozen input {name}: {path}")
    input_hashes = {name: e5.sha256(path) for name, path in inputs.items()}

    calibrated = json.loads(inputs["e5_calibrated_c"].read_text(encoding="utf-8"))
    if float(calibrated["selected_c"]) != C_FROZEN:
        raise RuntimeError("frozen E-5 calibrated c is not 0.1")

    runs = pd.read_csv(inputs["e5_real_runs"], dtype=STRING_COLUMNS)
    full = runs[np.isclose(runs["train_fraction"], 1.0) & (runs["status"] == "ok")].copy()
    if len(full) != 107 * len(B_grid):
        raise RuntimeError(f"expected {107 * len(B_grid)} frozen full-prefix rows, found {len(full)}")

    decisions = pd.read_csv(inputs["e5_real_decisions"], dtype=STRING_COLUMNS)
    frozen_full = decisions[np.isclose(decisions["train_fraction"], 1.0)]
    frozen_selected = {
        (row.dataset, row.series): int(row.selected_B) for row in frozen_full.itertuples()
    }
    if len(frozen_selected) != 107:
        raise RuntimeError("expected 107 frozen full-prefix decisions")

    outer = pd.read_csv(inputs["b2_outer_raw"], dtype=STRING_COLUMNS)
    if not (outer["status"] == "ok").all():
        raise RuntimeError("frozen B2 outer surface contains non-ok rows")
    if len(outer) != 107 * len(B_grid):
        raise RuntimeError("frozen B2 outer surface row count drifted")

    b2_decisions = pd.read_csv(inputs["b2_decisions_raw"], dtype=STRING_COLUMNS)
    b2_anchor = b2_decisions[b2_decisions["arm"] == "TokenScore"].set_index(["dataset", "series"])
    if len(b2_anchor) != 107:
        raise RuntimeError("frozen B2 TokenScore arm does not cover 107 series")

    series_specs, dataset_evidence = e5.validate_real_datasets(cfg, load_values=True)

    run_rows = []
    ablation_rows = []
    crossfit_rows = []
    check = {"component_max_rel_diff": 0.0, "n_train_mismatch": 0}
    for spec in series_specs:
        key = (spec["dataset"], spec["series"])
        component = full[(full["dataset"] == key[0]) & (full["series"] == key[1])]
        if sorted(component["B"].astype(int)) != B_grid:
            raise RuntimeError(f"frozen component grid incomplete for {key}")
        surface = outer[(outer["dataset"] == key[0]) & (outer["series"] == key[1])]
        if sorted(surface["B"].astype(int)) != B_grid:
            raise RuntimeError(f"frozen outer surface incomplete for {key}")

        x_train, _ = e5.chronological_split(spec["values"], 1.0, holdout)
        n_train_frozen = int(component["n_train"].iloc[0])
        if len(x_train) != n_train_frozen or component["n_train"].nunique() != 1:
            check["n_train_mismatch"] += 1
            raise RuntimeError(f"training prefix length drifted for {key}")

        rho1 = lag1_autocorr(x_train)
        lambda_hat = abs(rho1)
        c_lambda = C_THEORY / (1.0 + 2.0 * lambda_hat)

        merged = component.merge(
            surface[["B", "raw_CRPS"]].rename(columns={"raw_CRPS": "outer_CRPS"}),
            on="B", validate="one_to_one",
        ).sort_values("B").reset_index(drop=True)

        for row_index, row in merged.iterrows():
            B = int(row["B"])
            recomputed = recompute_full_components(x_train, B)
            for frozen_name, recomputed_name in [
                ("D_hat_out", "D_full_recomputed"),
                ("R_raw", "R_full_recomputed"),
                ("Psi_hat_n", "Psi_full_recomputed"),
            ]:
                frozen_value = float(row[frozen_name])
                new_value = recomputed[recomputed_name]
                rel = abs(new_value - frozen_value) / max(abs(frozen_value), 1e-300)
                check["component_max_rel_diff"] = max(check["component_max_rel_diff"], rel)
                if rel > 1e-9:
                    raise RuntimeError(
                        f"recomputed {frozen_name} drifted for {key}, B={B}: "
                        f"{new_value} vs frozen {frozen_value}"
                    )
            cf = crossfit_components(x_train, B)
            merged.loc[row_index, "D_cf5"] = cf["D_cf5"]
            merged.loc[row_index, "score_oof"] = cf["score_oof"]
            merged.loc[row_index, "D_cf5_fold_min"] = cf["D_cf5_fold_min"]
            merged.loc[row_index, "D_cf5_fold_max"] = cf["D_cf5_fold_max"]

        merged["score_c_frozen"] = merged["D_hat_out"] + C_FROZEN * merged["R_times_Psi"]
        merged["score_c_theory4"] = merged["D_hat_out"] + C_THEORY * merged["R_times_Psi"]
        merged["score_c_lambda"] = merged["D_hat_out"] + c_lambda * merged["R_times_Psi"]
        merged["score_cfD"] = merged["D_cf5"] + C_FROZEN * merged["R_times_Psi"]
        merged["lambda_hat"] = lambda_hat
        merged["c_lambda"] = c_lambda
        run_rows.extend(merged.to_dict("records"))

        outer_surface = pd.DataFrame(
            {"B": merged["B"].astype(int), "raw_CRPS": merged["outer_CRPS"]}
        )

        for variant, c_value, column in [
            ("c_frozen_0.1", C_FROZEN, "score_c_frozen"),
            ("c_theory_4.0", C_THEORY, "score_c_theory4"),
            ("c_theory_lambda", c_lambda, "score_c_lambda"),
        ]:
            score_frame = pd.DataFrame(
                {"B": merged["B"].astype(int), "score": merged[column]}
            )
            selected_B = e5.choose_B(score_frame, "score")
            priced = price_selection(outer_surface, selected_B)
            correlation, _ = spearmanr(
                merged[column].to_numpy(), merged["outer_CRPS"].to_numpy()
            )
            ablation_rows.append(
                {
                    "dataset": key[0], "series": key[1], "variant": variant,
                    "c_value": float(c_value), "lambda_hat": lambda_hat,
                    "rho1": rho1, **priced,
                    "spearman_score_vs_outer": float(correlation),
                    "changed_vs_frozen": bool(priced["selected_B"] != frozen_selected[key]),
                }
            )
            if variant == "c_frozen_0.1":
                if priced["selected_B"] != frozen_selected[key]:
                    raise RuntimeError(f"c=0.1 anchor selection drifted for {key}")
                anchor_row = b2_anchor.loc[key]
                if int(anchor_row["selected_B"]) != priced["selected_B"] or not np.isclose(
                    float(anchor_row["relative_CRPS_regret"]),
                    priced["relative_CRPS_regret"], rtol=1e-9, atol=1e-12,
                ):
                    raise RuntimeError(f"B2 TokenScore anchor regret drifted for {key}")

        anchor_B = frozen_selected[key]
        for arm, column in [
            ("tokenscore_full_anchor", "score_c_frozen"),
            ("tokenscore_cfD", "score_cfD"),
            ("tokenscore_oof", "score_oof"),
        ]:
            score_frame = pd.DataFrame(
                {"B": merged["B"].astype(int), "score": merged[column]}
            )
            selected_B = e5.choose_B(score_frame, "score")
            priced = price_selection(outer_surface, selected_B)
            crossfit_rows.append(
                {
                    "dataset": key[0], "series": key[1], "arm": arm, **priced,
                    "agrees_with_anchor": bool(priced["selected_B"] == anchor_B),
                    "log2_B_shift_vs_anchor": float(
                        np.log2(priced["selected_B"] / anchor_B)
                    ),
                }
            )

    run_frame = pd.DataFrame(run_rows)
    ablation_frame = pd.DataFrame(ablation_rows)
    crossfit_frame = pd.DataFrame(crossfit_rows)

    summary_rows = []
    for variant, group in ablation_frame.groupby("variant", sort=False):
        for dataset, chunk in group.groupby("dataset", sort=False):
            summary_rows.append(summarize(chunk, "c_ablation", variant, dataset))
        summary_rows.append(
            summarize(
                group, "c_ablation", variant, "pooled",
                {"n_changed_vs_frozen": int(group["changed_vs_frozen"].sum())},
            )
        )
    for arm, group in crossfit_frame.groupby("arm", sort=False):
        for dataset, chunk in group.groupby("dataset", sort=False):
            summary_rows.append(
                summarize(
                    chunk, "crossfit_D", arm, dataset,
                    {"agreement_fraction": float(chunk["agrees_with_anchor"].mean())},
                )
            )
        summary_rows.append(
            summarize(
                group, "crossfit_D", arm, "pooled",
                {
                    "agreement_fraction": float(group["agrees_with_anchor"].mean()),
                    "n_disagree": int((~group["agrees_with_anchor"]).sum()),
                },
            )
        )
    summary_frame = pd.DataFrame(summary_rows)

    args.output.mkdir(parents=True, exist_ok=True)
    e5.atomic_csv(run_frame, args.output / "audit_runs.csv")
    e5.atomic_csv(ablation_frame, args.output / "c_ablation_decisions.csv")
    e5.atomic_csv(crossfit_frame, args.output / "crossfit_decisions.csv")
    e5.atomic_csv(summary_frame, args.output / "audit_summary.csv")
    manifest = {
        "schema_version": 1,
        "run_id": "b2_posthoc_audits_v1",
        "classification": "POST_HOC_DESCRIPTIVE_OUTSIDE_FROZEN_REGISTRATION",
        "created_at_utc": e5.utc_now(),
        "source_git_hash": e5.git_hash(),
        "script_sha256": e5.sha256(Path(__file__).resolve()),
        "frozen_e5_module_sha256": e5.sha256(
            ROOT / "tsrd_lab/experiments/run_e5_e11_tokenscore.py"
        ),
        "input_sha256": {name: input_hashes[name] for name in sorted(input_hashes)},
        "dataset_evidence": dataset_evidence,
        "parameters": {
            "score_formula": "D_component + c * R_hat_full * Psi_hat_n_full",
            "c_variants": {
                "c_frozen_0.1": C_FROZEN,
                "c_theory_4.0": C_THEORY,
                "c_theory_lambda": "4 / (1 + 2 * |lag-1 autocorrelation of training prefix|)",
            },
            "crossfit": {
                "folds": FOLDS,
                "scheme": "deterministic contiguous chronological blocks, no seed",
                "primary_arm": "score_cfD = D_cf5 + 0.1 * R_full * Psi_full",
                "secondary_arm": "score_oof = sum_f w_f (D_f + 0.1 * R_f * Psi_f)",
            },
            "endpoint": "frozen B2 outer CRPS surface, oracle = argmin, tie smallest B",
            "B_grid": B_grid,
            "tie_break": "smallest_B",
        },
        "anchor_checks": {
            "component_recompute_max_rel_diff": check["component_max_rel_diff"],
            "c_frozen_reproduces_all_107_frozen_selections": True,
            "c_frozen_matches_frozen_B2_TokenScore_regret": True,
        },
        "environment": {
            "python": sys.version, "executable": sys.executable,
            "numpy": np.__version__, "pandas": pd.__version__,
        },
    }
    e5.write_json(args.output / "audit_manifest.json", manifest)
    pooled = summary_frame[summary_frame["dataset"] == "pooled"]
    print(pooled.to_string(index=False))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
