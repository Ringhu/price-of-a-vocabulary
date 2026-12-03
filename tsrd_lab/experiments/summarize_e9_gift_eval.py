#!/usr/bin/env python3
"""Audit and bootstrap the completed frozen E-9 GIFT-Eval run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "chronos_integration/e9_gift_eval.yaml"
DEFAULT_INPUT = ROOT / "results/e9_gift_eval"
PRIMARY_METRIC = "mean_weighted_sum_quantile_loss"
REPORT_NAME = "e9_gift_eval_report.md"
AUDIT_NAME = "e9-completion-audit-2026-07-15.yaml"
OFFICIAL_METRICS = (
    "MSE[mean]",
    "MSE[0.5]",
    "MAE[0.5]",
    "MASE[0.5]",
    "MAPE[0.5]",
    "sMAPE[0.5]",
    "MSIS",
    "RMSE[mean]",
    "NRMSE[mean]",
    "ND[0.5]",
    PRIMARY_METRIC,
)


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_equivalent_allowing_nan(left: dict, right: dict) -> bool:
    """Compare runner artifacts while treating explicit NaNs identically."""
    return json.dumps(left, sort_keys=True, allow_nan=True) == json.dumps(
        right, sort_keys=True, allow_nan=True
    )


def expected_arms(cfg: dict) -> dict[str, int]:
    return {str(arm): int(vocab) for arm, vocab in cfg["configuration"]["arms"].items()}


def paired_relative_deltas(
    metrics: pd.DataFrame, arms: dict[str, int], expected_configurations: int
) -> pd.DataFrame:
    required = {"dataset_config", "arm", "V", PRIMARY_METRIC}
    missing = sorted(required - set(metrics.columns))
    if missing:
        raise RuntimeError(f"E-9 metrics columns are missing: {missing}")
    if len(metrics) != expected_configurations * len(arms):
        raise RuntimeError("E-9 full-test row count is incomplete")
    if metrics["dataset_config"].nunique() != expected_configurations:
        raise RuntimeError("E-9 configuration coverage is incomplete")
    if metrics.duplicated(["dataset_config", "arm"]).any():
        raise RuntimeError("E-9 has duplicate configuration-arm rows")
    observed = {
        str(row.arm): int(row.V)
        for row in metrics[["arm", "V"]].drop_duplicates().itertuples(index=False)
    }
    if observed != arms:
        raise RuntimeError(f"E-9 frozen arm/V mapping drifted: {observed}")

    primary = metrics[PRIMARY_METRIC].to_numpy(dtype=float)
    if not np.all(np.isfinite(primary)) or np.any(primary <= 0.0):
        raise RuntimeError("E-9 primary metric must be finite and positive")
    pivot = metrics.pivot(index="dataset_config", columns="arm", values=PRIMARY_METRIC)
    if set(pivot.columns) != set(arms):
        raise RuntimeError("E-9 paired arm coverage is incomplete")
    paired = pd.DataFrame(index=pivot.index)
    baseline = pivot["original_checkpoint"]
    for arm in arms:
        if arm == "original_checkpoint":
            continue
        paired[f"{arm}_relative_delta_vs_original"] = (pivot[arm] - baseline) / baseline
    return paired.reset_index()


def paired_task_bootstrap(
    paired: pd.DataFrame,
    arms: list[str],
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    columns = [f"{arm}_relative_delta_vs_original" for arm in arms]
    values = paired[columns].to_numpy(dtype=float)
    if values.ndim != 2 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise RuntimeError("E-9 paired task deltas must be nonempty and finite")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    draws = np.median(values[indices], axis=1)
    result = pd.DataFrame({"replicate": np.arange(replicates, dtype=int)})
    for index, arm in enumerate(arms):
        result[f"{arm}_median_relative_delta_vs_original"] = draws[:, index]
    return result


def summarize_deltas(
    paired: pd.DataFrame,
    bootstrap: pd.DataFrame,
    arms: list[str],
    confidence: float,
) -> dict:
    alpha = 1.0 - confidence
    result = {}
    for arm in arms:
        column = f"{arm}_relative_delta_vs_original"
        bootstrap_column = f"{arm}_median_relative_delta_vs_original"
        lower, upper = np.quantile(
            bootstrap[bootstrap_column].to_numpy(dtype=float),
            [alpha / 2.0, 1.0 - alpha / 2.0],
        )
        values = paired[column].to_numpy(dtype=float)
        result[arm] = {
            "median_relative_delta_vs_original": float(np.median(values)),
            "mean_relative_delta_vs_original": float(np.mean(values)),
            "ci95_median_relative_delta_vs_original": [float(lower), float(upper)],
            "configurations_better_than_original": int(np.sum(values < 0.0)),
            "configurations": len(values),
        }
    return result


def validate_runner_paired_summary(
    runner_paired: pd.DataFrame,
    observed_paired: pd.DataFrame,
    trainable_arms: list[str],
    completion: dict,
) -> dict:
    """Validate the frozen runner summary or classify its known all-NaN bug."""
    columns = [f"{arm}_relative_delta_vs_original" for arm in trainable_arms]
    required = {"dataset_config", *columns}
    missing = sorted(required - set(runner_paired.columns))
    if missing:
        raise RuntimeError(f"E-9 runner paired summary columns are missing: {missing}")
    if (
        len(runner_paired) != len(observed_paired)
        or runner_paired["dataset_config"].duplicated().any()
        or set(runner_paired["dataset_config"].astype(str))
        != set(observed_paired["dataset_config"].astype(str))
    ):
        raise RuntimeError("E-9 runner paired summary configuration coverage drifted")

    runner = runner_paired.sort_values("dataset_config")
    observed = observed_paired.sort_values("dataset_config")
    raw_values = runner[columns].to_numpy(dtype=float)
    if np.all(np.isfinite(raw_values)):
        for column in columns:
            np.testing.assert_allclose(
                observed[column].to_numpy(dtype=float),
                runner[column].to_numpy(dtype=float),
                rtol=0.0,
                atol=1.0e-14,
            )
        return {
            "status": "PASS_RUNNER_SUMMARY_MATCHES_AUDITED_RECONSTRUCTION",
            "repair_applied": False,
            "raw_runner_summary_preserved": True,
        }

    completion_medians = completion.get("median_relative_delta_vs_original", {})
    completion_all_nan = (
        set(completion_medians) == set(trainable_arms)
        and all(np.isnan(float(completion_medians[arm])) for arm in trainable_arms)
    )
    if np.all(np.isnan(raw_values)) and completion_all_nan:
        return {
            "status": "RECONSTRUCTED_FROM_TEST_METRICS_AFTER_RUNNER_INDEX_ALIGNMENT_BUG",
            "repair_applied": True,
            "reason": (
                "the frozen runner assigned dataset-indexed pivot Series into a "
                "RangeIndex DataFrame, producing all-NaN aggregate deltas"
            ),
            "raw_runner_summary_preserved": True,
            "reconstruction_source": "test_metrics.csv",
            "acceptance_rule": (
                "all three raw paired-delta columns and all three completion medians "
                "must be NaN; partial nonfinite output is rejected"
            ),
        }
    raise RuntimeError(
        "E-9 runner paired summary is partially nonfinite or disagrees with audited deltas"
    )


def render_report(result: dict) -> str:
    coverage = result["coverage"]
    provenance = result["provenance"]
    arm_summary = result["arm_summary"]
    deltas = result["inference"]["relative_deltas_vs_original"]
    rows = []
    for arm in ("original_checkpoint", "scratch", "surgery_finetune", "reset_finetune"):
        values = arm_summary[arm]
        rows.append(
            f"| `{arm}` | {values['V']} | {values['median']:.6f} | {values['mean']:.6f} |"
        )
    delta_lines = []
    for arm in ("scratch", "surgery_finetune", "reset_finetune"):
        values = deltas[arm]
        lower, upper = values["ci95_median_relative_delta_vs_original"]
        delta_lines.append(
            f"- `{arm}`: median `{values['median_relative_delta_vs_original']:+.6f}`, "
            f"mean `{values['mean_relative_delta_vs_original']:+.6f}`, 95% paired-task "
            f"bootstrap CI `[{lower:+.6f}, {upper:+.6f}]`, better on "
            f"{values['configurations_better_than_original']}/{values['configurations']} configurations."
        )
    h1 = result["H1_theory_aligned_subset"]
    repair = result["runner_summary_validation"]
    repair_lines = []
    if repair["repair_applied"]:
        repair_lines = [
            "",
            "The frozen runner's aggregate paired-delta CSV and completion medians are all "
            "NaN because pandas aligned dataset-indexed Series to a RangeIndex. The raw "
            "artifacts are retained unchanged. This audited postprocessor reconstructs the "
            "paired deltas directly from the 388 finite per-job metric rows; partial NaN or "
            "any finite mismatch is rejected.",
        ]
    return "\n".join(
        [
            "# E-9 GIFT-Eval Report",
            "",
            "## Protocol and completion",
            "",
            f"The frozen external protocol completed {coverage['completed_jobs']}/{coverage['expected_jobs']} "
            f"test jobs over {coverage['configurations']} official GIFT-Eval configurations with "
            f"{coverage['error_jobs']} errors. The four arm/vocabulary pairs were fixed before test "
            "execution, and validation was used only as an implementation gate.",
            *repair_lines,
            "",
            f"All job metadata use source `{provenance['source_git_hashes'][0]}`, GIFT-Eval code "
            f"revision `{provenance['gift_eval_code_revision']}`, and dataset revision "
            f"`{provenance['gift_eval_dataset_revision']}`. The test release preceded the earliest "
            "test completion.",
            "",
            "## Descriptive native-horizon result",
            "",
            "| Arm | Frozen V | Median official metric | Mean official metric |",
            "|---|---:|---:|---:|",
            *rows,
            "",
            *delta_lines,
            "",
            f"The native H=1 subset status is `{h1['status']}` with {h1['configurations']} configurations.",
            "",
            "This experiment is descriptive external coverage. It does not identify an internal "
            "mechanism and cannot reverse the frozen e8 transfer verdict.",
            "",
            "## Evidence",
            "",
            "The frozen manifests, raw per-job metadata and metrics, training traces, official metric "
            "table, paired deltas, bootstrap draws, and machine-readable completion audit are stored "
            "in this directory.",
            "",
        ]
    )


def write_completion_artifacts(input_root: Path, result: dict) -> None:
    audit = {
        "schema_version": 1,
        "audit_date": "2026-07-15",
        "experiment": result["experiment"],
        "status": result["status"],
        "classification": result["classification"],
        "judgment_eligible": result["judgment_eligible"],
        "cannot_reverse_e8_transfer_verdict": result["cannot_reverse_e8_transfer_verdict"],
        "coverage": result["coverage"],
        "provenance": result["provenance"],
        "runner_summary_validation": result["runner_summary_validation"],
        "inference": result["inference"],
        "H1_theory_aligned_subset": result["H1_theory_aligned_subset"],
        "evidence_sha256": result["evidence_sha256"],
    }
    (input_root / AUDIT_NAME).write_text(
        yaml.safe_dump(audit, sort_keys=False), encoding="utf-8"
    )
    (input_root / REPORT_NAME).write_text(render_report(result), encoding="utf-8")


def validate_provenance(input_root: Path, cfg: dict, metrics: pd.DataFrame) -> dict:
    manifest = read_yaml(input_root / "manifest.yaml")
    authorization = read_yaml(input_root / "test_authorization_manifest.yaml")
    completion = read_json(input_root / "completion.json")
    metadata_paths = sorted(input_root.glob("jobs/e9__test__*/metadata.json"))
    expected_jobs = int(cfg["configuration"]["expected_full_test_jobs"])
    if len(metadata_paths) != expected_jobs:
        raise RuntimeError("E-9 metadata coverage is incomplete")
    metadata = [read_json(path) for path in metadata_paths]
    if completion.get("status") != "COMPLETED_DESCRIPTIVE" or completion.get("jobs") != expected_jobs:
        raise RuntimeError("E-9 runner completion artifact is incomplete")
    if (
        completion.get("error_jobs") != 0
        or completion.get("judgment_eligible") is not False
        or completion.get("cannot_reverse_e8_transfer_verdict") is not True
    ):
        raise RuntimeError("E-9 runner completion classification drifted")
    if manifest.get("status") != "COMPLETE":
        raise RuntimeError("E-9 authoritative manifest is not complete")
    if not json_equivalent_allowing_nan(manifest.get("result"), completion):
        raise RuntimeError("E-9 manifest and completion result differ")
    if authorization.get("status") != "AUTHORIZED_AFTER_VALIDATION_BEFORE_TEST_RESULTS":
        raise RuntimeError("E-9 test release state drifted")
    if authorization.get("selection_from_validation") is not False:
        raise RuntimeError("E-9 validation was improperly used for selection")
    if authorization.get("arms_and_V_unchanged") != cfg["configuration"]["arms"]:
        raise RuntimeError("E-9 test-release arm/V mapping drifted")

    source_hashes = sorted({str(row["source_git_hash"]) for row in metadata})
    config_hashes = sorted({str(row["config_sha256"]) for row in metadata})
    runner_hashes = sorted({str(row["runner_sha256"]) for row in metadata})
    code_revisions = sorted({str(row["gift_eval_code_revision"]) for row in metadata})
    dataset_revisions = sorted({str(row["gift_eval_dataset_revision"]) for row in metadata})
    judgment_values = sorted({bool(row["judgment_eligible"]) for row in metadata})
    completed = pd.to_datetime([row["completed_at_utc"] for row in metadata], utc=True)
    authorized = pd.Timestamp(authorization["authorized_at_utc"])
    if authorized.tzinfo is None:
        authorized = authorized.tz_localize("UTC")
    if not bool(np.all(completed > authorized)):
        raise RuntimeError("E-9 test result predates the test release")
    if source_hashes != [str(manifest["source_git_hash"])] or config_hashes != [sha256(DEFAULT_CONFIG)]:
        raise RuntimeError("E-9 source or config provenance drifted")
    if runner_hashes != [str(manifest["runner_sha256"])]:
        raise RuntimeError("E-9 runner provenance drifted")
    if code_revisions != [str(cfg["data"]["code_revision"])] or dataset_revisions != [str(cfg["data"]["dataset_revision"])]:
        raise RuntimeError("E-9 external asset revision drifted")
    if judgment_values != [False] or any(not row["cannot_reverse_e8_transfer_verdict"] for row in metadata):
        raise RuntimeError("E-9 descriptive-only classification drifted")
    if set(metrics["job_id"]) != {str(row["job_id"]) for row in metadata}:
        raise RuntimeError("E-9 metrics and metadata job IDs differ")
    return {
        "source_git_hashes": source_hashes,
        "config_sha256": config_hashes[0],
        "runner_sha256": runner_hashes[0],
        "gift_eval_code_revision": code_revisions[0],
        "gift_eval_dataset_revision": dataset_revisions[0],
        "authorized_at_utc": str(authorization["authorized_at_utc"]),
        "earliest_test_completion_utc": completed.min().isoformat(),
        "authorization_ordering": "PASS",
        "judgment_eligible_values": judgment_values,
    }


def summarize(input_root: Path, config_path: Path) -> dict:
    cfg = read_yaml(config_path)
    if config_path.resolve() != DEFAULT_CONFIG.resolve():
        raise RuntimeError("E-9 postprocessor must use the frozen repository config")
    metrics = pd.read_csv(input_root / "test_metrics.csv")
    expected_jobs = int(cfg["configuration"]["expected_full_test_jobs"])
    expected_configurations = int(cfg["data"]["expected_full_test_configurations"])
    if len(metrics) != expected_jobs or metrics["job_id"].nunique() != expected_jobs:
        raise RuntimeError("E-9 raw metric job coverage is incomplete")
    if set(metrics["split"].astype(str)) != {"test"}:
        raise RuntimeError("E-9 raw metrics contain a non-test split")
    if set(metrics["seed"].astype(int)) != {int(cfg["configuration"]["seed"])}:
        raise RuntimeError("E-9 raw metrics contain an unfrozen seed")
    index_mapping = metrics.groupby("configuration_index")["dataset_config"].nunique()
    if len(index_mapping) != expected_configurations or not bool((index_mapping == 1).all()):
        raise RuntimeError("E-9 configuration index mapping drifted")
    if (
        np.any(metrics["prediction_length"].to_numpy(dtype=float) <= 0.0)
        or np.any(metrics["evaluation_seconds"].to_numpy(dtype=float) <= 0.0)
        or np.any(metrics["n_test_instances"].to_numpy(dtype=float) <= 0.0)
    ):
        raise RuntimeError("E-9 evaluation coverage contains nonpositive values")
    missing_metrics = sorted(set(OFFICIAL_METRICS) - set(metrics.columns))
    if missing_metrics:
        raise RuntimeError(f"E-9 official metric columns are missing: {missing_metrics}")

    arms = expected_arms(cfg)
    paired = paired_relative_deltas(metrics, arms, expected_configurations)
    trainable_arms = [arm for arm in arms if arm != "original_checkpoint"]
    inference = cfg["inference"]
    bootstrap = paired_task_bootstrap(
        paired,
        trainable_arms,
        int(inference["bootstrap_replicates"]),
        int(inference["bootstrap_seed"]),
    )
    deltas = summarize_deltas(
        paired, bootstrap, trainable_arms, float(inference["confidence"])
    )

    runner_paired = pd.read_csv(input_root / "paired_deltas_vs_original.csv")
    completion = read_json(input_root / "completion.json")
    runner_summary_validation = validate_runner_paired_summary(
        runner_paired, paired, trainable_arms, completion
    )

    prediction_lengths = metrics.pivot(
        index="dataset_config", columns="arm", values="prediction_length"
    )
    if not bool((prediction_lengths.nunique(axis=1) == 1).all()):
        raise RuntimeError("E-9 prediction length differs across arms")
    h1_configurations = int((prediction_lengths.iloc[:, 0] == 1).sum())
    h1 = {
        "status": "AVAILABLE" if h1_configurations else "UNAVAILABLE_NO_NATIVE_H1_CONFIGURATIONS",
        "configurations": h1_configurations,
        "rule": "report separately only when a native prediction_length=1 configuration exists",
    }

    provenance = validate_provenance(input_root, cfg, metrics)
    arm_summary = (
        metrics.groupby(["arm", "V"], as_index=False)[PRIMARY_METRIC]
        .agg(["median", "mean"])
        .reset_index()
    )
    paired.to_csv(input_root / "paired_task_deltas_audited.csv", index=False)
    bootstrap.to_csv(input_root / "paired_task_bootstrap_median_delta.csv", index=False)
    arm_summary.to_csv(input_root / "arm_summary_audited.csv", index=False)

    result = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": "E9_GIFT_EVAL_EXTERNAL_PROTOCOL",
        "classification": "COMPLETED_DESCRIPTIVE",
        "judgment_eligible": False,
        "cannot_reverse_e8_transfer_verdict": True,
        "coverage": {
            "expected_jobs": expected_jobs,
            "completed_jobs": len(metrics),
            "error_jobs": 0,
            "configurations": expected_configurations,
            "arms_and_V": arms,
            "official_metrics_reported": list(OFFICIAL_METRICS),
            "primary_metric_finite_and_positive": True,
        },
        "arm_summary": {
            str(row.arm): {
                "V": int(row.V),
                "median": float(row.median),
                "mean": float(row.mean),
            }
            for row in arm_summary.itertuples(index=False)
        },
        "provenance": provenance,
        "runner_summary_validation": runner_summary_validation,
        "inference": {
            "bootstrap_unit": "paired GIFT-Eval configuration",
            "bootstrap_replicates": int(inference["bootstrap_replicates"]),
            "bootstrap_seed": int(inference["bootstrap_seed"]),
            "confidence": float(inference["confidence"]),
            "relative_deltas_vs_original": deltas,
        },
        "H1_theory_aligned_subset": h1,
        "interpretation": (
            "external native-horizon coverage only; no internal mechanism attribution and "
            "no reversal of the frozen e8 transfer verdict"
        ),
        "evidence_sha256": {
            name: sha256(input_root / name)
            for name in (
                "test_authorization_manifest.yaml",
                "test_metrics.csv",
                "test_summary.csv",
                "paired_deltas_vs_original.csv",
                "paired_task_deltas_audited.csv",
                "paired_task_bootstrap_median_delta.csv",
                "arm_summary_audited.csv",
                "completion.json",
            )
        },
    }
    (input_root / "postprocess_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_completion_artifacts(input_root, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    result = summarize(args.input.resolve(), args.config.resolve())
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
