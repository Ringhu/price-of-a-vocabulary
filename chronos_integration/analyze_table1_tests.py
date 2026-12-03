#!/usr/bin/env python3
"""Table 1 corrected significance tests. Recompute only; no training.

Imports _cluster_bootstrap from the read-only P18 runner. Does not copy code.
Writes only under /PATH/TO/WORKSPACE/table1_tests/.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from statsmodels.stats.multitest import multipletests

WORKSPACE = Path("/PATH/TO/WORKSPACE")
OUT_DIR = Path("/PATH/TO/WORKSPACE/table1_tests")

# The four code copies of run_p18_factorial.py are byte-identical. Import the
# copy that adjudicate() in run_p18_arch_decoder.py calls (p18._cluster_bootstrap).
FACTORIAL_PY = (
    WORKSPACE / "code_p18_arch" / "chronos_integration" / "run_p18_factorial.py"
)
RUNNER_FILES = [
    WORKSPACE / "code_p18" / "chronos_integration" / "run_p18_factorial.py",
    WORKSPACE / "code_p18_ext" / "chronos_integration" / "run_p18_factorial.py",
    WORKSPACE / "code_p18_ext" / "chronos_integration" / "run_p18_ext_factorial.py",
    WORKSPACE / "code_p18_ext2" / "chronos_integration" / "run_p18_factorial.py",
    WORKSPACE / "code_p18_ext2" / "chronos_integration" / "run_p18_ext2_factorial.py",
    WORKSPACE / "code_p18_arch" / "chronos_integration" / "run_p18_factorial.py",
    WORKSPACE / "code_p18_arch" / "chronos_integration" / "run_p18_arch_decoder.py",
]
PROTOCOL_FILES = {
    "p18_factorial": WORKSPACE
    / "code_p18"
    / "chronos_integration"
    / "p18_factorial.yaml",
    "p18_ext_factorial": WORKSPACE
    / "code_p18_ext"
    / "chronos_integration"
    / "p18_ext_factorial.yaml",
    "p18_ext2_factorial": WORKSPACE
    / "code_p18_ext2"
    / "chronos_integration"
    / "p18_ext2_factorial.yaml",
    "p18_arch_decoder": WORKSPACE
    / "code_p18_arch"
    / "chronos_integration"
    / "p18_arch_decoder.yaml",
}

ARMS = [
    {
        "arm": "p18_factorial",
        "arch": "encoder_decoder",
        "output": WORKSPACE / "p18_factorial",
        "tasks_name": "p18_tasks.csv",
        "deltas_name": "p18_relative_deltas.csv",
        "has_dataset_column_in_existing_deltas": False,
        "forced_dataset_if_missing": "ETTh1",
    },
    {
        "arm": "p18_ext_factorial",
        "arch": "encoder_decoder",
        "output": WORKSPACE / "p18_ext_factorial",
        "tasks_name": "p18ext_tasks.csv",
        "deltas_name": "p18ext_relative_deltas.csv",
        "has_dataset_column_in_existing_deltas": True,
        "forced_dataset_if_missing": None,
    },
    {
        "arm": "p18_ext2_factorial",
        "arch": "encoder_decoder",
        "output": WORKSPACE / "p18_ext2_factorial",
        "tasks_name": "p18ext2_tasks.csv",
        "deltas_name": "p18ext2_relative_deltas.csv",
        "has_dataset_column_in_existing_deltas": True,
        "forced_dataset_if_missing": None,
    },
    {
        "arm": "p18_arch_decoder",
        "arch": "decoder_only",
        "output": WORKSPACE / "p18_arch_decoder",
        "tasks_name": "p18arch_tasks.csv",
        "deltas_name": "p18arch_relative_deltas.csv",
        "has_dataset_column_in_existing_deltas": True,
        "forced_dataset_if_missing": None,
    },
]

COMPARE_COLUMNS = [
    "median_across_channels",
    "rel_delta_vs_baseline_4096_4096",
    "rel_delta_vs_baseline_ci95_low",
    "rel_delta_vs_baseline_ci95_high",
]

CONTRASTS = [
    {
        "name": "out_256_vs_4096_at_in256",
        "A": (256, 256),
        "B": (256, 4096),
        "kind": "output",
    },
    {
        "name": "out_1024_vs_4096_at_in256",
        "A": (256, 1024),
        "B": (256, 4096),
        "kind": "output",
    },
    {
        "name": "in_4096_vs_256_at_out1024",
        "A": (4096, 1024),
        "B": (256, 1024),
        "kind": "input",
    },
]

BASELINE = (4096, 4096)
REPRO_TOL = 1e-9
BH_Q = 0.05


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cluster_bootstrap():
    spec = importlib.util.spec_from_file_location("p18_factorial_arch", FACTORIAL_PY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {FACTORIAL_PY}")
    module = importlib.util.module_from_spec(spec)
    # Register before exec so dataclasses / typing inside the module resolve.
    sys.modules["p18_factorial_arch"] = module
    spec.loader.exec_module(module)
    fn = module._cluster_bootstrap
    return fn


def assert_bootstrap_constants() -> dict:
    constants = {}
    for arm, path in PROTOCOL_FILES.items():
        proto = yaml.safe_load(path.read_text(encoding="utf-8"))
        boot = proto["summarization"]["bootstrap"]
        replicates = int(boot["replicates"])
        seed = int(boot["seed"])
        confidence = float(boot["confidence"])
        if replicates != 10000 or seed != 918281 or confidence != 0.95:
            raise RuntimeError(
                f"{arm} bootstrap constants are {replicates}, {seed}, {confidence}; "
                "expected 10000, 918281, 0.95"
            )
        if boot.get("unit") != "channel":
            raise RuntimeError(f"{arm} bootstrap unit is {boot.get('unit')!r}, not channel")
        constants[arm] = {
            "replicates": replicates,
            "seed": seed,
            "confidence": confidence,
            "unit": boot["unit"],
            "protocol": str(path),
        }
    return constants


def load_arm_metrics(arm: dict) -> tuple[pd.DataFrame, dict]:
    """Same load path as adjudicate: tasks CSV, require metrics.csv and DONE.

    Dataset is taken from the task row (adjudicate writes frame['dataset'] =
    task.dataset). If a metrics file lacks a dataset column, the task dataset
    is the only source; p18_factorial is ETTh1.
    Rows are kept only when split == 'test' and horizon == 1, which is what
    the metric writer records and what adjudicate consumes (it does not filter
    further because every written row already has those values). Any other
    split or horizon is a mismatch and stops the run.
    """
    output = arm["output"]
    tasks = pd.read_csv(output / arm["tasks_name"])
    frames = []
    input_rows = []
    n_missing = 0
    for task in tasks.itertuples(index=False):
        metrics_path = output / "jobs" / str(task.job_id) / "metrics.csv"
        done_path = output / "jobs" / str(task.job_id) / "DONE"
        if not metrics_path.exists() or not done_path.exists():
            n_missing += 1
            continue
        frame = pd.read_csv(metrics_path)
        if "dataset" not in frame.columns:
            if arm["forced_dataset_if_missing"] is None:
                raise RuntimeError(
                    f"{arm['arm']} metrics {metrics_path} lacks dataset column"
                )
            frame["dataset"] = arm["forced_dataset_if_missing"]
        else:
            # adjudicate overwrites dataset from the task row for every arm
            # that tags it. p18 factorial adjudicate does not tag, but the
            # column is present and equals ETTh1. Require agreement.
            if not (frame["dataset"].astype(str) == str(task.dataset)).all():
                raise RuntimeError(
                    f"{arm['arm']} job {task.job_id} dataset column disagrees with task"
                )
        if "split" not in frame.columns or "horizon" not in frame.columns:
            raise RuntimeError(f"{metrics_path} missing split or horizon")
        bad_split = frame.loc[frame["split"].astype(str) != "test"]
        bad_horizon = frame.loc[frame["horizon"].astype(int) != 1]
        if len(bad_split) or len(bad_horizon):
            raise RuntimeError(
                f"{metrics_path} has rows outside split=test horizon=1 "
                f"(n_split={len(bad_split)}, n_horizon={len(bad_horizon)})"
            )
        frames.append(frame)
        input_rows.append(
            {
                "arm": arm["arm"],
                "path": str(metrics_path),
                "n_rows": int(len(frame)),
                "dataset": str(task.dataset),
                "job_id": str(task.job_id),
            }
        )
    if n_missing:
        raise RuntimeError(f"{arm['arm']} missing {n_missing} completed jobs")
    if not frames:
        raise RuntimeError(f"{arm['arm']} produced no metrics")
    metrics = pd.concat(frames, ignore_index=True)
    return metrics, {"files": input_rows, "n_task_rows": int(len(tasks))}


def seed_means(metrics: pd.DataFrame) -> pd.DataFrame:
    # groupby default sort=True matches adjudicate (pandas 2.2).
    return (
        metrics.groupby(["dataset", "V_in", "V_out", "channel"], as_index=False)[
            "normalized_CRPS"
        ]
        .mean()
        .rename(columns={"normalized_CRPS": "mean_normalized_CRPS_over_seeds"})
    )


def cell_bootstrap(seed_mean: pd.DataFrame, cluster_bootstrap, boot: dict):
    """Return medians and bootstrap replicate vectors keyed by (dataset, Vin, Vout).

    Channel order is the groupby order used by adjudicate (sorted channel
    labels), so the RNG stream hits the same positions as the original run.
    """
    medians = {}
    boots = {}
    n_channels = {}
    grouped = seed_mean.groupby(["dataset", "V_in", "V_out"], sort=True)
    for (ds, v_in, v_out), group in grouped:
        values = group["mean_normalized_CRPS_over_seeds"].to_numpy(dtype=float)
        _lower, _upper, samples = cluster_bootstrap(
            values, int(boot["replicates"]), int(boot["seed"]), float(boot["confidence"])
        )
        key = (str(ds), int(v_in), int(v_out))
        medians[key] = float(np.median(values))
        boots[key] = samples
        n_channels[key] = int(len(values))
    return medians, boots, n_channels


def relative_deltas(medians: dict, boots: dict, confidence: float) -> pd.DataFrame:
    alpha = 1.0 - float(confidence)
    rows = []
    datasets = sorted({key[0] for key in medians})
    for ds in datasets:
        baseline_key = (ds, BASELINE[0], BASELINE[1])
        if baseline_key not in boots:
            raise RuntimeError(f"baseline cell missing for {ds}")
        baseline_median = medians[baseline_key]
        base_boot = boots[baseline_key]
        cells = sorted(key for key in medians if key[0] == ds)
        for key in cells:
            median_cell = medians[key]
            if baseline_median == 0.0:
                rel = float("nan")
            else:
                rel = float((median_cell - baseline_median) / baseline_median)
            rel_boot = (boots[key] - base_boot) / np.where(base_boot != 0.0, base_boot, np.nan)
            lo, hi = np.nanquantile(rel_boot, [alpha / 2.0, 1.0 - alpha / 2.0])
            rows.append(
                {
                    "dataset": ds,
                    "V_in": key[1],
                    "V_out": key[2],
                    "median_across_channels": median_cell,
                    "rel_delta_vs_baseline_4096_4096": rel,
                    "rel_delta_vs_baseline_ci95_low": float(lo),
                    "rel_delta_vs_baseline_ci95_high": float(hi),
                }
            )
    return pd.DataFrame(rows)


def reproduction_rows(arm: dict, recomputed: pd.DataFrame) -> pd.DataFrame:
    existing = pd.read_csv(arm["output"] / arm["deltas_name"])
    if "dataset" not in existing.columns:
        if arm["forced_dataset_if_missing"] is None:
            raise RuntimeError(f"{arm['arm']} existing deltas lack dataset")
        existing = existing.copy()
        existing["dataset"] = arm["forced_dataset_if_missing"]
    keys = ["dataset", "V_in", "V_out"]
    left = existing[keys + COMPARE_COLUMNS].copy()
    right = recomputed[keys + COMPARE_COLUMNS].copy()
    for frame in (left, right):
        frame["V_in"] = frame["V_in"].astype(int)
        frame["V_out"] = frame["V_out"].astype(int)
        frame["dataset"] = frame["dataset"].astype(str)
    merged = left.merge(right, on=keys, how="outer", suffixes=("_existing", "_recomputed"), indicator=True)
    if (merged["_merge"] != "both").any():
        bad = merged.loc[merged["_merge"] != "both", keys + ["_merge"]]
        raise RuntimeError(f"{arm['arm']} row mismatch:\n{bad.to_string(index=False)}")
    out_rows = merged[keys].copy()
    out_rows.insert(0, "arm", arm["arm"])
    max_abs = 0.0
    for col in COMPARE_COLUMNS:
        a = merged[f"{col}_existing"].to_numpy(dtype=float)
        b = merged[f"{col}_recomputed"].to_numpy(dtype=float)
        diff = np.abs(a - b)
        # NaN only matches NaN; a finite/NaN disagreement is a failure.
        both_nan = np.isnan(a) & np.isnan(b)
        disagree_nan = np.isnan(a) ^ np.isnan(b)
        diff = np.where(both_nan, 0.0, diff)
        if disagree_nan.any() or not np.all(np.isfinite(diff)):
            raise RuntimeError(f"{arm['arm']} non-finite comparison on {col}")
        out_rows[f"{col}_existing"] = a
        out_rows[f"{col}_recomputed"] = b
        out_rows[f"{col}_abs_diff"] = diff
        max_abs = max(max_abs, float(diff.max()) if len(diff) else 0.0)
    out_rows.attrs["max_abs"] = max_abs
    return out_rows


def contrast_table(arch: str, medians: dict, boots: dict, confidence: float) -> pd.DataFrame:
    alpha = 1.0 - float(confidence)
    datasets = sorted({key[0] for key in medians})
    rows = []
    for ds in datasets:
        for spec in CONTRASTS:
            key_a = (ds, spec["A"][0], spec["A"][1])
            key_b = (ds, spec["B"][0], spec["B"][1])
            if key_a not in medians or key_b not in medians:
                raise RuntimeError(f"missing cell for {arch} {ds} {spec['name']}")
            med_a = medians[key_a]
            med_b = medians[key_b]
            boot_a = boots[key_a]
            boot_b = boots[key_b]
            if med_b == 0.0:
                point = float("nan")
            else:
                point = float((med_a - med_b) / med_b)
            denom = np.where(boot_b != 0.0, boot_b, np.nan)
            replicates = (boot_a - boot_b) / denom
            lo, hi = np.nanquantile(replicates, [alpha / 2.0, 1.0 - alpha / 2.0])
            finite = replicates[np.isfinite(replicates)]
            if len(finite) != len(replicates):
                raise RuntimeError(
                    f"non-finite bootstrap replicates for {arch} {ds} {spec['name']} "
                    f"({len(replicates) - len(finite)} of {len(replicates)})"
                )
            p_boot = float(min(1.0, 2.0 * min(np.mean(finite >= 0.0), np.mean(finite <= 0.0))))
            if spec["kind"] == "output":
                sig_unadj = bool(hi < 0.0)
                sig_reverse = bool(lo > 0.0)
            else:
                sig_unadj = bool(lo > 0.0 or hi < 0.0)
                sig_reverse = False
            rows.append(
                {
                    "arch": arch,
                    "dataset": ds,
                    "contrast": spec["name"],
                    "contrast_kind": spec["kind"],
                    "median_A": med_a,
                    "median_B": med_b,
                    "point": point,
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "p_boot": p_boot,
                    "sig_unadj": sig_unadj,
                    "sig_reverse_unadj": sig_reverse,
                }
            )
    return pd.DataFrame(rows)


def apply_bh(frame: pd.DataFrame) -> pd.DataFrame:
    """BH within each architecture over the 24 tests. q = 0.05."""
    pieces = []
    for arch, sub in frame.groupby("arch", sort=False):
        sub = sub.copy()
        if len(sub) != 24:
            raise RuntimeError(f"{arch} has {len(sub)} tests, expected 24")
        rejected, p_adj, _, _ = multipletests(sub["p_boot"].to_numpy(dtype=float), alpha=BH_Q, method="fdr_bh")
        sub["p_bh"] = p_adj
        sub["sig_bh"] = rejected.astype(bool)
        pieces.append(sub)
    return pd.concat(pieces, ignore_index=True)


def counts_payload(contrasts: pd.DataFrame) -> dict:
    payload = {}
    for arch, sub in contrasts.groupby("arch", sort=True):
        output = sub[sub["contrast_kind"] == "output"]
        datasets = sorted(sub["dataset"].unique())
        unadj = []
        bh = []
        for ds in datasets:
            rows = output[output["dataset"] == ds]
            if bool((rows["ci_high"] < 0.0).any()):
                unadj.append(ds)
            if bool(((rows["ci_high"] < 0.0) & rows["sig_bh"]).any()):
                bh.append(ds)
        contrast3 = sub[sub["contrast"] == "in_4096_vs_256_at_out1024"]
        pos = sorted(contrast3.loc[contrast3["ci_low"] > 0.0, "dataset"].tolist())
        neg = sorted(contrast3.loc[contrast3["ci_high"] < 0.0, "dataset"].tolist())
        zero = sorted(
            contrast3.loc[~((contrast3["ci_low"] > 0.0) | (contrast3["ci_high"] < 0.0)), "dataset"].tolist()
        )
        payload[arch] = {
            "n_datasets": len(datasets),
            "datasets": datasets,
            "output_only_sig_unadj_n": len(unadj),
            "output_only_sig_unadj_datasets": unadj,
            "output_only_sig_bh_n": len(bh),
            "output_only_sig_bh_datasets": bh,
            "contrast3_ci_excludes_0_positive_n": len(pos),
            "contrast3_ci_excludes_0_positive_datasets": pos,
            "contrast3_ci_excludes_0_negative_n": len(neg),
            "contrast3_ci_excludes_0_negative_datasets": neg,
            "contrast3_ci_includes_0_n": len(zero),
            "contrast3_ci_includes_0_datasets": zero,
        }
    return payload


def write_report(step0_max: dict, counts: dict, notes: list[str]) -> str:
    lines = []
    lines.append("# Table 1 tests")
    lines.append("")
    lines.append(
        "Step 0 reproduction check: PASSED. "
        "Max absolute difference versus existing relative-delta CSVs:"
    )
    for arm, value in step0_max.items():
        lines.append(f"- {arm}: {value:.3e}")
    lines.append("")
    lines.append(
        "Bootstrap constants read from each arm protocol yaml and asserted: "
        "10000 replicates, seed 918281, confidence 0.95, unit channel. "
        "Channel filter: split == test and horizon == 1 (every metrics row; "
        "any other value would have stopped the run). "
        "Seed-mean per channel, then _cluster_bootstrap imported from "
        "code_p18_arch/chronos_integration/run_p18_factorial.py."
    )
    lines.append("")
    lines.append("Counts (8 datasets per architecture, 3 contrasts, BH q=0.05 over 24 tests):")
    for arch in ("decoder_only", "encoder_decoder"):
        block = counts[arch]
        lines.append(f"- {arch}: output_only_sig_unadj {block['output_only_sig_unadj_n']}/8 "
                     f"{block['output_only_sig_unadj_datasets']}")
        lines.append(f"  output_only_sig_bh {block['output_only_sig_bh_n']}/8 "
                     f"{block['output_only_sig_bh_datasets']}")
        lines.append(
            f"  contrast3 CI excludes 0 and point direction positive "
            f"(ci_low>0) {block['contrast3_ci_excludes_0_positive_n']}/8 "
            f"{block['contrast3_ci_excludes_0_positive_datasets']}"
        )
        lines.append(
            f"  contrast3 CI excludes 0 and point direction negative "
            f"(ci_high<0) {block['contrast3_ci_excludes_0_negative_n']}/8 "
            f"{block['contrast3_ci_excludes_0_negative_datasets']}"
        )
        lines.append(
            f"  contrast3 CI includes 0 {block['contrast3_ci_includes_0_n']}/8 "
            f"{block['contrast3_ci_includes_0_datasets']}"
        )
    lines.append("")
    if notes:
        lines.append("Notes:")
        for note in notes:
            lines.append(f"- {note}")
    else:
        lines.append("Notes: none. No missing cells and no non-finite replicates.")
    lines.append("")
    text = "\n".join(lines) + "\n"
    if text.count("\n") > 40:
        raise RuntimeError(f"REPORT.md has {text.count(chr(10))} lines, limit is 40")
    return text


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    constants = assert_bootstrap_constants()
    cluster_bootstrap = load_cluster_bootstrap()
    # One shared constant set; all four yamls were asserted equal.
    boot = constants["p18_arch_decoder"]

    repro_frames = []
    step0_max = {}
    arch_medians: dict[str, dict] = {}
    arch_boots: dict[str, dict] = {}
    input_files = []
    notes = []

    loaded = {}
    for arm in ARMS:
        metrics, info = load_arm_metrics(arm)
        loaded[arm["arm"]] = (arm, metrics, info)
        input_files.extend(info["files"])
        # Record split/horizon uniqueness actually observed.
        splits = sorted(metrics["split"].astype(str).unique())
        horizons = sorted(int(x) for x in metrics["horizon"].unique())
        if splits != ["test"] or horizons != [1]:
            raise RuntimeError(f"{arm['arm']} observed split={splits} horizon={horizons}")

    # Step 0 must pass before any contrast file is written.
    per_arm_cells = {}
    for arm_name, (arm, metrics, info) in loaded.items():
        seed_mean = seed_means(metrics)
        medians, boots, n_channels = cell_bootstrap(seed_mean, cluster_bootstrap, boot)
        recomputed = relative_deltas(medians, boots, boot["confidence"])
        rows = reproduction_rows(arm, recomputed)
        max_abs = float(
            max(rows[f"{col}_abs_diff"].max() for col in COMPARE_COLUMNS)
        )
        step0_max[arm_name] = max_abs
        print(f"STEP0 {arm_name} max_abs_diff={max_abs:.3e} n_rows={len(rows)}", flush=True)
        if max_abs > REPRO_TOL:
            repro_path = OUT_DIR / "reproduction_check.csv"
            pd.concat(repro_frames + [rows], ignore_index=True).to_csv(repro_path, index=False)
            raise SystemExit(
                f"STOP: reproduction check failed for {arm_name}: "
                f"max abs diff {max_abs} > {REPRO_TOL}. Wrote {repro_path}."
            )
        repro_frames.append(rows)
        per_arm_cells[arm_name] = (arm["arch"], medians, boots, n_channels)

    repro = pd.concat(repro_frames, ignore_index=True)
    repro.to_csv(OUT_DIR / "reproduction_check.csv", index=False)

    # Merge encoder-decoder arms. Cells must not overlap on (dataset, Vin, Vout).
    for arch in ("decoder_only", "encoder_decoder"):
        merged_medians = {}
        merged_boots = {}
        for arm_name, (arm_arch, medians, boots, n_channels) in per_arm_cells.items():
            if arm_arch != arch:
                continue
            for key, value in medians.items():
                if key in merged_medians:
                    raise RuntimeError(f"duplicate cell {key} while merging {arch}")
                merged_medians[key] = value
                merged_boots[key] = boots[key]
        datasets = sorted({key[0] for key in merged_medians})
        if len(datasets) != 8:
            raise RuntimeError(f"{arch} has datasets {datasets}, expected 8")
        for ds in datasets:
            cells = {(key[1], key[2]) for key in merged_medians if key[0] == ds}
            expected = {(a, b) for a in (256, 1024, 4096) for b in (256, 1024, 4096)}
            if cells != expected:
                raise RuntimeError(f"{arch} {ds} cells {sorted(cells)} != 3x3 grid")
        arch_medians[arch] = merged_medians
        arch_boots[arch] = merged_boots

    contrast_frames = []
    for arch in ("decoder_only", "encoder_decoder"):
        contrast_frames.append(
            contrast_table(arch, arch_medians[arch], arch_boots[arch], boot["confidence"])
        )
    contrasts = apply_bh(pd.concat(contrast_frames, ignore_index=True))
    # Column order fixed by the output format. contrast_kind is dropped from the CSV
    # after BH grouping has used it; counts are computed before the drop.
    counts = counts_payload(contrasts)
    out_cols = [
        "arch",
        "dataset",
        "contrast",
        "median_A",
        "median_B",
        "point",
        "ci_low",
        "ci_high",
        "p_boot",
        "p_bh",
        "sig_unadj",
        "sig_reverse_unadj",
        "sig_bh",
    ]
    contrasts = contrasts.sort_values(["arch", "dataset", "contrast"]).reset_index(drop=True)
    # Recompute counts after sort is unnecessary; counts_payload sorts datasets.
    contrasts[out_cols].to_csv(OUT_DIR / "contrasts.csv", index=False)
    (OUT_DIR / "counts.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")

    # Input file list with row counts: one record per metrics.csv plus the
    # four existing delta CSVs and four task CSVs that were read.
    extra_inputs = []
    for arm in ARMS:
        for name in (arm["tasks_name"], arm["deltas_name"]):
            path = arm["output"] / name
            # row count = physical data rows
            n_rows = sum(1 for _ in path.open("r", encoding="utf-8")) - 1
            extra_inputs.append({"arm": arm["arm"], "path": str(path), "n_rows": int(n_rows), "dataset": "", "job_id": ""})

    script_path = OUT_DIR / "analyze_table1_tests.py"
    imported = [FACTORIAL_PY] + [p for p in RUNNER_FILES if p != FACTORIAL_PY]
    # Factorial copies are duplicates of the imported file; record every runner
    # the tasks name, once each.
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "script_sha256": sha256_file(script_path),
        "imported_runner_sha256": {str(path): sha256_file(path) for path in imported},
        "protocol_bootstrap": constants,
        "step0_max_abs_diff": step0_max,
        "step0_tolerance": REPRO_TOL,
        "step0_passed": all(v <= REPRO_TOL for v in step0_max.values()),
        "bh_method": "statsmodels.stats.multitest.multipletests method=fdr_bh alpha=0.05",
        "input_files": extra_inputs + input_files,
        "notes": notes,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    report = write_report(step0_max, counts, notes)
    (OUT_DIR / "REPORT.md").write_text(report, encoding="utf-8")
    print("WROTE", OUT_DIR, flush=True)
    print(json.dumps({"step0": step0_max, "counts_n": {a: {k: counts[a][k] for k in counts[a] if k.endswith("_n") or k == "n_datasets"} for a in counts}}, indent=2))


if __name__ == "__main__":
    main()
