#!/usr/bin/env python3
"""Post-hoc analysis: B5 tied diagonal extended with B in {256, 512}.

Reads the frozen B5 artifacts (read-only) plus the extension run produced by
``run_b5_tied_ext.py``.  The frozen free minimum keeps its original
definition (minimum over the 48-pair frozen grid).  The tied minimum is
re-optimized over the extended diagonal {4,...,512}.  All outputs are
descriptive robustness numbers, not part of the frozen b5 protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FROZEN_DIR = ROOT / "results/b5"
EXT_DIR = ROOT / "results/b5_tied_ext"
N_SEEDS = 30
REPLICATES = 10000
BOOTSTRAP_BASE = 20260721  # post-hoc analysis seed base; frozen run used 20260717
DIAG_B = [128, 256, 512]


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


def choose_index(values: np.ndarray, pairs: np.ndarray, allowed: np.ndarray | None = None) -> int:
    candidates = np.arange(len(values)) if allowed is None else np.flatnonzero(allowed)
    minimum = float(np.min(values[candidates]))
    tied = candidates[values[candidates] <= minimum * (1.0 + 1.0e-12)]
    order = np.lexsort((pairs[tied, 1], pairs[tied, 0]))
    return int(tied[order[0]])


def paired_bootstrap_ext(
    matrix: np.ndarray,
    pairs: np.ndarray,
    free_mask: np.ndarray,
    tied_mask: np.ndarray,
    replicates: int,
    seed: int,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=float)
    n_seeds = matrix.shape[0]
    for index in range(replicates):
        surface = matrix[rng.integers(0, n_seeds, size=n_seeds)].mean(axis=0)
        free = float(surface[choose_index(surface, pairs, free_mask)])
        tied = float(surface[choose_index(surface, pairs, tied_mask)])
        values[index] = (tied - free) / tied
    low, high = np.quantile(values, [0.025, 0.975])
    return float(np.mean(values)), float(low), float(high)


def check_hash_comparability(frozen: pd.DataFrame, ext: pd.DataFrame) -> dict:
    frozen_train = frozen.groupby(["process", "seed", "n"])["train_pairs_sha256"].first()
    frozen_eval = frozen.groupby(["process", "seed"])[["w1_eval_sha256", "crps_eval_sha256"]].first()
    train_ok = eval_ok = True
    for row in ext.itertuples():
        key = (row.process, int(row.seed), int(row.n))
        if frozen_train.loc[key] != row.train_pairs_sha256:
            train_ok = False
        frozen_w1, frozen_crps = frozen_eval.loc[(row.process, int(row.seed))]
        if frozen_w1 != row.w1_eval_sha256 or frozen_crps != row.crps_eval_sha256:
            eval_ok = False
    return {
        "train_hash_matches_frozen_all_720": bool(train_ok),
        "eval_hash_matches_frozen_all_720": bool(eval_ok),
    }


def analyze(frozen_dir: Path, ext_dir: Path) -> dict:
    frozen_risk = pd.read_csv(frozen_dir / "b5_risk.csv")
    frozen_summary = pd.read_csv(frozen_dir / "b5_summary.csv")
    ext_all = pd.read_csv(ext_dir / "b5_tied_ext_risk.csv")
    manifest_path = ext_dir / "b5_tied_ext_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if len(frozen_risk) != 17280 or (frozen_risk["status"] != "ok").any():
        raise RuntimeError("frozen b5_risk.csv unexpected")
    is_anchor = ext_all["is_anchor"].astype(str) == "True"
    ext = ext_all[~is_anchor].reset_index(drop=True)
    if len(ext) != 720 or (ext["status"] != "ok").any():
        raise RuntimeError("extension rows unexpected")
    distinct_ok = bool(
        ext.groupby(["process", "n", "B_in"])["est_W1"].nunique().eq(N_SEEDS).all()
    )
    hash_checks = check_hash_comparability(frozen_risk, ext)
    if not all(hash_checks.values()):
        raise RuntimeError(f"hash comparability failed: {hash_checks}")

    columns = ["process", "seed", "n", "B_in", "B_out", "est_W1", "raw_CRPS"]
    combined = pd.concat([frozen_risk[columns], ext[columns]], ignore_index=True)

    summary_rows = []
    cross_check_max_diff = 0.0
    for (process, n), group in combined.groupby(["process", "n"], sort=True):
        pairs = group[["B_in", "B_out"]].drop_duplicates().sort_values(["B_in", "B_out"]).to_numpy(int)
        pair_index = {tuple(pair): index for index, pair in enumerate(pairs)}
        if len(pairs) != 50:
            raise RuntimeError(f"expected 50 pairs for {process} n={n}, got {len(pairs)}")
        frozen_mask = np.array([not (pair[0] == pair[1] and pair[0] > 128) for pair in pairs], dtype=bool)
        frozen_tied_mask = np.array([pair[0] == pair[1] and pair[0] <= 128 for pair in pairs], dtype=bool)
        ext_tied_mask = np.array([pair[0] == pair[1] for pair in pairs], dtype=bool)
        for metric in ["est_W1", "raw_CRPS"]:
            matrix = np.full((N_SEEDS, len(pairs)), np.nan)
            for row in group.itertuples():
                matrix[int(row.seed), pair_index[(int(row.B_in), int(row.B_out))]] = float(getattr(row, metric))
            if np.isnan(matrix).any():
                raise RuntimeError("matrix has holes")
            surface = matrix.mean(axis=0)

            free_index = choose_index(surface, pairs, frozen_mask)
            frozen_tied_index = choose_index(surface, pairs, frozen_tied_mask)
            ext_tied_index = choose_index(surface, pairs, ext_tied_mask)
            free_value = float(surface[free_index])
            frozen_tied_value = float(surface[frozen_tied_index])
            ext_tied_value = float(surface[ext_tied_index])

            ref = frozen_summary[
                (frozen_summary["process"] == process)
                & (frozen_summary["n"] == n)
                & (frozen_summary["metric"] == metric)
            ].iloc[0]
            cross_check_max_diff = max(
                cross_check_max_diff,
                abs(free_value - float(ref["free_risk"])),
                abs(frozen_tied_value - float(ref["tied_risk"])),
            )
            if int(ref["tied_B"]) != int(pairs[frozen_tied_index, 0]):
                raise RuntimeError("frozen tied_B mismatch")
            if (int(ref["free_B_in"]), int(ref["free_B_out"])) != (
                int(pairs[free_index, 0]), int(pairs[free_index, 1])
            ):
                raise RuntimeError("frozen free pair mismatch")

            diag = {B: float(surface[pair_index[(B, B)]]) for B in DIAG_B}
            _, ci_low, ci_high = paired_bootstrap_ext(
                matrix, pairs, frozen_mask, ext_tied_mask, REPLICATES,
                BOOTSTRAP_BASE + int(n) + sum(ord(char) for char in process)
                + (0 if metric == "est_W1" else 1),
            )
            ext_cells = surface[[pair_index[(256, 256)], pair_index[(512, 512)]]]
            summary_rows.append({
                "process": process, "n": int(n), "metric": metric,
                "free_B_in": int(pairs[free_index, 0]), "free_B_out": int(pairs[free_index, 1]),
                "free_risk": free_value,
                "frozen_tied_B": int(pairs[frozen_tied_index, 0]),
                "frozen_tied_risk": frozen_tied_value,
                "frozen_improvement": (frozen_tied_value - free_value) / frozen_tied_value,
                "frozen_tied_censored": bool(pairs[frozen_tied_index, 0] == 128),
                "ext_tied_B": int(pairs[ext_tied_index, 0]),
                "ext_tied_risk": ext_tied_value,
                "ext_improvement": (ext_tied_value - free_value) / ext_tied_value,
                "ext_ci_low": ci_low, "ext_ci_high": ci_high,
                "argmin_moved_beyond_128": bool(pairs[ext_tied_index, 0] > 128),
                "ext_tied_at_new_cap": bool(pairs[ext_tied_index, 0] == 512),
                "diag_128": diag[128], "diag_256": diag[256], "diag_512": diag[512],
                "rise_128_to_256": bool(diag[256] > diag[128]),
                "rise_256_to_512": bool(diag[512] > diag[256]),
                "ext_beats_frozen_free": bool(float(np.min(ext_cells)) < free_value),
            })

    summary = pd.DataFrame(summary_rows)
    atomic_csv(summary, ext_dir / "b5_tied_ext_summary.csv")

    checks = {
        "combined_pairs_per_cell": 50,
        "ext_rows": int(len(ext)),
        "all_ext_cells_have_30_distinct_est_W1": distinct_ok,
        **hash_checks,
        "frozen_summary_cross_check_max_abs_diff": float(cross_check_max_diff),
        "bootstrap_replicates": REPLICATES,
        "bootstrap_seed_base": BOOTSTRAP_BASE,
        "any_est_W1_argmin_moved_beyond_128": bool(
            summary[summary["metric"] == "est_W1"]["argmin_moved_beyond_128"].any()
        ),
        "any_ext_beats_frozen_free": bool(summary["ext_beats_frozen_free"].any()),
        "all_diag_rise_beyond_128": bool(
            (summary["rise_128_to_256"] & summary["rise_256_to_512"]).all()
        ),
    }
    manifest["ext_analyzer_sha256"] = sha256(Path(__file__))
    manifest["ext_analysis"] = checks
    manifest["ext_analysis_outputs"] = {
        "b5_tied_ext_summary.csv": sha256(ext_dir / "b5_tied_ext_summary.csv")
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-dir", type=Path, default=FROZEN_DIR)
    parser.add_argument("--ext-dir", type=Path, default=EXT_DIR)
    args = parser.parse_args()
    print(json.dumps(analyze(args.frozen_dir.resolve(), args.ext_dir.resolve()), indent=2))


if __name__ == "__main__":
    main()
