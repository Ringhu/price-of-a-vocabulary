#!/usr/bin/env python3
"""Main-text P12 figure: descriptive V-curves + judgment contrast.

Reads only the frozen p12 judgment artifacts mirrored in
results/e8_ext_family/ and asserts, before drawing, that every
number reproduced in the figure matches the adjudicated files
(p12_verdict.json / p12_descriptive_summary.csv / p12_cluster_deltas.csv).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results/e8_ext_family"
DEFAULT_OUTPUT = ROOT / "artifacts/supplement"
V_GRID = [256, 512, 1024, 2048, 4096]
FAMILIES = ["scratch", "surgery_finetune"]
LABELS = {"scratch": "scratch (random init)", "surgery_finetune": "surgery+FT (pretrained)"}
COLORS = {"scratch": "#1f77b4", "surgery_finetune": "#d95f02"}


def load_and_audit(input_dir: Path):
    agg = pd.read_csv(input_dir / "p12_aggregate_rows.csv")
    if len(agg) != 350:
        raise RuntimeError(f"aggregate rows {len(agg)} != 350")
    summary = pd.read_csv(input_dir / "p12_descriptive_summary.csv")
    deltas = pd.read_csv(input_dir / "p12_cluster_deltas.csv")
    verdict = json.loads((input_dir / "p12_verdict.json").read_text(encoding="utf-8"))
    boots = {
        fam: pd.read_csv(input_dir / f"p12_bootstrap_{fam}.csv")["median_delta"].to_numpy()
        for fam in FAMILIES
    }

    domain_mean = (
        agg.groupby(["family", "V", "cluster_id"])["normalized_CRPS"].mean().reset_index()
    )
    curves = {}
    for fam in FAMILIES:
        med = [
            float(domain_mean[(domain_mean["family"] == fam) & (domain_mean["V"] == v)][
                "normalized_CRPS"
            ].median())
            for v in V_GRID
        ]
        curves[fam] = med
        ref = [
            float(summary[(summary["family"] == fam) & (summary["V"] == v)][
                "median_normalized_CRPS_across_domains"
            ].iloc[0])
            for v in V_GRID
        ]
        if not np.allclose(med, ref, atol=1e-9):
            raise RuntimeError(f"curve audit failed for {fam}: {med} vs {ref}")

    seed_pts = (
        agg.groupby(["family", "V", "seed"])["normalized_CRPS"].median().reset_index()
    )

    for fam, key in [("scratch", "primary"), ("surgery_finetune", "secondary")]:
        fam_deltas = deltas[deltas["family"] == fam]["delta"].to_numpy()
        if len(fam_deltas) != 7:
            raise RuntimeError(f"{fam} cluster deltas {len(fam_deltas)} != 7")
        med = float(np.median(fam_deltas))
        if abs(med - verdict[key]["median_delta"]) > 1e-9:
            raise RuntimeError(f"{fam} median delta audit failed")
        lo, hi = np.quantile(boots[fam], [0.025, 0.975])
        vlo, vhi = verdict[key]["ci95_median_delta"]
        if abs(lo - vlo) > 1e-6 or abs(hi - vhi) > 1e-6:
            raise RuntimeError(f"{fam} bootstrap CI audit failed: [{lo},{hi}] vs [{vlo},{vhi}]")

    return curves, seed_pts, deltas, verdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    curves, seed_pts, deltas, verdict = load_and_audit(args.input)
    args.output.mkdir(parents=True, exist_ok=True)

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(3.35, 1.95), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    x = np.arange(len(V_GRID))
    for fam in FAMILIES:
        pts = seed_pts[seed_pts["family"] == fam]
        jitter = {v: i for i, v in enumerate(V_GRID)}
        ax_a.scatter(
            [jitter[v] + np.random.default_rng(0).uniform(-0.08, 0.08) for v in pts["V"]],
            pts["normalized_CRPS"], s=4, alpha=0.35, color=COLORS[fam], linewidths=0,
        )
        ax_a.plot(x, curves[fam], marker="o", ms=2.6, lw=1.2, color=COLORS[fam],
                  label=LABELS[fam])
    ax_a.set_xticks(x, [str(v) for v in V_GRID], fontsize=5.5, rotation=45)
    ax_a.tick_params(axis="y", labelsize=5.5)
    ax_a.set_xlabel("vocabulary $V$", fontsize=7, labelpad=1)
    ax_a.set_ylabel("median normalized CRPS", fontsize=7, labelpad=1)
    ax_a.legend(fontsize=5.2, frameon=False, loc="center left", handlelength=1.4)
    ax_a.set_title("(a) full-test curves", fontsize=7)

    positions = {"scratch": 0.0, "surgery_finetune": 1.0}
    for fam, key in [("scratch", "primary"), ("surgery_finetune", "secondary")]:
        fam_deltas = 100.0 * deltas[deltas["family"] == fam]["delta"].to_numpy()
        med = 100.0 * verdict[key]["median_delta"]
        lo, hi = (100.0 * v for v in verdict[key]["ci95_median_delta"])
        pos = positions[fam]
        rng = np.random.default_rng(1)
        ax_b.scatter(pos + rng.uniform(-0.10, 0.10, size=len(fam_deltas)), fam_deltas,
                     s=5, alpha=0.55, color=COLORS[fam], linewidths=0)
        filled = "full" if key == "primary" else "none"
        ax_b.errorbar([pos + 0.22], [med], yerr=[[med - lo], [hi - med]],
                      fmt="D", ms=3.2, lw=1.1, capsize=2.2, color=COLORS[fam],
                      fillstyle=filled)
    ax_b.axhline(0.0, color="0.4", lw=0.7, ls=":")
    ax_b.set_xticks([0.11, 1.11], ["scratch", "surgery+FT"], fontsize=6)
    ax_b.tick_params(axis="y", labelsize=5.5)
    ax_b.set_ylabel(r"$\Delta$CRPS $1024$ vs $4096$ (%)", fontsize=7, labelpad=1)
    ax_b.set_xlim(-0.35, 1.6)
    ax_b.set_title("(b) judgment contrast", fontsize=7)

    out_pdf = args.output / "FIG_P12.pdf"
    fig.savefig(out_pdf, metadata={"CreationDate": None})
    plt.close(fig)
    manifest = {
        "inputs": [str(args.input / n) for n in [
            "p12_aggregate_rows.csv", "p12_descriptive_summary.csv",
            "p12_cluster_deltas.csv", "p12_verdict.json",
            "p12_bootstrap_scratch.csv", "p12_bootstrap_surgery_finetune.csv"]],
        "audits": "curves==summary, medians==verdict, bootstrap quantiles==verdict CI",
        "output": str(out_pdf),
    }
    (args.output / "fig_p12_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"written": str(out_pdf), "audits_passed": True}, indent=2))


if __name__ == "__main__":
    main()
