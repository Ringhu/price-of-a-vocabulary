"""Emit the dual-grid and input-tolerance supplement tables (paper supplement, Section F).

Every number is recomputed from the mirrored artifacts under results/;
nothing is transcribed by hand.  Produces one .tex file that A_appendix.tex
\\input's.

Usage:
    python tsrd_lab/experiments/build_p14_p19_tables.py
"""

from __future__ import annotations

import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2] / "results"
OUT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "artifacts/supplement/p14_p19_tables.generated.tex"
)

DATASETS = [
    "ETTh1",
    "ETTh2",
    "ETTm1",
    "ETTm2",
    "electricity",
    "traffic",
    "weather",
    "exchange_rate",
]
VOCABS = [256, 1024, 4096]
METRIC = "median_across_channels"


def esc(name: str) -> str:
    return name.replace("_", "\\_")


def seq_cells() -> pd.DataFrame:
    etth1 = pd.read_csv(ROOT / "p18_factorial/p18_per_cell_summary.csv").assign(
        dataset="ETTh1"
    )
    return pd.concat(
        [
            etth1,
            pd.read_csv(ROOT / "p18_ext_factorial/p18ext_per_cell_summary.csv"),
            pd.read_csv(ROOT / "p18_ext2_factorial/p18ext2_per_cell_summary.csv"),
        ],
        ignore_index=True,
    )


def surface_table(cells: pd.DataFrame, arch: str, tag: str) -> list[str]:
    rows = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Full $3\\times3$ dual-grid surface, {arch}: median "
        "normalized CRPS across channels, five seeds per cell.  Rows are input "
        "vocabularies, columns output vocabularies.  Lower is better; the "
        "per-dataset minimum is in bold.}",
        f"\\label{{tab:surface-{tag}}}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}llccc@{}}",
        "\\toprule",
        "Dataset & $V_{\\mathrm{in}}$ & "
        + " & ".join(f"$V_{{\\mathrm{{out}}}}{{=}}{v}$" for v in VOCABS)
        + " \\\\",
        "\\midrule",
    ]
    for ds in DATASETS:
        sub = cells[cells.dataset == ds].pivot_table(
            index="V_in", columns="V_out", values=METRIC
        )
        best = sub.min().min()
        for j, vin in enumerate(VOCABS):
            cellvals = []
            for vout in VOCABS:
                v = sub.loc[vin, vout]
                cellvals.append(
                    f"\\textbf{{{v:.4f}}}" if abs(v - best) < 1e-12 else f"{v:.4f}"
                )
            label = esc(ds) if j == 0 else ""
            rows.append(f"{label} & {vin} & " + " & ".join(cellvals) + " \\\\")
        rows.append("\\addlinespace[2pt]")
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return rows


def p15_table() -> list[str]:
    import json

    v = json.load(open(ROOT / "p15_replication/p15_verdict.json"))
    rows = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Registered replication of the small-vocabulary preference "
        "($V{=}1024$ versus $V{=}4096$, scratch training).  Statistic is the "
        "seed-mean relative CRPS delta per channel, aggregated to a channel "
        "median; the criterion is a channel-cluster bootstrap interval with "
        "upper endpoint strictly below zero (10{,}000 replicates, 95\\%).  "
        "Negative favors the smaller vocabulary.}",
        "\\label{tab:p15}",
        "\\small",
        "\\begin{tabular}{@{}lrrl@{}}",
        "\\toprule",
        "Dataset & Channels & Median delta & Verdict \\\\",
        "\\midrule",
    ]
    for ds, d in sorted(
        v["per_dataset"].items(), key=lambda kv: kv[1]["median_delta"]
    ):
        verdict = "confirmed" if d["status"] == "CONFIRMED" else "not confirmed"
        rows.append(
            f"{esc(ds)} & {d['n_channels']} & "
            f"{100 * d['median_delta']:+.1f}\\% & {verdict} \\\\"
        )
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return rows


def h96_table() -> list[str]:
    d = pd.read_csv(ROOT / "p15_h96_ltsf/p15h96_contrast.csv")
    d = d[d.metric == "normalized_CRPS"]
    rows = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Multi-step re-evaluation of the same 70 trained weights "
        "(no retraining): lookback 96, autoregressive rollout to 336 steps.  "
        "Entries are the median relative normalized-CRPS delta of $V{=}1024$ "
        "against $V{=}4096$ with a 95\\% channel-cluster interval; negative "
        "favors the smaller vocabulary.}",
        "\\label{tab:h96}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}lccc@{}}",
        "\\toprule",
        "Dataset & $H{=}96$ & $H{=}192$ & $H{=}336$ \\\\",
        "\\midrule",
    ]
    for ds in DATASETS:
        sub = d[d.dataset == ds]
        if sub.empty:
            continue
        cells = []
        for h in (96, 192, 336):
            r = sub[sub.H == h]
            if r.empty:
                cells.append("--")
                continue
            r = r.iloc[0]
            cells.append(
                f"{100 * r.median_relative_delta_1024_vs_4096:+.1f} "
                f"[{100 * r.ci95_lower_median_delta:+.1f}, "
                f"{100 * r.ci95_upper_median_delta:+.1f}]"
            )
        rows.append(f"{esc(ds)} & " + " & ".join(cells) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return rows


def tolerance_table() -> list[str]:
    cols = ["model_id", "dataset", "B_in", "relative_worsening_vs_native_median"]
    ext = pd.concat(
        [
            pd.read_csv(ROOT / f)[cols]
            for f in (
                "p17_crossarch/per_dataset_curve.csv",
                "p17_ext_boltbase/per_dataset_curve.csv",
                "p19_external/per_dataset_curve.csv",
            )
        ],
        ignore_index=True,
    )
    grid = [8, 64, 256, 512, 1024]
    rows = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Input-resolution tolerance of frozen pretrained forecasters "
        "outside the Chronos-T5 family: median relative worsening (\\%) when the "
        "model's input is requantized to $B_{\\mathrm{in}}$ bins, against "
        "unquantized input on the same channels.  The plateau-then-cliff shape "
        "is common to every model; exchange\\_rate and weather have no plateau "
        "because their unquantized error is already low.}",
        "\\label{tab:tolerance}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}ll" + "r" * len(grid) + "@{}}",
        "\\toprule",
        "Model & Dataset & "
        + " & ".join(f"$B_{{\\mathrm{{in}}}}{{=}}{b}$" for b in grid)
        + " \\\\",
        "\\midrule",
    ]
    for mid in sorted(ext.model_id.unique()):
        sub = ext[ext.model_id == mid]
        first = True
        for ds in DATASETS:
            s = sub[sub.dataset == ds]
            if s.empty:
                continue
            cells = []
            for b in grid:
                r = s[s.B_in == b]
                cells.append(
                    f"{100 * r.iloc[0].relative_worsening_vs_native_median:+.0f}"
                    if not r.empty
                    else "--"
                )
            label = esc(mid) if first else ""
            rows.append(f"{label} & {esc(ds)} & " + " & ".join(cells) + " \\\\")
            first = False
        rows.append("\\addlinespace[2pt]")
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return rows


def occupancy_table() -> list[str]:
    o = pd.read_csv(ROOT / "p18_factorial/occupancy_diagnostic.csv")
    rows = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Occupancy diagnostic on the training pool of the dual-grid "
        "experiment.  $\\Khalf/B$ stays near $0.13$ on both sides, so occupancy "
        "grows in proportion to resolution and neither side saturates; the "
        "estimation envelope $\\sqrt{\\Khalf/(n+1)}$ differs because the two "
        "sides see different sample counts.}",
        "\\label{tab:occupancy}",
        "\\small",
        "\\begin{tabular}{@{}llrrr@{}}",
        "\\toprule",
        "Side & $V$ & Train samples & $\\Khalf/B$ & Envelope \\\\",
        "\\midrule",
    ]
    for side in ("input", "output"):
        for _, r in o[o.side == side].sort_values("V").iterrows():
            rows.append(
                f"{side} & {int(r.V)} & {int(r.n_train_tokens):,} & "
                f"{r.K_half_over_B:.3f} & {100 * r.envelope_at_n_train:.2f}\\% \\\\"
            )
        rows.append("\\addlinespace[2pt]")
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return rows


def main() -> None:
    parts = [
        "% Generated by tsrd_lab/experiments/build_p14_p19_tables.py",
        "% Source: results/  (mirrored from 3090 run artifacts)",
        "\\section{Dual-Grid and Input-Tolerance Tables}\\label{app:phase4e}",
        "",
        "This section backs the claims of the main-paper evaluation section that",
        "are reported there in summary form.  Training recipe for both",
        "architectures: context length 128, one-step target, AdamW at",
        "$5\\times10^{-4}$, batch 32, 1{,}200 steps, segmented input/output",
        "embeddings with output-segment logit masking, five seeds (6501--6505)",
        "per cell.  Evaluation uses 1{,}000 uniformly spaced test windows per",
        "channel, normalized CRPS against the channel median absolute deviation,",
        "and a channel-cluster bootstrap with 10{,}000 replicates at 95\\%.",
        "",
    ]
    parts += surface_table(seq_cells(), "encoder--decoder", "encdec")
    parts += surface_table(
        pd.read_csv(ROOT / "p18_arch_decoder/p18arch_per_cell_summary.csv"),
        "decoder-only",
        "dec",
    )
    parts += occupancy_table()
    parts += p15_table()
    parts += h96_table()
    parts += tolerance_table()
    OUT.write_text("\n".join(parts))
    print(f"wrote {OUT} ({len(parts)} lines)")


if __name__ == "__main__":
    main()
