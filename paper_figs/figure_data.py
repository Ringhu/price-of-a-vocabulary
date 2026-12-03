#!/usr/bin/env python3
"""Build hero figure + generality exhibits for the AAAI paper.

Outputs (PDF + PNG preview) into the paper repo figures/generated/:
  FIG_HERO_v1            -- 3-panel hero (pipeline / two-sided law / factorial marginals)
  FIG_TOL9_OVERLAY_v1    -- variant A1: nine-model tolerance overlay (median across datasets)
  FIG_TOL9_GRID_v1       -- variant A2: 3x3 small multiples, per-dataset curves
  FIG_EVIDENCE_MATRIX_v1 -- variant B: dataset x evidence matrix, CI-based symbols
Sources: frozen experiment artifacts only.  The factorial columns of the matrix are
parsed from figures/generated/TABLE_P18_DUALGRID.tex so that values and dagger
criteria agree with Table 1 and Section 5.1 verbatim.
"""
import csv, json, math, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = f"{_REPO}/results"
RESULTS = ROOT
# Reference copy of the main table; the evidence-matrix figures read it.
TABLE_DIR = f"{_REPO}/artifacts/camera_ready"
OUT = os.environ.get("TSRD_FIG_OUT", f"{_REPO}/paper_figs/out")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8.0,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
})

DSETS = ["ETTh1","ETTh2","ETTm1","ETTm2","electricity","exchange_rate","traffic","weather"]
DLAB  = {"ETTh1":"ETTh1","ETTh2":"ETTh2","ETTm1":"ETTm1","ETTm2":"ETTm2",
         "electricity":"electr.","exchange_rate":"exch.","traffic":"traffic","weather":"weather"}

def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))

# ---------------------------------------------------------------- factorial cells
def load_factorial_cells():
    ed = {}
    for row in read_csv(f"{RESULTS}/p18_factorial/p18_per_cell_summary.csv"):
        ed.setdefault("ETTh1", {})[(int(row["V_in"]), int(row["V_out"]))] = float(row["median_across_channels"])
    for fn in ["p18_ext_factorial/p18ext_per_cell_summary.csv","p18_ext2_factorial/p18ext2_per_cell_summary.csv"]:
        for row in read_csv(f"{RESULTS}/{fn}"):
            ed.setdefault(row["dataset"], {})[(int(row["V_in"]), int(row["V_out"]))] = float(row["median_across_channels"])
    do = {}
    for row in read_csv(f"{RESULTS}/p18_arch_decoder/p18arch_per_cell_summary.csv"):
        do.setdefault(row["dataset"], {})[(int(row["V_in"]), int(row["V_out"]))] = float(row["median_across_channels"])
    return ed, do

# ---------------------------------------------------------------- Table 1 parse
def parse_p18_table():
    """Parse TABLE_P18_DUALGRID.tex -> per dataset dict matching Table 1 exactly."""
    txt = open(f"{TABLE_DIR}/TABLE_P18_DUALGRID.tex").read()
    rows = {}
    name_map = {"exchange": "exchange_rate"}
    pat = re.compile(r"^(\w+)\s*&\s*(\d+)\s*&\s*([\d.]+)(\$\^\\dagger\$)?\s*&\s*(\d+)\s*&\s*([\d.]+)(\$\^\\dagger\$)?\s*&\s*([+-][\d.]+)\s*&\s*([+-][\d.]+)", re.M)
    for m in pat.finditer(txt):
        ds = name_map.get(m.group(1), m.group(1))
        rows[ds] = dict(
            best_ed=int(m.group(2)), cost_ed=float(m.group(3)), dag_ed=bool(m.group(4)),
            best_do=int(m.group(5)), cost_do=float(m.group(6)), dag_do=bool(m.group(7)),
            in_ed=float(m.group(8)), in_do=float(m.group(9)))
    assert len(rows) == 8, rows.keys()
    return rows

# ---------------------------------------------------------------- tolerance data
MODELS9 = [
    ("Chronos-T5 tiny",  "p14raw", "amazon/chronos-t5-tiny",  "#c6dbef"),
    ("Chronos-T5 small", "p14raw", "amazon/chronos-t5-small", "#9ecae1"),
    ("Chronos-T5 base",  "p14raw", "amazon/chronos-t5-base",  "#4292c6"),
    ("Chronos-T5 large", "p14ext", "amazon/chronos-t5-large", "#08519c"),
    ("Chronos-Bolt small","p17",   "chronos_bolt_small",      "#74c476"),
    ("Chronos-Bolt base", "p17b",  "chronos_bolt_base",       "#238b45"),
    ("Chronos-2",         "p17",   "chronos_2",               "#807dba"),
    ("TimesFM-2.0-500M",  "p19",   "timesfm_2_0_500m",        "#fd8d3c"),
    ("Moirai-1.1-large",  "p19",   "moirai_1_1_R_large",      "#cb181d"),
]
BINS = [8,16,32,64,128,256,512,1024]

def load_tolerance():
    out = {}
    raw = {}
    for fn in ["p14_input_tolerance/p14_descriptive_summary_all_models.csv",
               "p14_ext_large/p14_descriptive_summary_all_models.csv"]:
        for row in read_csv(f"{RESULTS}/{fn}"):
            raw.setdefault((row["model"], row["dataset"]), {})[row["b_in"]] = float(row["median"])
    rel = {}
    for fn in ["p17_crossarch/per_dataset_curve.csv","p17_ext_boltbase/per_dataset_curve.csv",
               "p19_external/per_dataset_curve.csv"]:
        for row in read_csv(f"{RESULTS}/{fn}"):
            if not row["B_in"].isdigit():
                continue
            rel.setdefault((row["model_id"], row["dataset"]), {})[int(row["B_in"])] = \
                1.0 + float(row["relative_worsening_vs_native_median"])
    for label, src, key, _c in MODELS9:
        cur = {}
        for ds in DSETS:
            if src in ("p14raw","p14ext"):
                d = raw.get((key, ds), {})
                if "native" in d:
                    cur[ds] = {b: d[str(b)]/d["native"] for b in BINS if str(b) in d}
            else:
                d = rel.get((key, ds), {})
                cur[ds] = {b: d[b] for b in BINS if b in d}
        out[label] = cur
    return out

# ---------------------------------------------------------------- evidence matrix data
def load_matrix():
    t = parse_p18_table()
    cols = {}
    # cols 1-2: fine-output cost within coarse-input row (= Table 1), dagger = significance
    for name, ck, dk, bk in [("ed","cost_ed","dag_ed","best_ed"), ("do","cost_do","dag_do","best_do")]:
        col = {}
        for ds in DSETS:
            col[ds] = dict(v=t[ds][ck], dag=t[ds][dk], rev=(t[ds][bk] == 4096))
        cols[name] = col
    # col 3: replication, cost of 4096 vs 1024 (sign-flip of P15 delta); ETTh1 from P12 primary
    v15 = json.load(open(f"{RESULTS}/p15_replication/p15_verdict.json"))
    col = {}
    for ds, d in v15["per_dataset"].items():
        lo, hi = d["ci95_median_delta"]
        col[ds] = dict(v=-100*d["median_delta"], lo=-100*hi, hi=-100*lo)
    v12 = json.load(open(f"{ROOT}/e8_ext_family/p12_verdict.json"))["primary"]
    lo, hi = v12["ci95_median_delta"]
    col["ETTh1"] = dict(v=-100*v12["median_delta"], lo=-100*hi, hi=-100*lo, dagger=True)
    cols["repl"] = col
    # col 4: rollout H=336
    col = {}
    for row in read_csv(f"{RESULTS}/p15_h96_ltsf/p15h96_contrast.csv"):
        if row["H"] == "336" and row["metric"] == "normalized_CRPS":
            col[row["dataset"]] = dict(v=-100*float(row["median_relative_delta_1024_vs_4096"]),
                                       lo=-100*float(row["ci95_upper_median_delta"]),
                                       hi=-100*float(row["ci95_lower_median_delta"]))
    cols["roll"] = col
    # col 5: dense-label intervention: percent shrink of fine-output penalty, 100*(1-exp(dS))
    col = {}
    for row in read_csv(f"{ROOT}/p20_masking/p20_deltaS_bootstrap.csv"):
        dS, lo, hi = (float(row[k]) for k in ("deltaS_channel_median","ci95_low","ci95_high"))
        col[row["dataset"]] = dict(v=100*(1-math.exp(dS)), lo=100*(1-math.exp(hi)), hi=100*(1-math.exp(lo)))
    cols["dense"] = col
    # cols 6-7: input side from Table 1 (positive = coarse input better), magnitude only
    cols["edin"] = {ds: dict(v=t[ds]["in_ed"], noci=True) for ds in DSETS}
    cols["doin"] = {ds: dict(v=t[ds]["in_do"], noci=True) for ds in DSETS}
    return cols

# ---------------------------------------------------------------- FIG A1 overlay
def fig_tol_overlay(tol):
    fig, ax = plt.subplots(figsize=(3.35, 2.3), dpi=200)
    for label, src, key, c in MODELS9:
        cur = tol[label]
        med = [np.median([cur[ds][b] for ds in DSETS if b in cur.get(ds, {})]) for b in BINS]
        ax.plot(BINS, med, color=c, lw=1.3, marker="o", ms=2.0, label=label, zorder=3)
    ax.axhline(1.0, color="0.4", lw=0.7, ls=":", zorder=1)
    ax.axvspan(512, 1024, color="0.92", zorder=0)
    ax.text(724, 1.06, "flat", ha="center", fontsize=6.2, color="0.35")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(BINS); ax.set_xticklabels([str(b) for b in BINS])
    ax.set_yticks([1,2,4,8]); ax.set_yticklabels(["1×","2×","4×","8×"])
    ax.minorticks_off()
    ax.set_xlabel(r"input requantization $B_{\mathrm{in}}$")
    ax.set_ylabel("CRPS ratio vs native input")
    ax.legend(ncol=2, frameon=False, loc="upper right", handlelength=1.4, columnspacing=0.8)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf","png"): fig.savefig(f"{OUT}/FIG_TOL9_OVERLAY_v1.{ext}")
    plt.close(fig)

# ---------------------------------------------------------------- FIG A2 grid
def fig_tol_grid(tol):
    fig, axes = plt.subplots(3, 3, figsize=(3.45, 3.25), dpi=200, sharex=True, sharey=True)
    for ax, (label, src, key, c) in zip(axes.flat, MODELS9):
        for ds in DSETS:
            cur = tol[label].get(ds, {})
            bs = [b for b in BINS if b in cur]
            ax.plot(bs, [cur[b] for b in bs], color="0.75", lw=0.55, zorder=2)
        med = [np.median([tol[label][ds][b] for ds in DSETS if b in tol[label].get(ds, {})]) for b in BINS]
        ax.plot(BINS, med, color=c, lw=1.4, zorder=3)
        ax.axhline(1.0, color="0.4", lw=0.5, ls=":", zorder=1)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_title(label, fontsize=6.3, pad=1.5)
        ax.tick_params(length=2, pad=1)
        ax.minorticks_off()
    axes[0,0].set_ylim(0.8, 14)
    for ax in axes[2]: ax.set_xticks([8,64,512]); ax.set_xticklabels(["8","64","512"], fontsize=6)
    for ax in axes[:,0]:
        ax.set_yticks([1,2,4,8]); ax.set_yticklabels(["1×","2×","4×","8×"], fontsize=6)
    fig.supxlabel(r"input requantization $B_{\mathrm{in}}$", fontsize=7.2, y=0.015)
    fig.supylabel("CRPS ratio vs native input", fontsize=7.2, x=0.012)
    fig.tight_layout(pad=0.35, h_pad=0.5, w_pad=0.4)
    for ext in ("pdf","png"): fig.savefig(f"{OUT}/FIG_TOL9_GRID_v1.{ext}")
    plt.close(fig)

# ---------------------------------------------------------------- FIG B matrix
def fig_matrix(cols):
    order = ["ed","do","repl","roll","dense","edin","doin"]
    heads = ["fine out\ncost\nE–D","fine out\ncost\nD-only","4096 vs\n1024\nrepl.","4096 vs\n1024\nH=336",
             "dense\nlabels\nshrink","fine in\ncost\nE–D","fine in\ncost\nD-only"]
    M = np.full((len(DSETS), len(order)), np.nan)
    ann = [["" for _ in order] for _ in DSETS]
    sym = [["" for _ in order] for _ in DSETS]
    for j, cname in enumerate(order):
        col = cols[cname]
        for i, ds in enumerate(DSETS):
            if ds not in col: continue
            d = col[ds]; v = d["v"]
            M[i,j] = v
            ann[i][j] = f"{v:+.1f}"
            if d.get("noci"):
                sym[i][j] = ""
            elif "dag" in d:                      # factorial columns, Table-1 criteria
                if d["rev"]: sym[i][j] = "$\\times$"
                elif d["dag"]: sym[i][j] = "$\\bullet$"
                else: sym[i][j] = "$\\circ$"
            else:
                lo, hi = d["lo"], d["hi"]
                if lo > 0: sym[i][j] = "$\\bullet$"
                elif hi < 0: sym[i][j] = "$\\times$"
                elif v > 0: sym[i][j] = "$\\circ$"
                else: sym[i][j] = "--"
    fig, ax = plt.subplots(figsize=(3.45, 2.6), dpi=200)
    vmax = 25
    im = ax.imshow(np.clip(M, -vmax, vmax), cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(len(DSETS)):
        for j in range(len(order)):
            if np.isnan(M[i,j]):
                ax.text(j, i, "--", ha="center", va="center", fontsize=6, color="0.5")
                continue
            dark = abs(np.clip(M[i,j], -vmax, vmax)) > 0.7*vmax
            c = "white" if dark else "black"
            ax.text(j, i-0.17, ann[i][j], ha="center", va="center", fontsize=5.6, color=c)
            ax.text(j, i+0.25, sym[i][j], ha="center", va="center", fontsize=5.8, color=c)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(heads, fontsize=5.5)
    ax.set_yticks(range(len(DSETS))); ax.set_yticklabels([DLAB[d] for d in DSETS], fontsize=6.4)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("relative CRPS effect (%), blue = as predicted", fontsize=5.8)
    cb.ax.tick_params(labelsize=5.6)
    fig.text(0.005, 0.012,
             "$\\bullet$ significant, predicted direction   $\\circ$ direction only   "
             "$\\times$ reversal   -- no separation   (input columns: magnitude only)",
             fontsize=5.3)
    fig.tight_layout(rect=(0, 0.03, 1, 1), pad=0.3)
    for ext in ("pdf","png"): fig.savefig(f"{OUT}/FIG_EVIDENCE_MATRIX_v1.{ext}")
    plt.close(fig)

# ---------------------------------------------------------------- HERO
def hero_panel_pipeline(ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    C_IN, C_EST, C_OUT = "#2c7fb8", "#d95f0e", "#756bb1"
    def box(x, y, w, h, text, ec="0.25", fs=6.6, lw=0.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12",
                     fc="0.97", ec=ec, lw=lw, mutation_scale=1))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=fs)
    def arrow(x0, y0, x1, y1, c="0.25"):
        ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1), arrowstyle="-|>", mutation_scale=7,
                     lw=0.9, color=c, shrinkA=1, shrinkB=1))
    box(0.1, 6.7, 1.85, 1.6, "series\n$X_{1:t}$")
    box(2.65, 6.7, 2.0, 1.6, "input grid\n$V_{\\mathrm{in}}$", ec=C_IN, lw=1.3)
    box(5.15, 6.7, 2.0, 1.6, "sequence\nmodel")
    box(7.85, 6.7, 2.05, 1.6, "output grid\n$V_{\\mathrm{out}}$", ec=C_OUT, lw=1.3)
    arrow(1.95, 7.5, 2.65, 7.5); arrow(4.65, 7.5, 5.15, 7.5); arrow(7.15, 7.5, 7.85, 7.5)
    ax.text(8.87, 5.75, "$\\widehat{P}$", ha="center", fontsize=8)
    arrow(8.87, 6.6, 8.87, 6.3)
    ax.text(3.65, 5.75, "reads coarsely", ha="center", fontsize=6.1, color=C_IN)
    ax.text(3.65, 5.05, "$2\\sum_i \\lambda_i D_{\\mathrm{in},i}$", ha="center", fontsize=6.4, color=C_IN)
    arrow(4.1, 6.6, 5.5, 4.75, c=C_EST)
    ax.text(6.15, 4.25, "splits $n$ among contexts", ha="center", fontsize=6.1, color=C_EST)
    ax.text(6.15, 3.55, "$4R\\,\\Psi(\\pi_{\\mathrm{in}})$", ha="center", fontsize=6.4, color=C_EST)
    ax.text(8.87, 4.9, "speaks coarsely", ha="center", fontsize=6.1, color=C_OUT)
    ax.text(8.87, 4.2, "$D_{\\mathrm{out}}$", ha="center", fontsize=6.4, color=C_OUT)
    ax.text(5.0, 1.9, "$\\mathcal{R}_n \\leq D_{\\mathrm{out}} + 2\\sum_i \\lambda_i D_{\\mathrm{in},i} + 4R\\,\\Psi(\\pi_{\\mathrm{in}})$",
            ha="center", fontsize=7.4)
    ax.text(5.0, 0.55, "one vocabulary, three prices", ha="center", fontsize=6.6, style="italic")

def hero_panel_law(ax):
    B = np.logspace(np.log10(8), np.log10(8192), 400)
    m1, m2 = 2.2e3, 2.2e5
    out1 = 1.35/B + 1.0*B/(B+m1)
    out2 = 1.35/B + 1.0*B/(B+m2)
    inn  = 1.35/B + 0.28*np.sqrt(B/3.5e6)
    ax.plot(B, out1, color="#756bb1", lw=1.5, label=r"output grid, $m$ labels")
    ax.plot(B, out2, color="#756bb1", lw=1.2, ls="--", label=r"output grid, $Lm$ labels")
    ax.plot(B, inn,  color="#2c7fb8", lw=1.5, label=r"input grid, $Lm$ tokens")
    for curve, c in [(out1,"#756bb1"),(out2,"#756bb1"),(inn,"#2c7fb8")]:
        i = int(np.argmin(curve))
        ax.plot(B[i], curve[i], "v", color=c, ms=4, zorder=5)
    i1, i2 = int(np.argmin(out1)), int(np.argmin(out2))
    ax.annotate("", xy=(B[i2], out2[i2]*0.92), xytext=(B[i1], out1[i1]*0.92),
                arrowprops=dict(arrowstyle="-|>", color="0.3", lw=0.9,
                                connectionstyle="arc3,rad=-0.3"))
    ax.text(math.sqrt(B[i1]*B[i2]), 0.062, "label budget ↑\noptimum →", ha="center",
            fontsize=6.0, color="0.25")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks([8,64,512,4096]); ax.set_xticklabels(["8","64","512","4096"])
    ax.set_yticks([]); ax.minorticks_off()
    ax.set_xlabel("grid resolution $B$ (log)")
    ax.set_ylabel("risk bound (a.u.)")
    ax.legend(frameon=False, loc="upper center", handlelength=1.5, borderaxespad=0.05)
    ax.text(0.03, 0.05, "$B^{*}_{\\mathrm{out}}\\asymp\\sqrt{n_{\\mathrm{lab}}/2\\alpha}"
                        "\\quad B^{*}_{\\mathrm{in}}\\asymp n_{\\mathrm{ctx}}^{1/(d+2)}$",
            transform=ax.transAxes, fontsize=6.4)

def hero_panel_data(ax_in, ax_out):
    ed, do = load_factorial_cells()
    VV = [256, 1024, 4096]
    for ax, vary in [(ax_in, "in"), (ax_out, "out")]:
        for cells, c, lab in [(ed, "#2c7fb8", "enc–dec"), (do, "#d95f0e", "dec-only")]:
            allc = []
            for ds in DSETS:
                ys = [cells[ds][(v,1024)] for v in VV] if vary == "in" else \
                     [cells[ds][(256,v)] for v in VV]
                allc.append(100*(np.array(ys)/min(ys) - 1))
            A = np.array(allc)
            med = np.median(A, axis=0)
            q1, q3 = np.percentile(A, 25, axis=0), np.percentile(A, 75, axis=0)
            ax.fill_between(VV, q1, q3, color=c, alpha=0.15, lw=0, zorder=2)
            ax.plot(VV, med, color=c, lw=1.7, marker="o", ms=2.6, zorder=4,
                    label=lab if vary == "in" else None)
        ax.set_xscale("log", base=2)
        ax.set_xticks(VV); ax.set_xticklabels(["256","1k","4k"])
        ax.minorticks_off()
        ax.set_ylim(-1.2, 22)
    ax_in.set_ylabel("CRPS above best (%)")
    ax_in.set_xlabel("$V_{\\mathrm{in}}$ ($V_{\\mathrm{out}}{=}1024$)")
    ax_out.set_xlabel("$V_{\\mathrm{out}}$ ($V_{\\mathrm{in}}{=}256$)")
    ax_in.legend(frameon=False, loc="upper left", handlelength=1.3, borderaxespad=0.1)
    ax_in.set_title("input: nearly free", fontsize=7.0, style="italic", pad=2)
    ax_out.set_title("output: interior", fontsize=7.0, style="italic", pad=2)
    plt.setp(ax_out.get_yticklabels(), visible=False)

def fig_hero():
    fig = plt.figure(figsize=(7.0, 2.2), dpi=200)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.32, 1.02, 0.56, 0.56],
                          left=0.006, right=0.995, top=0.845, bottom=0.16, wspace=0.33)
    axa = fig.add_subplot(gs[0]); hero_panel_pipeline(axa)
    axb = fig.add_subplot(gs[1]); hero_panel_law(axb)
    axc1 = fig.add_subplot(gs[2]); axc2 = fig.add_subplot(gs[3], sharey=axc1)
    hero_panel_data(axc1, axc2)
    axa.text(0.01, 1.10, "(a) a vocabulary is a statistical interface", transform=axa.transAxes,
             fontsize=7.5, fontweight="bold", va="bottom")
    axb.text(-0.06, 1.10, "(b) the two-sided law", transform=axb.transAxes,
             fontsize=7.5, fontweight="bold", va="bottom")
    axc1.text(-0.28, 1.10, "(c) trained forecasters, 8 datasets", transform=axc1.transAxes,
              fontsize=7.5, fontweight="bold", va="bottom")
    for ext in ("pdf","png"): fig.savefig(f"{OUT}/FIG_HERO_v1.{ext}")
    plt.close(fig)

# ---------------------------------------------------------------- sanity
def sanity():
    t = parse_p18_table()
    print("Table1 parse: E-D daggers:", sum(t[d]["dag_ed"] for d in DSETS),
          " D-O daggers:", sum(t[d]["dag_do"] for d in DSETS),
          " finest-best:", [d for d in DSETS if t[d]["best_ed"] == 4096], [d for d in DSETS if t[d]["best_do"] == 4096])
    cols = load_matrix()
    for cname in ["repl","roll","dense"]:
        print(f"  {cname}:", {ds: round(cols[cname][ds]['v'],1) for ds in DSETS if ds in cols[cname]})

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    sanity()
    tol = load_tolerance()
    fig_tol_overlay(tol)
    fig_tol_grid(tol)
    fig_matrix(load_matrix())
    fig_hero()
    print("done ->", OUT)
