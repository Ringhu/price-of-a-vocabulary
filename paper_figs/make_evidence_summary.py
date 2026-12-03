#!/usr/bin/env python3
"""Evidence-summary figure, v3 (extended version, Appendix H).

Same layout as v2.  The two "finest out" columns and the two "fine in" columns are now read
from the main table (figures/generated/TABLE_P18_DUALGRID.tex), so their values
and significance markers are exactly those of Table 1:
  finest out: value = excess (%) of V_out=4096 over the row best;
              filled up   = a coarser output is significantly better (dagger / double dagger),
              filled down = coarser outputs significantly worse (circle), open = by sign only.
  fine in:    value and 95% interval of the input-refinement cost; filled = interval excludes 0.
The other three columns are unchanged from v2 (same local result files).

Usage: python make_evidence_summary.py [OUT_DIR]   (default: paper_figs/out)
"""
import os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_data as m

TABLE = f"{m.TABLE_DIR}/TABLE_P18_DUALGRID.tex"
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else m.OUT
os.makedirs(OUT_DIR, exist_ok=True)
DSETS, DLAB = m.DSETS, m.DLAB

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def parse_table1():
    rows = {}
    for line in open(TABLE):
        cells = [c.strip() for c in line.rstrip().rstrip("\\").split("&")]
        if len(cells) != 11 or cells[0] == "Dataset":
            continue
        ds = cells[0].replace("\\_", "_")
        def out_side(c256, c1024, excess):
            marks = c256 + c1024
            return dict(v=float(excess), better="dagger" in marks, worse="circ" in marks)
        def in_side(c):
            v, lo, hi = (float(x) for x in re.findall(r"[+-]\d+\.\d+", c))
            return dict(v=v, lo=lo, hi=hi)
        rows[ds] = dict(ed=out_side(cells[1], cells[2], cells[4]), do=out_side(cells[5], cells[6], cells[8]),
                        edin=in_side(cells[9]), doin=in_side(cells[10]))
    assert sorted(rows) == sorted(DSETS), sorted(rows)
    return rows


m.parse_p18_table = lambda: {ds: dict(best_ed=0, cost_ed=0.0, dag_ed=False, best_do=0, cost_do=0.0,
                                      dag_do=False, in_ed=0.0, in_do=0.0) for ds in DSETS}
cols = m.load_matrix()          # repl / roll / dense come from here; the other four are replaced below
t1 = parse_table1()
for k in ("ed", "do", "edin", "doin"):
    cols[k] = {ds: t1[ds][k] for ds in DSETS}

order = ["ed", "do", "repl", "roll", "dense", "edin", "doin"]
heads = ["finest out\nE–D", "finest out\nD-only", "4096:1024\nrepl.", "4096:1024\nH=336",
         "dense lab.\nshrink", "fine in\nE–D", "fine in\nD-only"]
M = np.full((len(DSETS), len(order)), np.nan)
mark = [[None for _ in order] for _ in DSETS]
for j, cname in enumerate(order):
    for i, ds in enumerate(DSETS):
        if ds not in cols[cname]:
            continue
        d = cols[cname][ds]; v = d["v"]; M[i, j] = v
        if "better" in d:
            if d["better"]: mark[i][j] = ("^", True)
            elif d["worse"]: mark[i][j] = ("v", True)
            else: mark[i][j] = ("^", False) if v > 0 else ("v", False)
        else:
            lo, hi = d["lo"], d["hi"]
            if lo > 0: mark[i][j] = ("^", True)
            elif hi < 0: mark[i][j] = ("v", True)
            else: mark[i][j] = ("^", False) if v > 0 else ("v", False)

fig, ax = plt.subplots(figsize=(3.45, 2.75), dpi=200)
vmax = 25
im = ax.imshow(np.clip(M, -vmax, vmax), cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
for i in range(len(DSETS)):
    for j in range(len(order)):
        if np.isnan(M[i, j]):
            ax.text(j, i, "--", ha="center", va="center", fontsize=6, color="0.45"); continue
        c = "white" if abs(np.clip(M[i, j], -vmax, vmax)) > 0.7 * vmax else "black"
        ax.text(j - 0.14, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=5.9, color=c)
        mk, filled = mark[i][j]
        ax.scatter([j + 0.30], [i], marker=mk, s=9, facecolors=c if filled else "none",
                   edgecolors=c, linewidths=0.7, zorder=5)
ax.set_xticks(range(len(order))); ax.set_xticklabels(heads, fontsize=5.4)
ax.set_yticks(range(len(DSETS))); ax.set_yticklabels([DLAB[d] for d in DSETS], fontsize=6.6)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
cb.set_label("relative CRPS effect (%), blue = as hypothesized", fontsize=5.9)
cb.ax.tick_params(labelsize=5.6)
proxies = [Line2D([], [], ls="none", marker="^", ms=3.4, mfc="k", mec="k"),
           Line2D([], [], ls="none", marker="^", ms=3.4, mfc="none", mec="k"),
           Line2D([], [], ls="none", marker="v", ms=3.4, mfc="none", mec="k"),
           Line2D([], [], ls="none", marker="v", ms=3.4, mfc="k", mec="k")]
fig.legend(proxies, ["supports, significant", "supports", "against", "against, significant"],
           loc="lower center", ncol=4, frameon=False, fontsize=5.3, handletextpad=0.15,
           columnspacing=0.9, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.045, 1, 1), pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT_DIR}/evidence_summary.{ext}")
for cname in ("ed", "do", "edin", "doin"):
    print(cname, {ds: (cols[cname][ds]["v"], mark[DSETS.index(ds)][order.index(cname)]) for ds in DSETS})
