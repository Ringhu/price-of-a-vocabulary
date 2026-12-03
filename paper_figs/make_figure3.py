#!/usr/bin/env python3
"""v2: story-board hero (no data panels), triangle-symbol evidence matrix,
dashed no-plateau lines in the 3x3 tolerance grid."""
import math, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figure_data import (read_csv, load_matrix, load_tolerance, MODELS9, BINS,
                             DSETS, DLAB, OUT)

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42,
})

C_IN, C_EST, C_OUT = "#2c7fb8", "#d95f0e", "#756bb1"

# ================================================================ HERO v2
def panel_a(ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    # --- series with quantization grid
    xs = np.linspace(0.25, 2.3, 120)
    ys = 7.55 + 1.05*np.sin(4.1*xs+0.4) + 0.35*np.sin(11*xs)
    for gy in np.linspace(6.25, 9.0, 5):
        ax.plot([0.15, 2.4], [gy, gy], color="0.85", lw=0.5, zorder=1)
    ax.plot(xs, ys, color="0.15", lw=1.1, zorder=3)
    ax.text(1.27, 9.45, "continuous series", ha="center", fontsize=6.2, color="0.25")
    # --- arrow -> tokens
    ax.add_patch(FancyArrowPatch((2.55, 7.6), (3.15, 7.6), arrowstyle="-|>",
                 mutation_scale=7, lw=0.9, color="0.25"))
    ids = ["17", "4", "9", "12"]
    for i, t in enumerate(ids):
        ax.add_patch(Rectangle((3.3+0.62*i, 7.15), 0.54, 0.9, fc="#deebf7",
                     ec=C_IN, lw=1.0, zorder=3))
        ax.text(3.57+0.62*i, 7.6, t, ha="center", va="center", fontsize=6.0, color=C_IN)
    ax.text(4.52, 9.45, "tokens ($V_{\\mathrm{in}}$)", ha="center", fontsize=6.2, color=C_IN)
    # --- arrow -> model
    ax.add_patch(FancyArrowPatch((5.9, 7.6), (6.45, 7.6), arrowstyle="-|>",
                 mutation_scale=7, lw=0.9, color="0.25"))
    ax.add_patch(FancyBboxPatch((6.6, 6.95), 1.5, 1.3, boxstyle="round,pad=0.1",
                 fc="0.96", ec="0.3", lw=0.8))
    ax.text(7.35, 7.6, "model", ha="center", va="center", fontsize=6.6)
    # --- arrow -> histogram forecast
    ax.add_patch(FancyArrowPatch((8.25, 7.6), (8.75, 7.6), arrowstyle="-|>",
                 mutation_scale=7, lw=0.9, color="0.25"))
    hb = [0.25, 0.75, 1.35, 0.85, 0.35]
    for i, h in enumerate(hb):
        ax.add_patch(Rectangle((8.85+0.22*i, 6.95), 0.19, h, fc="#dadaeb", ec=C_OUT, lw=0.7))
    ax.text(9.4, 9.45, "forecast ($V_{\\mathrm{out}}$)", ha="center", fontsize=6.2, color=C_OUT)
    # --- three prices
    yy = 5.15
    ax.text(0.3, yy, "$\\bullet$", fontsize=8, color=C_IN, va="center")
    ax.text(0.75, yy, "reads coarsely  $\\rightarrow\\ 2\\sum_i\\lambda_i D_{\\mathrm{in},i}$",
            fontsize=6.6, va="center", color="0.1")
    ax.text(0.3, yy-1.05, "$\\bullet$", fontsize=8, color=C_OUT, va="center")
    ax.text(0.75, yy-1.05, "speaks coarsely  $\\rightarrow\\ D_{\\mathrm{out}}$",
            fontsize=6.6, va="center", color="0.1")
    ax.text(0.3, yy-2.1, "$\\bullet$", fontsize=8, color=C_EST, va="center")
    ax.text(0.75, yy-2.1, "splits $n$ among contexts  $\\rightarrow\\ 4R\\,\\Psi(\\pi_{\\mathrm{in}})$",
            fontsize=6.6, va="center", color="0.1")
    ax.text(5.0, 0.95, "risk $\\leq$ read $+$ speak $+$ split   (Thm. 4)",
            ha="center", fontsize=6.9, style="italic", color="0.05")

def panel_b(ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    # --- one training window of L positions
    n, x0, w, gap = 13, 0.45, 0.56, 0.10
    y0, h = 7.7, 0.85
    for i in range(n):
        last = (i == n-1)
        ax.add_patch(Rectangle((x0+i*(w+gap), y0), w, h,
                     fc="#fee6ce" if last else "#deebf7",
                     ec=C_OUT if last else C_IN, lw=1.2 if last else 0.7, zorder=3))
    ax.text(0.45+ (n*(w+gap))/2, 9.35, "one training window: $L$ positions",
            ha="center", fontsize=6.6, color="0.15")
    ax.text(x0+(n-1)*(w+gap)+w/2, 7.25, "label", ha="center", fontsize=5.6, color=C_OUT)
    # --- funnel: every position feeds the input grid
    xr = x0 + n*(w+gap) - gap
    ax.add_patch(Polygon([(x0, y0-0.12), (xr, y0-0.12), (3.55, 5.0), (1.15, 5.0)],
                 closed=True, fc=C_IN, alpha=0.16, ec="none", zorder=1))
    ax.add_patch(FancyBboxPatch((0.75, 3.55), 3.2, 1.35, boxstyle="round,pad=0.1",
                 fc="#f3f8fc", ec=C_IN, lw=1.2))
    ax.text(2.35, 4.5, "input grid", ha="center", fontsize=6.8, color=C_IN)
    ax.text(2.35, 3.95, "sees every position", ha="center", fontsize=6.0, color="0.2")
    # --- single line: one label feeds the output grid
    ax.add_patch(FancyArrowPatch((xr-w/2, y0-0.15), (7.6, 4.95), arrowstyle="-|>",
                 mutation_scale=6, lw=1.1, color=C_OUT))
    ax.add_patch(FancyBboxPatch((6.1, 3.55), 3.2, 1.35, boxstyle="round,pad=0.1",
                 fc="#f7f5fb", ec=C_OUT, lw=1.2))
    ax.text(7.7, 4.5, "output grid", ha="center", fontsize=6.8, color=C_OUT)
    ax.text(7.7, 3.95, "one label per window", ha="center", fontsize=6.0, color="0.2")
    # --- budgets
    ax.text(2.35, 2.85, "$n_{\\mathrm{ctx}} = L\\,m$ tokens", ha="center", fontsize=6.6, color=C_IN)
    ax.text(7.7, 2.85, "$n_{\\mathrm{lab}} = m$ labels", ha="center", fontsize=6.6, color=C_OUT)
    ax.text(5.0, 1.75, "in our factorial: 4,915,200 tokens vs 38,400 labels ($\\times$128)",
            ha="center", fontsize=6.2, color="0.25")
    ax.text(5.0, 0.85, "same data — two very different budgets", ha="center",
            fontsize=6.9, style="italic", color="0.05")

def panel_c(ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    # ---- left mini: input law
    lx0, lx1, ly0, ly1 = 0.45, 4.35, 4.15, 8.9
    ax.plot([lx0, lx0, lx1], [ly1, ly0, ly0], color="0.55", lw=0.7)
    t = np.linspace(0, 1, 100)
    ax.plot(lx0+0.15+(lx1-lx0-0.3)*t, ly0+0.4+2.6*np.exp(-5.5*t)+0.25*(1-t),
            color=C_IN, lw=1.6)
    ax.text((lx0+lx1)/2, 9.35, "input grid", ha="center", fontsize=6.8, color=C_IN)
    ax.text((lx0+lx1)/2, 5.6, "refining $\\approx$ free", ha="center", fontsize=6.2,
            style="italic", color="0.2")
    ax.text((lx0+lx1)/2, 3.3, "$B^{*}_{\\mathrm{in}}\\asymp n_{\\mathrm{ctx}}^{1/(d+2)}$",
            ha="center", fontsize=6.6, color="0.1")
    # ---- right mini: output law with moving optimum
    rx0, rx1, ry0, ry1 = 5.55, 9.75, 4.15, 8.9
    ax.plot([rx0, rx0, rx1], [ry1, ry0, ry0], color="0.55", lw=0.7)
    tt = np.linspace(0.04, 1, 140)
    def U(c, s):  # min at t=c
        return ry0+0.55 + s*2.1*(np.log(tt/c))**2/ (np.log(1/0.04))**2 * 4
    u1 = ry0+0.55 + 2.6*((np.log(tt)-np.log(0.22))**2)/3.2
    u2 = ry0+0.30 + 2.6*((np.log(tt)-np.log(0.55))**2)/4.6
    m = u1 < ry1-0.1
    ax.plot(rx0+0.15+(rx1-rx0-0.3)*tt[m], u1[m], color=C_OUT, lw=1.6)
    m2 = u2 < ry1-0.1
    ax.plot(rx0+0.15+(rx1-rx0-0.3)*tt[m2], u2[m2], color=C_OUT, lw=1.2, ls=(0,(3,1.6)), alpha=0.75)
    p1 = (rx0+0.15+(rx1-rx0-0.3)*0.22, ry0+0.55)
    p2 = (rx0+0.15+(rx1-rx0-0.3)*0.55, ry0+0.30)
    ax.plot(*p1, "o", color=C_OUT, ms=3.4, zorder=5)
    ax.plot(*p2, "o", mfc="white", mec=C_OUT, ms=3.4, zorder=5)
    ax.add_patch(FancyArrowPatch((p1[0]+0.12, p1[1]-0.02), (p2[0]-0.12, p2[1]+0.02),
                 arrowstyle="-|>", mutation_scale=6, lw=0.9, color="0.3",
                 connectionstyle="arc3,rad=0.35"))
    ax.text((p1[0]+p2[0])/2+0.15, ry0+1.5, "labels $\\times L$", ha="center",
            fontsize=5.8, color="0.25")
    ax.text((rx0+rx1)/2, 9.35, "output grid", ha="center", fontsize=6.8, color=C_OUT)
    ax.text((rx0+rx1)/2, 3.3, "$B^{*}_{\\mathrm{out}}\\asymp\\sqrt{n_{\\mathrm{lab}}/2\\alpha}$",
            ha="center", fontsize=6.6, color="0.1")
    # ---- factual footer
    ax.text(5.0, 1.75, "8 datasets, 2 architectures: coarse input free or better;",
            ha="center", fontsize=6.2, color="0.25")
    ax.text(5.0, 0.85, "finest output best on 1 of 8; denser labels shift $B^{*}_{\\mathrm{out}}$ only up",
            ha="center", fontsize=6.2, color="0.25")

def fig_hero_v2():
    fig = plt.figure(figsize=(7.0, 2.3), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.06, 1.0, 1.0],
                          left=0.008, right=0.995, top=0.855, bottom=0.03, wspace=0.10)
    axs = [fig.add_subplot(gs[i]) for i in range(3)]
    panel_a(axs[0]); panel_b(axs[1]); panel_c(axs[2])
    heads = ["(a)  one vocabulary, three prices",
             "(b)  two grids, two budgets",
             "(c)  hence two laws — and a moving optimum"]
    for ax, htxt in zip(axs, heads):
        ax.text(0.01, 1.055, htxt, transform=ax.transAxes, fontsize=7.6,
                fontweight="bold", va="bottom")
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False,
                     ec="0.8", lw=0.6, zorder=0))
    for ext in ("pdf","png"): fig.savefig(f"{OUT}/FIG_HERO_v2.{ext}")
    plt.close(fig)

# ================================================================ MATRIX v2
def fig_matrix_v2():
    cols = load_matrix()
    order = ["ed","do","repl","roll","dense","edin","doin"]
    heads = ["finest out\nE–D","finest out\nD-only","4096:1024\nrepl.","4096:1024\nH=336",
             "dense lab.\nshrink","fine in\nE–D","fine in\nD-only"]
    M = np.full((len(DSETS), len(order)), np.nan)
    ann = [["" for _ in order] for _ in DSETS]
    mark = [[None for _ in order] for _ in DSETS]     # (marker, filled)
    for j, cname in enumerate(order):
        col = cols[cname]
        for i, ds in enumerate(DSETS):
            if ds not in col: continue
            d = col[ds]; v = d["v"]
            M[i,j] = v
            ann[i][j] = f"{v:+.1f}"
            if d.get("noci"):
                mark[i][j] = None
            elif "dag" in d:
                if d["rev"]: mark[i][j] = ("v", False)
                elif d["dag"]: mark[i][j] = ("^", True)
                else: mark[i][j] = ("^", False)
            else:
                lo, hi = d["lo"], d["hi"]
                if lo > 0: mark[i][j] = ("^", True)
                elif hi < 0: mark[i][j] = ("v", True)
                elif v > 0: mark[i][j] = ("^", False)
                else: mark[i][j] = ("v", False)
    fig, ax = plt.subplots(figsize=(3.45, 2.75), dpi=200)
    vmax = 25
    im = ax.imshow(np.clip(M, -vmax, vmax), cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(len(DSETS)):
        for j in range(len(order)):
            if np.isnan(M[i,j]):
                ax.text(j, i, "--", ha="center", va="center", fontsize=6, color="0.45")
                continue
            dark = abs(np.clip(M[i,j], -vmax, vmax)) > 0.7*vmax
            c = "white" if dark else "black"
            has_m = mark[i][j] is not None
            ax.text(j-0.14 if has_m else j, i, ann[i][j], ha="center", va="center",
                    fontsize=5.9, color=c)
            if has_m:
                mk, filled = mark[i][j]
                ax.scatter([j+0.30], [i], marker=mk, s=9,
                           facecolors=c if filled else "none",
                           edgecolors=c, linewidths=0.7, zorder=5)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(heads, fontsize=5.4)
    ax.set_yticks(range(len(DSETS))); ax.set_yticklabels([DLAB[d] for d in DSETS], fontsize=6.6)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("relative CRPS effect (%), blue = as predicted", fontsize=5.9)
    cb.ax.tick_params(labelsize=5.6)
    proxies = [Line2D([],[], ls="none", marker="^", ms=3.4, mfc="k", mec="k"),
               Line2D([],[], ls="none", marker="^", ms=3.4, mfc="none", mec="k"),
               Line2D([],[], ls="none", marker="v", ms=3.4, mfc="none", mec="k"),
               Line2D([],[], ls="none", marker="v", ms=3.4, mfc="k", mec="k")]
    fig.legend(proxies, ["supports, significant", "supports", "against", "against, significant"],
               loc="lower center", ncol=4, frameon=False, fontsize=5.3,
               handletextpad=0.15, columnspacing=0.9, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.045, 1, 1), pad=0.3)
    for ext in ("pdf","png"): fig.savefig(f"{OUT}/FIG_EVIDENCE_MATRIX_v2.{ext}")
    plt.close(fig)

# ================================================================ GRID v2
def fig_tol_grid_v2():
    tol = load_tolerance()
    NOPLAT = {"exchange_rate", "weather"}
    fig, axes = plt.subplots(3, 3, figsize=(3.45, 3.25), dpi=200, sharex=True, sharey=True)
    for ax, (label, src, key, c) in zip(axes.flat, MODELS9):
        for ds in DSETS:
            cur = tol[label].get(ds, {})
            bs = [b for b in BINS if b in cur]
            ax.plot(bs, [cur[b] for b in bs], color="0.72", lw=0.55,
                    ls=(0,(2,1.2)) if ds in NOPLAT else "-", zorder=2)
        med = [np.median([tol[label][ds][b] for ds in DSETS if b in tol[label].get(ds, {})]) for b in BINS]
        ax.plot(BINS, med, color=c, lw=1.5, zorder=3)
        ax.axhline(1.0, color="0.4", lw=0.5, ls=":", zorder=1)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_title(label, fontsize=6.4, pad=1.5)
        ax.tick_params(length=2, pad=1)
        ax.minorticks_off()
    axes[0,0].set_ylim(0.8, 14)
    for ax in axes[2]: ax.set_xticks([8,64,1024]); ax.set_xticklabels(["8","64","1k"], fontsize=6)
    for ax in axes[:,0]:
        ax.set_yticks([1,2,4,8]); ax.set_yticklabels(["1×","2×","4×","8×"], fontsize=6)
    fig.supxlabel(r"input requantization $B_{\mathrm{in}}$", fontsize=7.2, y=0.015)
    fig.supylabel("CRPS ratio vs native input", fontsize=7.2, x=0.012)
    fig.tight_layout(pad=0.35, h_pad=0.5, w_pad=0.4)
    for ext in ("pdf","png"): fig.savefig(f"{OUT}/figure3.{ext}")
    plt.close(fig)

if __name__ == "__main__":
    # Only the tolerance grid is used in the paper (Figure 3).  The hero sketch was
    # redrawn by hand, and the evidence matrix is produced by make_evidence_summary.py;
    # fig_matrix_v2 parses the earlier-version layout of Table 1 and no longer applies.
    fig_tol_grid_v2()
    print("v2 done ->", OUT)
