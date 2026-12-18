#!/usr/bin/env python3
"""
Washout state resemblance, fast vs slow learners.

For each participant the whole-DMN seed map during washout is correlated with
the same participant's late-learning map and baseline map; the difference of
the Fisher-z values, z(r_WO,LL) - z(r_WO,B), is positive when washout looks
more like late learning than baseline.

Reads state_resemblance_stats.tsv and state_resemblance_nulls.npz from
STATE_RESEMBLANCE_DIR (see config.py), draws half-violins with individual participants
and the group mean +/- 95% CI, and marks the Welch test between groups.

Outputs (in <STATE_RESEMBLANCE_DIR>/figures):
    panelA_nature_183mm.{pdf,svg,png}   for a double-column figure
    panelA_nature_120mm.{pdf,svg,png}   for a stand-alone figure
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import config  # noqa: E402
SRC = config.STATE_RESEMBLANCE_DIR
OUT = os.path.join(SRC, "figures")
os.makedirs(OUT, exist_ok=True)

MM = 1 / 25.4
INK, MUTED = "#1A1A1A", "#6E6E6E"
FAST, SLOW = "#EF7B6A", "#138086"
FAST_L, SLOW_L = "#F9CDC5", "#A6D2D9"
BC, LLC = "#7A8B99", "#2E7D6F"
DOT = "#4D4D4D"  # participant dots, neutral grey

T = pd.read_csv(f"{SRC}/state_resemblance_stats.tsv", sep="\t").set_index("measure")
Z = np.load(f"{SRC}/state_resemblance_nulls.npz", allow_pickle=True)
GRP, TH = Z["grp"], Z["v_a_diff_zcorr"]
R = T.loc["a_diff_zcorr"]
NF, NS = int((GRP == 0).sum()), int((GRP == 1).sum())


def build(width_mm, height_mm, FS, FS_TICK, tag):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5,
        "xtick.major.size": 2, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    ax = fig.add_axes([0.105, 0.300, 0.875, 0.480])
    lo, hi = TH.min() - 0.135, TH.max() + 0.175
    xs = np.linspace(lo, hi, 400)
    ax.axvline(0, color="#C4C4C4", lw=0.7, zorder=1)
    MEANY = []
    for gi, (col, fill, lab, n, y0) in enumerate(
            [(FAST, FAST_L, "Fast", NF, 1.0), (SLOW, SLOW_L, "Slow", NS, 0.0)]):
        v = TH[GRP == gi]
        d = st.gaussian_kde(v)(xs)
        d = d / d.max() * 0.30
        ax.fill_between(xs, y0 + 0.30, y0 + 0.30 + d, color=fill, alpha=0.95,
                        linewidth=0, zorder=2)
        ax.plot(xs, y0 + 0.30 + d, color=col, lw=1.0, zorder=3)
        rng = np.random.default_rng(7 + gi)
        # dots neutral grey so the group colour carries only the summary
        ax.scatter(v, y0 + 0.17 + rng.uniform(-0.085, 0.085, len(v)), s=11,
                   color=DOT, alpha=0.80, linewidths=0, zorder=5)
        ci = st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        ax.errorbar([v.mean()], [y0 + 0.035], xerr=[ci], color=col, lw=0,
                    elinewidth=1.5, capsize=2.6, capthick=1.0, zorder=6)
        ax.scatter([v.mean()], [y0 + 0.035], s=28, marker="|", color=col,
                   linewidths=1.9, zorder=7)
        MEANY.append(y0 + 0.035)
        # group label, kept below the violin outline (y0 + 0.30)
        ax.text(lo + 0.006, y0 + 0.115, f"{lab}\n$n$ = {n}", fontsize=FS,
                color=col, va="center", ha="left", fontweight="bold",
                linespacing=1.35)
    ax.set_yticks([])
    ax.set_ylim(-0.10, 1.80)
    ax.set_xlim(lo, hi)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Washout map similarity to late learning minus baseline\n"
                  "$z(r_{WO,LL}) - z(r_{WO,B})$", labelpad=2,
                  linespacing=1.55)
    ax.text(-0.008, 1.74, "resembles baseline  ←", fontsize=FS_TICK, color=BC,
            ha="right", va="center")
    ax.text(0.008, 1.74, "→  resembles late learning", fontsize=FS_TICK,
            color=LLC, ha="left", va="center")
    # bracket between the two group means for the between-group test
    xb = TH.max() + 0.055
    tick = (hi - lo) * 0.011
    y_hi, y_lo = max(MEANY), min(MEANY)
    ax.plot([xb, xb + tick, xb + tick, xb], [y_hi, y_hi, y_lo, y_lo],
            color=INK, lw=0.8, solid_capstyle="butt", zorder=8,
            clip_on=False)
    star = ("***" if R.p_welch < 1e-3 else "**" if R.p_welch < 1e-2
            else "*" if R.p_welch < 0.05 else "n.s.")
    ax.text(xb + tick * 2.2, (y_hi + y_lo) / 2 + 0.055, star, fontsize=FS + 3,
            ha="left", va="center", color=INK, fontweight="bold", zorder=8)
    ax.text(xb + tick * 2.2, (y_hi + y_lo) / 2 - 0.115,
            f"$P$ = {R.p_welch:.3f}", fontsize=FS_TICK, ha="left",
            va="center", color=INK, zorder=8)

    ax.set_title((f"Hedges' $g$ = {R.hedges_g:+.2f} "
                  f"[{R.g_lo:+.2f}, {R.g_hi:+.2f}]").replace("-", "−"),
                 fontsize=FS, pad=4, color=INK)
    for ext, kw in [("pdf", {}), ("svg", {}), ("png", dict(dpi=600))]:
        fig.savefig(f"{OUT}/panelA_nature_{tag}.{ext}", facecolor="white", **kw)
    print(f"saved panelA_nature_{tag} ({width_mm} x {height_mm} mm)")
    plt.close(fig)


build(183, 54, 7, 6, "183mm")
build(120, 52, 7, 6, "120mm")
