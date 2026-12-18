#!/usr/bin/env python3
"""
Cursor-error curves and epoch bars for faster vs slower learners, sharing one y axis.

Groups
  Faster and slower learners are defined by functional principal component analysis
  (fPCA) of each participant's two-day cursor-error trajectory: participants are split
  at the median of their first-component (fPC1) score. The split is read from SPLIT,
  a table with one row per participant (columns: sub, group = "fast" | "slow").

Left panel   concatenated Day 1 -> Day 2 timeline, group means +/- s.e.m. per bin,
             epoch labels and a day divider.
Right panel  mean error per epoch (B, EL, LL, EW, LW) for each day and group,
             drawn on the same y axis so each bar sits at the height of the curve
             it summarises.

Epochs, defined from the data's own epoch labels within each day:
    B    all baseline bins
    EL   the first N_EARLY learning bins
    LL   the last N_LATE learning bins
    EW   the first EW_BINS washout bins
    LW   the remaining washout bins

Error sign: (rotation - adaptation) during learning, -adaptation elsewhere, so
positive values are errors in the direction of the perturbation.

Statistics: two-sided Welch's t-test between groups for every day x epoch.
Stars: * P < 0.05, ** P < 0.01, *** P < 0.001.

Outputs (in OUT):fpca_curves_plus_bars_welch.{png,svg,pdf}
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind


def first(c):
    for p in c:
        if os.path.exists(p):
            return p
    return c[0]


# Paths
PROJ = first(["/Users/maryam/Documents/Claude/Projects/Washout project/PC1vsPC2"])
CSV = first(["/Users/maryam/Desktop/adaptation-manifolds/adaptman/32subjects/"
             "VAN_SM_analysis/behavioral/fPCA/fpca2/adaptation/"
             "correct adaptation_All/subject_behavior_bin_degrees_corrected.csv"])
SPLIT = f"{PROJ}/fPCA/fpc1_split_bothdays.tsv"  # fPC1 median split
OUT = f"{PROJ}/fPCA/bar plots"
os.makedirs(OUT, exist_ok=True)

# Settings
COLOR_FAST, COLOR_SLOW = "#EF7B6A", "#138086"
FAST_LIGHT, SLOW_LIGHT = "#F9CDC5", "#A6D2D9"  # lighter shades for the s.e.m. bands
PHASES = ["B", "EL", "LL", "EW", "LW"]
ROT = 45.0
LEARN = {"early", "-", "late"}
SESSIONS = ["ses-01", "ses-02"]
EPO = {"base": 0, "early": 1, "-": 2, "late": 3, "washout": 4}
N_EARLY, N_LATE, EW_BINS = 15, 15, 8
YLIM = (-30, 48)
YTICKS = np.arange(-20, 41, 10)

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42})


def stars_for(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else ""


# Data
d = pd.read_csv(CSV).rename(columns={"error": "adaptation"})
d = d[d["ses"].isin(SESSIONS)].copy()
d["err"] = np.where(d["epoch"].isin(LEARN), ROT - d["adaptation"], -d["adaptation"])
d["Day"] = d["ses"].map({"ses-01": 1, "ses-02": 2})
d["_e"] = d["epoch"].map(EPO)
d = d.sort_values(["sub", "Day", "_e", "trial_bin"])
d["_k"] = d["ses"] + "||" + d["epoch"].astype(str) + "||" + d["trial_bin"].astype(str)
d["concat"] = d.groupby("sub")["_k"].transform(lambda s: pd.factorize(s, sort=False)[0])
NB = int(d["concat"].max() + 1)
DAY_DIV = d[d["ses"] == "ses-01"]["concat"].max() + 1.5

sp = pd.read_csv(SPLIT, sep="\t")
assert set(sp["sub"]) == set(d["sub"]), "participants differ between split and data"
GRP = dict(zip(sp["sub"], sp["group"]))
d["grp"] = d["sub"].map(GRP)
RANGES = d.groupby(["ses", "epoch"])["concat"].agg(["min", "max"])


def label_phases(g):
    out = pd.Series(index=g.index, dtype=object)
    out[g["epoch"] == "base"] = "B"
    lm = g["epoch"].isin(LEARN)
    n = int(lm.sum())
    lab = np.full(n, None, dtype=object)
    li = np.arange(n)
    lab[li < N_EARLY] = "EL"
    lab[li >= n - N_LATE] = "LL"
    out[lm] = lab
    wm = g["epoch"] == "washout"
    out[wm] = np.where(np.arange(int(wm.sum())) < EW_BINS, "EW", "LW")
    return out


d["Phase"] = (d.groupby(["sub", "Day"], group_keys=False)
              .apply(label_phases, include_groups=False).reindex(d.index))
PS = (d.dropna(subset=["Phase"])
      .groupby(["sub", "grp", "Day", "Phase"])["err"].mean().reset_index())

# Statistics
STAR_P = {}
for day in (1, 2):
    for ph in PHASES:
        g = PS[(PS.Day == day) & (PS.Phase == ph)].dropna(subset=["err"])
        a = g[g.grp == "fast"]["err"].values
        b = g[g.grp == "slow"]["err"].values
        STAR_P[(day, ph)] = ttest_ind(a, b, equal_var=False).pvalue

# Figure
fig = plt.figure(figsize=(13.6, 5.0))
gs = fig.add_gridspec(1, 2, width_ratios=[3.0, 1.5], wspace=0.06,
                      left=0.062, right=0.985, top=0.90, bottom=0.135)
ax = fig.add_subplot(gs[0])
ax_bar = fig.add_subplot(gs[1], sharey=ax)

# Left: concatenated curves
for grp, col, fill, lab in [("fast", COLOR_FAST, FAST_LIGHT, "Faster learners"),
                            ("slow", COLOR_SLOW, SLOW_LIGHT, "Slower learners")]:
    g = d[d["grp"] == grp].groupby("concat")["err"]
    m, se = g.mean(), g.sem()
    ax.plot(m.index, m.values, color=col, lw=0.9, label=lab, zorder=3)
    ax.fill_between(m.index, m - se, m + se, color=fill, alpha=0.7, lw=0, zorder=2)
ax.axhline(0, color="grey", lw=0.4, zorder=1)
for ses in SESSIONS:
    b0, b1 = RANGES.loc[(ses, "base")]
    l0 = RANGES.loc[(ses, "early"), "min"]
    l1 = RANGES.loc[(ses, "late"), "max"]
    w0, w1 = RANGES.loc[(ses, "washout")]
    for xv in [l0 - .5, w0 - .5]:
        ax.axvline(xv, color="grey", lw=0.4, zorder=1)
    ax.text((b0 + b1) / 2, 42, "baseline", ha="center", color="grey", fontsize=8)
    ax.text((l0 + l1) / 2, 42, "learning (45° CW)", ha="center", color="grey", fontsize=8)
    ax.text((w0 + w1) / 2, 42, "washout", ha="center", color="grey", fontsize=8)
ax.axvline(DAY_DIV, color="grey", lw=0.6, ls="--", zorder=4)
ax.text(DAY_DIV / 2, 46, "Day 1", ha="center", color="grey", fontweight="bold")
ax.text(DAY_DIV + (NB - DAY_DIV) / 2, 46, "Day 2", ha="center", color="grey",
        fontweight="bold")
ax.set_xlim(0, NB + 1)
ax.set_ylim(*YLIM)
ax.set_yticks(YTICKS)
ax.set_xlabel("Trial bin (Day 1 → Day 2, 8 trials per bin)")
ax.set_ylabel("Cursor error (°)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=9)

# Right: epoch bars on the same y axis
width = 0.36
gap = len(PHASES) + 0.6
positions = np.array([di * gap + bi for di in (0, 1)
                      for bi in range(len(PHASES))], dtype=float)
for grp, col in [("fast", COLOR_FAST), ("slow", COLOR_SLOW)]:
    means, sems, xs = [], [], []
    for di, day in enumerate([1, 2]):
        for bi, ph in enumerate(PHASES):
            v = PS[(PS.Day == day) & (PS.Phase == ph) & (PS.grp == grp)]["err"].dropna()
            means.append(v.mean())
            sems.append(v.std(ddof=1) / np.sqrt(len(v)))
            xs.append(di * gap + bi)
    off = (-0.5 if grp == "fast" else 0.5) * width
    ax_bar.bar(np.asarray(xs) + off, means, width=width, yerr=sems, color=col,
               capsize=2.5, zorder=2, error_kw={"lw": 1.0})
ax_bar.axhline(0, color="grey", lw=0.4, zorder=1)
ax_bar.axvline((len(PHASES) - 1 + gap) / 2, color="grey", lw=0.6, ls="--", zorder=4)
for idx, (day, ph) in enumerate([(dy, p) for dy in (1, 2) for p in PHASES]):
    s = stars_for(STAR_P[(day, ph)])
    if s:
        ax_bar.text(positions[idx], 38, s, ha="center", va="bottom", fontsize=11)
ax_bar.text((len(PHASES) - 1) / 2, 46, "Day 1", ha="center", color="grey",
            fontweight="bold")
ax_bar.text(gap + (len(PHASES) - 1) / 2, 46, "Day 2", ha="center", color="grey",
            fontweight="bold")
ax_bar.set_xlim(-0.8, gap + len(PHASES) - 1 + 0.8)
ax_bar.set_xticks(positions)
ax_bar.set_xticklabels(PHASES * 2, fontsize=9)
ax_bar.set_xlabel("Epoch")
plt.setp(ax_bar.get_yticklabels(), visible=False)
ax_bar.tick_params(axis="y", length=0)
for s in ("top", "right", "left"):
    ax_bar.spines[s].set_visible(False)

for ext in ("png", "svg", "pdf"):
    fig.savefig(f"{OUT}/fpca_curves_plus_bars_welch.{ext}",
                dpi=600 if ext == "png" else None, facecolor="white")
plt.close(fig)
print("saved fpca_curves_plus_bars_welch")
for day in (1, 2):
    for ph in PHASES:
        print(f"  Day {day} {ph:2s}  Welch P = {STAR_P[(day, ph)]:.4f}  "
              f"{stars_for(STAR_P[(day, ph)])}")
