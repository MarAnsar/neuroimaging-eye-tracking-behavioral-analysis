#!/usr/bin/env python3
"""
Epoch bar plot and statistics (B / EL / LL / EW / LW per day, faster vs slower learners).

Groups
  Faster and slower learners are defined by functional principal component analysis
  (fPCA) of each participant's two-day cursor-error trajectory: participants are split
  at the median of their first-component (fPC1) score. The split is read from SPLIT,
  a table with one row per participant (columns: sub, group = "fast" | "slow").

Epochs, defined from the data's own epoch labels within each day:
    B    all baseline bins
    EL   the first N_EARLY learning bins
    LL   the last N_LATE learning bins
    EW   the first EW_BINS washout bins
    LW   the remaining washout bins

Error sign: (rotation - adaptation) during learning, -adaptation elsewhere, so
positive values are errors in the direction of the perturbation.

Statistics, per day x epoch, faster vs slower:
    two-sided Welch's t-test (used for the stars), Hedges' g, Mann-Whitney U.
Stars: * P < 0.05, ** P < 0.01, *** P < 0.001.

Outputs (in OUT):
    fpca_phase_bars_welch.{png,svg,pdf}     bars + s.e.m. + stars
    fpca_phase_bars_stats_welch.tsv         per day x epoch statistics
    fpca_phase_bars_persubject_welch.tsv    per participant x day x epoch means
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, mannwhitneyu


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
PHASES = ["B", "EL", "LL", "EW", "LW"]
ROT = 45.0
LEARN_EPOCHS = {"early", "-", "late"}
N_EARLY, N_LATE, EW_BINS = 15, 15, 8

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42})


def stars_for(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else ""


# Data
d = pd.read_csv(CSV).rename(columns={"error": "adaptation"})
d = d[d["ses"].isin(["ses-01", "ses-02"])].copy()
d["Day"] = d["ses"].map({"ses-01": 1, "ses-02": 2})
d["Error"] = np.where(d["epoch"].isin(LEARN_EPOCHS), ROT - d["adaptation"], -d["adaptation"])

sp = pd.read_csv(SPLIT, sep="\t")
assert set(sp["sub"]) == set(d["sub"]), "participants differ between split and data"
d["grp"] = d["sub"].map(dict(zip(sp["sub"], sp["group"])))

EPO = {"base": 0, "early": 1, "-": 2, "late": 3, "washout": 4}
d["_e"] = d["epoch"].map(EPO)
d = d.sort_values(["sub", "Day", "_e", "trial_bin"])


def label_phases(g):
    out = pd.Series(index=g.index, dtype=object)
    out[g["epoch"] == "base"] = "B"
    lm = g["epoch"].isin(LEARN_EPOCHS)
    li = np.arange(lm.sum())
    lab = np.full(lm.sum(), None, dtype=object)
    lab[li < N_EARLY] = "EL"
    lab[li >= lm.sum() - N_LATE] = "LL"
    out[lm] = lab
    wm = g["epoch"] == "washout"
    out[wm] = np.where(np.arange(wm.sum()) < EW_BINS, "EW", "LW")
    return out


d["Phase"] = (d.groupby(["sub", "Day"], group_keys=False)
              .apply(label_phases, include_groups=False).reindex(d.index))
PS = (d.dropna(subset=["Phase"])
      .groupby(["sub", "grp", "Day", "Phase"])["Error"].mean().reset_index())
PS.to_csv(f"{OUT}/fpca_phase_bars_persubject_welch.tsv", sep="\t", index=False)

# Statistics
rows = []
for day in (1, 2):
    for ph in PHASES:
        s = PS[(PS.Day == day) & (PS.Phase == ph)]
        a = s[s.grp == "fast"]["Error"].dropna().values
        b = s[s.grp == "slow"]["Error"].dropna().values
        sp_ = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                      / (len(a) + len(b) - 2))
        rows.append(dict(day=day, phase=ph,
                         mean_fast=a.mean(), mean_slow=b.mean(),
                         sem_fast=a.std(ddof=1) / np.sqrt(len(a)),
                         sem_slow=b.std(ddof=1) / np.sqrt(len(b)),
                         hedges_g=(a.mean() - b.mean()) / sp_
                         * (1 - 3 / (4 * (len(a) + len(b)) - 9)),
                         p_welch=ttest_ind(a, b, equal_var=False).pvalue,
                         p_mannwhitney=mannwhitneyu(a, b).pvalue))
ST = pd.DataFrame(rows)
ST["stars"] = ST["p_welch"].apply(stars_for)
ST.to_csv(f"{OUT}/fpca_phase_bars_stats_welch.tsv", sep="\t", index=False)
STAR_P = {(r.day, r.phase): r.p_welch for r in ST.itertuples()}

YLO = min(PS["Error"].min() * 1.15, -5)
YHI = PS["Error"].max() * 1.30

# Figure
fig, ax = plt.subplots(figsize=(6.2, 5.0))
width = 0.36
gap = len(PHASES) + 0.6
positions = np.array([di * gap + bi for di in (0, 1)
                      for bi in range(len(PHASES))], dtype=float)
for grp, col, lab in [("fast", COLOR_FAST, "Faster learners"),
                      ("slow", COLOR_SLOW, "Slower learners")]:
    means, sems, xs = [], [], []
    for di, day in enumerate([1, 2]):
        for bi, ph in enumerate(PHASES):
            v = PS[(PS.Day == day) & (PS.Phase == ph) & (PS.grp == grp)]["Error"]
            means.append(v.mean())
            sems.append(v.std(ddof=1) / np.sqrt(len(v)))
            xs.append(di * gap + bi)
    off = (-0.5 if grp == "fast" else 0.5) * width
    ax.bar(np.asarray(xs) + off, means, width=width, yerr=sems, color=col,
           capsize=2.5, zorder=2, error_kw={"lw": 1.0}, label=lab)

ax.axhline(0, color="grey", lw=0.4, zorder=1)
ax.axvline((len(PHASES) - 1 + gap) / 2, color="grey", lw=0.7, ls="--", zorder=1)
for idx, (day, ph) in enumerate([(dy, p) for dy in (1, 2) for p in PHASES]):
    s = stars_for(STAR_P[(day, ph)])
    if s:
        ax.text(positions[idx], YHI * 0.97, s, ha="center", va="top", fontsize=11)
ax.set_xlim(-0.8, gap + len(PHASES) - 1 + 0.8)
ax.set_xticks(positions)
ax.set_xticklabels(PHASES * 2, fontsize=9)
ax.set_ylim(YLO, YHI)
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Cursor error (°)", fontsize=12)
ax.tick_params(labelsize=10)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.text((len(PHASES) - 1) / 2, YHI, "Day 1", ha="center", color="grey",
        fontweight="bold", fontsize=11, va="bottom")
ax.text(gap + (len(PHASES) - 1) / 2, YHI, "Day 2", ha="center", color="grey",
        fontweight="bold", fontsize=11, va="bottom")
ax.legend(frameon=False, fontsize=9.5, loc="lower right")
fig.tight_layout()
for ext in ("png", "svg", "pdf"):
    fig.savefig(f"{OUT}/fpca_phase_bars_welch.{ext}",
                dpi=600 if ext == "png" else None, facecolor="white")
plt.close(fig)
print("saved fpca_phase_bars_welch")
print(ST[["day", "phase", "mean_fast", "mean_slow", "hedges_g", "p_welch",
          "p_mannwhitney", "stars"]].round(4).to_string(index=False))
