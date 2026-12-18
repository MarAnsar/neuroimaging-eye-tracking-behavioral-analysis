#!/usr/bin/env python3
"""
Return-versus-persistence heat maps per network, for all participants and
for fast and slow learners separately.

For each participant and network (mean over the 237 regions with a
significant whole-brain epoch effect), in the joint PC1-PC3 space of the
two-day average trajectory:

    Sigma = within-subject covariance across windows (3 x 3, ridge 1e-6)
    d_B   = Mahalanobis distance between the washout and baseline centroids
    d_L   = Mahalanobis distance between the washout and learned centroids
    value = d_B - d_L   (> 0: washout closer to the learned state,
                         < 0: closer to baseline)

Each network is tested with a Wilcoxon signed-rank test (one-tailed, H1 > 0,
for fast learners; two-sided otherwise) and FDR-corrected within group.
Cells show the median and the rank-biserial r.

The epoch windows have to be chosen before running (0-based indices into the
per-subject window cache), either below or from the shell:

    B_IDX="0,1" LEARN_IDX="15,16" WO_IDX="19,20" \
    LEARN_LABEL="LATE-LEARN" WO_LABEL="LATE-WASHOUT" \
    python plot_return_vs_persist_heatmaps.py

OUTDIR=<name> writes into a subfolder.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap, rgb_to_hsv, hsv_to_rgb
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.stats import rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests


# Epoch windows (lists of 0-based window indices)
B_IDX = []      # baseline anchor
LEARN_IDX = []  # learned anchor (early or late learning)
WO_IDX = []     # washout epoch being tested
LEARN_LABEL = "LEARNED"   # e.g. "EARLY-LEARN" or "LATE-LEARN"
WO_LABEL = "WASHOUT"      # e.g. "LATE-WASHOUT"


def _env_idx(name, default):
    v = os.environ.get(name)
    return [int(x) for x in v.split(",")] if v else default

B_IDX = _env_idx("B_IDX", B_IDX)
LEARN_IDX = _env_idx("LEARN_IDX", LEARN_IDX)
WO_IDX = _env_idx("WO_IDX", WO_IDX)
LEARN_LABEL = os.environ.get("LEARN_LABEL", LEARN_LABEL)
WO_LABEL = os.environ.get("WO_LABEL", WO_LABEL)

missing = [n for n, v in (("B_IDX", B_IDX), ("LEARN_IDX", LEARN_IDX), ("WO_IDX", WO_IDX)) if not v]
if missing:
    raise SystemExit("Fill in the epoch windows first: " + ", ".join(missing) +
                     " (edit them at the top of the script or set them as environment variables).")


def first(c):
    for p in c:
        if os.path.exists(p): return p
    return c[0]

P = first(["/Users/maryam/Documents/Claude/Projects/Washout project/PC1vsPC2"])
BASE = f"{P}/equal windows' numbers/Whole 237 regions (step1)"
CACHE = f"{P}/multivariate test/figures/trajectory/_subject_windows.npz"
GATE = f"{P}/multivariate test/results_7net_full.tsv"
OUT = f"{BASE}/manuscript heat maps/{LEARN_LABEL.lower()}"
if os.environ.get("OUTDIR"):
    OUT = f"{OUT}/{os.environ['OUTDIR']}"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})

A_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default", "Subcortex", "Cerebellum"]
LTAG = "w" + "-".join(str(i) for i in LEARN_IDX)
WOTAG = "w" + "-".join(str(i) for i in WO_IDX)
FAST = ["sub-26","sub-16","sub-03","sub-17","sub-09","sub-32","sub-19","sub-13","sub-31","sub-18","sub-27","sub-05","sub-23","sub-01","sub-08","sub-30"]
SLOW = ["sub-11","sub-29","sub-15","sub-14","sub-24","sub-07","sub-28","sub-21","sub-06","sub-22","sub-04","sub-12","sub-20","sub-10","sub-25","sub-02"]

z = np.load(CACHE, allow_pickle=True); D1, D2, rois = z["D1"], z["D2"], [str(r) for r in z["rois"]]
n_win = D1.shape[1]
bad = [i for i in B_IDX + LEARN_IDX + WO_IDX if not 0 <= i < n_win]
if bad:
    raise SystemExit(f"Window indices out of range (cache has {n_win} windows, 0-{n_win - 1}): {bad}")
n2i = {r: i for i, r in enumerate(rois)}
full = pd.read_csv(GATE, sep="\t"); gate = full[full["sig"] == 1].copy()
assert len(gate) == 237
nr = {net: [n2i[r] for r in g["roi"].astype(str) if r in n2i] for net, g in gate.groupby("network")}
NETS = [n for n in A_ORDER if n in nr and len(nr[n]) > 0]
sub_ids = [f"sub-{i+1:02d}" for i in range(D1.shape[0])]
GROUPS = {"Fast": np.array([s in FAST for s in sub_ids]), "Slow": np.array([s in SLOW for s in sub_ids])}
arr_all = (D1 + D2) / 2.0  # average of the two days

def joint_vals(arr, net):
    """Per-subject d(WO, B) - d(WO, LEARN) in PC1-3 (Mahalanobis)."""
    p = arr[:, :, nr[net], :3].mean(2); out = np.empty(p.shape[0])
    for s in range(p.shape[0]):
        traj = p[s]
        Bc = traj[B_IDX].mean(0); Lc = traj[LEARN_IDX].mean(0); Wc = traj[WO_IDX].mean(0)
        Si = np.linalg.pinv(np.cov(traj, rowvar=False) + np.eye(3) * 1e-6)
        out[s] = np.sqrt(max((Wc - Bc) @ Si @ (Wc - Bc), 0.)) - np.sqrt(max((Wc - Lc) @ Si @ (Wc - Lc), 0.))
    return out

def rank_biserial_r(v):
    v = np.asarray(v, float); v = v[v != 0]; n = len(v)
    ranks = rankdata(np.abs(v))
    Wpos = ranks[v > 0].sum()
    meanW = n * (n + 1) / 4
    vals, counts = np.unique(np.abs(v), return_counts=True)
    tie_term = (counts ** 3 - counts).sum()
    sdW = np.sqrt(n * (n + 1) * (2 * n + 1) / 24 - tie_term / 48)
    return (Wpos - meanW) / sdW / np.sqrt(n)

VALS = {"Main": {n: joint_vals(arr_all, n) for n in NETS}}
for grp, mask in GROUPS.items():
    a = arr_all[mask]
    VALS[grp] = {n: joint_vals(a, n) for n in NETS}

rows = []
for grp in ["Main", "Fast", "Slow"]:
    for n in NETS:
        v = VALS[grp][n]
        if grp == "Fast":
            try:
                stat, p_two = wilcoxon(v)
                p = p_two / 2 if np.median(v) > 0 else 1 - p_two / 2
            except Exception:
                p = np.nan
        else:
            try:
                p = float(wilcoxon(v)[1])
            except Exception:
                p = np.nan
        rows.append(dict(group=grp, network=n, n_subj=len(v), median=float(np.median(v)),
                          rank_biserial_r=float(rank_biserial_r(v)), p=p))
res = pd.DataFrame(rows)
res["q"] = np.nan
for grp, g in res.groupby("group"):
    res.loc[g.index, "q"] = multipletests(g["p"].fillna(1), method="fdr_bh")[1]
res["sig_unc"] = (res["p"] < 0.05).astype(int)
res["sig_fdr"] = (res["q"] < 0.05).astype(int)
res.to_csv(f"{OUT}/per_network_JOINT3PC_237gate_maha_{LEARN_LABEL}_{WO_LABEL}.tsv", sep="\t", index=False)
print(res.to_string(index=False))

BASE_CMAP = LinearSegmentedColormap.from_list("crimson_navy_matte3", [
    "#1f3350", "#7c93b0", "#f0ece6", "#c1414f", "#7a1626",
])
xs = np.linspace(0, 1, 256)
hsv = rgb_to_hsv(BASE_CMAP(xs)[:, :3])
hsv[:, 1] *= 0.85
hsv[:, 2] = hsv[:, 2] * 0.97 + 0.03
CMAP = LinearSegmentedColormap.from_list("crimson_navy_matte4", hsv_to_rgb(hsv))

def draw(cellvals, sig_unc, sig_fdr, vmax, title, fname, notext=False, fmt="{:.2f}"):
    nrows = len(NETS)
    norm = TwoSlopeNorm(0, -vmax, vmax)
    fig, ax = plt.subplots(figsize=(3.5, 6.4))
    clip = FancyBboxPatch((0, 0), 1, nrows, boxstyle="round,pad=0,rounding_size=0.18",
                          transform=ax.transData, facecolor="none", edgecolor="black", linewidth=0.5, zorder=6)
    for i, n in enumerate(NETS):
        rect = Rectangle((0, i), 1, 1, facecolor=CMAP(norm(cellvals[n])), edgecolor="black", linewidth=0.3)
        rect.set_clip_path(clip); ax.add_patch(rect)
        mark = "**" if sig_fdr[n] else ("*" if sig_unc[n] else "")
        tc = "white" if abs(cellvals[n]) > 0.6 * vmax else "0.15"
        if not notext:
            ax.text(0.5, i + 0.5, fmt.format(cellvals[n]), ha="center", va="center", fontsize=9.5,
                    color=tc, fontweight="bold" if mark else "normal")
        if mark:
            ax.text(0.86, i + 0.22, mark, ha="center", va="center", fontsize=12, fontweight="bold", color=tc)
    ax.add_patch(clip)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, nrows + 0.02); ax.invert_yaxis(); ax.set_aspect("auto")
    ax.set_xticks([0.5]); ax.set_xticklabels(["PC1–PC3\n(joint)"], fontsize=11)
    ax.set_yticks([i + 0.5 for i in range(nrows)]); ax.set_yticklabels(NETS, fontsize=10); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=CMAP), ax=ax, shrink=0.72, pad=0.06)
    cb.set_ticks([-vmax, 0, vmax])
    cb.set_ticklabels(["closer to\nbaseline", "0\nequidistant", f"closer to\n{LEARN_LABEL.lower()}"])
    cb.outline.set_visible(False)
    if not notext:
        ax.set_title(title, fontsize=8.0, fontweight="bold")
    fig.savefig(f"{OUT}/{fname}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{OUT}/{fname}.svg", bbox_inches="tight"); plt.close(fig)

R = res.set_index(["group", "network"])

med_main = {n: R.loc[("Main", n), "median"] for n in NETS}
r_main = {n: R.loc[("Main", n), "rank_biserial_r"] for n in NETS}
su_main = {n: int(R.loc[("Main", n), "sig_unc"]) for n in NETS}
sf_main = {n: int(R.loc[("Main", n), "sig_fdr"]) for n in NETS}
vmax_med_main = max(abs(v) for v in med_main.values()) * 1.02
vmax_r_main = max(abs(v) for v in r_main.values()) * 1.15

HDR = f"{LEARN_LABEL} [{LTAG}] vs {WO_LABEL} [{WOTAG}]"

draw(med_main, su_main, sf_main, vmax_med_main,
     f"Return vs persist — 237-region whole-brain FDR gate, JOINT 3-PC (maha) — BothDays\n"
     f"{HDR}: cell = median(d(WO,B) − d(WO,L))\n"
     f">0 {LEARN_LABEL.lower()}, <0 baseline; Wilcoxon (two-sided), * p<0.05, ** FDR",
     "return_vs_persist_237gate_JOINT_median_BothDays")

draw(r_main, su_main, sf_main, vmax_r_main,
     f"Return vs persist — 237-region whole-brain FDR gate, JOINT 3-PC (maha) — BothDays\n"
     f"{HDR}: cell = rank-biserial r = Z/√N\n"
     f">0 {LEARN_LABEL.lower()}, <0 baseline; Wilcoxon (two-sided), * p<0.05, ** FDR",
     "return_vs_persist_237gate_JOINT_rankbiserialR_BothDays")
draw(r_main, su_main, sf_main, vmax_r_main, "", "return_vs_persist_237gate_JOINT_rankbiserialR_BothDays_notext", notext=True)

med_fs = {g: {n: R.loc[(g, n), "median"] for n in NETS} for g in ["Fast", "Slow"]}
r_fs = {g: {n: R.loc[(g, n), "rank_biserial_r"] for n in NETS} for g in ["Fast", "Slow"]}
vmax_med_fs = max(abs(v) for d in med_fs.values() for v in d.values()) * 1.02
vmax_r_fs = max(abs(v) for d in r_fs.values() for v in d.values()) * 1.15

su_fast = {n: int(R.loc[("Fast", n), "sig_unc"]) for n in NETS}
sf_fast = {n: int(R.loc[("Fast", n), "sig_fdr"]) for n in NETS}
su_slow = {n: int(R.loc[("Slow", n), "sig_unc"]) for n in NETS}
sf_slow = {n: int(R.loc[("Slow", n), "sig_fdr"]) for n in NETS}

draw(med_fs["Fast"], su_fast, sf_fast, vmax_med_fs,
     f"Return vs persist — FAST (n=16) — 237-region FDR gate, JOINT 3-PC — BothDays\n"
     f"{HDR}: cell = median(d(WO,B) − d(WO,L))\n"
     "one-tailed Wilcoxon (H1: >0), * p<0.05, ** FDR",
     "fastslow_JOINT_237gate_median_Fast_BothDays_onetailed")
draw(med_fs["Slow"], su_slow, sf_slow, vmax_med_fs,
     f"Return vs persist — SLOW (n=16) — 237-region FDR gate, JOINT 3-PC — BothDays\n"
     f"{HDR}: cell = median(d(WO,B) − d(WO,L))\n"
     "Wilcoxon signed-rank (two-sided), * p<0.05, ** FDR",
     "fastslow_JOINT_237gate_median_Slow_BothDays")

draw(r_fs["Fast"], su_fast, sf_fast, vmax_r_fs,
     f"Return vs persist — FAST (n=16) — 237-region FDR gate, JOINT 3-PC — BothDays\n"
     f"{HDR}: cell = rank-biserial r = Z/√N\n"
     "one-tailed Wilcoxon (H1: >0), * p<0.05, ** FDR",
     "fastslow_JOINT_237gate_rankbiserialR_Fast_BothDays_onetailed")
draw(r_fs["Fast"], su_fast, sf_fast, vmax_r_fs, "",
     "fastslow_JOINT_237gate_rankbiserialR_Fast_BothDays_onetailed_notext", notext=True)

draw(r_fs["Slow"], su_slow, sf_slow, vmax_r_fs,
     f"Return vs persist — SLOW (n=16) — 237-region FDR gate, JOINT 3-PC — BothDays\n"
     f"{HDR}: cell = rank-biserial r = Z/√N\n"
     "Wilcoxon signed-rank (two-sided), * p<0.05, ** FDR",
     "fastslow_JOINT_237gate_rankbiserialR_Slow_BothDays")
draw(r_fs["Slow"], su_slow, sf_slow, vmax_r_fs, "",
     "fastslow_JOINT_237gate_rankbiserialR_Slow_BothDays_notext", notext=True)

print("\nheat maps saved to", OUT)
