#!/usr/bin/env python3
"""
DMN-dorsal attention and DMN-somatomotor coupling across baseline, late
learning and washout.

Input: seed_DMN_network_level_persubject.npz (from dmn_network_level_test.py,
32 subjects x 8 networks x 3 epochs) and the seed_DMN_slidingwindow_*.tsv
parcel tables.

Statistics: paired t-tests and Wilcoxon signed-rank tests (both reported,
since the somatomotor differences are skewed), Cohen's dz and 10,000-sample
bootstrap CIs. Results are written to dmn_coupling_epoch_stats.tsv.

Figures (183 mm wide, Arial, vector PDF/SVG plus 600 dpi PNG):
  fig1  per-subject epoch profiles for both couplings, and the washout change
        for all 8 target networks (mean, 95% CI)
  fig2  learning change vs washout change per subject, against the
        full-persistence and full-return lines; the two change estimates
        with bootstrap CIs
  fig3  t distributions of the dorsal attention and somatomotor target parcels
        per contrast, FDR-surviving parcels marked, and their counts
  fig1ab_..._sharedy, fig1ab_..._stacked, fig1ab_..._paired_TOST
        variants of panels a-b; the last one uses subject-centred values with
        Cousineau-Morey 95% CIs and shows the paired differences with a TOST
        equivalence band
  panelA_DMN_coupling_trajectory
        panel a on its own, in units of 1e-6
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import ttest_rel, wilcoxon, pearsonr


def first(c):
    for p in c:
        if os.path.exists(p):
            return p
    return c[0]


PROJ = first(["/Users/maryam/Documents/Claude/Projects/Washout project/PC1vsPC2"])
SEEDDIR = f"{PROJ}/equal windows' numbers/Whole 237 regions (step1)/seed maps"
OUT = f"{SEEDDIR}/DMN brain maps plotting/vtk outline/connectivity couplings"
os.makedirs(OUT, exist_ok=True)

MM = 1 / 25.4
W = 183 * MM
FS, FS_TICK, FS_PANEL = 7, 6, 8.5
INK, MUTED, GRID = "#1A1A1A", "#6E6E6E", "#E4E4E4"

# 7-network colours used in all figures
COL = {"DorsAttn": "#5E9A72", "SomMot": "#5B86B0", "Default": "#C76B72",
       "Vis": "#7E5A9B", "SalVentAttn": "#A86FB0", "Limbic": "#BBAE6B",
       "Cont": "#D69A52", "Subcortex": "#7A7A7A", "Cerebellum": "#9C9C9C"}
NICE = {"DorsAttn": "Dorsal attention", "SomMot": "Somatomotor",
        "SalVentAttn": "Salience / VentAttn", "Vis": "Visual", "Limbic": "Limbic",
        "Cont": "Control", "Subcortex": "Subcortex", "Cerebellum": "Cerebellum"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
    "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_TICK,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
})

SCALE = 1e5  # raw values are of order 1e-5
EPOCHS = ["B", "LL", "WO"]
EP_LAB = {"B": "Baseline", "LL": "Late\nlearning", "WO": "Washout"}
PAIR = [("DorsAttn", "DMN–dorsal attention"), ("SomMot", "DMN–somatomotor")]
NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont",
        "Subcortex", "Cerebellum"]
RNG = np.random.default_rng(11)
NBOOT = 10000

z = np.load(f"{SEEDDIR}/seed_DMN_network_level_persubject.npz", allow_pickle=True)
N = len(z["subs"])


def vals(net, ep):
    return z[f"{net}__{ep}"] * SCALE


def boot_ci(x, fn=np.mean, nboot=NBOOT):
    idx = RNG.integers(0, len(x), size=(nboot, len(x)))
    bs = np.array([fn(np.asarray(x)[i]) for i in idx])
    return np.percentile(bs, [2.5, 97.5])


def paired(x, y):
    d = np.asarray(x) - np.asarray(y)
    t, p = ttest_rel(x, y)
    wp = wilcoxon(x, y)[1]
    return dict(mean=d.mean(), t=t, p=p, wp=wp, dz=d.mean() / d.std(ddof=1),
                ci=boot_ci(d), n_up=int((d > 0).sum()))


def pfmt(p):
    return "P < 0.001" if p < 0.001 else f"P = {p:.3f}"


STAT = {}
for net, _ in PAIR:
    B, L, Wv = vals(net, "B"), vals(net, "LL"), vals(net, "WO")
    STAT[net] = {"LL-B": paired(L, B), "WO-LL": paired(Wv, L), "WO-B": paired(Wv, B)}

rows = []
for net, _ in PAIR:
    for k, s in STAT[net].items():
        rows.append(dict(coupling=f"DMN-{net}", contrast=k, n=N, mean_change=s["mean"],
                         ci_lo=s["ci"][0], ci_hi=s["ci"][1], t=s["t"], p_ttest=s["p"],
                         p_wilcoxon=s["wp"], cohen_dz=s["dz"], n_subjects_up=s["n_up"]))
pd.DataFrame(rows).to_csv(f"{OUT}/dmn_coupling_epoch_stats.tsv", sep="\t", index=False)
print(pd.DataFrame(rows).to_string(index=False))


def bracket(ax, x0, x1, y, label, span, colour=INK):
    h = 0.03 * span
    ax.plot([x0, x0, x1, x1], [y, y + h, y + h, y], lw=0.5, color=colour, clip_on=False)
    ax.text((x0 + x1) / 2, y + h * 1.15, label, ha="center", va="bottom",
            fontsize=FS_TICK, color=colour, clip_on=False)


def panel_letter(fig, x, y, ch):
    fig.text(x, y, ch, fontsize=FS_PANEL, fontweight="bold", va="top", ha="left", color=INK)


def save(fig, name):
    for ext, kw in [("pdf", {}), ("svg", {}), ("png", dict(dpi=600))]:
        p = f"{OUT}/{name}.{ext}"
        fig.savefig(p, facecolor="white", **kw)
    print("saved", name)
    plt.close(fig)


# Figure 1: coupling trajectories and specificity
fig = plt.figure(figsize=(W, 68 * MM))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.45], left=0.075, right=0.985,
                      top=0.86, bottom=0.145, wspace=0.42)

for i, (net, title) in enumerate(PAIR):
    ax = fig.add_subplot(gs[0, i])
    V = np.vstack([vals(net, e) for e in EPOCHS])
    x = np.arange(3)
    for s in range(V.shape[1]):
        ax.plot(x, V[:, s], color="#B9BDC2", lw=0.35, alpha=0.7, zorder=1)
    m = V.mean(1)
    se = V.std(1, ddof=1) / np.sqrt(V.shape[1])
    ax.errorbar(x, m, yerr=se, color=COL[net], lw=1.5, marker="o", ms=3.6, capsize=2,
                capthick=0.7, elinewidth=1.0, zorder=3, mec="white", mew=0.6)
    ax.set_xticks(x); ax.set_xticklabels([EP_LAB[e] for e in EPOCHS])
    ax.set_xlim(-0.35, 2.35)
    if i == 0:
        ax.set_ylabel("Seed coupling  (a.u. × 10$^{-5}$)", labelpad=2)
    ax.set_title(title, fontsize=FS, color=COL[net], fontweight="bold", pad=4)
    lo, hi = ax.get_ylim(); span = hi - lo
    top = max(m + se)
    s1, s2, s3 = STAT[net]["LL-B"], STAT[net]["WO-LL"], STAT[net]["WO-B"]
    bracket(ax, 0, 1, top + 0.10 * span, pfmt(s1["p"]), span)
    bracket(ax, 1, 2, top + 0.10 * span, "n.s.", span, colour=MUTED)
    bracket(ax, 0, 2, top + 0.26 * span, pfmt(s3["p"]), span)
    ax.set_ylim(lo, top + 0.44 * span)
    ax.text(0.02, 0.02, f"$d_z$ = {s1['dz']:+.2f} / {s3['dz']:+.2f}",
            transform=ax.transAxes, fontsize=FS_TICK - 0.5, color=MUTED, va="bottom")

# c: washout change for every target network
axc = fig.add_subplot(gs[0, 2])
eff = []
for net in NETS:
    d = vals(net, "WO") - vals(net, "B")
    eff.append((net, d.mean(), *boot_ci(d)))
eff.sort(key=lambda r: r[1])
ypos = np.arange(len(eff))
for y, (net, m, lo, hi) in zip(ypos, eff):
    hot = net in ("DorsAttn", "SomMot")
    c = COL[net] if hot else "#C4C8CC"
    axc.plot([lo, hi], [y, y], color=c, lw=1.6 if hot else 1.0,
             solid_capstyle="round", zorder=2)
    axc.plot([m], [y], "o", color=c, ms=4.2 if hot else 3.0, mec="white",
             mew=0.5, zorder=3)
axc.axvline(0, color=INK, lw=0.5, ls=(0, (3, 2)), zorder=1)
axc.set_yticks(ypos)
axc.set_yticklabels([NICE[n] for n in [e[0] for e in eff]], fontsize=FS_TICK)
for lbl, (net, *_ ) in zip(axc.get_yticklabels(), eff):
    if net in ("DorsAttn", "SomMot"):
        lbl.set_color(COL[net]); lbl.set_fontweight("bold")
axc.set_xlabel("Change in DMN coupling, washout − baseline\n(a.u. × 10$^{-5}$, mean and 95% CI)",
               labelpad=2)
axc.grid(axis="x", lw=0.3, color=GRID, zorder=0)
axc.set_axisbelow(True)
axc.set_title("Specificity across target networks", fontsize=FS, pad=4)
xlo = min(e[2] for e in eff); xhi = max(e[3] for e in eff)
pad = 0.10 * (xhi - xlo)
axc.set_xlim(xlo - pad, xhi + pad)
axc.set_ylim(-0.7, len(eff) - 0.3)

for x, ch in [(0.012, "a"), (0.335, "b"), (0.615, "c")]:
    panel_letter(fig, x, 0.975, ch)
fig.text(0.985, 0.985, f"n = {N} · paired t-tests, uncorrected", ha="right",
         va="top", fontsize=FS_TICK - 0.5, color=MUTED)
save(fig, "fig1_DMN_coupling_trajectory")


# Figure 2: return vs persistence
fig = plt.figure(figsize=(W, 72 * MM))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.95], left=0.075, right=0.985,
                      top=0.86, bottom=0.235, wspace=0.34)

retain = {}
for i, (net, title) in enumerate(PAIR):
    ax = fig.add_subplot(gs[0, i])
    dl = vals(net, "LL") - vals(net, "B")  # learning-related change
    dw = vals(net, "WO") - vals(net, "B")  # change still present at washout
    lim = np.nanmax(np.abs(np.concatenate([dl, dw]))) * 1.12
    ax.plot([-lim, lim], [-lim, lim], lw=0.6, color=INK, ls=(0, (3, 2)), zorder=1)
    ax.axhline(0, lw=0.5, color="#9AA0A6", zorder=1)
    ax.axvline(0, lw=0.5, color="#9AA0A6", zorder=1)
    ax.scatter(dl, dw, s=13, facecolor=COL[net], edgecolor="white", linewidth=0.4,
               alpha=0.95, zorder=3)
    r, p = pearsonr(dl, dw)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel("Learning change\n(late learning − baseline)", labelpad=2)
    if i == 0:
        ax.set_ylabel("Washout change\n(washout − baseline)", labelpad=2)
    ax.set_title(title, fontsize=FS, color=COL[net], fontweight="bold", pad=4)
    ax.text(0.04, 0.955, f"r = {r:.2f}, {pfmt(p)}", transform=ax.transAxes,
            fontsize=FS_TICK, color=INK, va="top")
    npersist = int(((dl > 0) & (dw > 0)).sum())
    ax.text(0.04, 0.885, f"{npersist}/{N} up in both", transform=ax.transAxes,
            fontsize=FS_TICK - 0.5, color=MUTED, va="top")
    ax.text(0.97, 0.06, "full persistence", transform=ax.transAxes, fontsize=FS_TICK - 1,
            color=MUTED, ha="right", rotation=45, va="bottom")
    retain[net] = (dl, dw)

# c: the two change estimates side by side (a ratio is unstable because the
# learning change is close to zero in some bootstrap samples)
axc = fig.add_subplot(gs[0, 2])
for i, (net, _) in enumerate(PAIR):
    dl, dw = retain[net]
    for j, (d, mark, lab) in enumerate([(dl, "o", "learning"), (dw, "D", "washout")]):
        xp = i + (j - 0.5) * 0.30
        lo, hi = boot_ci(d)
        axc.plot([xp, xp], [lo, hi], color=COL[net], lw=1.6,
                 alpha=1.0 if j == 0 else 0.55, solid_capstyle="round", zorder=2)
        axc.plot([xp], [d.mean()], mark, color=COL[net], ms=4.6 if j == 0 else 4.0,
                 mec="white", mew=0.6, alpha=1.0 if j == 0 else 0.75, zorder=3)
    axc.plot([i - 0.15, i + 0.15], [dl.mean(), dw.mean()], color=COL[net], lw=0.7,
             ls=(0, (2, 1.5)), zorder=1)
    axc.text(i, max(boot_ci(dl)[1], boot_ci(dw)[1]) + 0.05, "n.s.", ha="center",
             va="bottom", fontsize=FS_TICK, color=MUTED)
axc.axhline(0, lw=0.6, color="#9AA0A6")
axc.set_xticks([0, 1]); axc.set_xticklabels(["Dorsal\nattention", "Somato-\nmotor"])
axc.set_xlim(-0.5, 1.5)
axc.set_ylabel("Change in coupling from baseline\n(a.u. \u00d7 10$^{-5}$, mean and 95% CI)",
               labelpad=2)
axc.grid(axis="y", lw=0.3, color=GRID, zorder=0)
axc.set_axisbelow(True)
axc.set_title("Learning vs washout change", fontsize=FS, pad=4)
_lo, _hi = axc.get_ylim()
axc.set_ylim(_lo, _hi + 0.16 * (_hi - _lo))
axc.legend(handles=[
    Line2D([], [], marker="o", ls="none", ms=3.6, mfc=INK, mec="white",
           label="late learning \u2212 baseline"),
    Line2D([], [], marker="D", ls="none", ms=3.2, mfc=INK, mec="white", alpha=0.75,
           label="washout \u2212 baseline"),
], frameon=False, loc="lower right", handlelength=1.0, labelspacing=0.3,
    borderpad=0.1, fontsize=FS_TICK - 0.5)

for x, ch in [(0.012, "a"), (0.335, "b"), (0.665, "c")]:
    panel_letter(fig, x, 0.975, ch)
fig.text(0.012, 0.022, "Dashed diagonal: the washout change equals the learning change "
                       "(full persistence).  Horizontal: return to baseline.",
         ha="left", va="bottom", fontsize=FS_TICK - 0.5, color=MUTED)
save(fig, "fig2_DMN_coupling_return_vs_persist")


# Figure 3: parcel-level t values
CONTRASTS = [("LL", "B", "Late learning\n> Baseline"),
             ("WO", "LL", "Washout\n> Late learning"),
             ("WO", "B", "Washout\n> Baseline")]
parc = {}
for a, b, _ in CONTRASTS:
    df = pd.read_csv(f"{SEEDDIR}/seed_DMN_slidingwindow_{a}vs{b}.tsv", sep="\t")
    for c in ["T", "q_fdr", "sig_fdr"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    parc[(a, b)] = df[~df["is_seed"].astype(bool)]

fig = plt.figure(figsize=(W, 62 * MM))
gs = fig.add_gridspec(1, 2, width_ratios=[1.9, 1], left=0.075, right=0.985,
                      top=0.90, bottom=0.215, wspace=0.26)

axa = fig.add_subplot(gs[0, 0])
xt, xl = [], []
for ci, (a, b, lab) in enumerate(CONTRASTS):
    d = parc[(a, b)]
    for ni, (net, _) in enumerate(PAIR):
        g = d[d["network"] == net]
        pos = ci * 2.6 + ni
        jit = RNG.uniform(-0.16, 0.16, len(g))
        ns = g["sig_fdr"] != 1
        axa.scatter(pos + jit[ns.values], g.loc[ns, "T"], s=7, facecolor="#CDD2D6",
                    edgecolor="none", zorder=2)
        sg = g["sig_fdr"] == 1
        axa.scatter(pos + jit[sg.values], g.loc[sg, "T"], s=14, facecolor=COL[net],
                    edgecolor="white", linewidth=0.35, zorder=4)
        med = g["T"].median()
        axa.plot([pos - 0.34, pos + 0.34], [med, med], color=INK, lw=1.1, zorder=5)
        xt.append(pos); xl.append("DorsAttn" if net == "DorsAttn" else "SomMot")
    axa.text(ci * 2.6 + 0.5, axa.get_ylim()[1], lab, ha="center", va="bottom",
             fontsize=FS_TICK, color=INK)
axa.axhline(0, lw=0.5, color="#9AA0A6", zorder=1)
axa.set_xticks(xt); axa.set_xticklabels(xl, fontsize=FS_TICK)
axa.set_ylabel("t  (per target parcel)", labelpad=2)
axa.set_ylim(-3.4, 6.2)
axa.grid(axis="y", lw=0.3, color=GRID, zorder=0)
axa.set_axisbelow(True)
axa.legend(handles=[
    Line2D([], [], marker="o", ls="none", ms=3.4, mfc=COL["DorsAttn"], mec="white",
           label="DorsAttn parcel, $q_{FDR}$ < 0.05"),
    Line2D([], [], marker="o", ls="none", ms=3.4, mfc=COL["SomMot"], mec="white",
           label="SomMot parcel, $q_{FDR}$ < 0.05"),
    Line2D([], [], marker="o", ls="none", ms=2.6, mfc="#CDD2D6", mec="none",
           label="not significant"),
    Line2D([], [], color=INK, lw=1.1, label="median"),
], frameon=False, loc="lower right", handlelength=1.1, labelspacing=0.3,
    borderpad=0.1, bbox_to_anchor=(1.005, -0.02))

axb = fig.add_subplot(gs[0, 1])
wid = 0.36
for ni, (net, _) in enumerate(PAIR):
    y = [int((parc[(a, b)][(parc[(a, b)]["network"] == net)]["sig_fdr"] == 1).sum())
         for a, b, _ in CONTRASTS]
    xpos = np.arange(3) + (ni - 0.5) * wid
    axb.bar(xpos, y, wid * 0.9, color=COL[net], linewidth=0, zorder=2,
            label=NICE[net])
    for xv, yv in zip(xpos, y):
        axb.text(xv, yv + 0.16, str(yv), ha="center", va="bottom", fontsize=FS_TICK,
                 color=INK if yv else MUTED)
axb.set_xticks(np.arange(3))
axb.set_xticklabels([l for _, _, l in CONTRASTS], fontsize=FS_TICK)
axb.set_ylabel("Parcels at $q_{FDR}$ < 0.05\n(count)", labelpad=2)
axb.set_ylim(0, 13)
axb.legend(frameon=False, loc="upper left", handlelength=1.0, handleheight=0.8,
           borderpad=0.1, labelspacing=0.3)
axb.grid(axis="y", lw=0.3, color=GRID, zorder=0)
axb.set_axisbelow(True)

for x, ch in [(0.012, "a"), (0.655, "b")]:
    panel_letter(fig, x, 0.975, ch)
fig.text(0.075, 0.028, "46 DorsAttn and 77 SomMot target parcels · FDR across all 373 "
                       "non-seed targets within each contrast", ha="left", va="bottom",
         fontsize=FS_TICK - 0.5, color=MUTED)
save(fig, "fig3_DMN_coupling_parcel_level")

print("\nsaved to", OUT)


# Panels a and b on a shared y axis, so the difference in level between the
# two couplings stays visible.
V_ALL = {net: np.vstack([vals(net, e) for e in EPOCHS]) for net, _ in PAIR}
allv = np.concatenate([V.ravel() for V in V_ALL.values()])
dlo, dhi = allv.min(), allv.max()
pad = 0.05 * (dhi - dlo)
YLO = dlo - pad
tops = {net: (V.mean(1) + V.std(1, ddof=1) / np.sqrt(V.shape[1])).max()
        for net, V in V_ALL.items()}
TOP = max(tops.values())
SPAN = dhi - YLO
YHI = TOP + 0.30 * SPAN  # headroom shared by both bracket stacks

fig = plt.figure(figsize=(120 * MM, 64 * MM))
gs = fig.add_gridspec(1, 2, left=0.135, right=0.985, top=0.845, bottom=0.155,
                      wspace=0.06)
axes = []
for i, (net, title) in enumerate(PAIR):
    ax = fig.add_subplot(gs[0, i], sharey=axes[0] if axes else None)
    axes.append(ax)
    V = V_ALL[net]
    x = np.arange(3)
    for s in range(V.shape[1]):
        ax.plot(x, V[:, s], color="#B9BDC2", lw=0.35, alpha=0.7, zorder=1)
    m = V.mean(1)
    se = V.std(1, ddof=1) / np.sqrt(V.shape[1])
    ax.errorbar(x, m, yerr=se, color=COL[net], lw=1.5, marker="o", ms=3.6, capsize=2,
                capthick=0.7, elinewidth=1.0, zorder=3, mec="white", mew=0.6)
    ax.set_xticks(x); ax.set_xticklabels([EP_LAB[e] for e in EPOCHS])
    ax.set_xlim(-0.35, 2.35)
    ax.set_title(title, fontsize=FS, color=COL[net], fontweight="bold", pad=4)

    s1, s3 = STAT[net]["LL-B"], STAT[net]["WO-B"]
    # brackets just above this panel's mean + SEM
    b0 = tops[net] + 0.05 * SPAN
    bracket(ax, 0, 1, b0, pfmt(s1["p"]), SPAN)
    bracket(ax, 1, 2, b0, "n.s.", SPAN, colour=MUTED)
    bracket(ax, 0, 2, b0 + 0.13 * SPAN, pfmt(s3["p"]), SPAN)
    ax.text(0.03, 0.02, f"$d_z$ = {s1['dz']:+.2f} / {s3['dz']:+.2f}",
            transform=ax.transAxes, fontsize=FS_TICK - 0.5, color=MUTED, va="bottom")
    if i == 1:
        plt.setp(ax.get_yticklabels(), visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)

axes[0].set_ylim(YLO, YHI)
axes[0].set_ylabel("Seed coupling\n(tapered-window covariance, a.u. × 10$^{-5}$)",
                   labelpad=3)
for x, ch in [(0.012, "a"), (0.545, "b")]:
    panel_letter(fig, x, 0.975, ch)
fig.text(0.985, 0.975, f"n = {N} · shared y axis", ha="right", va="top",
         fontsize=FS_TICK - 0.5, color=MUTED)
save(fig, "fig1ab_DMN_coupling_trajectory_sharedy")


# Same two panels stacked vertically, sharing the epoch labels and the y axis.
fig = plt.figure(figsize=(92 * MM, 112 * MM))
gs = fig.add_gridspec(2, 1, left=0.235, right=0.975, top=0.955, bottom=0.115,
                      hspace=0.10)
axes = []
for i, (net, title) in enumerate(PAIR):
    ax = fig.add_subplot(gs[i, 0], sharex=axes[0] if axes else None,
                         sharey=axes[0] if axes else None)
    axes.append(ax)
    V = V_ALL[net]
    x = np.arange(3)
    for s in range(V.shape[1]):
        ax.plot(x, V[:, s], color="#B9BDC2", lw=0.35, alpha=0.7, zorder=1)
    m = V.mean(1)
    se = V.std(1, ddof=1) / np.sqrt(V.shape[1])
    ax.errorbar(x, m, yerr=se, color=COL[net], lw=1.5, marker="o", ms=3.6, capsize=2,
                capthick=0.7, elinewidth=1.0, zorder=3, mec="white", mew=0.6)
    ax.text(0.025, 0.955, title, transform=ax.transAxes, fontsize=FS,
            color=COL[net], fontweight="bold", va="top")

    s1, s3 = STAT[net]["LL-B"], STAT[net]["WO-B"]
    b0 = tops[net] + 0.05 * SPAN
    bracket(ax, 0, 1, b0, pfmt(s1["p"]), SPAN)
    bracket(ax, 1, 2, b0, "n.s.", SPAN, colour=MUTED)
    bracket(ax, 0, 2, b0 + 0.13 * SPAN, pfmt(s3["p"]), SPAN)
    ax.text(0.975, 0.03, f"$d_z$ = {s1['dz']:+.2f} / {s3['dz']:+.2f}",
            transform=ax.transAxes, fontsize=FS_TICK - 0.5, color=MUTED,
            va="bottom", ha="right")
    if i == 0:
        plt.setp(ax.get_xticklabels(), visible=False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)

axes[0].set_ylim(YLO, YHI)
axes[-1].set_xticks(np.arange(3))
axes[-1].set_xticklabels([EP_LAB[e].replace("\n", " ") for e in EPOCHS])
axes[-1].set_xlim(-0.35, 2.35)
fig.text(0.028, 0.535, "Seed coupling\n(tapered-window covariance, a.u. × 10$^{-5}$)",
         rotation=90, va="center", ha="left", fontsize=FS)
for y, ch in [(0.985, "a"), (0.535, "b")]:
    panel_letter(fig, 0.012, y, ch)
fig.text(0.975, 0.985, f"n = {N}", ha="right", va="top", fontsize=FS_TICK - 0.5,
         color=MUTED)
save(fig, "fig1ab_DMN_coupling_trajectory_stacked")


# Panels a-b, version 2.
# a: subject-centred values with Cousineau-Morey 95% CIs (all tests are within
#    subject, so between-subject differences in overall level are removed).
# b: the paired differences that were tested, one point per subject, with the
#    95% CI of the mean. The shaded band is the TOST equivalence bound
#    (delta = the learning effect) for washout vs late learning.
from scipy import stats as _st

K = len(EPOCHS)


def centred(V):
    """Subject-centred values + grand mean (Cousineau normalisation)."""
    return V - V.mean(axis=0, keepdims=True) + V.mean()


def cm_ci(V):
    """Cousineau-Morey 95% CI half-widths, with the k/(k-1) correction."""
    C = centred(V)
    sd = C.std(axis=1, ddof=1) * np.sqrt(K / (K - 1))
    return _st.t.ppf(0.975, V.shape[1] - 1) * sd / np.sqrt(V.shape[1])


def tost(d, delta):
    se = d.std(ddof=1) / np.sqrt(len(d))
    df = len(d) - 1
    return max(1 - _st.t.cdf((d.mean() + delta) / se, df),
               _st.t.cdf((d.mean() - delta) / se, df))


fig = plt.figure(figsize=(150 * MM, 78 * MM))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], left=0.088, right=0.985,
                      top=0.875, bottom=0.235, wspace=0.30)

# a: subject-centred trajectories; brackets above the somatomotor series and
# below the dorsal attention series
axa = fig.add_subplot(gs[0, 0])
OFF = 0.07
MEAN, CIH = {}, {}
for i, (net, title) in enumerate(PAIR):
    V = V_ALL[net]
    C = centred(V)
    x = np.arange(3) + (i - 0.5) * 2 * OFF
    for sj in range(C.shape[1]):
        axa.plot(x, C[:, sj], color=COL[net], lw=0.3, alpha=0.22, zorder=1)
    MEAN[net], CIH[net] = V.mean(1), cm_ci(V)
    axa.errorbar(x, MEAN[net], yerr=CIH[net], color=COL[net], lw=1.8, marker="o",
                 ms=4.2, capsize=2.2, capthick=0.8, elinewidth=1.1, zorder=3,
                 mec="white", mew=0.7)
    axa.annotate(title.replace("DMN\u2013", ""), xy=(2 + (i - 0.5) * 2 * OFF, MEAN[net][2]),
                 xytext=(6, 0), textcoords="offset points", va="center",
                 fontsize=FS_TICK, color=COL[net], fontweight="bold")

_span = max(np.concatenate([MEAN[n] + CIH[n] for n, _ in PAIR])) - \
        min(np.concatenate([MEAN[n] - CIH[n] for n, _ in PAIR]))


def sig_bracket(ax, x0, x1, y, txt, colour, up=True):
    """Bracket whose tips point back toward the series it belongs to."""
    tip = (-1 if up else 1) * 0.035 * _span
    ax.plot([x0, x0, x1, x1], [y + tip, y, y, y + tip], lw=0.5, color=colour,
            clip_on=False, zorder=5)
    ax.text((x0 + x1) / 2, y + (0.012 * _span if up else -0.012 * _span), txt,
            ha="center", va="bottom" if up else "top", fontsize=FS_TICK - 0.5,
            color=colour, clip_on=False, zorder=5)


LEVELS = {}
for i, (net, _) in enumerate(PAIR):
    up = (net == "SomMot")  # somatomotor is the upper series
    xo = (i - 0.5) * 2 * OFF
    edge = (MEAN[net] + CIH[net]) if up else (MEAN[net] - CIH[net])
    sgn = 1 if up else -1
    l1 = (max(edge) if up else min(edge)) + sgn * 0.13 * _span
    l2 = l1 + sgn * 0.20 * _span
    LEVELS[net] = l2
    s1 = STAT[net]["LL-B"]; s3 = STAT[net]["WO-B"]
    # WO vs LL: plain paired test here; the equivalence test is shown in panel b
    sig_bracket(axa, xo, 1 + xo, l1, pfmt(s1["p"]), COL[net], up)
    sig_bracket(axa, 1 + xo, 2 + xo, l1, pfmt(STAT[net]["WO-LL"]["p"]), MUTED, up)
    sig_bracket(axa, xo, 2 + xo, l2, pfmt(s3["p"]), COL[net], up)

axa.set_xticks(np.arange(3))
axa.set_xticklabels([EP_LAB[e].replace("\n", " ") for e in EPOCHS])
axa.set_xlim(-0.4, 3.05)
axa.set_ylim(min(LEVELS.values()) - 0.13 * _span, max(LEVELS.values()) + 0.15 * _span)
axa.set_ylabel("Seed coupling, subject-centred\n(a.u. \u00d7 10$^{-5}$, 95% CI)", labelpad=2)
axa.grid(axis="y", lw=0.3, color=GRID, zorder=0)
axa.set_axisbelow(True)

# b: paired differences with the TOST band
axb = fig.add_subplot(gs[0, 1])
CONTR = [("LL-B", "Late learning\n\u2212 baseline"),
         ("WO-LL", "Washout\n\u2212 late learning"),
         ("WO-B", "Washout\n\u2212 baseline")]
XCLIP = 1.9
ticks, labels, n_out = [], [], 0
for ci_, (key, lab) in enumerate(CONTR):
    y0 = ci_ * 2.2
    ticks.append(y0); labels.append(lab)
    for ni, (net, _) in enumerate(PAIR):
        y = y0 + (0.48 if ni == 0 else -0.48)
        a_, b_ = key.split("-")
        d = vals(net, a_) - vals(net, b_)
        if key == "WO-LL":
            delta = (vals(net, "LL") - vals(net, "B")).mean()
            axb.add_patch(plt.Rectangle((-delta, y - 0.36), 2 * delta, 0.72,
                                        facecolor=COL[net], alpha=0.11,
                                        edgecolor="none", zorder=0))
            p_t = tost(d, delta)
            axb.text(XCLIP - 0.05, y, f"$p_{{TOST}}$ = {p_t:.3f}", va="center",
                     ha="right", fontsize=FS_TICK - 0.5,
                     color=COL[net] if p_t < 0.05 else MUTED)
        inside = np.abs(d) <= XCLIP
        n_out += int((~inside).sum())
        axb.scatter(d[inside], np.full(inside.sum(), y) + RNG.uniform(-0.14, 0.14, inside.sum()),
                    s=5, facecolor=COL[net], alpha=0.32, edgecolor="none", zorder=2)
        lo, hi = boot_ci(d)
        axb.plot([lo, hi], [y, y], color=COL[net], lw=2.2, solid_capstyle="round",
                 zorder=3)
        axb.plot([d.mean()], [y], "o", color=COL[net], ms=4.8, mec="white", mew=0.7,
                 zorder=4)
axb.axvline(0, color=INK, lw=0.6, zorder=1)
axb.set_yticks(ticks); axb.set_yticklabels(labels, fontsize=FS_TICK)
axb.set_ylim(-1.0, max(ticks) + 1.0)
axb.set_xlim(-XCLIP, XCLIP)
axb.invert_yaxis()
axb.set_xlabel("Change in coupling  (a.u. \u00d7 10$^{-5}$, mean and 95% CI)", labelpad=2)
axb.grid(axis="x", lw=0.3, color=GRID, zorder=0)
axb.set_axisbelow(True)
if n_out:
    axb.text(0.995, 0.015, f"{n_out} subject points beyond axis", transform=axb.transAxes,
             ha="right", va="bottom", fontsize=FS_TICK - 1.5, color=MUTED)

fig.legend(handles=[
    Line2D([], [], color=COL["DorsAttn"], lw=2.0, marker="o", ms=4.0, mec="white",
           label="DMN\u2013dorsal attention"),
    Line2D([], [], color=COL["SomMot"], lw=2.0, marker="o", ms=4.0, mec="white",
           label="DMN\u2013somatomotor"),
    plt.Rectangle((0, 0), 1, 1, facecolor="#9AA0A6", alpha=0.20, edgecolor="none",
                  label="TOST equivalence bound (\u00b1 the learning effect)"),
], frameon=False, loc="lower center", ncol=3, handlelength=1.4, columnspacing=1.6,
    bbox_to_anchor=(0.53, -0.015), fontsize=FS_TICK)

panel_letter(fig, 0.012, 0.985, "a")
panel_letter(fig, 0.455, 0.985, "b")
fig.text(0.985, 0.985, f"n = {N}", ha="right", va="top", fontsize=FS_TICK - 0.5,
         color=MUTED)
save(fig, "fig1ab_DMN_coupling_paired_TOST")


# Panel a on its own, in units of 1e-6 so the y ticks are integers
from matplotlib.ticker import MaxNLocator

S6 = 10.0  # 1e-5 -> 1e-6

fig = plt.figure(figsize=(68 * MM, 104 * MM))
ax = fig.add_axes([0.25, 0.105, 0.70, 0.875])

OFF = 0.07
M6, C6 = {}, {}
for i, (net, title) in enumerate(PAIR):
    V = V_ALL[net] * S6
    x = np.arange(3) + (i - 0.5) * 2 * OFF
    M6[net] = V.mean(1)
    C6[net] = cm_ci(V)
    ax.errorbar(x, M6[net], yerr=C6[net], color=COL[net], lw=1.8, marker="o", ms=4.2,
                capsize=2.2, capthick=0.8, elinewidth=1.1, zorder=3,
                mec="white", mew=0.7)
    ax.annotate("DorsAttn" if net == "DorsAttn" else "SomMot",
                xy=(2 + (i - 0.5) * 2 * OFF, M6[net][2]),
                xytext=(5, 0), textcoords="offset points", va="center",
                fontsize=FS_TICK - 0.5, color=COL[net], fontweight="bold")

_span6 = max(np.concatenate([M6[n] + C6[n] for n, _ in PAIR])) - \
         min(np.concatenate([M6[n] - C6[n] for n, _ in PAIR]))


def sig_bracket6(a, x0, x1, y, txt, colour, up=True):
    tip = (-1 if up else 1) * 0.035 * _span6
    a.plot([x0, x0, x1, x1], [y + tip, y, y, y + tip], lw=0.5, color=colour,
           clip_on=False, zorder=5)
    a.text((x0 + x1) / 2, y + (0.012 * _span6 if up else -0.012 * _span6), txt,
           ha="center", va="bottom" if up else "top", fontsize=FS_TICK - 0.5,
           color=colour, clip_on=False, zorder=5)


LV = {}
for i, (net, _) in enumerate(PAIR):
    up = (net == "SomMot")
    xo = (i - 0.5) * 2 * OFF
    edge = (M6[net] + C6[net]) if up else (M6[net] - C6[net])
    sgn = 1 if up else -1
    l1 = (max(edge) if up else min(edge)) + sgn * 0.07 * _span6
    l2 = l1 + sgn * 0.13 * _span6
    LV[net] = l2
    s1 = STAT[net]["LL-B"]; s3 = STAT[net]["WO-B"]
    sig_bracket6(ax, xo, 1 + xo, l1, pfmt(s1["wp"]), COL[net], up)
    sig_bracket6(ax, 1 + xo, 2 + xo, l1, pfmt(STAT[net]["WO-LL"]["wp"]), MUTED, up)
    sig_bracket6(ax, xo, 2 + xo, l2, pfmt(s3["wp"]), COL[net], up)

ax.set_xticks(np.arange(3))
ax.set_xticklabels([EP_LAB[e] for e in EPOCHS])
ax.set_xlim(-0.42, 2.66)
# y limits cover the group means, CIs and brackets; a few individual lines
# extend beyond them (their number is printed)
_need_lo = min(LV.values()) - 0.05 * _span6
_need_hi = max(LV.values()) + 0.09 * _span6
# even ticks inside the limits
_ylo, _yhi = _need_lo, _need_hi
ax.set_ylim(_ylo, _yhi)
ax.set_yticks(np.arange(2 * np.ceil(_ylo / 2), 2 * np.floor(_yhi / 2) + 0.1, 2))
ax.set_ylabel("Seed coupling, subject-centred\n(a.u. \u00d7 10$^{-6}$, 95% CI)", labelpad=3)
ax.grid(False)
fig.text(0.985, 0.985, f"n = {N} · Wilcoxon", ha="right", va="top",
         fontsize=FS_TICK - 0.5, color=MUTED)
save(fig, "panelA_DMN_coupling_trajectory")
print("y ticks:", [t for t in ax.get_yticks()])
