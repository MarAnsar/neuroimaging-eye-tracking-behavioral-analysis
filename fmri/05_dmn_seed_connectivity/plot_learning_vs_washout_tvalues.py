#!/usr/bin/env python3
"""
Late learning > baseline vs washout > baseline t values for every whole-DMN
seed target (373 targets across the whole brain), coloured by network, with
the least-squares fit and the Pearson correlation.

Needs _common.py (shared figure helpers and data loading) in this folder.
"""
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import _common as C

COL = dict(C.NETCOL, Subcortex="#000000", Cerebellum="#666666")
NAME = {"Vis": "Visual", "SomMot": "Somatomotor", "DorsAttn": "Dorsal attention",
        "SalVentAttn": "Salience/ventral attention", "Limbic": "Limbic",
        "Cont": "Control", "Subcortex": "Subcortex", "Cerebellum": "Cerebellum"}
LIM = 5.6
ALPHA = 0.6
SOLID = {"Subcortex", "Cerebellum"}  # drawn without transparency


def a(n):
    return 1.0 if n in SOLID else ALPHA

w = C.wide(whole=True)
x, y = w["t_LLvB"].values, w["t_WOvB"].values
net = w["network"].values
sig = ((w["fdr_LLvB"] == 1) | (w["fdr_WOvB"] == 1)).values
r, p = stats.pearsonr(x, y)

fig = plt.figure(figsize=(72 * C.MM, 86 * C.MM))
ax = fig.add_axes([0.17, 0.33, 0.78, 0.78 * 72 / 86])

ax.plot([-LIM, LIM], [-LIM, LIM], ls=(0, (3, 2)), lw=0.6, color="#AAAAAA", zorder=1)

# cortical targets first, then subcortex and cerebellum on top so they stay visible
order = [n for n in C.NETORDER if n not in ("Subcortex", "Cerebellum")] + ["Subcortex", "Cerebellum"]
for n in order:
    m = net == n
    ax.scatter(x[m], y[m], s=22, color=COL[n], alpha=a(n), linewidths=0, zorder=3)

sl, ic = np.polyfit(x, y, 1)
ax.plot([-LIM, LIM], sl * np.array([-LIM, LIM]) + ic, lw=1.0, color="#222222", zorder=4)

e = int(np.floor(np.log10(p)))
ax.text(0.04, 0.96, f"$r$ = {r:.2f}\n" + ("$P$ < 0.001" if p < 0.001 else f"$P$ = {p:.3f}"),
        transform=ax.transAxes, va="top", ha="left", fontsize=6.5, linespacing=1.45)

ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal")
ax.set_xticks([-4, -2, 0, 2, 4]); ax.set_yticks([-4, -2, 0, 2, 4])
ax.set_xlabel("Late learning > baseline ($t$)")
ax.set_ylabel("Washout > baseline ($t$)")
for s in ("left", "bottom"):
    ax.spines[s].set_position(("outward", 3))

# legend below the axes
hs = [plt.Line2D([], [], ls="", marker="o", ms=4.8, mfc=COL[n], mec="none", alpha=a(n),
                 label=NAME[n]) for n in C.NETORDER if n in set(net)]
fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.10, 0.205), ncol=2, frameon=False,
           handletextpad=0.2, columnspacing=1.0, labelspacing=0.35, fontsize=5.8)

C.save(fig, "figG_panelA_wholebrain_nature")
print(f"n={len(w)} r={r:.4f} p={p:.3e} FDR={int(sig.sum())} "
      f"noncortical FDR={int((sig & np.isin(net, ['Subcortex', 'Cerebellum'])).sum())}")
