#!/usr/bin/env python3
"""
Polar "fingerprint" of whole-DMN seed connectivity across the 8 target
networks, one panel per epoch contrast (LL > B, WO > LL, WO > B).

Radius is the network-level paired t value from dmn_network_level_test.py
(seed_DMN_network_level_test.tsv); a star marks networks with FDR q < 0.05.
Default is not shown because it is the seed.

Output: fig_C4_strategicstyle_fingerprint.{png,svg}
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def first(c):
    for p in c:
        if os.path.exists(p): return p
    return c[0]

PROJ = first(["/Users/maryam/Documents/Claude/Projects/Washout project/PC1vsPC2"])
SRC = f"{PROJ}/equal windows' numbers/Whole 237 regions (step1)/seed maps"
OUT = f"{SRC}/trying figures (DMN)"
os.makedirs(OUT, exist_ok=True)

LW = 0.5
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "svg.fonttype": "none",
    "axes.linewidth": LW, "xtick.major.width": LW, "ytick.major.width": LW,
    "patch.linewidth": LW, "lines.linewidth": LW,
})

ACCENT = "#33474F"

CONTRASTS = [("LL", "B"), ("WO", "LL"), ("WO", "B")]
CLABEL = {("LL", "B"): "Learning  (LL > B)", ("WO", "LL"): "Washout onset  (WO > LL)",
          ("WO", "B"): "Washout retention  (WO > B)"}

# Default is left out because it is the seed
NET_ORDER = ["Cont", "DorsAttn", "SalVentAttn", "Limbic", "SomMot", "Vis", "Subcortex", "Cerebellum"]

df = pd.read_csv(f"{SRC}/seed_DMN_network_level_test.tsv", sep="\t")

ang = np.linspace(0, 2 * np.pi, len(NET_ORDER), endpoint=False)
ang_c = np.append(ang, ang[0])


def panel(ax, key):
    a, b = key
    sub = df[df["contrast"] == f"{a}vs{b}"].set_index("network").reindex(NET_ORDER)
    v = sub["T"].values
    sig = sub["sig_fdr"].values.astype(bool)
    v_c = np.append(v, v[0])

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(ang)
    ax.set_xticklabels(NET_ORDER, fontsize=13)
    ax.tick_params(pad=6)
    ax.grid(True, lw=LW, alpha=0.5, color="0.5")
    ax.spines["polar"].set_linewidth(LW)

    # same radial scale (-3 to 3) in every panel
    ax.set_ylim(-3, 3)
    ax.set_rlabel_position(95)
    rticks = np.arange(-3, 4, 1)
    ax.set_yticks(rticks)
    ax.set_yticklabels([str(t) for t in rticks], fontsize=9, color="0.45")
    for t, lbl in zip(rticks, ax.get_yticklabels()):
        if t == 0:
            lbl.set_fontsize(11)
            lbl.set_color("0.30")
            lbl.set_fontweight("bold")

    # dashed ring at t = 0
    ax.plot(ang_c, np.zeros_like(ang_c), color="0.30", lw=1.1, ls="--", zorder=3)

    # data polygon
    ax.plot(ang_c, v_c, color=ACCENT, lw=LW, zorder=4)
    ax.fill(ang_c, v_c, color=ACCENT, alpha=0.12, lw=LW, zorder=2)

    # FDR-significant networks: filled disc with a white star
    for a_, val, s_ in zip(ang, v, sig):
        if s_:
            ax.scatter([a_], [val], s=130, color=ACCENT, edgecolor="k", lw=1.1, zorder=6)
            ax.scatter([a_], [val], s=55, marker="*", color="white", zorder=7)
        else:
            ax.scatter([a_], [val], s=9, color="white", edgecolor=ACCENT, lw=LW, zorder=5)

    nsig = int(sig.sum())
    ax.set_title(f"{CLABEL[key]}\n{nsig}/8 networks FDR-sig. (network-level test)",
                 fontsize=13.5, fontweight="bold", pad=24)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(21, 7.6), subplot_kw=dict(projection="polar"))
    for ax, key in zip(axes, CONTRASTS):
        panel(ax, key)

    handles = [
        plt.Line2D([0], [0], color=ACCENT, lw=1.6, label="whole-DMN seed connectivity (N = 32)"),
        plt.Line2D([0], [0], color="0.30", lw=1.1, ls="--", label="0 = no seed-connectivity change"),
        plt.scatter([], [], s=90, color=ACCENT, edgecolor="k", lw=1.1, marker="o", label="_nolegend_"),
    ]
    star_handle = plt.Line2D([0], [0], marker="*", color="w", markerfacecolor=ACCENT,
                              markeredgecolor="k", markersize=11, lw=0, label="network-level FDR q<0.05")
    fig.legend(handles=[handles[0], handles[1], star_handle], loc="upper center", ncol=3,
               fontsize=12.5, frameon=False, bbox_to_anchor=(0.5, 1.05))

    fig.suptitle("Whole-DMN seed connectivity strategic fingerprint across networks",
                 fontsize=16, fontweight="bold", y=1.14)

    fig.text(0.5, -0.04,
              "Radius = network-level paired t-value (each subject's mean seed connectivity across all regions "
              "in the target network, LL/WO/B epoch contrast, N = 32).\n"
              "Outward = increased whole-DMN seed connectivity; inward of dashed 0-ring = decreased. "
              "★ = FDR q<0.05 across the 8 target networks (Default excluded: it is the seed itself).",
              ha="center", fontsize=11, color="0.3", linespacing=1.6)

    fig.tight_layout(rect=[0.01, 0.04, 1, 0.90], w_pad=4.0)
    for ext in ("png", "svg"):
        out = f"{OUT}/fig_C4_strategicstyle_fingerprint.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight", facecolor="white")
        print("saved", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
