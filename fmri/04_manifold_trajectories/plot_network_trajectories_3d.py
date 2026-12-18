#!/usr/bin/env python3
"""
3D trajectories of each network through gradient space (PC1-PC3) across
the 21 sliding windows, for Day 1, Day 2 and the two-day average.

Each network's path is the mean over its regions that survive the whole-brain
epoch test (results_7net_full.tsv, sig == 1; 237 of 464 regions), so the
trajectories use the same regions as the return-vs-persist heat maps.
Networks with fewer than TRAJ_MIN_GATED (default 3) gated regions are skipped,
which drops Limbic (1 region).

The path is a cardinal spline through the measured windows (it passes
through every window exactly); the measured windows are drawn as dots and the
colour along the path encodes time. Markers sit on the first window of each
anchor: B = w0, LL = w15, LW = w19.

Outputs (in TRAJ_OUT):
  traj_<Net>_<Day1|Day2|Average>.png/.svg        transparent background
  traj_<Net>_<Day1|Day2|Average>_white.png/.svg  white background
  traj_time_colorbar.svg/.png, traj_milestone_legend.svg/.png

Environment variables: TRAJ_CACHE, TRAJ_GATE, TRAJ_OUT, TRAJ_FLAG_IDX
(e.g. "0,13,17" to mark phase onsets instead), TRAJ_TENSION, TRAJ_TICKSTEP,
TRAJ_XSCALE, TRAJ_MIN_GATED.
"""
import os, sys, importlib, colorsys, numpy as np

# The cache was written with numpy >= 2, which pickles references to
# numpy._core. Alias it to numpy.core so the file also loads under numpy 1.x.
if not hasattr(np, "_core"):
    try:
        sys.modules["numpy._core"] = importlib.import_module("numpy.core")
        for _sub in ("multiarray", "numeric", "umath", "_multiarray_umath",
                     "numerictypes", "_dtype", "_internal"):
            try:
                sys.modules[f"numpy._core.{_sub}"] = importlib.import_module(f"numpy.core.{_sub}")
            except Exception:
                pass
    except Exception:
        pass

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Line3DCollection

# Paths
_CACHE_CANDIDATES = [
    os.environ.get("TRAJ_CACHE", ""),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "_groupmean.npz"),
    "/Users/maryam/Documents/Claude/Projects/Washout project/PC1vsPC2/multivariate test/figures/trajectory/_groupmean.npz",
]
CACHE = next((p for p in _CACHE_CANDIDATES if p and os.path.exists(p)), _CACHE_CANDIDATES[1])

OUT = os.environ.get("TRAJ_OUT", "") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "manuscript", "start windows", "237 gate")
os.makedirs(OUT, exist_ok=True)

# same tick spacing on every axis of every figure
TICKSTEP = float(os.environ.get("TRAJ_TICKSTEP", "0.15"))

# length of the drawn PC1 axis relative to PC2/PC3 (1.0 = cube)
XSCALE = float(os.environ.get("TRAJ_XSCALE", "1.25"))

# regions with a significant whole-brain epoch effect (Hotelling-Lawley, FDR q < 0.05)
GATE = os.environ.get("TRAJ_GATE", "") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
    "multivariate test", "results_7net_full.tsv")
# networks with fewer gated regions than this are not drawn
MIN_GATED = int(os.environ.get("TRAJ_MIN_GATED", "3"))

# Style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
})

A = {"Vis": "#7E5A9B", "SomMot": "#5B86B0", "DorsAttn": "#5E9A72", "SalVentAttn": "#A86FB0",
     "Limbic": "#BBAE6B", "Cont": "#D69A52", "Default": "#C76B72",
     "Subcortex": "#8F8F8F", "Cerebellum": "#9B9B9B"}
ORDER = list(A.keys())
PCS = ["g1", "g2", "g3"]

# Marker windows: first window of each anchor (B w0-1, LL w15-16, LW w19-20).
# Use TRAJ_FLAG_IDX="0,13,17" to mark the phase onsets instead.
_FI = [int(x) for x in os.environ.get("TRAJ_FLAG_IDX", "0,15,19").split(",")]
FLAG = [(_FI[0], "B", "o"), (_FI[1], "LL", "D"), (_FI[2], "LW", "s")]
PHASE_OF = (["baseline"] * 5 + ["early-learn"] * 5 + ["middle"] * 3 +
            ["late-learn"] * 4 + ["washout"] * 4)

# grey ramp for the shared time colour bar
TIME_CMAP = LinearSegmentedColormap.from_list("time", ["#dadada", "#252525"])

TRANSP = os.environ.get("TRANSP", "1") != "0"

ELEV, AZIM = 20, -55  # fixed camera


def _fmt(v, _pos):
    """Integer when whole, else minimal decimals (drop trailing zeros)."""
    if abs(v - round(v)) < 1e-9:
        return f"{int(round(v))}"
    return f"{v:.2f}".rstrip("0").rstrip(".")


# Colour
def net_cmap(base_hex):
    """Time ramp within the network's colour: light (early) -> base -> dark (late)."""
    r, g, b = to_rgb(base_hex)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    lo = colorsys.hls_to_rgb((h - 0.045) % 1, min(1.0, l + 0.34), max(0.0, s * 0.80))
    hi = colorsys.hls_to_rgb((h + 0.045) % 1, max(0.0, l - 0.22), min(1.0, s * 1.08))
    return LinearSegmentedColormap.from_list(base_hex, [lo, (r, g, b), hi])


def _shade(base_hex, f):
    """Darken a colour by a fraction f (used for the marker cores)."""
    r, g, b = to_rgb(base_hex)
    return (r * (1 - f), g * (1 - f), b * (1 - f))


# Geometry
# curve tension: 0 = Catmull-Rom, 1 = straight segments
CURVE_TENSION = float(os.environ.get("TRAJ_TENSION", "0.68"))


def catmull_rom(P, n=12, tension=CURVE_TENSION):
    """Cardinal-spline interpolation through points P (Nx3). Passes through
    every true point exactly; tension damps the tangents to limit overshoot."""
    P = np.asarray(P, float)
    if len(P) < 3:
        return P
    c = 1.0 - tension
    Pp = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    h00 = 2 * t ** 3 - 3 * t ** 2 + 1
    h10 = t ** 3 - 2 * t ** 2 + t
    h01 = -2 * t ** 3 + 3 * t ** 2
    h11 = t ** 3 - t ** 2
    out = []
    for i in range(1, len(Pp) - 2):
        p0, p1, p2, p3 = Pp[i - 1], Pp[i], Pp[i + 1], Pp[i + 2]
        m1 = c * 0.5 * (p2 - p0)
        m2 = c * 0.5 * (p3 - p1)
        out.append(h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2)
    out.append(P[-1][None, :])
    return np.vstack(out)


def net_of(roi):
    s = str(roi)
    if s.startswith("7Networks"):
        return s.split("_")[2]
    if s.startswith("region"):
        return "Cerebellum"
    return "Subcortex"


def load():
    """Load the group-mean cache and keep only the gated regions.

    The cache holds all 464 regions; the heat maps and bar panels are computed
    on the 237 that survive the whole-brain epoch test, so the trajectories are
    restricted to the same regions here. Returns the subset plus a report of
    how many regions each network kept.
    """
    if not os.path.exists(CACHE):
        raise SystemExit(f"Cache not found: {CACHE}")
    z = np.load(CACHE, allow_pickle=True)
    D1, D2, rois = z["D1"], z["D2"], [str(r) for r in z["rois"]]

    if not os.path.exists(GATE):
        raise SystemExit(f"Gate file not found: {GATE}")
    import pandas as pd
    g = pd.read_csv(GATE, sep="\t")
    keep_rois = set(g.loc[g["sig"] == 1, "roi"].astype(str))
    if len(keep_rois) != 237:
        print(f"  ! gate holds {len(keep_rois)} regions, expected 237")
    m = np.array([r in keep_rois for r in rois])
    if not m.any():
        raise SystemExit("No cache region matched the gate - check ROI naming.")
    print(f"gate: {m.sum()}/{len(rois)} regions kept")
    return D1[:, m, :], D2[:, m, :], [r for r, k in zip(rois, m) if k]


# Drawing
def _style_axes(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0) if TRANSP else (0.995, 0.995, 1.0, 1))
        axis.pane.set_edgecolor((0.80, 0.80, 0.84, 1))
        axis.pane.set_linewidth(0.5)
        axis.line.set_linewidth(0.5)
        axis._axinfo["grid"].update(color=(0.90, 0.90, 0.92, 1), linewidth=0.5)
        axis.set_major_locator(MultipleLocator(TICKSTEP))
        axis.set_major_formatter(FuncFormatter(_fmt))
    try:
        # PC1 drawn a little longer than PC2/PC3 so the baseline->learning
        # limb has room; data limits are untouched, only the box is stretched.
        ax.set_box_aspect((XSCALE, 1, 1))
    except Exception:
        pass
    ax.view_init(elev=ELEV, azim=AZIM)


def _pad_lims(*arrs):
    out = []
    for v in arrs:
        lo, hi = float(np.min(v)), float(np.max(v))
        m = (hi - lo) * 0.10 or 0.1
        out.append((lo - m, hi + m))
    return out


def _time_line(ax, S, cmap, lw=1.6, zbase=2):
    """Draw path S (N x 3) at constant width, coloured by time."""
    t = np.linspace(0, 1, len(S))
    cols = np.asarray(cmap(t))
    seg_c = 0.5 * (cols[:-1] + cols[1:])  # per-segment colour
    pts = S.reshape(-1, 1, 3)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = Line3DCollection(segs, colors=seg_c, linewidths=lw,
                          capstyle="round", zorder=zbase)
    ax.add_collection3d(lc)


def _milestones(ax, lx, ly, lz, base, label=True, s=110):
    """Marker (with a soft halo) and label for B, LL and LW."""
    core = _shade(base, 0.34)
    # offset the labels so they do not sit on the markers
    dx = 0.05 * (ax.get_xlim()[1] - ax.get_xlim()[0])
    dz = 0.045 * (ax.get_zlim()[1] - ax.get_zlim()[0])
    for k, lab, mk in FLAG:
        # halo
        ax.scatter(lx[k], ly[k], lz[k], color=base, s=s * 2.2, marker=mk,
                   alpha=0.22, edgecolor="none", depthshade=False, zorder=5)
        # core
        ax.scatter(lx[k], ly[k], lz[k], color=core, s=s, marker=mk,
                   edgecolor="none", depthshade=False, zorder=6)
        if label:
            ax.text(lx[k] + dx, ly[k], lz[k] + dz, lab, fontsize=10,
                    fontweight="bold", color=core, zorder=8)


def _draw_net(ax, arr, net, nets_arr, ts=15):
    """One network's trajectory + measured windows + milestones."""
    def wm(pc):
        return arr[:, nets_arr == net, pc].mean(1)

    base = A[net]
    cmap = net_cmap(base)
    lx, ly, lz = wm(0), wm(1), wm(2)
    S = catmull_rom(np.column_stack([lx, ly, lz]))

    xl, yl, zl = _pad_lims(S[:, 0], S[:, 1], S[:, 2])
    ax.set_xlim(xl); ax.set_ylim(yl); ax.set_zlim(zl)

    _time_line(ax, S, cmap, lw=1.6)
    # measured windows as dots in the same time colour as the line;
    # the marker windows are skipped because they get their own symbol
    keep = [i for i in range(len(lx)) if i not in {k for k, _, _ in FLAG}]
    ax.scatter(lx[keep], ly[keep], lz[keep],
               c=np.linspace(0, 1, len(lx))[keep], cmap=cmap, vmin=0, vmax=1,
               s=13, depthshade=False, zorder=4, edgecolor="none")
    _milestones(ax, lx, ly, lz, base)

    ax.set_title(net, fontsize=ts, fontweight="bold", color=_shade(base, 0.15), pad=4)
    ax.set_xlabel("PC1", fontsize=12, labelpad=4, fontweight="bold")
    ax.set_ylabel("PC2", fontsize=12, labelpad=4, fontweight="bold")
    ax.set_zlabel("PC3", fontsize=12, labelpad=4, fontweight="bold")
    ax.tick_params(labelsize=9, pad=0)
    _style_axes(ax)


def _savefig(fig, base):
    """Save PNG + SVG.

    bbox_inches="tight" is avoided on purpose: on 3D axes it cuts off the PC3
    label, and a fixed canvas keeps all panels the same size.
    """
    fc = "none" if TRANSP else "white"
    fig.savefig(base + ".png", dpi=300, facecolor=fc, transparent=TRANSP)
    fig.savefig(base + ".svg", facecolor=fc, transparent=TRANSP)
    plt.close(fig)


def per_network_singles(D1, D2, nets_arr, nets):
    """Each network as its own single-panel figure, per version."""
    Davg = 0.5 * (D1 + D2)
    for dname, arr in [("Day1", D1), ("Day2", D2), ("Average", Davg)]:
        for net in nets:
            fig = plt.figure(figsize=(5.6, 5.0))
            ax = fig.add_subplot(111, projection="3d")
            _draw_net(ax, arr, net, nets_arr)
            # tight_layout clips the 3D z-label; fixed margins keep "PC3" inside
            fig.subplots_adjust(left=0.0, right=0.86, bottom=0.05, top=0.94)
            _savefig(fig, f"{OUT}/traj_{net}_{dname}{BGSUF}")
        print(f"  saved single-network figures: {dname}{BGSUF or ' (transparent)'}")


def save_colorbar():
    """Shared time legend -> traj_time_colorbar.svg/.png (transparent)."""
    fig = plt.figure(figsize=(3.4, 0.7))
    cax = fig.add_axes([0.06, 0.50, 0.88, 0.32])
    sm = mpl.cm.ScalarMappable(cmap=TIME_CMAP, norm=Normalize(1, 21))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([1, 17, 21])
    cb.set_ticklabels(["B (early)", "LL", "LW (late)"])
    cb.ax.tick_params(labelsize=10, length=2, pad=2)
    cb.outline.set_visible(False)
    cb.set_label("window  (time)", fontsize=11, labelpad=3)
    fig.savefig(f"{OUT}/traj_time_colorbar.svg", bbox_inches="tight", transparent=True)
    fig.savefig(f"{OUT}/traj_time_colorbar.png", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print("  wrote traj_time_colorbar.svg/.png")


def save_milestone_legend():
    """Standalone marker key -> traj_milestone_legend.svg/.png (transparent)."""
    fig = plt.figure(figsize=(5.6, 0.5))
    handles = [Line2D([], [], color="0.25", marker=mk, ls="none", ms=9,
                      markeredgecolor="none",
                      label={"o": "B  baseline", "D": "LL  late-learn",
                             "s": "LW  late-washout"}[mk]) for _, _, mk in FLAG]
    fig.legend(handles=handles, loc="center", ncol=3, frameon=False, fontsize=11)
    fig.savefig(f"{OUT}/traj_milestone_legend.svg", bbox_inches="tight", transparent=True)
    fig.savefig(f"{OUT}/traj_milestone_legend.png", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print("  wrote traj_milestone_legend.svg/.png")


def main():
    global TRANSP, BGSUF
    D1, D2, rois = load()
    nets_arr = np.array([net_of(r) for r in rois])
    counts = {n: int((nets_arr == n).sum()) for n in ORDER}
    nets = [n for n in ORDER if counts.get(n, 0) >= MIN_GATED]
    dropped = [f"{n} ({counts[n]})" for n in ORDER
               if 0 < counts.get(n, 0) < MIN_GATED]
    print("gated regions per network: "
          + ", ".join(f"{n} {counts[n]}" for n in ORDER if counts.get(n, 0)))
    if dropped:
        print(f"  skipped (fewer than {MIN_GATED} gated regions): "
              + ", ".join(dropped))
    print(f"cache: {CACHE}")
    print(f"Networks: {nets} | windows: {D1.shape[0]} | out: {OUT}")
    print(f"tension: {CURVE_TENSION}  (0 = loopy, 1 = straight)")

    for transp in (True, False):  # transparent + white variants
        TRANSP = transp
        BGSUF = "" if transp else "_white"
        per_network_singles(D1, D2, nets_arr, nets)

    TRANSP = True
    save_colorbar()
    save_milestone_legend()
    print("done")


BGSUF = ""

if __name__ == "__main__":
    main()
