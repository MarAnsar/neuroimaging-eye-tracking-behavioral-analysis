#!/usr/bin/env python3
"""
Figures for the whole-brain epoch effect (baseline vs early learning).

The region-wise test (Hotelling-Lawley MANOVA on the 7-network data, FDR
q < 0.05) leaves 237 of the 464 regions significant. This script draws:

  1. a cortical map of -log10(p_FDR) for the significant parcels on the fsLR
     midthickness surface (lateral and medial views), with each significant
     parcel outlined in black. Optional dorsal and posterior views.
  2. a bar chart of significant regions per network, drawn over the total
     number of regions of that network in the 464-region atlas.

The map needs brainspace + vtk (tested with Python 3.9, vtk 9.1.0, numpy < 2);
the bar chart only needs matplotlib.

Usage:
    python plot_epoch_effect_regions.py           # map + bar chart
    python plot_epoch_effect_regions.py all       # map + extra views + bar chart
    python plot_epoch_effect_regions.py map       # map only
    python plot_epoch_effect_regions.py views     # map + extra views
    python plot_epoch_effect_regions.py bars      # bar chart only
"""
import os, sys
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true"); os.environ.setdefault("VTK_OFFSCREEN", "true")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.ticker import MultipleLocator


def first(c):
    for p in c:
        if os.path.exists(p) and os.path.getsize(p) > 0: return p
    return c[0]


# Paths
REPO = "/Users/maryam/Desktop/adaptation-manifolds"
OUT = first([
    "/Users/maryam/Documents/Claude/Projects/Washout project/PC1vsPC2/multivariate test",
])
SURF = f"{REPO}/newdata/resources/surfaces"
DLAB = f"{REPO}/newdata/nixtract_data/Schaefer2018_400Parcels_7Networks_order.dlabel.nii"
RESFILE = f"{OUT}/results_7net_renderfmt.tsv"  # map input
FULLF = f"{OUT}/results_7net_full.tsv"  # bar-chart input
ALL464 = first([
    "/Users/maryam/Documents/Claude/Projects/Washout project/PC1vsPC2/equal windows' numbers/contrast test (step1)_464/contrast_baseVearly_ALL464.tsv",
])
ML = f"{SURF}/S1200.L.midthickness_MSMAll.32k_fs_LR.surf.gii"
MR = f"{SURF}/S1200.R.midthickness_MSMAll.32k_fs_LR.surf.gii"
SUF = "_7net_ol_regions"


# 1. Cortical map
ORYL = LinearSegmentedColormap.from_list("oryl", ["#cc4c02", "#ec7014", "#fe9929", "#fec44f", "#ffff66"])
GRAY = (0.84, 0.84, 0.84, 1.0)
VMIN, VMAX = -np.log10(0.05), 6.0


def _cortex_arrays():
    import nibabel as nib
    res = pd.read_csv(RESFILE, sep="\t")
    val = res["neglog10_pFDR"].to_numpy(float).copy()
    val[res["sig"].to_numpy() == 0] = np.nan  # non-sig -> gray
    val = np.clip(val, None, VMAX)
    CTX = val[32:432]  # rows 32:432 are the 400 cortical parcels

    cif = nib.load(DLAB)
    cdata = np.asarray(cif.get_fdata()).squeeze(); bm = cif.header.get_axis(1)
    name2int = {v[0]: kk for kk, v in cif.header.get_axis(0).label[0].items()}
    nL = nib.load(ML).darrays[0].data.shape[0]; nR = nib.load(MR).darrays[0].data.shape[0]
    ctx_names = res["region"].iloc[32:432].to_numpy()
    p2v = {name2int[nm]: CTX[i] for i, nm in enumerate(ctx_names) if nm in name2int}
    vatt = np.full_like(cdata, np.nan, float); vpid = np.full_like(cdata, np.nan, float)
    for pid, vv in p2v.items():
        m = cdata == pid; vatt[m] = vv; vpid[m] = pid
    lh = np.full(nL, np.nan); rh = np.full(nR, np.nan)
    lp = np.full(nL, np.nan); rp = np.full(nR, np.nan)
    for sn, sl, mdl in bm.iter_structures():
        if sn == "CIFTI_STRUCTURE_CORTEX_LEFT": lh[mdl.vertex] = vatt[sl]; lp[mdl.vertex] = vpid[sl]
        elif sn == "CIFTI_STRUCTURE_CORTEX_RIGHT": rh[mdl.vertex] = vatt[sl]; rp[mdl.vertex] = vpid[sl]

    # border vertex: significant and next to a non-significant vertex or another parcel
    def _bord(v, pid, faces):
        b = np.zeros(len(v), bool); sig = ~np.isnan(v)
        for x, y in ((faces[:, 0], faces[:, 1]), (faces[:, 1], faces[:, 2]), (faces[:, 2], faces[:, 0])):
            other = (~sig[y]) | (pid[x] != pid[y])
            b[x[sig[x] & other]] = True
            other = (~sig[x]) | (pid[y] != pid[x])
            b[y[sig[y] & other]] = True
        return b
    fL = np.asarray(nib.load(ML).darrays[1].data); fR = np.asarray(nib.load(MR).darrays[1].data)
    bL = _bord(lh, lp, fL); bR = _bord(rh, rp, fR)
    # outlines are drawn by adding a black band just below the colour range
    nblack, nbase = 16, 256
    cols = [(0, 0, 0, 1)] * nblack + [ORYL(i / (nbase - 1)) for i in range(nbase)]
    ext = ListedColormap(cols); fb = nblack / (nblack + nbase)
    V0 = VMIN - fb / (1 - fb) * (VMAX - VMIN)
    lh[bL] = V0; rh[bR] = V0
    try: mpl.colormaps.register(ext, name="gwcmap_ol", force=True)
    except Exception: pass
    return lh, rh, "gwcmap_ol", (V0, VMAX)


def _smooth(bsp):
    import vtk
    from brainspace.vtk_interface import wrap_vtk
    nf = vtk.vtkPolyDataNormals(); nf.SetInputData(bsp.VTKObject)
    nf.SplittingOff(); nf.ConsistencyOn(); nf.ComputePointNormalsOn(); nf.SetFeatureAngle(180); nf.Update()
    return wrap_vtk(nf.GetOutput())


def cortex():
    from brainspace.mesh.mesh_io import read_surface
    from brainspace.plotting import plot_surf
    from PIL import Image
    lh, rh, cmap_name, crange = _cortex_arrays()
    sl_, sr_ = _smooth(read_surface(ML, itype="gii")), _smooth(read_surface(MR, itype="gii"))
    sl_.append_array(lh, name="v", at="p"); sr_.append_array(rh, name="v", at="p")
    out = f"{OUT}/cortex_gateway{SUF}.png"
    plot_surf({"lh": sl_, "rh": sr_}, layout=[["lh", "rh"], ["lh", "rh"]], array_name="v",
              view=[["lateral", "medial"], ["medial", "lateral"]], size=(1600, 1300), zoom=1.3,
              cmap=cmap_name, color_bar=False, color_range=crange, nan_color=GRAY,
              background=(1, 1, 1), share="both", screenshot=True, filename=out, scale=(4, 4), transparent_bg=True)
    im = Image.open(out).convert("RGBA"); W, H = im.size; hw, hh = W // 2, H // 2
    q = [im.crop((0, 0, hw, hh)), im.crop((hw, 0, W, hh)), im.crop((0, hh, hw, H)), im.crop((hw, hh, W, H))]
    q = [c.crop(c.getbbox()) if c.getbbox() else c for c in q]
    cw = max(c.width for c in q); ch = max(c.height for c in q); g = int(cw * 0.07)
    cv = Image.new("RGBA", (2 * cw + g, 2 * ch + g), (0, 0, 0, 0))
    for c, (x, y) in zip(q, [(0, 0), (cw + g, 0), (0, ch + g), (cw + g, ch + g)]):
        cv.paste(c, (x + (cw - c.width) // 2, y + (ch - c.height) // 2), c)
    cv.save(out); print("  cortex done ->", out)


def views():
    from brainspace.mesh.mesh_io import read_surface
    from brainspace.mesh.mesh_operations import combine_surfaces
    from brainspace.plotting import plot_surf
    import brainspace.plotting.surface_plotting as _bsp
    _bsp.orientations.setdefault("posterior", (-90, 0, 0)); _bsp.orientations.setdefault("anterior", (90, 0, 0))
    from PIL import Image
    lh, rh, cmap_name, crange = _cortex_arrays()
    both = _smooth(combine_surfaces(read_surface(ML, itype="gii"), read_surface(MR, itype="gii")))
    both.append_array(np.concatenate([lh, rh]), name="v", at="p")
    for vname in ("dorsal", "posterior"):
        out = f"{OUT}/cortex_gateway_{vname}{SUF}.png"
        plot_surf({"both": both}, layout=[["both"]], array_name="v", view=[[vname]], size=(1000, 900), zoom=1.45,
                  cmap=cmap_name, color_bar=False, color_range=crange, nan_color=GRAY,
                  background=(1, 1, 1), screenshot=True, filename=out, scale=(4, 4), transparent_bg=True)
        im = Image.open(out).convert("RGBA"); bb = im.getbbox(); (im.crop(bb) if bb else im).save(out)
    print("  views done")


# 2. Bar chart
A = {"Vis": "#7E5A9B", "SomMot": "#5B86B0", "DorsAttn": "#5E9A72", "SalVentAttn": "#A86FB0",
     "Limbic": "#BBAE6B", "Cont": "#D69A52", "Default": "#C76B72", "Subcortex": "#8F8F8F", "Cerebellum": "#9B9B9B"}
LBL = {"Vis": "Visual", "SomMot": "Somatomotor", "DorsAttn": "Dorsal attention",
       "SalVentAttn": "Salience / VenAttn", "Limbic": "Limbic", "Cont": "Control",
       "Default": "Default mode", "Subcortex": "Subcortex", "Cerebellum": "Cerebellum"}


def bars():
    with plt.rc_context({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        full_df = pd.read_csv(FULLF, sep="\t")
        sig_df = full_df[full_df["sig"] == 1]
        tot_df = pd.read_csv(ALL464, sep="\t")
        sig = sig_df["network"].value_counts()
        tot = tot_df["network"].value_counts()
        order = [n for n in A if n in tot.index]
        sig = sig.reindex(order).fillna(0).astype(int)
        tot = tot.reindex(order).fillna(0).astype(int)
        g = pd.DataFrame({"sig": sig, "total": tot}).sort_values("sig", ascending=True)  # largest on top
        nets = g.index.tolist(); sigv = g["sig"].values; totv = g["total"].values
        y = np.arange(len(nets))

        fig, ax = plt.subplots(figsize=(7.2, 5.0))
        xmax = totv.max()
        for i, n in enumerate(nets):
            ax.barh(y[i], totv[i], height=0.62, color=A[n], alpha=0.16, edgecolor="none", zorder=1)  # total
            ax.barh(y[i], sigv[i], height=0.62, color=A[n], alpha=0.95, edgecolor="none", zorder=2)  # significant
        ax.set_yticks(y); ax.set_yticklabels([LBL[n] for n in nets], fontsize=11.5, color="black")
        ax.set_xlabel("number of significant regions  (FDR q < 0.05)", fontsize=12)
        ax.set_xlim(0, xmax * 1.10)
        ax.xaxis.set_major_locator(MultipleLocator(30))
        for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#8a8a85"); ax.tick_params(axis="x", labelsize=10, colors="black")
        ax.tick_params(axis="y", length=0)
        ax.grid(False)
        n_sig = int(sigv.sum())
        ax.set_title(f"Step-1 gate (237-region gateway): regions modulated by early learning\n{n_sig} regions across the brain "
                     f"(baseline vs early-learning, FDR q < 0.05)", fontsize=12.5, fontweight="bold", pad=10)
        fig.tight_layout()
        fig.savefig(f"{OUT}/sig_regions_per_network_237gateway_FDR.png", dpi=400, bbox_inches="tight", facecolor="white")
        fig.savefig(f"{OUT}/sig_regions_per_network_237gateway_FDR.svg", bbox_inches="tight", transparent=True)
        plt.close(fig)
    print("  bars done ->", dict(zip(nets, sigv)))


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "default"
    if w not in ("default", "all", "map", "views", "bars"):
        raise SystemExit("usage: plot_epoch_effect_regions.py [default | all | map | views | bars]")
    if w in ("default", "all", "map", "views"):
        cortex()
    if w in ("all", "views"):
        views()
    if w in ("default", "all", "bars"):
        bars()
    print("done")
