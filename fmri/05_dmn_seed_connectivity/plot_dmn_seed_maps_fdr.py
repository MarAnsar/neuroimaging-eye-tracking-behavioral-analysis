#!/usr/bin/env python3
"""
Supplementary version of plot_dmn_seed_maps.py: only target parcels that
survive FDR correction (sig_fdr == 1) are coloured; all other targets stay
grey. Everything else (rendering, outlines, options) is the same.

With the current results 18 targets survive for LL > B, 18 for WO > B and none
for WO > LL; the empty panel is labelled as such in the figure.

Usage:
    python plot_dmn_seed_maps_fdr.py [variant ...]

Outputs go to "DMN brain maps plotting/vtk outline/Supple/".
"""
import os
import sys
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image


def first(c):
    for p in c:
        if os.path.exists(p):
            return p
    return c[0]


PROJ = first(["/Users/maryam/Documents/Claude/Projects/Washout project/PC1vsPC2"])
SEEDDIR = f"{PROJ}/equal windows' numbers/Whole 237 regions (step1)/seed maps"
BASE = f"{SEEDDIR}/DMN brain maps plotting"
OUT = f"{BASE}/vtk outline/Supple"
os.makedirs(OUT, exist_ok=True)

REPO = first(["/Users/maryam/Desktop/adaptation-manifolds/newdata"])
SURFDIR = f"{REPO}/resources/surfaces"
ST = os.environ.get("SURF", "midthickness")
DLAB = f"{REPO}/nixtract_data/Schaefer2018_400Parcels_7Networks_order.dlabel.nii"

LW = float(os.environ.get("LW", "4.4"))
SS = int(os.environ.get("SS", "3"))
NUDGE = float(os.environ.get("NUDGE", "0.12"))
TAG = os.environ.get("TAG", "")  # file name suffix
OUTLINE_HEX = os.environ.get("OUTLINE_HEX", "#000000")
SIZE = (1500, 1300)
KEY = (255, 0, 255)  # background colour, made transparent afterwards
MEDIAL = (214, 214, 214)  # medial wall

CONTRASTS = [("LL", "B"), ("WO", "LL"), ("WO", "B")]
VMIN, VMAX = -5.0, 5.0

VARIANTS = {"mustard": "#C9A24B", "yellow": "#F5D033", "plain": "#D6D6D6",
            "pureyellow": "#FFFF00", "pureyellow_light": "#FFFF66",
            "pureyellow_pale": "#FFFF99", "pureyellow_verypale": "#FFFFB8",
            "pureyellow_cream": "#FFFFD4"}

MAIN_CMAP = LinearSegmentedColormap.from_list("diverging", [
    (0.0, "#0000FF"), (0.25, "#5E9CFF"), (0.49, "#E8F5FF"),
    (0.5, "#FFFFFF"), (0.51, "#FFECE8"), (0.75, "#FFAAAA"), (1.0, "#FF0000"),
], N=256)

VIEWS = [("LHlat", "L"), ("LHmed", "L"), ("RHlat", "R"), ("RHmed", "R")]


def hx(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _surf_path(hemi):
    return f"{SURFDIR}/S1200.{hemi}.{ST}_MSMAll.32k_fs_LR.surf.gii"


# Atlas
cif = nib.load(DLAB)
cdata = np.asarray(cif.get_fdata()).squeeze().astype(int)
bm = cif.header.get_axis(1)
name2int = {v[0]: int(kk) for kk, v in cif.header.get_axis(0).label[0].items()}
int2name = {i: nm for nm, i in name2int.items()}

seed_df = pd.read_csv(f"{SEEDDIR}/seed_DMN_slidingwindow_LLvsB.tsv", sep="\t")
DMN_ROIS = [r for r in seed_df.loc[seed_df["is_seed"].astype(bool), "roi"]
            if str(r).startswith("7Networks")]
DMN_PIDS = np.array(sorted(name2int[r] for r in DMN_ROIS if r in name2int))
print(f"DMN cortical parcels: {len(DMN_PIDS)}")

HEMI = {}
for hemi, sname in [("L", "CIFTI_STRUCTURE_CORTEX_LEFT"), ("R", "CIFTI_STRUCTURE_CORTEX_RIGHT")]:
    path = _surf_path(hemi)
    g = nib.load(path)
    pts = np.ascontiguousarray(g.darrays[0].data, np.float64)
    fac = np.asarray(g.darrays[1].data, np.int64)
    pid = np.zeros(pts.shape[0], int)
    for sn, sl, mdl in bm.iter_structures():
        if sn == sname:
            pid[mdl.vertex] = cdata[sl]
    HEMI[hemi] = dict(path=path, pts=pts, fac=fac, pid=pid)


# VTK rendering
def _polydata(hemi, rgba):
    import vtk
    from vtk.util import numpy_support as ns
    h = HEMI[hemi]
    pts, fac = h["pts"], h["fac"]
    n = fac.shape[0]
    vp = vtk.vtkPoints(); vp.SetData(ns.numpy_to_vtk(pts, deep=1))
    pd = vtk.vtkPolyData(); pd.SetPoints(vp)
    ca = vtk.vtkCellArray()
    ca.SetData(ns.numpy_to_vtkIdTypeArray(np.arange(0, 3 * (n + 1), 3, dtype=np.int64), deep=1),
               ns.numpy_to_vtkIdTypeArray(np.ascontiguousarray(fac.ravel(), np.int64), deep=1))
    pd.SetPolys(ca)
    nf = vtk.vtkPolyDataNormals(); nf.SetInputData(pd)
    nf.SplittingOff(); nf.ConsistencyOn(); nf.ComputePointNormalsOn(); nf.SetFeatureAngle(180)
    nf.Update()
    pdn = nf.GetOutput()
    col = ns.numpy_to_vtk(np.ascontiguousarray(rgba), deep=1, array_type=vtk.VTK_UNSIGNED_CHAR)
    col.SetName("col")
    pdn.GetPointData().SetScalars(col)
    nrm = ns.vtk_to_numpy(pdn.GetPointData().GetNormals())
    return pdn, nrm


def _dmn_boundary_lines(hemi, nrm):
    """Mesh edges separating parcels, kept only where a DMN parcel is involved."""
    import vtk
    from vtk.util import numpy_support as ns
    h = HEMI[hemi]
    pts, fac, pid = h["pts"], h["fac"], h["pid"]

    lab = pid[fac]
    a, b, c = lab[:, 0], lab[:, 1], lab[:, 2]
    maj = np.where(a == b, a, np.where(a == c, a, np.where(b == c, b, a)))  # face parcel
    face_is_dmn = np.isin(maj, DMN_PIDS).astype(np.int64)

    edges = np.sort(np.vstack([fac[:, [0, 1]], fac[:, [1, 2]], fac[:, [2, 0]]]), axis=1)
    fl = np.concatenate([maj, maj, maj])
    fd = np.concatenate([face_is_dmn] * 3)

    key = edges[:, 0].astype(np.int64) * (pts.shape[0] + 1) + edges[:, 1]
    uk, inv = np.unique(key, return_inverse=True)
    mn = np.full(uk.shape, 1 << 30); mx = np.full(uk.shape, -1)
    np.minimum.at(mn, inv, fl); np.maximum.at(mx, inv, fl)
    anydmn = np.zeros(uk.shape, np.int64)
    np.maximum.at(anydmn, inv, fd)

    bk = uk[(mn != mx) & (anydmn == 1)]
    va = (bk // (pts.shape[0] + 1)).astype(np.int64)
    vb = (bk % (pts.shape[0] + 1)).astype(np.int64)

    P = pts + NUDGE * nrm
    vp = vtk.vtkPoints(); vp.SetData(ns.numpy_to_vtk(np.ascontiguousarray(P), deep=1))
    lines = vtk.vtkCellArray()
    seg = np.empty((len(va), 3), np.int64)
    seg[:, 0] = 2; seg[:, 1] = va; seg[:, 2] = vb
    lines.SetCells(len(va), ns.numpy_to_vtkIdTypeArray(np.ascontiguousarray(seg.ravel()), deep=1))
    lpd = vtk.vtkPolyData(); lpd.SetPoints(vp); lpd.SetLines(lines)
    return lpd


def _render(fill, lines, view, out, size=SIZE):
    import vtk
    b = fill.GetBounds()
    cx, cy, cz = (b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2
    dist = max(b[1] - b[0], b[3] - b[2], b[5] - b[4]) * 3

    fm = vtk.vtkPolyDataMapper(); fm.SetInputData(fill)
    fm.SetScalarModeToUsePointData(); fm.SetColorModeToDirectScalars(); fm.ScalarVisibilityOn()
    fa = vtk.vtkActor(); fa.SetMapper(fm)
    pr = fa.GetProperty(); pr.SetAmbient(0.45); pr.SetDiffuse(0.60); pr.SetSpecular(0.04)

    lm = vtk.vtkPolyDataMapper(); lm.SetInputData(lines); lm.ScalarVisibilityOff()
    la = vtk.vtkActor(); la.SetMapper(lm)
    _oc = hx(OUTLINE_HEX)
    lp = la.GetProperty()
    lp.SetColor(_oc[0] / 255, _oc[1] / 255, _oc[2] / 255)
    lp.SetLineWidth(LW * SS); lp.SetLighting(False)
    try:
        lp.SetRenderLinesAsTubes(True)
    except Exception:
        pass

    ren = vtk.vtkRenderer(); ren.AddActor(fa); ren.AddActor(la)
    ren.SetBackground(KEY[0] / 255, KEY[1] / 255, KEY[2] / 255)
    rw = vtk.vtkRenderWindow(); rw.SetOffScreenRendering(1); rw.AddRenderer(ren)
    rw.SetSize(size[0] * SS, size[1] * SS)
    try:
        rw.SetMultiSamples(8)
    except Exception:
        pass

    cam = ren.GetActiveCamera(); cam.ParallelProjectionOn()
    pos = {"LHlat": (cx - dist, cy, cz), "LHmed": (cx + dist, cy, cz),
           "RHlat": (cx + dist, cy, cz), "RHmed": (cx - dist, cy, cz)}[view]
    cam.SetFocalPoint(cx, cy, cz); cam.SetPosition(*pos); cam.SetViewUp(0, 0, 1)
    cam.SetParallelScale(0.52 * max(b[3] - b[2], b[5] - b[4]))
    ren.ResetCameraClippingRange(); rw.Render()

    w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(rw)
    w2i.SetInputBufferTypeToRGB(); w2i.ReadFrontBufferOff(); w2i.Update()
    wr = vtk.vtkPNGWriter(); wr.SetFileName(out)
    wr.SetInputConnection(w2i.GetOutputPort()); wr.Write()

    im = Image.open(out).convert("RGB")
    arr = np.asarray(im).astype(np.int16)
    R, G, B = arr[..., 0], arr[..., 1], arr[..., 2]
    keyed = (R > 150) & (B > 150) & (G < 100)
    im = Image.fromarray(np.dstack([arr[..., 0], arr[..., 1], arr[..., 2],
                                    np.where(keyed, 0, 255)]).astype(np.uint8), "RGBA")
    im = im.resize(size, Image.LANCZOS)
    im.save(out)
    return out


NSIG = {}


# Colours
def vertex_rgba(hemi, tvals, seed_hex):
    """Per-vertex colours: t map for targets, flat colour for the DMN seed, grey elsewhere."""
    pid = HEMI[hemi]["pid"]
    rgba = np.zeros((len(pid), 4), np.uint8)
    rgba[:] = (*MEDIAL, 255)

    norm = (np.clip(np.array(list(tvals.values())), VMIN, VMAX) - VMIN) / (VMAX - VMIN)
    lut = {p: (np.array(MAIN_CMAP(n)[:3]) * 255).astype(np.uint8)
           for p, n in zip(tvals.keys(), norm)}
    for p, col in lut.items():
        m = pid == p
        if m.any():
            rgba[m, 0:3] = col

    seed_rgb = np.array(hx(seed_hex), np.uint8)
    m = np.isin(pid, DMN_PIDS)
    rgba[m, 0:3] = seed_rgb
    return rgba


def panel(a, b, vname, seed_hex):
    df = pd.read_csv(f"{SEEDDIR}/seed_DMN_slidingwindow_{a}vs{b}.tsv", sep="\t")
    df["T"] = pd.to_numeric(df["T"], errors="coerce")
    ctx = df[df["roi"].str.startswith("7Networks") & (~df["is_seed"].astype(bool))]
    # only FDR-surviving targets are coloured
    ctx = ctx[ctx["sig_fdr"].astype(int) == 1]
    NSIG[(a, b)] = len(ctx)
    tvals = {name2int[r]: t for r, t in zip(ctx["roi"], ctx["T"])
             if r in name2int and not pd.isna(t)}

    tiles = {}
    for view, hemi in VIEWS:
        fill, nrm = _polydata(hemi, vertex_rgba(hemi, tvals, seed_hex))
        lines = _dmn_boundary_lines(hemi, nrm)
        tile = f"{OUT}/_tile_{a}vs{b}_{vname}_{view}.png"
        _render(fill, lines, view, tile)
        tiles[view] = tile

    ims = {v: Image.open(tiles[v]).convert("RGBA") for v, _ in VIEWS}
    ims = {v: (im.crop(im.getbbox()) if im.getbbox() else im) for v, im in ims.items()}
    W = max(i.width for i in ims.values()); H = max(i.height for i in ims.values())
    g = int(W * 0.06)
    canvas = Image.new("RGBA", (2 * W + g, 2 * H + g), (0, 0, 0, 0))
    for v, x, y in [("LHlat", 0, 0), ("RHlat", W + g, 0), ("LHmed", 0, H + g), ("RHmed", W + g, H + g)]:
        im = ims[v]
        canvas.paste(im, (x + (W - im.width) // 2, y + (H - im.height) // 2), im)
    out = f"{OUT}/seed_DMN_{a}vs{b}_cortex_vtkoutline_{vname}{TAG}.png"
    canvas.save(out)
    for t in tiles.values():
        os.remove(t)
    print(f"  {a}>{b} [{vname}] -> {os.path.basename(out)}", flush=True)


def grid(vname, vhex):
    fig = plt.figure(figsize=(21, 6.9))
    gs = fig.add_gridspec(1, 3, wspace=0.015)
    for ci, (a, b) in enumerate(CONTRASTS):
        ax = fig.add_subplot(gs[0, ci])
        img = f"{OUT}/seed_DMN_{a}vs{b}_cortex_vtkoutline_{vname}{TAG}.png"
        if os.path.exists(img):
            ax.imshow(mpimg.imread(img))
        ax.axis("off")
        n = NSIG.get((a, b), 0)
        ax.set_title(f"{a} > {b}" + (f"   ({n} ROIs)" if n else "   (no ROIs)"),
                     fontsize=22, pad=10)
        if not n:
            # label empty panels so they are not mistaken for a rendering problem
            ax.text(0.5, -0.04, "no target region survives FDR correction",
                    transform=ax.transAxes, ha="center", va="top",
                    fontsize=15, style="italic", color="#444444")

    fig.suptitle("Whole-DMN seed connectivity — full sample (N=32) — "
             "FDR-corrected target regions only", fontsize=25, y=1.02)

    cax = fig.add_axes([0.335, 0.095, 0.16, 0.028])
    cax.imshow(np.linspace(0, 1, 512).reshape(1, -1), aspect="auto", cmap=MAIN_CMAP,
               extent=[-5, 5, 0, 1])
    cax.set_yticks([]); cax.set_xticks([-5, 0, 5])
    cax.set_xticklabels(["-5", "0", "5"], fontsize=12)
    cax.tick_params(length=3, width=0.7)
    for s in cax.spines.values():
        s.set_visible(False)
    fig.text(0.415, 0.020, "t  (target region, whole-DMN seed connectivity; q < 0.05, FDR)",
             ha="center", va="bottom", fontsize=13)

    lax = fig.add_axes([0.545, 0.085, 0.32, 0.045]); lax.axis("off")
    lax.set_xlim(0, 1); lax.set_ylim(0, 1)
    lax.add_patch(Rectangle((0.0, 0.22), 0.07, 0.56, facecolor=vhex,
                            edgecolor=OUTLINE_HEX, linewidth=1.6))
    lax.plot([0.035, 0.035], [0.22, 0.78], color=OUTLINE_HEX, lw=1.2)
    if OUTLINE_HEX.upper() != "#000000":  # thin grey edge so a light key stays visible
        lax.add_patch(Rectangle((0.0, 0.22), 0.07, 0.56, facecolor="none",
                                edgecolor="#9A9A9A", linewidth=0.4))
    lax.text(0.09, 0.5, "DMN seed regions, outlined (excluded as targets)   ·   grey = does not survive FDR",
             va="center", ha="left", fontsize=13)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.17)
    out = f"{OUT}/seed_DMN_3contrasts_cortex_grid_vtkoutline_{vname}{TAG}.png"
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.basename(out), flush=True)


def chooser(names, outname, title):
    names = [n for n in names
             if os.path.exists(f"{OUT}/seed_DMN_LLvsB_cortex_vtkoutline_{n}.png")]
    ncol = min(3, len(names))
    nrow = -(-len(names) // ncol)
    fig = plt.figure(figsize=(6.2 * ncol, 5.0 * nrow))
    gs = fig.add_gridspec(nrow, ncol, wspace=0.02, hspace=0.10)
    for i, n in enumerate(names):
        ax = fig.add_subplot(gs[i // ncol, i % ncol])
        ax.imshow(mpimg.imread(f"{OUT}/seed_DMN_LLvsB_cortex_vtkoutline_{n}.png"))
        ax.axis("off")
        ax.set_title(f"{n}  ({VARIANTS[n]})", fontsize=17, pad=8)
    fig.suptitle(title, fontsize=22, y=0.99)
    out = f"{OUT}/{outname}"
    fig.savefig(out, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    only = [v for v in sys.argv[1:] if v in VARIANTS]
    todo = {k: v for k, v in VARIANTS.items() if not only or k in only}
    for vname, vhex in todo.items():
        for a, b in CONTRASTS:
            panel(a, b, vname, vhex)
        grid(vname, vhex)
    if os.environ.get("CHOOSER") == "1":
        chooser(["pureyellow", "pureyellow_light", "pureyellow_pale",
                 "pureyellow_verypale", "pureyellow_cream"],
                "seed_DMN_vtk_pureyellow_chooser.png",
                "DMN seed fill \u2014 pure yellow at three lightnesses (LL > B panel)")
    print("done:", OUT)
