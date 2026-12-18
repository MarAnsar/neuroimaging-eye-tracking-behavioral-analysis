#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared code for the connectivity-gradient analysis (Day 1 and Day 2).

Gradients are computed with BrainSpace (PCA, cosine kernel, 5 components) on
every re-centred 96-TR window. Because the windows are cut within each epoch
(see 01_connectivity), every window, and so every gradient, belongs to exactly
one epoch, and windows are processed one at a time, independently of each
other.

All windows are Procrustes-aligned to a single template: PCA of the
Riemannian mean of all baseline windows from both days (4 per subject and
day, every window weighted equally). Only windows labelled "baseline" are
used, so the template contains no learning data even though baseline and
learning are recorded in the same run.

Imported by gradients_day1.py and gradients_day2.py.
"""

import os, glob, sys
import numpy as np
import pandas as pd
from pathlib import Path
from brainspace.gradient import GradientMaps
from pyriemann.utils.mean import mean_riemann

# Use the adaptman helpers when available, otherwise simple local versions.
try:
    from adaptman.utils import get_files as _pkg_get_files, display as _pkg_display  # type: ignore
    def get_files(pattern):
        return _pkg_get_files(pattern)
    def display(*args, **kwargs):
        return _pkg_display(*args, **kwargs)
except (ImportError, AttributeError):
    import glob as _glob
    def get_files(pattern):
        if isinstance(pattern, (list, tuple)):
            pattern = os.path.join(*pattern)
        return sorted(_glob.glob(pattern))
    def display(*args, **kwargs):
        print(*args, **kwargs)

FLOAT_FMT = "%1.8f"
N_COMPONENTS = 5
SAVE_PROP_THRESHOLD = 0.01  # gradients explaining <= 1% of variance are not saved

# Paths
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import config  # noqa: E402
DAY1_CENTERED = os.path.join(config.CONNECTIVITY_DIR, "Day1-centered")
DAY2_CENTERED = os.path.join(config.CONNECTIVITY_DIR, "Day2-centered")
PCA_ROOT = config.GRADIENTS_DIR
TEMPLATE_DIR = os.path.join(PCA_ROOT, "template")


def _read_cmat(path):
    return pd.read_table(path, index_col=0)

def _labels_g(n):
    return [f"g{i}" for i in range(1, n + 1)]

def _pca_gradients(x, ref_gradients=None):
    """PCA with cosine kernel; Procrustes alignment if reference provided."""
    align = None if ref_gradients is None else "procrustes"
    gm = GradientMaps(
        n_components=N_COMPONENTS,
        approach="pca",
        kernel="cosine",
        alignment=align
    )
    gm.fit(x, reference=ref_gradients)
    return gm

def _eig_table(lambdas, labels):
    return pd.DataFrame(
        {"eigenvalues": lambdas,
         "proportion": lambdas / (lambdas.sum() if lambdas.sum() != 0 else 1)},
        index=labels
    )

def _save_gradients(gradients, lambdas, regions, out_prefix,
                    float_fmt=FLOAT_FMT, save_threshold=SAVE_PROP_THRESHOLD):
    labels = _labels_g(gradients.shape[1])
    G = pd.DataFrame(gradients, index=regions, columns=labels)
    eig = _eig_table(lambdas, labels)

    if save_threshold is not None:
        keep = eig.index[eig["proportion"] > save_threshold]
        if len(keep) > 0:
            G = G[keep]

    G.to_csv(out_prefix + "_gradient.tsv", sep="\t", float_format=float_fmt)
    eig.to_csv(out_prefix + "_eigenvalues.tsv", sep="\t", float_format=float_fmt)


# Template from the baseline windows of both days
def build_bothdays_reference(day1_centered: Path, day2_centered: Path, template_dir: Path):
    template_dir.mkdir(parents=True, exist_ok=True)

    files_d1 = sorted(glob.glob(str(day1_centered / "sub-*" / "*_baseline.tsv")))
    files_d2 = sorted(glob.glob(str(day2_centered / "sub-*" / "*_baseline.tsv")))
    if not files_d1 or not files_d2:
        raise RuntimeError(
            "Baseline window files missing.\n"
            f"  Day1 ({day1_centered}): {len(files_d1)} files\n"
            f"  Day2 ({day2_centered}): {len(files_d2)} files\n"
            "Expected filenames ending with '_baseline.tsv' on both days."
        )
    files = files_d1 + files_d2
    display(f"Template from {len(files_d1)} Day1 + {len(files_d2)} Day2 baseline windows")

    # keep the regions present in every baseline matrix (order of the first file)
    tables = [_read_cmat(f) for f in files]
    common_set = set(tables[0].index)
    for m in tables[1:]:
        common_set &= set(m.index)
    common = [r for r in tables[0].index if r in common_set]

    stack = np.stack([m.loc[common, common].values for m in tables], axis=0)
    ref_cmat = mean_riemann(stack)
    ref_df = pd.DataFrame(ref_cmat, index=common, columns=common)
    ref_df.to_csv(template_dir / "reference_cmat_bothdays_baseline_windows.tsv",
                  sep="\t", float_format=FLOAT_FMT)

    pd.Series(files, name="baseline_window_file").to_csv(
        template_dir / "reference_input_files.tsv", sep="\t", index=False)

    gm = _pca_gradients(ref_df.values, ref_gradients=None)
    labels = _labels_g(gm.gradients_.shape[1])
    ref_grad_path = template_dir / "reference_gradient.tsv"
    pd.DataFrame(gm.gradients_, index=ref_df.index, columns=labels)\
        .to_csv(ref_grad_path, sep="\t", float_format=FLOAT_FMT)
    _eig_table(gm.lambdas_, labels).to_csv(
        template_dir / "reference_eigenvalues.tsv", sep="\t", float_format=FLOAT_FMT)

    display(f"Template saved to {ref_grad_path}")
    return ref_grad_path

def load_or_build_reference(day1_centered, day2_centered, template_dir):
    """Reuse the both-days reference if it exists; otherwise build it."""
    day1_centered, day2_centered, template_dir = map(Path, (day1_centered, day2_centered,
                                                            template_dir))
    ref_grad = template_dir / "reference_gradient.tsv"
    if ref_grad.exists():
        return ref_grad
    return build_bothdays_reference(day1_centered, day2_centered, template_dir)


# Gradients per window
def window_gradients(cmat_file, ref_grad_df, out_root: Path, tag=""):
    fname = os.path.basename(cmat_file)
    sub_id = fname[:6]  # subject label, e.g. "sub-XX"
    display(f"  PCA{tag}: {fname}")

    cmat = _read_cmat(cmat_file)

    # match the region order of the template
    ref_order = list(ref_grad_df.index)
    present = [r for r in ref_order if r in set(cmat.index)]
    if len(present) == 0:
        raise RuntimeError(f"No overlapping ROIs between reference and {fname}")
    cmat = cmat.loc[present, present]
    ref_this = ref_grad_df.loc[present, :].values

    gm = _pca_gradients(cmat.values, ref_gradients=ref_this)

    save_dir = out_root / sub_id
    save_dir.mkdir(parents=True, exist_ok=True)
    out_prefix = str(save_dir / fname[:-4])
    _save_gradients(gm.aligned_, gm.lambdas_, regions=present, out_prefix=out_prefix)


def collect_cmats(centered_dir: Path):
    cmats = get_files([str(centered_dir), "sub-*/*.tsv"])
    cmats = [
        c for c in cmats
        if not c.endswith("grand_mean.tsv")
        and not c.endswith("window_metadata.tsv")
        and not c.endswith("Gaussian_window_metadata.tsv")
    ]
    if not cmats:
        raise RuntimeError(f"No centered Gaussian sliding cmats found in {centered_dir}")
    return cmats
