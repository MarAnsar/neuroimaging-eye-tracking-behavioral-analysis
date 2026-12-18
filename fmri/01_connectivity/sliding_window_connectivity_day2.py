#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sliding-window functional connectivity for the Day 2 sessions.

Same pipeline as sliding_window_connectivity_day1.py (96-TR Gaussian-tapered
windows, 48-TR step, Riemannian re-centring). The Day 2 data are re-centred
on their own grand mean, independently of Day 1. Output file names are built
from the BIDS-style input names (with the trailing "_timeseries" removed).

Edit the paths in main() before running.
"""

import os
import glob
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from nilearn.connectome import ConnectivityMeasure
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import sqrtm, logm, expm, invsqrtm

# Use the adaptman helpers when available, otherwise simple local versions.
try:
    from adaptman.utils import get_files as _pkg_get_files, display as _pkg_display  # type: ignore
    def get_files(pattern):
        return _pkg_get_files(pattern)
    def display(*args, **kwargs):
        return _pkg_display(*args, **kwargs)
except (ImportError, AttributeError):
    def get_files(pattern):
        """Sorted glob; `pattern` can be a string or a list of path parts."""
        if isinstance(pattern, (list, tuple)):
            pattern = os.path.join(*pattern)
        return sorted(glob.glob(pattern))
    def display(*args, **kwargs):
        print(*args, **kwargs)

pjoin = os.path.join
FLOAT_FMT = '%1.8f'

EPOCH_L = 240  # length (in volumes) of the baseline, early and late epochs


# Helpers
def _drop_nontask_samps(x):
    """Drop the first 4 and last 8 volumes."""
    return x[4:-8, :]

def sliding_windows(tseries, w, step):
    """
    Generate sliding windows over the entire time series.
    Returns:
        win_list: list of (w x R) arrays
        starts: list of 0-based start indices
        ends: list of 0-based end indices (exclusive)
        mids: list of midpoints (0-based float)
    """
    n_vols = tseries.shape[0]
    if n_vols < w:
        raise ValueError(f"Time series too short for windowing: {n_vols} < {w}")

    starts = list(range(0, n_vols - w + 1, step))
    ends = [st + w for st in starts]
    mids = [(st + en - 1) / 2 for st, en in zip(starts, ends)]
    win_list = [tseries[st:en, :] for st, en in zip(starts, ends)]
    return win_list, starts, ends, mids

def label_windows(fname, n_vols_trimmed, mids):
    """
    Label each window as baseline/early/late if 'rotation' file,
    or washout if 'washout' file, else 'unknown'.
    Epochs are defined on the trimmed series.
    """
    labels = []
    if 'rotation' in fname:
        base_start, base_end = 0, EPOCH_L
        early_start, early_end = EPOCH_L, 2 * EPOCH_L
        late_start, late_end = n_vols_trimmed - EPOCH_L, n_vols_trimmed

        for m in mids:
            if base_start <= m < base_end:
                labels.append("baseline")
            elif early_start <= m < early_end:
                labels.append("early")
            elif late_start <= m < late_end:
                labels.append("late")
            else:
                labels.append("middle")

    elif 'washout' in fname:
        labels = ["washout"] * len(mids)
    else:
        labels = ["unknown"] * len(mids)

    return labels

def _stem_without_ext(fname):
    return os.path.splitext(os.path.basename(fname))[0]

def _cmat_stem_from_bids(fname):
    """
    Build a clean cmat stem from BIDS-like timeseries names.
    Strips trailing '_timeseries' if present.
    """
    stem = _stem_without_ext(fname)
    if stem.endswith('_timeseries'):
        stem = stem[:-len('_timeseries')]
    return stem


# Gaussian-tapered windows
def gaussian_weights(L, sigma_tr):
    """
    Gaussian weights centered in the window, normalized to sum=1.
    L: window length in TRs
    sigma_tr: sigma in TRs
    """
    t = np.arange(L) - (L - 1) / 2
    w = np.exp(-(t ** 2) / (2 * sigma_tr ** 2))
    w = w / np.sum(w)
    return w

def apply_gaussian_taper(win, sigma_tr):
    """
    Multiply each TR in a window by Gaussian weights.
    win: (L, R)
    sigma_tr: sigma in TRs
    """
    L = win.shape[0]
    w = gaussian_weights(L, sigma_tr)
    return win * w[:, None]


# Connectivity
def compute_connectivity(timeseries, output_dir, w, step, sigma_tr, float_fmt=FLOAT_FMT):
    fname = os.path.split(timeseries)[1]
    display(f"[Gaussian W={w}, step={step}, sigma={sigma_tr:.3f}] Processing: {fname}")

    data = pd.read_table(timeseries)
    tseries = data.values
    regions = data.columns

    # Trim non-task samples
    tseries = _drop_nontask_samps(tseries)
    n_vols_trimmed = tseries.shape[0]

    # Sliding windows
    win_list, starts, ends, mids = sliding_windows(tseries, w=w, step=step)

    # taper first, then covariance
    win_list = [apply_gaussian_taper(wi, sigma_tr) for wi in win_list]

    conn = ConnectivityMeasure(kind='covariance')
    connectivities = conn.fit_transform(win_list)

    # Subject output folder
    subj_out = pjoin(output_dir, fname[:6])
    os.makedirs(subj_out, exist_ok=True)

    stem = _cmat_stem_from_bids(fname)
    epoch_labels = label_windows(fname, n_vols_trimmed, mids)

    out_files = []
    for i, (cmat, st, en, lab) in enumerate(
        zip(connectivities, starts, ends, epoch_labels), start=1
    ):
        out_name = f"{stem}_w{w}_step{step}_win{i:04d}_start{st+1:04d}_end{en:04d}_{lab}.tsv"
        out_path = pjoin(subj_out, out_name)
        out_df = pd.DataFrame(cmat, index=regions, columns=regions)
        out_df.to_csv(out_path, float_format=float_fmt, sep='\t')
        out_files.append(out_path)

    # window metadata
    meta = pd.DataFrame({
        "window_idx": np.arange(1, len(starts)+1),
        "start_vol_trimmed_1based": np.array(starts) + 1,
        "end_vol_trimmed_1based": np.array(ends),
        "mid_vol_trimmed_1based": np.array(mids) + 1,
        "epoch_label": epoch_labels,
        "sigma_tr": sigma_tr,
        "cmat_file": [os.path.basename(x) for x in out_files]
    })
    meta_path = pjoin(subj_out, f"{stem}_w{w}_step{step}_Gaussian_window_metadata.tsv")
    meta.to_csv(meta_path, sep="\t", index=False)
    display(f"[Gaussian W={w}]   wrote metadata: {meta_path}")

def connectivity_analysis(input_data, out_dir, w, step, sigma_tr, njobs_subjects=45):
    os.makedirs(out_dir, exist_ok=True)

    timeseries = get_files(input_data + '/*.tsv')
    timeseries = [i for i in timeseries if 'rest' not in i]

    if not timeseries:
        raise FileNotFoundError(f"No .tsv files found in {input_data}")

    display(f"[Gaussian W={w}] Found {len(timeseries)} time series files")
    Parallel(n_jobs=njobs_subjects)(
        delayed(compute_connectivity)(ts, out_dir, w, step, sigma_tr) for ts in timeseries
    )


# Riemannian re-centring
def _to_tangent(s, mean):
    p = sqrtm(mean)
    p_inv = invsqrtm(mean)
    return p @ logm(p_inv @ s @ p_inv) @ p

def _gl_transport(t, sub_mean, grand_mean):
    g = sqrtm(grand_mean) @ invsqrtm(sub_mean)
    return g @ t @ g.T

def _from_tangent(t, grand_mean):
    p = sqrtm(grand_mean)
    p_inv = invsqrtm(grand_mean)
    return p @ expm(p_inv @ t @ p_inv) @ p

def center_cmat(c, sub_mean, grand_mean):
    t = _to_tangent(c, sub_mean)
    tc = _gl_transport(t, sub_mean, grand_mean)
    return _from_tangent(tc, grand_mean)

def center_matrices(dataset_dir, w, float_fmt=FLOAT_FMT):
    cmats = get_files([dataset_dir, '*/*.tsv'])
    cmats = [c for c in cmats
             if not c.endswith('window_metadata.tsv')
             and not c.endswith('Gaussian_window_metadata.tsv')]
    if not cmats:
        raise FileNotFoundError(f"[Gaussian W={w}] No connectivity matrices found under {dataset_dir}")

    out_dir = dataset_dir + '-centered'
    os.makedirs(out_dir, exist_ok=True)

    all_cmats = np.array([pd.read_table(i, index_col=0).values for i in cmats])
    roi_labels = pd.read_table(cmats[0], index_col=0).columns

    display(f"[Gaussian W={w}] Computing grand mean (all subjects, all windows)")
    grand_mean = mean_riemann(all_cmats)

    pd.DataFrame(grand_mean, index=roi_labels, columns=roi_labels).to_csv(
        pjoin(out_dir, 'grand_mean.tsv'), sep='\t', float_format=float_fmt
    )
    display(f"[Gaussian W={w}]   wrote: {pjoin(out_dir, 'grand_mean.tsv')}")

    subs = np.unique([os.path.basename(x)[:6] for x in cmats])
    for s in subs:
        display(f"[Gaussian W={w}] Centering subject: {s}")
        sub_files = [i for i in cmats if os.path.basename(i).startswith(s)]
        sub_cmats = np.array([pd.read_table(i, index_col=0).values for i in sub_files])

        sub_mean = mean_riemann(sub_cmats)
        centered_cmats = np.array([center_cmat(c, sub_mean, grand_mean) for c in sub_cmats])

        for i, fname in enumerate(sub_files):
            df = pd.DataFrame(centered_cmats[i], index=roi_labels, columns=roi_labels)
            out_name = fname.replace(dataset_dir, out_dir)
            os.makedirs(os.path.split(out_name)[0], exist_ok=True)
            df.to_csv(out_name, sep='\t', float_format=float_fmt)


def run_one_gaussian96(data_path, out_dir, njobs_subjects=45):
    w = 96
    step = 48

    # Allen et al. (2014) used L = 16, sigma = 3, i.e. sigma = L / 5.33
    sigma_tr = w / 5.33

    display(f"\nGaussian windows: w={w}, step={step}, sigma={sigma_tr:.3f}")
    connectivity_analysis(data_path, out_dir, w, step, sigma_tr, njobs_subjects=njobs_subjects)
    center_matrices(out_dir, w)
    display(f"Finished w={w}\n")


def main():
    data_path = "/Users/maryam/Desktop/adaptation-manifolds/adaptman/32subjects/washout project/464_32data_day2"

    out_dir = "/Users/maryam/Desktop/adaptation-manifolds/adaptman/32subjects/washout project/sliding window analysis/Gaussian_96/connectivity/Day2"

    njobs_subjects = 45
    run_one_gaussian96(data_path, out_dir, njobs_subjects=njobs_subjects)

    display("Day 2 done.")


if __name__ == "__main__":
    main()
