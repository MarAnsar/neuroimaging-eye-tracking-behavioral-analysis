#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sliding-window functional connectivity for the Day 1 sessions.

For every task time series (rest runs are skipped):
  1. drop the first 4 and last 8 volumes (non-task samples),
  2. split it into epochs: in rotation runs baseline (first 240 volumes),
     early learning (next 240), late learning (last 240) and the middle part
     in between; a washout run is one epoch,
  3. within each epoch separately, cut windows of 96 TRs with a step of 48 TRs
     (50% overlap), so no window crosses an epoch boundary (a 240-volume
     epoch gives 4 windows; volumes left over at the end of an epoch that do
     not fill a whole window are not used),
  4. taper each window with a Gaussian (sigma = W / 5.33, the same ratio as
     Allen et al., 2014: L = 16, sigma = 3) and compute its covariance matrix.

All windows are then re-centred with a Riemannian approach: each subject's
matrices are moved from the subject mean to the grand mean (parallel transport
in the tangent space), which removes stable between-subject differences.

Outputs: one .tsv per window plus a per-run metadata table, and a
"<out_dir>-centered" folder with the re-centred matrices and the grand mean.
Input and output folders are set in config.py.
"""

import os
import sys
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
        if isinstance(pattern, (list, tuple)):
            pattern = os.path.join(*pattern)
        return sorted(glob.glob(pattern))
    def display(*args, **kwargs):
        print(*args, **kwargs)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import config  # noqa: E402

pjoin = os.path.join

FLOAT_FMT = "%1.8f"
EPOCH_L = 240  # length (in volumes) of the baseline, early and late epochs


# Helpers
def _drop_nontask_samps(x):
    """Drop the first 4 and last 8 volumes."""
    return x[4:-8, :]

def epoch_segments(fname, n_vols):
    """
    Epochs of a run, as (label, start, end) in volumes of the trimmed series
    (0-based, end exclusive).

    Rotation runs: baseline = first EPOCH_L volumes, early = next EPOCH_L,
    late = last EPOCH_L, middle = everything between early and late.
    Washout runs are a single epoch.
    """
    if "rotation" in fname:
        late_start = max(2 * EPOCH_L, n_vols - EPOCH_L)
        return [("baseline", 0, EPOCH_L),
                ("early", EPOCH_L, 2 * EPOCH_L),
                ("middle", 2 * EPOCH_L, late_start),
                ("late", late_start, n_vols)]
    if "washout" in fname:
        return [("washout", 0, n_vols)]
    return [("unknown", 0, n_vols)]

def epoch_windows(tseries, fname, w, step):
    """
    Sliding windows computed separately within each epoch, so that no window
    crosses an epoch boundary. Windows that would run past the end of their
    epoch are not used (e.g. a 240-volume epoch with w = 96 and step = 48
    gives 4 windows).

    Returns win_list, starts, ends, mids (volume indices of the trimmed
    series, 0-based), the epoch label of each window and its index within
    the epoch (1-based).
    """
    win_list, starts, ends, mids, labels, epoch_idx = [], [], [], [], [], []
    for label, seg_start, seg_end in epoch_segments(fname, tseries.shape[0]):
        seg_starts = list(range(seg_start, seg_end - w + 1, step))
        if not seg_starts and seg_end > seg_start:
            display(f"  {fname}: {label} epoch has {seg_end - seg_start} volumes, "
                    f"shorter than one window ({w}); no windows")
        for k, st in enumerate(seg_starts, start=1):
            en = st + w
            win_list.append(tseries[st:en, :])
            starts.append(st)
            ends.append(en)
            mids.append((st + en - 1) / 2)
            labels.append(label)
            epoch_idx.append(k)
    if not win_list:
        raise ValueError(f"No complete window fits in any epoch of {fname}")
    return win_list, starts, ends, mids, labels, epoch_idx


# Gaussian-tapered windows
def gaussian_weights(L, sigma_tr):
    """Gaussian weights centred in a window of L TRs, normalised to sum to 1."""
    t = np.arange(L) - (L - 1) / 2
    w = np.exp(-(t ** 2) / (2 * sigma_tr ** 2))
    w = w / np.sum(w)
    return w

def apply_gaussian_taper(win, sigma_tr):
    """Weight each TR of a (L x regions) window by a Gaussian."""
    L = win.shape[0]
    w = gaussian_weights(L, sigma_tr)
    return win * w[:, None]


# Connectivity
def compute_connectivity(timeseries, output_dir, w, step, sigma_tr, float_fmt=FLOAT_FMT):
    fname = os.path.split(timeseries)[1]
    display(f"[Gaussian w={w}, step={step}, sigma={sigma_tr:.3f}] Processing: {fname}")

    data = pd.read_table(timeseries)
    tseries = data.values
    regions = data.columns

    # Trim non-task samples
    tseries = _drop_nontask_samps(tseries)

    # sliding windows within each epoch
    win_list, starts, ends, mids, epoch_labels, epoch_win_idx = epoch_windows(
        tseries, fname, w=w, step=step)

    # taper first, then covariance
    win_list = [apply_gaussian_taper(wi, sigma_tr) for wi in win_list]

    conn = ConnectivityMeasure(kind="covariance")
    connectivities = conn.fit_transform(win_list)  # (n_windows, R, R)

    # Subject output folder
    subj_out = pjoin(output_dir, fname[:6])
    os.makedirs(subj_out, exist_ok=True)

    stem = fname.split("_464data")[0]


    # one file per window
    out_files = []
    for i, (cmat, st, en, lab) in enumerate(
        zip(connectivities, starts, ends, epoch_labels), start=1
    ):
        out_name = (
            f"{stem}_w{w}_step{step}_win{i:04d}_start{st+1:04d}_end{en:04d}_{lab}.tsv"
        )
        out_path = pjoin(subj_out, out_name)
        out_df = pd.DataFrame(cmat, index=regions, columns=regions)
        out_df.to_csv(out_path, float_format=float_fmt, sep="\t")
        out_files.append(out_path)

    # window metadata
    meta = pd.DataFrame({
        "window_idx": np.arange(1, len(starts) + 1),
        "start_vol_trimmed_1based": np.array(starts) + 1,
        "end_vol_trimmed_1based": np.array(ends),
        "mid_vol_trimmed_1based": np.array(mids) + 1,
        "epoch_label": epoch_labels,
        "window_idx_in_epoch": epoch_win_idx,
        "sigma_tr": sigma_tr,
        "cmat_file": [os.path.basename(x) for x in out_files],
    })

    meta_path = pjoin(subj_out, f"{stem}_w{w}_step{step}_Gaussian_window_metadata.tsv")
    meta.to_csv(meta_path, sep="\t", index=False)
    display(f"  wrote metadata: {meta_path}")

def connectivity_analysis(input_data, out_dir, w, step, sigma_tr, njobs=45):
    os.makedirs(out_dir, exist_ok=True)

    timeseries = get_files(input_data + "/*.tsv")
    timeseries = [i for i in timeseries if "rest" not in i]

    if not timeseries:
        raise FileNotFoundError(f"No .tsv files found in {input_data}")

    display(f"[Gaussian w={w}, step={step}] Found {len(timeseries)} time series files")

    Parallel(njobs)(
        delayed(compute_connectivity)(ts, out_dir, w, step, sigma_tr)
        for ts in timeseries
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

def center_matrices(dataset_dir, float_fmt=FLOAT_FMT):
    cmats = get_files([dataset_dir, "*/*.tsv"])
    cmats = [c for c in cmats if not c.endswith("window_metadata.tsv")
             and not c.endswith("Gaussian_window_metadata.tsv")]
    if not cmats:
        raise FileNotFoundError(f"No connectivity matrices found under {dataset_dir}")

    out_dir = dataset_dir + "-centered"
    os.makedirs(out_dir, exist_ok=True)

    all_cmats = np.array([pd.read_table(i, index_col=0).values for i in cmats])
    roi_labels = pd.read_table(cmats[0], index_col=0).columns

    display(f"Computing grand mean for {dataset_dir}")
    grand_mean = mean_riemann(all_cmats)

    pd.DataFrame(grand_mean, index=roi_labels, columns=roi_labels).to_csv(
        pjoin(out_dir, "grand_mean.tsv"), sep="\t", float_format=float_fmt
    )
    display(f"  wrote: {pjoin(out_dir, 'grand_mean.tsv')}")

    subs = np.unique([os.path.basename(x)[:6] for x in cmats])
    for s in subs:
        display(f"Centering subject: {s}")
        sub_files = [i for i in cmats if os.path.basename(i).startswith(s)]
        sub_cmats = np.array([pd.read_table(i, index_col=0).values for i in sub_files])

        sub_mean = mean_riemann(sub_cmats)
        centered_cmats = np.array(
            [center_cmat(c, sub_mean, grand_mean) for c in sub_cmats]
        )

        for i, fname in enumerate(sub_files):
            df = pd.DataFrame(centered_cmats[i], index=roi_labels, columns=roi_labels)
            out_name = fname.replace(dataset_dir, out_dir)
            os.makedirs(os.path.split(out_name)[0], exist_ok=True)
            df.to_csv(out_name, sep="\t", float_format=float_fmt)


def run_config(data_path, w, step, sigma_tr, out_dir, inner_jobs):
    display(f"\nGaussian windows: w={w}, step={step}, sigma={sigma_tr:.3f}")
    display(f"Output: {out_dir}")

    connectivity_analysis(data_path, out_dir, w, step, sigma_tr, njobs=inner_jobs)
    center_matrices(out_dir)

    display(f"Finished w={w}, step={step}\n")


def main():
    data_path = config.TIMESERIES_DAY1_DIR

    w = 96
    step = 48

    # Allen et al. (2014) used L = 16, sigma = 3, i.e. sigma = L / 5.33
    sigma_tr = w / 5.33

    out_dir = os.path.join(config.CONNECTIVITY_DIR, "Day1")

    inner_jobs = 45

    run_config(data_path, w, step, sigma_tr, out_dir, inner_jobs)

    display("Day 1 done.")


if __name__ == "__main__":
    main()
