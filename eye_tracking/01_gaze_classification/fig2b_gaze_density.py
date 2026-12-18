"""
Figure 2b: kernel density estimates of gaze angle for aimers and non-aimers,
per day and analysis window.

Aimers and non-aimers come from the Gaussian-mixture labels in
exp_1_2_gmm_fixations_final.csv (Subgroup_id 1 = aimer, 3 = non-aimer,
2 = classification changed between days, excluded).

Analysis windows (8-trial bins, per day): baseline 1-6, early learning 7-21,
late learning 32-46, early washout 47-54, late washout 55-61.

Outputs (next to this script): Fig2_B.{png,svg}
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import gaussian_kde
import json
import os

rcParams['font.family'] = 'DejaVu Sans'
rcParams['svg.fonttype'] = 'none'
rcParams['pdf.fonttype'] = 42

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = None  # look for the data file in the parent folders
_d = HERE
for _ in range(6):
    _d = os.path.dirname(_d)
    _c = os.path.join(_d, 'exp_1_2_gmm_fixations_final.csv')
    if os.path.exists(_c):
        DATA_PATH = _c
        break
if DATA_PATH is None:
    raise SystemExit('exp_1_2_gmm_fixations_final.csv not found above ' + HERE)

FIRST_LEARNING_BIN = 7
N_WASHOUT_BINS = 15  # length of the early-learning window and of the washout block

COLOR_AIMER = '#C1440E'  # aimers
COLOR_NONAIMER = '#1F4E79'  # non-aimers

COLS = ['Baseline', 'Early learning', 'Late learning', 'Early washout', 'Late washout']
DAYS = [1, 2]

# Analysis windows (bins):
#   baseline 1-6, early learning 7-21 (first 15 learning bins),
#   late learning 32-46 (last 15; bins 22-31 are not used),
#   early washout 47-54 (first 8 washout bins), late washout 55-61 (last 7)
LAST_LEARNING_BIN = 46
FIRST_WASHOUT_BIN = 47
LAST_WASHOUT_BIN = 61
WASHOUT_SPLIT = 55


# GMM classification (same as Subgroup_id in the data file)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data",
                       "participant_groups.json")) as _fh:
    PARTICIPANT_GROUPS = json.load(_fh)  # kept private, not part of the repository
GMM_AIMERS = PARTICIPANT_GROUPS['gmm_aimers']
GMM_NONAIMERS = PARTICIPANT_GROUPS['gmm_nonaimers']
GMM_SWITCHERS = PARTICIPANT_GROUPS['gmm_excluded']  # Subgroup_id 2, excluded


def gmm_subgroup(sid):
    """1 = aimer, 3 = non-aimer, 0 = excluded."""
    if sid in GMM_AIMERS:
        return 1
    if sid in GMM_NONAIMERS:
        return 3
    return 0


def ms_subgroup(subject_id):
    if subject_id in GMM_AIMERS:
        return 1
    if subject_id in GMM_NONAIMERS:
        return 3
    return 0  # excluded


df = pd.read_csv(DATA_PATH)
df['Subgroup_id'] = df.Subject_id.map(gmm_subgroup)
df = df[(df.Subgroup_id == 1) | (df.Subgroup_id == 3)]


def epoch_label(row_block, row_bin):
    if row_bin < FIRST_LEARNING_BIN:
        return 'Baseline'
    if FIRST_LEARNING_BIN <= row_bin < FIRST_LEARNING_BIN + N_WASHOUT_BINS:
        return 'Early learning'
    if LAST_LEARNING_BIN - N_WASHOUT_BINS < row_bin <= LAST_LEARNING_BIN:
        return 'Late learning'
    if FIRST_WASHOUT_BIN <= row_bin < WASHOUT_SPLIT:
        return 'Early washout'
    if WASHOUT_SPLIT <= row_bin <= LAST_WASHOUT_BIN:
        return 'Late washout'
    return None


df['Epoch'] = [epoch_label(b, n) for b, n in zip(df.Block, df.Bin)]
df = df.dropna(subset=['Epoch', 'Fixation_angle'])

XLIM = (-70, 70)
XTICKS = [-50, 0, 50]
YTICKS = [0.00, 0.02, 0.04, 0.06, 0.08]
YMAX = 0.095


def main():
    fig, axes = plt.subplots(2, len(COLS), figsize=(15.5, 6.2), sharex=True, sharey=True)
    xx = np.linspace(XLIM[0], XLIM[1], 500)

    for i, day in enumerate(DAYS):
        for j, epoch in enumerate(COLS):
            ax = axes[i, j]
            for subgroup, color in [(1, COLOR_AIMER), (3, COLOR_NONAIMER)]:
                v = df[(df.Day == day) & (df.Epoch == epoch) & (df.Subgroup_id == subgroup)].Fixation_angle.values
                if len(v) > 5:
                    density = gaussian_kde(v)(xx)
                    ax.fill_between(xx, density, color=color, alpha=0.5, lw=0, zorder=2)
                    ax.plot(xx, density, color=color, lw=1.0, zorder=3)
            ax.axvline(0, color='k', lw=0.7, zorder=1)
            ax.set_xlim(*XLIM)
            ax.set_xticks(XTICKS)
            ax.set_ylim(0, YMAX)
            ax.set_yticks(YTICKS)
            ax.tick_params(labelsize=10)
            for spine in ['top', 'right']:
                ax.spines[spine].set_visible(False)
            if i == 0:
                ax.set_title(epoch, fontsize=13)
            if i == 1:
                ax.set_xlabel('Fixation angle (degrees)', fontsize=11)
            if j == 0:
                ax.set_ylabel('Density', fontsize=11)
            # no set_yticklabels([]) here: with sharey=True that would also clear
            # the labels of the first column

    # Day 1 / Day 2 row labels
    axes[0, 0].annotate('Day 1', xy=(-0.5, 0.5), xycoords='axes fraction',
                         fontsize=14, ha='center', va='center', rotation=90)
    axes[1, 0].annotate('Day 2', xy=(-0.5, 0.5), xycoords='axes fraction',
                         fontsize=14, ha='center', va='center', rotation=90)


    plt.tight_layout(rect=[0.03, 0, 1, 1])
    out_png = os.path.join(HERE, 'Fig2_B.png')
    out_svg = os.path.join(HERE, 'Fig2_B.svg')
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_svg)
    print(f'Saved: {out_png}')
    print(f'Saved: {out_svg}')
    print('N aimers (Subgroup_id 1):', df[df.Subgroup_id == 1].Subject_id.nunique())
    print('N non-aimers (Subgroup_id 3):', df[df.Subgroup_id == 3].Subject_id.nunique())


if __name__ == '__main__':
    main()
