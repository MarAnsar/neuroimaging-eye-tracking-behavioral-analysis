"""
Figure 1e-f: one example aimer and one example non-aimer (Day 1).

Data: exp_1_2_gmm_fixations_final.csv. Subgroup_id gives the gaze-based
classification: 1 = aimer, 3 = non-aimer, 2 = ambiguous (not used).

  e  example aimer
  f  example non-aimer
(the two participants are set in data/participant_groups.json)

Each row shows cursor error, hand angle and gaze angle across trials, and the
distribution of gaze angles (kernel density) per block.

Processing:
  - fixations without a GMM label (Weight is NaN; mostly blinks and other
    artefacts) are dropped
  - the gaze panel shows every valid fixation made during the 2 s target
    preview of each trial, not a per-trial average
  - error and hand angle are plotted once per trial
  - block dividers sit halfway between the last trial of one block and the
    first trial of the next

Outputs (next to this script): Fig1_EF.{png,svg,pdf}
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import ConnectionPatch
from scipy.stats import gaussian_kde
import json
import os

rcParams['font.family'] = 'DejaVu Sans'
rcParams['svg.fonttype'] = 'none'
rcParams['pdf.fonttype'] = 42

# Config
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(os.path.dirname(HERE), 'exp_1_2_gmm_fixations_final.csv')
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data",
                       "participant_groups.json")) as _fh:
    PARTICIPANT_GROUPS = json.load(_fh)  # kept private, not part of the repository
SUBJECT_E = PARTICIPANT_GROUPS['example_aimer']
SUBJECT_F = PARTICIPANT_GROUPS['example_nonaimer']
DAY = 1

# Block colours. The washout green is lighter than the other two so the three
# stay distinguishable for colour-blind readers.
COLORS = {'Baseline': '#023241', 'Learning': '#722121', 'Washout': '#6B8A77'}
BLOCK_ORDER = ['Baseline', 'Learning', 'Washout']

# Load data
df = pd.read_csv(DATA_PATH)
df = df[df.Weight.notna() | df.Fixation_angle.isna()]  # drop fixations without a GMM label


def get_subject(subject_id, day=DAY):
    return df[(df.Subject_id == subject_id) & (df.Day == day)]


def block_boundaries(sub):
    b1 = (sub[sub.Block == 'Baseline'].Trial_id.max() + sub[sub.Block == 'Learning'].Trial_id.min()) / 2
    b2 = (sub[sub.Block == 'Learning'].Trial_id.max() + sub[sub.Block == 'Washout'].Trial_id.min()) / 2
    return b1, b2


def detach_spines(ax, xbounds, ybounds, offset=6):
    """Move the left/bottom spines outward and trim them to the tick range."""
    ax.spines['left'].set_position(('outward', offset))
    ax.spines['bottom'].set_position(('outward', offset))
    ax.spines['left'].set_bounds(*ybounds)
    ax.spines['bottom'].set_bounds(*xbounds)


def draw_panel_row(fig, gridspec_row, sub, letter, show_titles, show_xlabel, show_yticklabels=True,
                    show_xticklabels=True):
    b1, b2 = block_boundaries(sub)
    trials = sub.drop_duplicates('Trial_id')
    xmax = sub.Trial_id.max()
    gaze_rows = sub.dropna(subset=['Fixation_angle'])  # every fixation, not trial means

    specs = [
        ('Error', 'Trial-to-trial error', 'Error (degrees)'),
        ('Hand_angle', 'Hand angle', 'Hand angle (degrees)'),
    ]
    axes = []
    for j, (col, title, ylab) in enumerate(specs):
        ax = fig.add_subplot(gridspec_row[j])
        axes.append(ax)
        for block in BLOCK_ORDER:
            t = trials[trials.Block == block]
            ax.scatter(t.Trial_id, t[col], s=10, c=COLORS[block],
                       edgecolors='none', alpha=0.95, zorder=3)
        ax.axhline(0, color='0.6', lw=0.8, linestyle='--', dashes=(4, 3))
        ax.axvline(b1, color='0.15', lw=0.9, linestyle='--', dashes=(4, 3))
        ax.axvline(b2, color='0.15', lw=0.9, linestyle='--', dashes=(4, 3))
        ax.set_ylim(-70, 70)
        ax.set_yticks([-60, -40, -20, 0, 20, 40, 60])
        ax.set_xlim(-8, xmax + 8)
        ax.set_xticks([1, 100, 200, 300, 400])
        ax.set_ylabel(ylab, fontsize=10)
        if show_titles:
            ax.set_title(title, fontsize=11, pad=6)
        if show_xlabel:
            ax.set_xlabel('Trial number', fontsize=10)
        ax.tick_params(labelsize=8.5)
        if not show_yticklabels:
            ax.set_yticklabels([])  # same y-scale as the row above -- avoid redundant labels
        if not show_xticklabels:
            ax.set_xticklabels([])  # shared with the row below
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        detach_spines(ax, (1, 400), (-60, 60))

    # gaze angle: every fixation
    ax = fig.add_subplot(gridspec_row[2])
    axes.append(ax)
    for block in BLOCK_ORDER:
        t = gaze_rows[gaze_rows.Block == block]
        ax.scatter(t.Trial_id, t.Fixation_angle, s=8, c=COLORS[block],
                   edgecolors='none', alpha=0.85, zorder=3)
    ax.axhline(0, color='0.6', lw=0.8, linestyle='--', dashes=(4, 3))
    ax.axvline(b1, color='0.15', lw=0.9, linestyle='--', dashes=(4, 3))
    ax.axvline(b2, color='0.15', lw=0.9, linestyle='--', dashes=(4, 3))
    ax.set_ylim(-70, 70)
    ax.set_yticks([-60, -40, -20, 0, 20, 40, 60])
    ax.set_xlim(-8, xmax + 8)
    ax.set_xticks([1, 100, 200, 300, 400])
    ax.set_ylabel('Gaze angle (degrees)', fontsize=10)
    if show_titles:
        ax.set_title('Gaze angle (target preview)', fontsize=11, pad=6)
    if show_xlabel:
        ax.set_xlabel('Trial number', fontsize=10)
    ax.tick_params(labelsize=8.5)
    if not show_yticklabels:
        ax.set_yticklabels([])
    if not show_xticklabels:
        ax.set_xticklabels([])
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    detach_spines(ax, (1, 400), (-60, 60))

    # gaze angle distribution (KDE)
    axd = fig.add_subplot(gridspec_row[3])
    axes.append(axd)
    yy = np.linspace(-70, 70, 400)
    for block in BLOCK_ORDER:
        v = gaze_rows[gaze_rows.Block == block].Fixation_angle.dropna().values
        if len(v) > 5:
            density = gaussian_kde(v)(yy)
            axd.fill_betweenx(yy, 0, density, color=COLORS[block], alpha=0.5, lw=0, zorder=3)
            axd.plot(density, yy, color=COLORS[block], lw=1.0, zorder=4)
    axd.set_ylim(-70, 70)
    axd.set_yticks([-60, -40, -20, 0, 20, 40, 60])
    axd.tick_params(labelsize=8.5)
    if not show_yticklabels:
        axd.set_yticklabels([])
    axd.set_xlim(0, 0.16)
    axd.set_xticks([0, 0.1])
    axd.set_xticklabels(['0', '0.1'] if show_xticklabels else [])
    if show_titles:
        axd.set_title('Gaze angle\ndistribution', fontsize=11, pad=6)
    if show_xlabel:
        axd.set_xlabel('Density', fontsize=10)
    for spine in ['top', 'right']:
        axd.spines[spine].set_visible(False)
    detach_spines(axd, (0, 0.1), (-60, 60))

    axes[0].text(-0.33, 1.04, letter, transform=axes[0].transAxes,
                 fontsize=20, fontweight='bold', va='top')
    return axes, (b1, b2)


def main():
    fig = plt.figure(figsize=(11.5, 5.4))
    outer = fig.add_gridspec(2, 1, hspace=0.08)
    row_e = GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.4, width_ratios=[1, 1, 1, 0.52])
    row_f = GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.4, width_ratios=[1, 1, 1, 0.52])

    # rows e and f share their x axes, so tick labels only on the bottom row
    axes_e, (b1_e, b2_e) = draw_panel_row(fig, row_e, get_subject(SUBJECT_E), 'E', show_titles=True,
                                           show_xlabel=False, show_xticklabels=False)
    axes_f, (b1_f, b2_f) = draw_panel_row(fig, row_f, get_subject(SUBJECT_F), 'F', show_titles=False,
                                           show_xlabel=True)

    # block boundaries are at the same trials for both participants, so the
    # dividers are joined across the gap between the two rows
    assert abs(b1_e - b1_f) < 1e-6 and abs(b2_e - b2_f) < 1e-6
    for j in range(3):  # trial-number columns only
        for b in (b1_e, b2_e):
            con = ConnectionPatch(xyA=(b, -70), coordsA=axes_e[j].transData,
                                   xyB=(b, 70), coordsB=axes_f[j].transData,
                                   color='0.15', lw=0.9, linestyle=(0, (4, 3)), zorder=1)
            fig.add_artist(con)

    fig.subplots_adjust(left=0.105, right=0.99, top=0.9, bottom=0.1)

    out_png = os.path.join(HERE, 'Fig1_EF.png')
    out_svg = os.path.join(HERE, 'Fig1_EF.svg')
    out_pdf = os.path.join(HERE, 'Fig1_EF.pdf')
    fig.savefig(out_png, dpi=600)
    fig.savefig(out_svg)
    fig.savefig(out_pdf)
    print(f'Saved: {out_png}')
    print(f'Saved: {out_svg}')
    print(f'Saved: {out_pdf}')


if __name__ == '__main__':
    main()
