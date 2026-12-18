"""
Counter-aiming fixations during de-adaptation (washout bins 47-61), aimers
only, no-report trials, Experiment 2 data (exp_1_2_gmm_fixations_final.csv).

  b  how often: percentage of trials with an opposite-side (counter-aim)
     fixation, per bin
  c  how far: mean angle of that fixation, per bin

Mean +/- s.e.m. across participants, Day 1 and Day 2. Sized (64 x 62 mm) to
sit as two small panels inside a larger figure.

Output (next to this script): Fig3_optI_inset.{png,svg,pdf}
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams.update({'font.family': 'sans-serif',
                 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                 'font.size': 6, 'axes.linewidth': 0.6,
                 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                 'xtick.major.size': 1.8, 'ytick.major.size': 1.8,
                 'svg.fonttype': 'none', 'pdf.fonttype': 42})

HERE = os.path.dirname(os.path.abspath(__file__))
_d = HERE
DATA = None
for _ in range(7):
    _d = os.path.dirname(_d)
    c = os.path.join(_d, 'exp_1_2_gmm_fixations_final.csv')
    if os.path.exists(c):
        DATA = c
        break

# two shades of the de-adaptation green: Day 1 darker, Day 2 lighter
C1, C2 = '#3E6A4A', '#8FAE97'
MM = 1 / 25.4
WO0, WO1 = 47, 61


def main():
    d = pd.read_csv(DATA)
    tr = d[(d.Report_trial == 0) & (d.Subgroup_id == 1)] \
        .drop_duplicates(['Subject_id', 'Day', 'Trial_id']).copy()
    w = tr[tr.Bin.between(WO0, WO1)].copy()
    w['opp'] = w.Fixation_angle_opposite.notna()

    prev = w.groupby(['Day', 'Bin', 'Subject_id']).opp.mean() * 100
    mag = w.groupby(['Day', 'Bin', 'Subject_id']).Fixation_angle_opposite.mean()

    fig, axes = plt.subplots(2, 1, figsize=(64 * MM, 62 * MM), sharex=True)
    fig.subplots_adjust(left=0.265, right=0.975, top=0.975, bottom=0.125, hspace=0.08)

    specs = ((axes[0], prev, 'How OFTEN\ntrials with a counter-aim (%)',
              (0, 104), [0, 20, 40, 60, 80, 100]),
             (axes[1], mag, 'How FAR\nits angle (\u00b0)', (0, 32), [0, 10, 20, 30]))
    for ax, S, ylab, ylim, yticks in specs:
        for day, mk, lab in ((1, 'o', 'Day 1'), (2, 's', 'Day 2')):
            g = S.xs(day, level='Day').groupby('Bin').agg(['mean', 'sem'])
            ax.errorbar(g.index, g['mean'], yerr=g['sem'], color=C1 if day == 1 else C2,
                        lw=1.0, marker=mk, ms=2.6,
                        mfc=C1 if day == 1 else 'white', mec=C1 if day == 1 else C2,
                        mew=0.7, elinewidth=0.6, capsize=0, label=lab)
        ax.set_ylim(*ylim); ax.set_yticks(yticks)
        ax.set_ylabel(ylab, fontsize=6.2)
        ax.tick_params(labelsize=5.8, pad=1.5)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        # offset axes
        ax.spines['left'].set_position(('outward', 3))
        ax.spines['bottom'].set_position(('outward', 3))
        ax.spines['left'].set_bounds(min(yticks), max(yticks))

    # shared x axis: only the lower panel shows it
    axes[0].spines['bottom'].set_visible(False)
    axes[0].tick_params(bottom=False)

    axes[0].legend(frameon=False, fontsize=5.8, loc='lower left',
                   bbox_to_anchor=(-0.01, -0.03), ncol=2, handlelength=1.1,
                   columnspacing=0.9, handletextpad=0.4)
    axes[1].set_xlim(WO0 - 0.6, WO1 + 0.6)
    axes[1].set_xticks([48, 52, 56, 60])
    axes[1].spines['bottom'].set_bounds(48, 60)
    axes[1].set_xlabel('Bin (of 8 trials), de-adaptation', fontsize=6.2, labelpad=1.5)

    for ax, letter in zip(axes, 'bc'):
        ax.text(-0.285, 1.06, letter, transform=ax.transAxes, fontsize=8.5,
                fontweight='bold', va='top', ha='left')

    for ext in ('png', 'svg', 'pdf'):
        o = os.path.join(HERE, f'Fig3_optI_inset.{ext}')
        fig.savefig(o, dpi=600 if ext == 'png' else None)
        print('Saved:', o)
    plt.close(fig)


if __name__ == '__main__':
    main()
