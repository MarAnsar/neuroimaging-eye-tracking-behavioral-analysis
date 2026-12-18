"""
Density of off-target fixation angles in baseline, adaptation and
de-adaptation, scaled so the area under each curve equals the proportion of
trials that contain an off-target fixation.

For each participant and block, the density of their selected fixation
angles (one per trial: whichever side-locked fixation lies further from the
target) is multiplied by their own prevalence (trials with a selected
fixation / trials in the block); the curves are then averaged across
participants. Participants without any selected fixation contribute zero.

A fixed 5 deg Gaussian kernel is used instead of Scott's rule, so that blocks
with very different numbers of fixations are smoothed by the same amount.

Data loading comes from lib/blocks/generate.py.

Outputs (next to this script): Blocks_panelB_prevalence.{png,svg,pdf},
Blocks_panelB_prevalence_values.csv
"""

import importlib.util
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location(
    'g', os.path.join(os.path.dirname(HERE), 'lib', 'blocks', 'generate.py'))
G = importlib.util.module_from_spec(_s)
_s.loader.exec_module(G)

rcParams.update({'font.family': 'sans-serif',
                 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                 'font.size': 7, 'axes.linewidth': 0.75,
                 'xtick.major.width': 0.75, 'ytick.major.width': 0.75,
                 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42})

MM, BLOCKS, FS = G.MM, G.BLOCKS, 7.0
BW = 5.0  # fixed kernel width, degrees
GRID = np.linspace(-70, 70, 561)


def kde_fixed(v, grid, bw=BW):
    """Gaussian KDE with a fixed bandwidth (integrates to 1; zeros if v is empty)."""
    v = np.asarray(v, float)
    if v.size == 0:
        return np.zeros_like(grid)
    z = (grid[:, None] - v[None, :]) / bw
    return np.exp(-0.5 * z ** 2).sum(1) / (v.size * bw * np.sqrt(2 * np.pi))


def main():
    tr = G.load()
    rows, curves = [], {}
    for key, lab, c in BLOCKS:
        g = tr[tr.Block == key]
        per = []
        for s, d in g.groupby('Subject_id'):
            v = d.Sel.dropna().values
            p = len(v) / len(d)  # this participant's prevalence
            per.append(kde_fixed(v, GRID) * p)  # area under the curve = p
        per = np.vstack(per)
        curves[lab] = (per.mean(0), per.std(0, ddof=1) / np.sqrt(len(per)), c, len(per))
        area = np.trapz(per.mean(0), GRID)
        rows.append(dict(block=lab, n_participants=len(per),
                         prevalence_pooled=round(100 * g.Sel.notna().mean(), 1),
                         prevalence_mean_of_participants=round(100 * per.sum(1).mean()
                                                               * (GRID[1] - GRID[0]), 1),
                         area_under_curve=round(area, 3),
                         peak_height=round(per.mean(0).max(), 5)))

    fig, ax = plt.subplots(figsize=(68 * MM, 58 * MM))
    fig.subplots_adjust(left=0.235, right=0.985, top=0.855, bottom=0.205)

    for xv, lab in ((0, 'target'), (-45, '−45°'), (45, '+45°')):
        ax.axvline(xv, color='0.72', lw=0.6, ls=(0, (3, 2)), zorder=0)
        ax.annotate(lab, xy=(xv, 1.0), xycoords=('data', 'axes fraction'),
                    xytext=(0, 2), textcoords='offset points', ha='center', va='bottom',
                    fontsize=FS)
    for lab, (m, se, c, n) in curves.items():
        ax.fill_between(GRID, 0, m, color=c, alpha=0.25, lw=0, zorder=2)
        ax.plot(GRID, m, color=c, lw=1.2, zorder=3, label=f'{lab}')

    ax.set_xlim(-70, 70); ax.set_xticks([-60, -30, 0, 30, 60])
    ax.set_ylim(0, None)
    ax.set_xlabel('Angle of the off-target fixation (°)', fontsize=FS)
    ax.set_ylabel('Proportion of trials per degree', fontsize=FS, labelpad=2)
    for xv, lab, ha_ in ((-68, 'aim side', 'left'), (68, 'mirror side', 'right')):
        ax.text(xv, ax.get_ylim()[1] * 0.97, lab, fontsize=FS, style='italic', ha=ha_,
                va='top')
    ax.legend(frameon=False, fontsize=6.5, loc='upper left',
          bbox_to_anchor=(0.005, 0.95), labelspacing=0.25, handlelength=1.2,
          handletextpad=0.5)
    ax.tick_params(labelsize=FS)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_position(('outward', 3))
    ax.spines['bottom'].set_bounds(-60, 60)

    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(os.path.join(HERE, f'Blocks_panelB_prevalence.{ext}'),
                    dpi=600 if ext == 'png' else None)
    plt.close(fig)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(HERE, 'Blocks_panelB_prevalence_values.csv'), index=False)
    print('Saved Blocks_panelB_prevalence.{png,svg,pdf}  (68 x 58 mm)\n')
    print(tab.to_string(index=False))


if __name__ == '__main__':
    main()
