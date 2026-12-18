"""
Side preference of off-target fixations in baseline, adaptation and
de-adaptation.

For each participant and day: percentage of trials with an aim-side fixation
minus percentage with a mirror-side fixation, then averaged over the two
days (one point per participant, n = 11). Bars show the mean +/- s.e.m.;
each block is tested against zero with a two-sided one-sample t-test.

This is a difference of two trial shares, so a trial with fixations on both
sides counts in both terms and cancels out. Positive values mean more
aim-side fixations.

Data loading comes from lib/blocks/generate.py.

Output (next to this script): Blocks_panelC_sidepreference.{png,svg,pdf}
"""

import importlib.util
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location(
    'g', os.path.join(os.path.dirname(HERE), 'lib', 'blocks', 'generate.py'))
G = importlib.util.module_from_spec(_s)
_s.loader.exec_module(G)

rcParams.update({'font.family': 'sans-serif',
                 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                 'font.size': 7, 'axes.linewidth': 0.75,
                 'xtick.major.width': 0.75, 'ytick.major.width': 0.75,
                 'ytick.major.size': 2.5,
                 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42})

MM, BLOCKS, FS = G.MM, G.BLOCKS, 7.0


def main():
    tr = G.load()
    fig, ax = plt.subplots(figsize=(54 * MM, 72 * MM))
    fig.subplots_adjust(left=0.430, right=0.975, top=0.885, bottom=0.255)

    ax.axhline(0, color='0.6', lw=0.7, zorder=1)
    rng = np.random.RandomState(0)
    for xi, (key, lab, c) in enumerate(BLOCKS):
        g = tr[tr.Block == key]
        bal = (100 * (g.groupby(['Subject_id', 'Day']).aim.mean()
                      - g.groupby(['Subject_id', 'Day']).mir.mean())
               ).groupby('Subject_id').mean()
        ax.scatter(xi + rng.uniform(-0.14, 0.14, len(bal)), bal, s=14, c=c, lw=0,
                   alpha=0.85, zorder=3)
        ax.plot([xi - 0.24, xi + 0.24], [bal.mean()] * 2, color='black', lw=1.2, zorder=4)
        ax.errorbar(xi, bal.mean(), yerr=stats.sem(bal), color='black', lw=0,
                    elinewidth=0.9, zorder=4)
        p_ = stats.ttest_1samp(bal, 0).pvalue
        # middle label raised so neighbouring labels do not overlap
        ax.text(xi, (112, 134, 112)[xi],
                '$P$ < 0.001' if p_ < 1e-3 else f'$P$ = {p_:.2f}', ha='center',
                fontsize=6.3)
        print(f'{lab:14s} {bal.mean():+6.2f}%  P = {p_:.4f}  n = {len(bal)}')

    ax.set_xticks(range(3))
    ax.set_xticklabels([l for _k, l, _c in BLOCKS], fontsize=6.8, rotation=40,
                       ha='right', rotation_mode='anchor')
    ax.set_xlim(-0.52, 2.52); ax.set_ylim(-108, 150)
    ax.set_yticks([-100, -50, 0, 50, 100])
    ax.set_ylabel('aim side − mirror side (%)', fontsize=FS)
    ax.yaxis.set_label_coords(-0.47, 0.5)
    for y0, y1, y_lab, lab in ((0.60, 0.92, 0.76, 'more aim side'),
                               (0.40, 0.08, 0.24, 'more mirror side')):
        ax.annotate('', xy=(-0.300, y1), xytext=(-0.300, y0), xycoords='axes fraction',
                    arrowprops=dict(arrowstyle='-|>', lw=0.8, color='black',
                                    mutation_scale=7))
        ax.text(-0.370, y_lab, lab, transform=ax.transAxes, rotation=90, ha='center',
                va='center', fontsize=FS)
    ax.tick_params(axis='y', labelsize=FS)
    ax.tick_params(axis='x', length=0, pad=3)
    for sp in ('top', 'right', 'bottom'):
        ax.spines[sp].set_visible(False)
    ax.spines['left'].set_position(('outward', 3))
    ax.spines['left'].set_bounds(-100, 100)

    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(os.path.join(HERE, f'Blocks_panelC_sidepreference.{ext}'),
                    dpi=600 if ext == 'png' else None)
    plt.close(fig)
    print('\nSaved Blocks_panelC_sidepreference.{png,svg,pdf}  (54 x 72 mm)')


if __name__ == '__main__':
    main()
