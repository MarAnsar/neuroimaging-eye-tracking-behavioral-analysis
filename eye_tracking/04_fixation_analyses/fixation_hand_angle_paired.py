"""
Hand angle on trials with vs without the selected fixation, per participant
(aimers, n = 11), for adaptation and de-adaptation on each day. Lines join
each participant's two values; black bars show the mean +/- s.e.m.; P values
are from paired t-tests. Each pair of panels (Day 1 / Day 2) shares its y
range, so the size of the effect can be compared across days.

The per-participant values and tests come from
lib/fixation_validation/generate.py.

Output (next to this script): ValFix_A_paired_nature.{png,svg,pdf}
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
    'v', os.path.join(os.path.dirname(HERE), 'lib', 'fixation_validation', 'generate.py'))
V = importlib.util.module_from_spec(_s)
_s.loader.exec_module(V)

rcParams.update({'font.family': 'sans-serif',
                 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                 'font.size': 7, 'axes.linewidth': 0.75,
                 'xtick.major.width': 0.75, 'ytick.major.width': 0.75,
                 'ytick.major.size': 2.5,
                 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42})

MM = V.MM
# y range per pair of panels; both span 32 deg so the scale is the same in every panel
SPAN = 32
RANGE = {'Adaptation': ((-52, -52 + SPAN), [-50, -40, -30, -20]),
         'De-adaptation': ((-28, -28 + SPAN), [-20, -10, 0])}


def main():
    C = V.cells(V.load())
    fig, axes = plt.subplots(1, 4, figsize=(183 * MM, 64 * MM))
    fig.subplots_adjust(left=0.058, right=0.992, top=0.80, bottom=0.165, wspace=0.40)

    for k, (ax, c) in enumerate(zip(axes, C)):
        lo_, hi_ = c['without'], c['with_']
        for a, b in zip(lo_, hi_):
            ax.plot([0, 1], [a, b], color='0.80', lw=0.55, zorder=2)
        ax.scatter(np.zeros(len(lo_)), lo_, s=13, facecolor='white',
                   edgecolor=c['colour'], lw=0.75, zorder=3)
        ax.scatter(np.ones(len(hi_)), hi_, s=13, color=c['colour'], lw=0, zorder=3)
        for x, v in ((0, lo_), (1, hi_)):
            ax.plot([x - 0.21, x + 0.21], [v.mean()] * 2, color='black', lw=1.3, zorder=5)
            ax.errorbar(x, v.mean(), yerr=stats.sem(v), color='black', lw=0,
                        elinewidth=0.9, capsize=0, zorder=5)

        ylim, yticks = RANGE[c['label']]
        ax.set_ylim(*ylim); ax.set_yticks(yticks)
        ax.set_xlim(-0.52, 1.52); ax.set_xticks([0, 1])
        ax.set_xticklabels(['fixation\nabsent', 'fixation\npresent'], fontsize=6.8)
        ps = '$P$ < 0.001' if c['p_pair'] < 1e-3 else f"$P$ = {c['p_pair']:.3f}"
        ax.text(0.5, 0.985, ps, transform=ax.transAxes, ha='center', va='top', fontsize=7)
        ax.text(0.5, 1.085, f"{c['label']}\nDay {c['day']}", transform=ax.transAxes,
                ha='center', va='bottom', fontsize=7, color=c['colour'], linespacing=1.3)
        ax.text(-0.30, 1.235, 'abcd'[k], transform=ax.transAxes, fontsize=8.5,
                fontweight='bold', va='top')

        for sp in ('top', 'right', 'bottom'):
            ax.spines[sp].set_visible(False)
        ax.spines['left'].set_position(('outward', 3))
        ax.spines['left'].set_bounds(*ylim)
        ax.tick_params(axis='y', labelsize=7)
        ax.tick_params(axis='x', length=0, pad=3)
        if k in (0, 2):
            ax.set_ylabel('Hand angle (°)', fontsize=7.5, labelpad=2)

    for ext, kw in (('pdf', {}), ('svg', {}), ('png', {'dpi': 600})):
        fig.savefig(os.path.join(HERE, f'ValFix_A_paired_nature.{ext}'), **kw)
    plt.close(fig)
    print('Saved ValFix_A_paired_nature.{png,svg,pdf}  (183 x 64 mm)')
    for c in C:
        print(f"  {c['label']:14s} Day {c['day']}  absent {c['without'].mean():7.2f}  "
              f"present {c['with_'].mean():7.2f}  P = {c['p_pair']:.4f}")


if __name__ == '__main__':
    main()
