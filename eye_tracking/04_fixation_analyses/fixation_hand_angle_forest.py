"""
Within-bin difference in hand angle between trials with and without the
selected fixation (present - absent), per participant, for adaptation and
de-adaptation on each day (aimers, n = 11).

The difference is computed within each 8-trial bin and then averaged per
participant, so both trial types come from the same point in the block.
Coloured points are participants; black dot and bar show the mean and 95% CI.

The per-participant values come from lib/fixation_validation/generate.py.

Output (next to this script): ValFix_B_forest_nature.{png,svg,pdf}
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
                 'xtick.major.width': 0.75, 'xtick.major.size': 2.5,
                 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42})

MM = V.MM
XLIM, XTICKS = (-17, 33), [-10, 0, 10, 20, 30]


def main():
    C = V.cells(V.load())
    fig, ax = plt.subplots(figsize=(89 * MM, 66 * MM))
    fig.subplots_adjust(left=0.265, right=0.975, top=0.845, bottom=0.165)

    ax.axvline(0, color='0.6', lw=0.75, zorder=1)
    rng = np.random.RandomState(1)
    labs = []
    for i, c in enumerate(C[::-1]):
        d = c['dif']
        ax.scatter(d, i + rng.uniform(-0.12, 0.12, len(d)), s=11, color=c['colour'],
                   lw=0, alpha=0.8, zorder=3)
        ci = stats.t.ppf(0.975, len(d) - 1) * stats.sem(d)
        ax.plot([d.mean() - ci, d.mean() + ci], [i, i], color='black', lw=1.1, zorder=4)
        ax.plot(d.mean(), i, 'o', color='black', ms=3.4, zorder=5)
        ps = '$P$ < 0.001' if c['p_dif'] < 1e-3 else f"$P$ = {c['p_dif']:.3f}"
        ax.text(d.mean(), i + 0.27, f'{d.mean():+.1f}°, {ps}', ha='center',
                va='bottom', fontsize=6.8)
        labs.append(f"{c['label']}\nDay {c['day']}")

    # arrows explaining the sign of the axis
    y = 3.78
    ax.annotate('', xy=(-13.5, y), xytext=(-0.8, y),
                arrowprops=dict(arrowstyle='-|>', lw=0.9, color=C[0]['colour'],
                                mutation_scale=7))
    ax.annotate('', xy=(26.5, y), xytext=(0.8, y),
                arrowprops=dict(arrowstyle='-|>', lw=0.9, color=C[2]['colour'],
                                mutation_scale=7))
    ax.text(-13.5, y + 0.12, 'more compensation', fontsize=6.5, color=C[0]['colour'],
            ha='left', va='bottom')
    ax.text(26.5, y + 0.12, 'aftereffect cancelled', fontsize=6.5, color=C[2]['colour'],
            ha='right', va='bottom')

    ax.set_yticks(range(4)); ax.set_yticklabels(labs, fontsize=7, linespacing=1.3)
    ax.set_ylim(-0.62, 4.30)
    ax.set_xlim(*XLIM); ax.set_xticks(XTICKS)
    ax.set_xlabel('Hand angle, fixation present − absent (°)', fontsize=7.5,
                  labelpad=2)
    ax.tick_params(axis='x', labelsize=7)
    ax.tick_params(axis='y', length=0, pad=3)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_position(('outward', 3))
    ax.spines['bottom'].set_bounds(XTICKS[0], XTICKS[-1])

    for ext, kw in (('pdf', {}), ('svg', {}), ('png', {'dpi': 600})):
        fig.savefig(os.path.join(HERE, f'ValFix_B_forest_nature.{ext}'), **kw)
    plt.close(fig)
    print('Saved ValFix_B_forest_nature.{png,svg,pdf}  (89 x 66 mm)')
    for c in C:
        d = c['dif']
        print(f"  {c['label']:14s} Day {c['day']}  {d.mean():+6.2f}°  "
              f"P = {c['p_dif']:.4f}  n = {len(d)}  bins = {c['n_bins']}")


if __name__ == '__main__':
    main()
