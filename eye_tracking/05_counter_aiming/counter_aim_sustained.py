"""
Reported aim across the 240-trial washout block (bins 27-56), washout-report
experiment (loaded with lib/exp7.py).

The curve is the group mean report per bin +/- 1 s.e.m. The block is split
in half: each half is tested against zero (one-sample t-test) and the halves
are compared with a paired t-test, to check whether the counter-aim fades
over the block or is maintained.

Output (next to this script): Fig_panelD_sustained.{png,svg,pdf}
"""

import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'lib'))
import exp7  # noqa: E402

MM = 1 / 25.4
rcParams.update({'font.family': 'sans-serif',
                 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                 'font.size': 7, 'axes.linewidth': 0.75,
                 'xtick.major.width': 0.75, 'ytick.major.width': 0.75,
                 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42})

CTR, INK = '#B3242B', '#2B2B2B'
WASH = (27, 56)


def main():
    T, _ = exp7.load()
    R = T.dropna(subset=['rep'])
    W = R[R.bin.between(*WASH)]

    wb = (W.groupby(['subj', 'bin']).rep.mean()
          .unstack('bin').reindex(columns=range(WASH[0], WASH[1] + 1)))
    m_, se_ = wb.mean(), wb.sem()

    mid = (WASH[0] + WASH[1]) // 2
    h1 = W[W.bin <= mid].groupby('subj').rep.mean()
    h2 = W[W.bin > mid].groupby('subj').rep.mean()
    t1, p1 = stats.ttest_1samp(h1, 0)
    t2, p2 = stats.ttest_1samp(h2, 0)
    td, pd_ = stats.ttest_rel(h2, h1)

    fig = plt.figure(figsize=(80 * MM, 62 * MM))
    ax = fig.add_axes([0.150, 0.195, 0.830, 0.745])

    ax.axhline(0, color='0.80', lw=0.7, zorder=1)
    ax.fill_between(m_.index, m_ - se_, m_ + se_, color=CTR, alpha=0.20, lw=0, zorder=2)
    ax.plot(m_.index, m_, color=CTR, lw=1.3, zorder=3)
    for x0, x1, v, pp in ((WASH[0], mid, h1.mean(), p1), (mid, WASH[1], h2.mean(), pp2 := p2)):
        ax.plot([x0, x1], [v, v], color=INK, lw=1.6, zorder=4, solid_capstyle='butt')
        ax.text((x0 + x1) / 2, 13.6, f'{v:+.1f}°, $P$ = {pp:.3f}', ha='center',
                va='bottom', fontsize=7, color=INK)
    ax.text(0.5, 0.035, f'halves do not differ, $P$ = {pd_:.2f}', transform=ax.transAxes,
            ha='center', fontsize=6.5, color='0.45')

    ax.set_xlim(WASH[0] - 0.5, WASH[1] + 0.5); ax.set_ylim(-6, 18)
    ax.set_xticks([30, 35, 40, 45, 50, 55])
    ax.set_yticks([-5, 0, 5, 10, 15])
    ax.set_xlabel('Bin of the 240-trial de-adaptation block', fontsize=7.5, labelpad=2)
    ax.set_ylabel('Reported aim (°)', fontsize=7.5, labelpad=2)
    ax.tick_params(labelsize=7, length=2.5)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp, lo, hi in (('left', -5, 15), ('bottom', 30, 55)):
        ax.spines[sp].set_position(('outward', 3))
        ax.spines[sp].set_bounds(lo, hi)

    for ext, kw in (('pdf', {}), ('svg', {}), ('png', {'dpi': 600})):
        fig.savefig(os.path.join(HERE, f'Fig_panelD_sustained.{ext}'),
                    bbox_inches='tight', **kw)
    plt.close(fig)
    print('  Saved Fig_panelD_sustained.pdf/.svg/.png (80 mm)')
    print(f'   first half  {h1.mean():+.2f}°  t({len(h1)-1}) = {t1:.2f}, P = {p1:.4f}')
    print(f'   second half {h2.mean():+.2f}°  t({len(h2)-1}) = {t2:.2f}, P = {p2:.4f}')
    print(f'   halves      difference {(h2 - h1).mean():+.2f}°, P = {pd_:.3f}')


if __name__ == '__main__':
    main()
