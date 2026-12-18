"""
Reported aim in baseline, rotation and washout (washout-report experiment,
loaded with lib/exp7.py).

Each participant's mean report per epoch:
    baseline  bins 1-6
    rotation  bins 7-26
    washout   bins 27-56
Thin grey lines are participants, the bold line is the group mean +/- 1 s.e.m.
Rotation and washout are each compared with the participant's own baseline
(paired t-test); the P values are printed beside each epoch.

Output (next to this script): Fig_panelB_three_epochs.{png,svg,pdf}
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
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'lib'))
import exp7  # noqa: E402

MM = 1 / 25.4
rcParams.update({'font.family': 'sans-serif',
                 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                 'font.size': 7, 'axes.linewidth': 0.75,
                 'xtick.major.width': 0.75, 'ytick.major.width': 0.75,
                 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42})

HERE = os.path.dirname(os.path.abspath(__file__))
LINEC, INK = '#B0B0B0', '#1A1A1A'
EPOCHS = [('baseline', 1, 6), ('rotation', 7, 26), ('washout', 27, 56)]


def main():
    T, _ = exp7.load()
    R = T.dropna(subset=['rep'])
    S = {}
    for nm, lo, hi in EPOCHS:
        S[nm] = R[R.bin.between(lo, hi)].groupby('subj').rep.mean()
    M = np.column_stack([S[nm].values for nm, _, _ in EPOCHS])
    n = M.shape[0]
    x = np.arange(len(EPOCHS))

    fig = plt.figure(figsize=(89 * MM, 84 * MM))
    ax = fig.add_axes([0.215, 0.130, 0.755, 0.780])

    ax.axhline(0, color='0.75', lw=0.7, zorder=1)
    for row in M:
        ax.plot(x, row, '-', color=LINEC, lw=0.8, zorder=2)
        ax.plot(x, row, 'o', mfc=LINEC, mec='white', mew=0.5, ms=3.4, ls='none', zorder=3)
    ax.errorbar(x, M.mean(0), yerr=stats.sem(M, axis=0), color=INK, lw=2.0, marker='s',
                ms=6, capsize=3, capthick=1.0, zorder=5)

    stats_txt = []
    for i, (nm, _, _) in enumerate(EPOCHS[1:], start=1):
        t, p = stats.ttest_rel(M[:, i], M[:, 0])
        d = M[:, i] - M[:, 0]
        dz = d.mean() / d.std(ddof=1)
        stats_txt.append((nm, d.mean(), t, p, dz))
        # P value next to its epoch
        ptxt = f'$P$ = {p:.3f}' if p >= 1e-3 else f'$P$ = {p:.4f}'
        up = d.mean() > 0
        ax.text(i - 0.30, M[:, i].mean() + (7.0 if up else -6.0), ptxt, ha='center',
                va='bottom' if up else 'top', fontsize=7, color=INK, zorder=6)

    ax.set_xlim(-0.32, len(EPOCHS) - 0.68)
    ax.set_xticks(x); ax.set_xticklabels([e[0] for e in EPOCHS], fontsize=7.5)
    ax.set_ylabel('Reported aim (°)', fontsize=7.5, labelpad=3)
    ax.set_ylim(-42, 24)
    ax.set_title('Each participant against their own baseline', fontsize=8, color='0.25',
                 pad=6)
    ax.set_yticks([-40, -30, -20, -10, 0, 10, 20])
    ax.text(0.97, 0.04, f'$n$ = {n}', transform=ax.transAxes, fontsize=7, color='0.35',
            ha='right')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

    for ext, kw in (('pdf', {}), ('svg', {}), ('png', {'dpi': 600})):
        fig.savefig(os.path.join(HERE, f'Fig_panelB_three_epochs.{ext}'),
                    bbox_inches='tight', pad_inches=0.01, **kw)
    plt.close(fig)
    print('  Saved Fig_panelB_three_epochs.pdf/.svg/.png (89 mm)')
    for i, (nm, _, _) in enumerate(EPOCHS):
        print(f'  {nm:>9}: {M[:, i].mean():+7.2f}°  (SE {stats.sem(M[:, i]):.2f})')
    for nm, m_, t, p, dz in stats_txt:
        print(f'  {nm} vs own baseline: {m_:+.2f}°, t({n-1}) = {t:.2f}, P = {p:.4g}, '
              f'dz = {dz:.2f}')


if __name__ == '__main__':
    main()
