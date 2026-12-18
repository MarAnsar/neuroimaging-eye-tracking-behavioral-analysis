"""
Hand angle and its explicit and implicit components across the whole
washout-report experiment (loaded with lib/exp7.py), aimers only, continued
through the stop-aiming block (block 5, bins 57-61).

Explicit is estimated two ways, from the verbal report and from the selected
fixation (de Brouwer's selection rule); implicit is hand minus explicit,
computed trial by trial. All bins 1-61 are shown at their original positions.

Block 5 has 40 trials without cursor feedback or target preview, with the
instruction to stop aiming. No reports were collected there, and without the
preview there are far fewer fixations, so only the hand angle is drawn into
block 5. One block-5 trial with |hand| > 45 deg (the only such trial in the
no-rotation phases) is removed; this screen is not applied anywhere else.

Needs lib/exp7.py and lib/generate_deBrouwer_strict_Exp7.py.

Output (next to this script): deBrouwer_Exp7_probe_untrimmed.{png,svg,pdf}
"""


import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'lib'))
sys.path.insert(0, HERE)
import exp7  # noqa: E402
from generate_deBrouwer_strict_Exp7 import components  # noqa: E402

STEM = 'deBrouwer_Exp7_probe_untrimmed'
TITLE = 'de Brouwer’s selection rule, implicit computed trial by trial'

rcParams.update({'font.family': 'sans-serif',
                 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                 'font.size': 7, 'axes.linewidth': 0.75,
                 'xtick.major.width': 0.75, 'ytick.major.width': 0.75,
                 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                 'svg.fonttype': 'none', 'pdf.fonttype': 42})

MM = 1 / 25.4
HAND = '#3A3A3A'
C_REP, C_REP_L = '#524F81', '#CFCEDC'
C_FIX, C_FIX_L = '#C1440E', '#F0C3AE'
DOT = (0, (0.01, 3.0))
WLAST = exp7.LAST_PLOT_BIN  # 56, last washout bin
LAST = 61  # last bin of block 5
PROBE0 = WLAST + 1  # 57, first stop-aiming bin
OUTLIER_DEG = 45  # outlier screen, block 5 only
# curves drawn into block 5 (no reports there, and gaze is not comparable without the preview)
PROBE_CURVES = {'Hand'}
MIN_N = 3
TICKS = [1, 13, 25, 37, 49, 61]

ROT0 = exp7.BLOCK_BINS['rotation'][0]  # 7
WSH0 = exp7.BLOCK_BINS['washout'][0]  # 27


def span(lo, hi):
    return hi - lo


def curve(ax, m, col, c, fill, ls, lw, cap, lab):
    keep = m[m.bin <= (LAST if col in PROBE_CURVES else WLAST)]
    g = keep.groupby('bin')[col].agg(['mean', 'sem', 'count'])
    g = g[g['count'] >= MIN_N]
    x = list(g.index)
    ax.fill_between(x, g['mean'] - g['sem'], g['mean'] + g['sem'], color=fill,
                    alpha=0.45, lw=0, zorder=2)
    ax.plot(x, g['mean'], color=c, ls=ls, lw=lw, zorder=3, dash_capstyle=cap,
            solid_capstyle='round', label=lab)


def main():
    T, F = exp7.load()
    cl = exp7.classify(T, F, verbose=False)
    base = T[T.subj.isin(cl['aimers'])].copy()
    n_bad = int(((base.block == 5) & (base.hand.abs() > OUTLIER_DEG)).sum())
    base.loc[(base.block == 5) & (base.hand.abs() > OUTLIER_DEG), 'hand'] = np.nan
    t, m = components(base, 'strict', 'trialwise')
    n = m.subj.nunique()
    YL = (-55, 32)

    fig, ax = plt.subplots(figsize=(125 * MM, 74 * MM))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.145)

    # analysis windows
    rlast = ROT0 + 19  # last rotation bin
    BANDS = [('B', 1, 6),
             ('ER', ROT0, ROT0 + span(*exp7.PHASES[1][1:])),
             ('LR', rlast - span(*exp7.PHASES[2][1:]), rlast),
             ('EW', WSH0, WSH0 + span(*exp7.PHASES[3][1:])),
             ('LW', WLAST - span(*exp7.PHASES[4][1:]), WLAST)]
    for ab, lo, hi in BANDS:
        ax.axvspan(lo - .5, hi + .5, color='0.90', lw=0, zorder=0)
        ax.text((lo + hi) / 2, YL[0] + 0.8, ab, ha='center', va='bottom', fontsize=7,
                color='0.45')
    for xv in (ROT0 - 0.5, WSH0 - 0.5):
        ax.axvline(xv, color='grey', lw=0.5, zorder=1)
    # stop-aiming block
    ax.axvline(PROBE0 - 0.5, color='0.35', lw=0.7, ls=(0, (2.5, 1.5)), zorder=4)
    ax.text(PROBE0 + 0.3, YL[1] - 2.0, 'no aiming', ha='left', va='top', fontsize=6,
            color='0.35', rotation=90)
    ax.axhline(0, color='grey', lw=0.4, zorder=1)
    ax.set_xlim(0.3, LAST + 0.7); ax.set_ylim(*YL)
    ax.set_xticks(TICKS)
    ax.set_xlabel('Bin (of 8 trials)', fontsize=8)
    ax.set_ylabel('Hand and learning-component angle (degrees)', fontsize=8)
    ax.tick_params(labelsize=7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

    curve(ax, m, 'Hand', HAND, '0.75', '-', 1.4, 'butt', 'Hand angle')
    curve(ax, m, 'Report', C_REP, C_REP_L, '-', 1.4, 'butt', 'Explicit — verbal report')
    curve(ax, m, 'Fixation', C_FIX, C_FIX_L, '-', 1.4, 'butt',
          'Explicit — selected fixation')
    curve(ax, m, 'Imp_report', C_REP, C_REP_L, DOT, 2.2, 'round',
          'Implicit (hand − report)')
    curve(ax, m, 'Imp_gaze', C_FIX, C_FIX_L, DOT, 2.2, 'round',
          'Implicit (hand − fixation)')
    ax.legend(loc='upper left', bbox_to_anchor=(0.025, 1.005), frameon=False, fontsize=6,
              labelspacing=0.28, handlelength=1.8, handletextpad=0.5)

    fig.text(0.5, 0.965, TITLE + ' — washout-report dataset (Exp 7), '
             f'aimers only (n = {n})', ha='center', fontsize=8)

    for ext in ('png', 'svg', 'pdf'):
        o = os.path.join(HERE, f'{STEM}.{ext}')
        fig.savefig(o, dpi=600 if ext == 'png' else None)
        print('Saved:', o)
    plt.close(fig)

    print(f'\nblock 5 trials dropped by the |hand| > {OUTLIER_DEG} screen: {n_bad}')
    print(f'curves crossing into block 5: {sorted(PROBE_CURVES)}; the rest stop at bin {WLAST}')
    hb = m[m.bin >= PROBE0].groupby('bin').Hand.agg(['mean', 'count'])
    print('\nhand angle in the stop-aiming block')
    for b, r_ in hb.iterrows():
        print(f'  bin {int(b)}: {r_["mean"]:+6.2f} deg  n = {int(r_["count"])}')
    byb = m.groupby('bin')[['Hand', 'Report', 'Fixation', 'Imp_report', 'Imp_gaze']].mean()
    rr = byb.loc[ROT0]
    print(f'first rotation bin ({ROT0}): '
          f'hand {rr.Hand:.2f}, report {rr.Report:.2f}, fixation {rr.Fixation:.2f}, '
          f'imp_rep {rr.Imp_report:.2f}, imp_gaze {rr.Imp_gaze:.2f}')


if __name__ == '__main__':
    main()
