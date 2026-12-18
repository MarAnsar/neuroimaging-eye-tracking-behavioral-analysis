"""
Stop-aiming block (block 5) of the washout-report experiment, as three bar
panels (data loaded and participants classified with lib/exp7.py).

  Bars_A  aftereffect: hand angle of each aimer in late washout vs the 40
          no-aiming trials (paired)
  Bars_B  change in hand angle when aiming stops, aimers vs non-aimers
  Bars_C  share of pre-movement fixations on the mirror side of the target
          (beyond +8.44 deg), late washout vs the no-aiming block (paired)

Both conditions use 40 trials: late washout = bins 52-56, no aiming = all 40
trials of block 5. Hand angles beyond 45 deg in the no-rotation phases are
screened out. Every participant is drawn on the bars, with lines joining the
paired values (DOTS and LINKS switch these off).

The figure is built in black and white by default; add 'group' to BUILD for
the aimer / non-aimer colour version.

Outputs (next to this script): Bars_A_aftereffect.*, Bars_B_change.*,
Bars_C_mirrorfix.* (png, svg, pdf) and post_bars_stats.csv
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SUPP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SUPP, 'lib'))
from exp7 import load, classify, C_AIM, C_NON  # noqa: E402

# Matched windows, 40 trials each:
#   late washout  bins 52-56 (last 5 bins)
#   no aiming     all 5 bins of block 5
# Note that the late-washout window used elsewhere (exp7.PHASES) is bins 49-56; it is
# shortened here so both conditions have the same number of trials.
LW_BINS = (52, 56)
AE_TRIALS = 40
OUTLIER_DEG = 45
EXCL_DEG = 8.44

# Geometry
PANEL_MM = (34, 56)
# A (level) and B (change) are both in degrees of hand angle and share one y scale;
# C is a proportion and has its own axis.
Y_DEG = dict(ylo=-10, yhi=5.5, ticks=[-10, -5, 0, 5])
PAD_MM = dict(left=10.0, right=1.2, top=9.5, bottom=8.5)
BAR_W = 0.34
X0, X1 = 0.0, 0.55  # bar centres
XLIM = (-0.30, 0.88)
JIT = 0.075  # dot jitter, half-width

# Colours: bar fill = condition, participant dots always grey
C_WASH = '#CFCFCF'  # late-washout bar
E_WASH = '#8C8C8C'
DOT_FACE, DOT_EDGE = '0.35', 'none'
# Two colour schemes:
#   'group'  aimer colour for the no-aiming bar, aimer / non-aimer colours in panel B
#   'mono'   black and white; in panel B the groups differ by fill shade
# b_pair = fills of the two group bars in panel B.
SCHEME = {'group': dict(after='#C1440E', dot='0.35',
                        b_pair=('#C1440E', C_NON), b_edge=(None, None)),
          'mono':  dict(after='#2B2B2B', dot='0.55',
                        b_pair=('#2B2B2B', C_WASH), b_edge=(None, E_WASH))}
ERR = dict(ecolor='black', elinewidth=0.8, capsize=1.8, capthick=0.8)
DOTS, LINKS = True, True
# label the group inside panels A and C (they only show aimers)
GROUP_TAG = True
FS_TICK, FS_LAB, FS_NOTE = 5.5, 6.5, 5.8

rcParams.update({'font.family': 'sans-serif',
                 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                 'font.size': 7, 'axes.linewidth': 0.75,
                 'xtick.major.width': 0.75, 'ytick.major.width': 0.75,
                 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                 'svg.fonttype': 'none', 'pdf.fonttype': 42})
MM = 1 / 25.4


def bounded(ax, ylo, yhi, pad=3):
    for s in ('top', 'right', 'bottom'):
        ax.spines[s].set_visible(False)
    ax.spines['left'].set_position(('outward', pad))
    ax.spines['left'].set_bounds(ylo, yhi)
    ax.tick_params(width=0.75, length=2.5, pad=2)
    ax.tick_params(axis='x', length=0)


def pstr(p):
    return 'P < 0.001' if p < 1e-3 else f'P = {p:.3f}'


# Data
T, F = load()
cl = classify(T, F, verbose=False)
AIM, NON = cl['aimers'], cl['nonaimers']

post = T[T.block == 5].copy()
post['pt'] = post.groupby('subj').cumcount() + 1
post.loc[post.hand.abs() > OUTLIER_DEG, 'hand'] = np.nan
lw = T[T.bin.between(*LW_BINS)].copy()
lw.loc[lw.hand.abs() > OUTLIER_DEG, 'hand'] = np.nan

hand_lw = lw.groupby('subj').hand.mean()
aftereffect = post[post.pt <= AE_TRIALS].groupby('subj').hand.mean()
change = aftereffect - hand_lw

A_LW = hand_lw.reindex(AIM).values
A_AE = aftereffect.reindex(AIM).values
CH_A = change.reindex(AIM).values
CH_N = change.reindex(NON).values

# gaze: share of pre-movement fixations on the mirror side
FX = F.merge(T[['subj', 'trial', 'gaze_ok']], on=['subj', 'trial'], how='left')
FX = FX[FX.gaze_ok == 1]


def mirror_share(mask):
    g = FX[mask].groupby('subj')
    return pd.DataFrame({'n_fix': g.size(),
                         'frac': g.ang.apply(lambda v: (v > EXCL_DEG).mean())})


MIR_LW = mirror_share(FX.bin.between(*LW_BINS))
MIR_PB = mirror_share(FX.block == 5)  # all 40 no-aiming trials
GAZE_BOTH = [s for s in AIM if s in MIR_LW.index and s in MIR_PB.index]
G_LW = MIR_LW.frac.reindex(GAZE_BOTH).values
G_PB = MIR_PB.frac.reindex(GAZE_BOTH).values

T_PAIR, P_PAIR = stats.ttest_rel(A_AE, A_LW)
T_WELCH, P_WELCH = stats.ttest_ind(CH_A, CH_N, equal_var=False)
T_GAZE, P_GAZE = stats.ttest_rel(G_LW, G_PB)

ROWS = [
    dict(figure='Bars_A', group='aimers', n=len(A_LW), bar='late washout',
         mean=round(A_LW.mean(), 4), sem=round(stats.sem(A_LW), 4)),
    dict(figure='Bars_A', group='aimers', n=len(A_AE), bar='no aiming, all 40 trials',
         mean=round(A_AE.mean(), 4), sem=round(stats.sem(A_AE), 4)),
    dict(figure='Bars_A', group='aimers', n=len(A_AE), bar='paired test',
         mean=round((A_AE - A_LW).mean(), 4), t=round(T_PAIR, 3), df=len(A_AE) - 1,
         p=P_PAIR),
    dict(figure='Bars_B', group='aimers', n=len(CH_A), bar='change when aiming stops',
         mean=round(CH_A.mean(), 4), sem=round(stats.sem(CH_A), 4)),
    dict(figure='Bars_B', group='non-aimers', n=len(CH_N), bar='change when aiming stops',
         mean=round(CH_N.mean(), 4), sem=round(stats.sem(CH_N), 4)),
    dict(figure='Bars_B', group='aimers vs non-aimers', n=len(CH_A) + len(CH_N),
         bar='between groups', mean=round(CH_A.mean() - CH_N.mean(), 4),
         t=round(T_WELCH, 3), p=P_WELCH, note='Welch'),
    dict(figure='Bars_C', group='aimers with gaze in both', n=len(G_LW),
         bar='mirror-side share, late washout', mean=round(G_LW.mean(), 4),
         sem=round(stats.sem(G_LW), 4)),
    dict(figure='Bars_C', group='aimers with gaze in both', n=len(G_PB),
         bar='mirror-side share, no aiming (40 trials)', mean=round(G_PB.mean(), 4),
         sem=round(stats.sem(G_PB), 4)),
    dict(figure='Bars_C', group='aimers with gaze in both', n=len(G_PB), bar='paired test',
         mean=round((G_PB - G_LW).mean(), 4), t=round(T_GAZE, 3), df=len(G_PB) - 1,
         p=P_GAZE, note='40 trials each side'),
]
pd.DataFrame(ROWS).to_csv(os.path.join(HERE, 'post_bars_stats.csv'), index=False)


# Drawing
def bar(ax, x, v, face, edge=None):
    m, e = np.mean(v), stats.sem(v)
    ax.bar(x, m, width=BAR_W, color=face, edgecolor=edge or face, lw=0.8, zorder=2)
    ax.errorbar(x, m, yerr=e, fmt='none', zorder=5, **ERR)


def scatter(ax, x, v, seed, face=None):
    """Participant dots; `face` overrides the default dot colour."""
    if not DOTS:
        return np.zeros(len(v))
    j = np.random.default_rng(seed).uniform(-JIT, JIT, len(v))
    ax.scatter(x + j, v, s=5.0, facecolor=face or DOT_FACE, edgecolor='none', lw=0, zorder=4)
    return j


def paired(ax, a, b_, seed_a, seed_b):
    """Bars first, then the lines and dots on top of them."""
    ja = np.random.default_rng(seed_a).uniform(-JIT, JIT, len(a))
    jb = np.random.default_rng(seed_b).uniform(-JIT, JIT, len(b_))
    if LINKS:
        for u, v, p_, q in zip(a, b_, ja, jb):
            ax.plot([X0 + p_, X1 + q], [u, v], color='0.60', lw=0.45, zorder=3)
    if DOTS:
        for x, j, v in ((X0, ja, a), (X1, jb, b_)):
            ax.scatter(x + j, v, s=5.0, facecolor=DOT_FACE, edgecolor=DOT_EDGE, lw=0,
                       zorder=4)


def new_panel(left=None):
    w, h = PANEL_MM
    pad = dict(PAD_MM)
    if left:
        pad['left'] = left
    fig, ax = plt.subplots(figsize=(w * MM, h * MM))
    fig.subplots_adjust(left=pad['left'] / w, right=1 - pad['right'] / w,
                        top=1 - pad['top'] / h, bottom=pad['bottom'] / h)
    return fig, ax


def finish(ax, labels, ylo, yhi, yticks, ylabel, notes):
    ax.set_xlim(*XLIM)
    ax.set_xticks([X0, X1])
    ax.set_xticklabels(labels, fontsize=FS_TICK)
    ax.set_ylim(min(ylo, yticks[0]) - abs(yticks[-1] - yticks[0]) * 0.04, yhi)
    ax.set_yticks(yticks)
    ax.set_ylabel(ylabel, fontsize=FS_LAB, labelpad=2)
    for k, txt in enumerate(notes):
        ax.text(0.5, 1.01 + 0.11 * (len(notes) - 1 - k), txt, transform=ax.transAxes,
                ha='center', va='bottom', fontsize=FS_NOTE, color='0.3')
    bounded(ax, yticks[0], yticks[-1])
    ax.tick_params(labelsize=FS_TICK)


def save(fig, name):
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(os.path.join(HERE, f'{name}.{ext}'),
                    dpi=600 if ext == 'png' else None, facecolor='white')
    plt.close(fig)


def build(mode):
    """Draw all three panels in one colour scheme.  `mode` suffixes the filenames."""
    global DOT_FACE, DOT_EDGE
    sch = SCHEME[mode]
    c_after, DOT_FACE, DOT_EDGE = sch['after'], sch['dot'], 'none'
    sfx = SUFFIX[mode]

    # A  the aftereffect, paired
    fig, ax = new_panel()
    bar(ax, X0, A_LW, C_WASH, E_WASH)
    bar(ax, X1, A_AE, c_after)
    paired(ax, A_LW, A_AE, 1, 2)
    ax.axhline(0, color='0.45', lw=0.6, zorder=1)
    if GROUP_TAG:
        ax.text(0.02, 0.985, f'Aimers (n = {len(A_AE)})', transform=ax.transAxes,
                ha='left', va='top', fontsize=FS_NOTE,
                color=c_after if mode == 'group' else '0.15')
    finish(ax, ['late\nwashout', 'no\naiming'], Y_DEG['ylo'], Y_DEG['yhi'],
           Y_DEG['ticks'], 'Hand angle (°)',
           [f'aftereffect {A_AE.mean():.1f}°', f'paired {pstr(P_PAIR)}'])
    save(fig, f'Bars_A_aftereffect{sfx}')

    # B  the change when aiming stops, aimers vs non-aimers
    fig, ax = new_panel()
    (fa, fb), (ea, eb) = sch['b_pair'], sch['b_edge']
    bar(ax, X0, CH_A, fa, ea)
    bar(ax, X1, CH_N, fb, eb)
    scatter(ax, X0, CH_A, 10)
    scatter(ax, X1, CH_N, 11)
    ax.axhline(0, color='0.45', lw=0.6, zorder=1)
    finish(ax, ['aimers', 'non-\naimers'], Y_DEG['ylo'], Y_DEG['yhi'], Y_DEG['ticks'],
           'Change when aiming stops (°)', [f'Welch {pstr(P_WELCH)}'])
    save(fig, f'Bars_B_change{sfx}')

    # C  mirror-side fixations, paired
    fig, ax = new_panel(left=11.0)
    bar(ax, X0, G_LW, C_WASH, E_WASH)
    bar(ax, X1, G_PB, c_after)
    paired(ax, G_LW, G_PB, 20, 21)
    ax.axhline(0, color='0.45', lw=0.6, zorder=1)
    if GROUP_TAG:
        ax.text(0.02, 0.985, f'Aimers (n = {len(G_PB)})', transform=ax.transAxes,
                ha='left', va='top', fontsize=FS_NOTE,
                color=c_after if mode == 'group' else '0.15')
    finish(ax, ['late\nwashout', 'no\naiming'], 0, 0.60, [0, 0.2, 0.4, 0.6],
           'Mirror-side share of fixations',
           [f'paired {pstr(P_GAZE)}'])
    save(fig, f'Bars_C_mirrorfix{sfx}')


# add 'group' to BUILD for the colour version as well
BUILD = ('mono',)
SUFFIX = {'mono': '', 'group': '_colour'}
for _mode in BUILD:
    build(_mode)

print(f'aimers n={len(AIM)}   non-aimers n={len(NON)}   gaze in both n={len(GAZE_BOTH)}')
print(f'A  late washout {A_LW.mean():+.2f} +- {stats.sem(A_LW):.2f}   '
      f'first cycle {A_AE.mean():+.2f} +- {stats.sem(A_AE):.2f}   '
      f'paired t({len(A_AE)-1}) = {T_PAIR:.2f}, P = {P_PAIR:.4f}')
print(f'B  aimers {CH_A.mean():+.2f} +- {stats.sem(CH_A):.2f}   '
      f'non-aimers {CH_N.mean():+.2f} +- {stats.sem(CH_N):.2f}   '
      f'Welch t = {T_WELCH:.2f}, P = {P_WELCH:.4f}')
print(f'C  late washout {G_LW.mean():.3f} +- {stats.sem(G_LW):.3f}   '
      f'no aiming {G_PB.mean():.3f} +- {stats.sem(G_PB):.3f}   '
      f'paired t({len(G_PB)-1}) = {T_GAZE:.2f}, P = {P_GAZE:.4f}   [all 40 probe trials]')
print(f'panels {PANEL_MM[0]} x {PANEL_MM[1]} mm, bar width {BAR_W}, '
      f'centres {X0} and {X1}')
print(f'windows: washout bins {LW_BINS[0]}-{LW_BINS[1]} (40 trials) vs all '
      f'{AE_TRIALS} no-aiming trials;  built: {BUILD} (black and white)')
