"""
Savings in washout for the 32-participant imaging cohort (fast vs slow
learners and everyone pooled).

Data: subject_behavior_bin_degrees_corrected.csv (2 sessions x 70 bins:
baseline 1-15, learning 16-55, washout 56-70); groups from
fpc1_split_bothdays.tsv (fPC1 median split, 16 fast / 16 slow). Error is
(rotation - adaptation) during learning and -adaptation otherwise, the same
convention as fast_slow_epoch_bars.py.

Savings = Day 1 - Day 2 for:
  - whole washout (bins 56-70)
  - initial washout (bins 56-57): the lab's savings definition (initial error
    over the first 16 trials) assuming 8 trials per bin
  - initial learning (bins 16-17): positive control
  - rate: number of bins until the washout error falls below half its first
    value (separates faster decay from a smaller starting aftereffect)

Each measure is tested against zero (t-test and Wilcoxon) and between groups
(Welch's t-test). "all" is the pooled sample, not a third group.

Outputs (next to this script): SavingsWashout32.{png,svg,pdf},
SavingsWashout32_initial.{png,svg,pdf}, savings_washout_32subj_values.csv,
savings_washout_32subj_stats.csv
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = '/Users/maryam/Documents/Claude/Projects/Washout project/PC1vsPC2'
CSV = ('/Users/maryam/Desktop/adaptation-manifolds/adaptman/32subjects/VAN_SM_analysis/'
       'behavioral/fPCA/fpca2/adaptation/correct adaptation_All/'
       'subject_behavior_bin_degrees_corrected.csv')
SPLIT = os.path.join(PROJ, 'fPCA', 'fpc1_split_bothdays.tsv')

ROT = 45.0
LEARN_EPOCHS = {'early', '-', 'late'}
WASH_ALL = (56, 70)  # whole washout
WASH_INIT = (56, 57)  # first two washout bins
LEARN_INIT = (16, 17)  # first two learning bins (positive control)
C_FAST, C_SLOW, C_ALL = '#EF7B6A', '#138086', '#4A4A4A'

rcParams.update({'font.family': 'sans-serif',
                 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                 'font.size': 7, 'axes.linewidth': 0.75,
                 'svg.fonttype': 'none', 'pdf.fonttype': 42})
MM = 1 / 25.4
ROWS = []


def bounded(ax, xlo, xhi, ylo, yhi, pad=6):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_position(('outward', pad))
    ax.spines['left'].set_bounds(ylo, yhi)
    ax.spines['bottom'].set_bounds(xlo, xhi)
    ax.tick_params(width=0.75, length=2.5, pad=2)


# Data
d = pd.read_csv(CSV).rename(columns={'error': 'adaptation'})
d['err'] = np.where(d['epoch'].isin(LEARN_EPOCHS), ROT - d['adaptation'], -d['adaptation'])
d['Day'] = d['ses'].map({'ses-01': 1, 'ses-02': 2})

sp = pd.read_csv(SPLIT, sep='\t')
FAST = sorted(sp.loc[sp.group == 'fast', 'sub'])
SLOW = sorted(sp.loc[sp.group == 'slow', 'sub'])
SUBS = sorted(FAST + SLOW)
assert set(SUBS) == set(d['sub'].unique()), 'split file and data disagree on the subject set'
GROUPS = (('fast', FAST, C_FAST), ('slow', SLOW, C_SLOW), ('all', SUBS, C_ALL))


def window(lo, hi):
    """Mean err over bins lo..hi, one value per participant per day, wide by day."""
    w = (d[d.trial_bin.between(lo, hi)]
         .groupby(['sub', 'Day'])['err'].mean().unstack())
    w.columns = ['D1', 'D2']
    w['savings'] = w.D1 - w.D2
    return w


MEAS = [('whole washout (bins 56-70)', WASH_ALL),
        ('initial washout (bins 56-57)', WASH_INIT),
        ('initial learning (bins 16-17)', LEARN_INIT)]
TBL = {name: window(*rng) for name, rng in MEAS}

V = pd.DataFrame({'group': pd.Series({s: ('fast' if s in FAST else 'slow') for s in SUBS})})
for name, t in TBL.items():
    key = name.split(' (')[0].replace(' ', '_')
    V[f'{key}_D1'], V[f'{key}_D2'] = t.D1, t.D2
    V[f'{key}_savings'] = t.savings
V.index.name = 'sub'
V.round(4).to_csv(os.path.join(HERE, 'savings_washout_32subj_values.csv'))

for name, t in TBL.items():
    for gname, subs, _ in GROUPS:
        g = t.loc[[s for s in subs if s in t.index]].dropna(subset=['savings'])
        tt, p = stats.ttest_1samp(g.savings, 0)
        _, pw = stats.wilcoxon(g.savings)
        ROWS.append(dict(measure=name, group=gname, n=len(g),
                         day1=round(g.D1.mean(), 3), day1_sem=round(stats.sem(g.D1), 3),
                         day2=round(g.D2.mean(), 3), day2_sem=round(stats.sem(g.D2), 3),
                         savings=round(g.savings.mean(), 3),
                         savings_sem=round(stats.sem(g.savings), 3),
                         t=round(tt, 3), df=len(g) - 1, p_ttest=p, p_wilcoxon=pw))
    a = t.loc[[s for s in FAST if s in t.index]].savings.dropna()
    s_ = t.loc[[s for s in SLOW if s in t.index]].savings.dropna()
    w = stats.ttest_ind(a, s_, equal_var=False)
    ROWS.append(dict(measure=name, group='fast vs slow', n=len(a) + len(s_),
                     savings=round(a.mean() - s_.mean(), 3), t=round(w.statistic, 3),
                     df=round(w.df, 1), p_ttest=w.pvalue))

# Rate: does the aftereffect decay faster on Day 2 once its starting size is
# divided out? (bins until the error drops below half of its first value)
rate = []
for (sub, day), g in d[d.trial_bin.between(*WASH_ALL)].groupby(['sub', 'Day']):
    g = g.sort_values('trial_bin')
    y = g.err.to_numpy()
    a0 = y[0]
    if not np.isfinite(a0) or abs(a0) < 1e-6:
        continue
    hit = np.where(y / a0 < 0.5)[0]
    rate.append(dict(sub=sub, Day=day, half_bin=float(hit[0]) if hit.size else np.nan))
RATE = pd.DataFrame(rate).pivot(index='sub', columns='Day', values='half_bin')
RATE.columns = ['D1', 'D2']
RATE['savings'] = RATE.D1 - RATE.D2
TBL['rate: bins to halve the aftereffect'] = RATE
MEAS.append(('rate: bins to halve the aftereffect', WASH_ALL))
for gname, subs, _ in GROUPS:
    g = RATE.loc[[x for x in subs if x in RATE.index]].dropna(subset=['savings'])
    tt, p = stats.ttest_1samp(g.savings, 0)
    ROWS.append(dict(measure='rate: bins to halve the aftereffect', group=gname, n=len(g),
                     day1=round(g.D1.mean(), 3), day1_sem=round(stats.sem(g.D1), 3),
                     day2=round(g.D2.mean(), 3), day2_sem=round(stats.sem(g.D2), 3),
                     savings=round(g.savings.mean(), 3),
                     savings_sem=round(stats.sem(g.savings), 3),
                     t=round(tt, 3), df=len(g) - 1, p_ttest=p))

ST = pd.DataFrame(ROWS)
ST.to_csv(os.path.join(HERE, 'savings_washout_32subj_stats.csv'), index=False)


def grab(measure, group):
    return ST[(ST.measure == measure) & (ST.group == group)].iloc[0]


def panel(ax, name, ylabel, ylim, yticks):
    t = TBL[name]
    step = 2.4
    for i, (gname, subs, col) in enumerate(GROUPS):
        g = t.loc[[s for s in subs if s in t.index]].dropna(subset=['savings'])
        x0, x1 = i * step, i * step + 1
        for s_ in g.index:
            ax.plot([x0, x1], [g.loc[s_, 'D1'], g.loc[s_, 'D2']], '-', color='0.85',
                    lw=0.4, zorder=1)
        ax.scatter([x0] * len(g), g.D1, s=7, color=col, lw=0, zorder=3)
        ax.scatter([x1] * len(g), g.D2, s=7, facecolor='white', edgecolor=col, lw=0.6, zorder=3)
        for x, v in ((x0, g.D1), (x1, g.D2)):
            ax.errorbar(x + 0.34, v.mean(), yerr=stats.sem(v), fmt='o', ms=2.8, color=col,
                        lw=0.9, capsize=2, mew=0, zorder=4)
        r = grab(name, gname)
        tr = ax.get_xaxis_transform()
        ax.text((x0 + x1) / 2, 1.13, f'{gname} (n={len(g)})', transform=tr, ha='center',
                va='bottom', color=col, fontsize=6.0)
        ax.text((x0 + x1) / 2, 1.02, f'P = {r.p_ttest:.3f}', transform=tr, ha='center',
                va='bottom', color='0.35', fontsize=6.0)
    ax.axhline(0, color='0.75', lw=0.6, zorder=0)
    ax.set_xlim(-0.5, 2 * step + 1.5)
    ax.set_xticks([i * step + k for i in range(3) for k in (0, 1)])
    ax.set_xticklabels(['D1', 'D2'] * 3, fontsize=6.3)
    ax.set_ylabel(ylabel, labelpad=2)
    ax.set_ylim(*ylim)
    ax.set_yticks(list(yticks))
    bounded(ax, 0, 2 * step + 1, yticks[0], yticks[-1])


lo = min(TBL['whole washout (bins 56-70)'][['D1', 'D2']].min().min(),
         TBL['initial washout (bins 56-57)'][['D1', 'D2']].min().min())
hi = max(TBL['whole washout (bins 56-70)'][['D1', 'D2']].max().max(),
         TBL['initial washout (bins 56-57)'][['D1', 'D2']].max().max())
pad = 0.08 * (hi - lo)
YL = (lo - pad, hi + pad)
YT = [v for v in (-60, -50, -40, -30, -20, -10, 0, 10) if YL[0] <= v <= YL[1]]

fig, axes = plt.subplots(1, 2, figsize=(132 * MM, 62 * MM))
panel(axes[0], 'whole washout (bins 56-70)', 'Mean error, whole\nwashout (°)', YL, YT)
panel(axes[1], 'initial washout (bins 56-57)', 'Initial error, first two\nwashout bins (°)', YL, YT)
for ax, L in zip(axes, 'ab'):
    ax.text(-0.28, 1.26, L, transform=ax.transAxes, fontsize=9, fontweight='bold', va='top')
fig.subplots_adjust(wspace=0.5, left=0.13, right=0.98, top=0.86, bottom=0.14)
for ext in ('png', 'svg', 'pdf'):
    fig.savefig(os.path.join(HERE, f'SavingsWashout32.{ext}'),
                dpi=600 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
plt.close(fig)

# single-panel version with the first two washout bins only
t_init = TBL['initial washout (bins 56-57)']
lo_i, hi_i = t_init[['D1', 'D2']].min().min(), t_init[['D1', 'D2']].max().max()
pad_i = 0.08 * (hi_i - lo_i)
YL_I = (lo_i - pad_i, hi_i + pad_i)
YT_I = [v for v in (-40, -30, -20, -10, 0, 10) if YL_I[0] <= v <= YL_I[1]]
f, a = plt.subplots(figsize=(78 * MM, 62 * MM))
panel(a, 'initial washout (bins 56-57)', 'Mean error, first two\nwashout bins (°)', YL_I, YT_I)
f.subplots_adjust(left=0.22, right=0.97, top=0.84, bottom=0.14)
for ext in ('png', 'svg', 'pdf'):
    f.savefig(os.path.join(HERE, f'SavingsWashout32_initial.{ext}'),
              dpi=600 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
plt.close(f)

print(f'32-subject cohort: fast n={len(FAST)}, slow n={len(SLOW)}\n')
print('savings = Day1 - Day2 (negative = smaller Day-2 error)\n')
for name, _ in MEAS:
    print(f'-- {name}')
    for gname, _, _ in GROUPS:
        r = grab(name, gname)
        print(f'   {gname:5s} n={r.n:2d}  D1 {r.day1:+7.2f}  D2 {r.day2:+7.2f}  '
              f'savings {r.savings:+6.2f}   t({r.df}) = {r.t:5.2f}, P = {r.p_ttest:.4f}  '
              f'Wilcoxon P = {r.p_wilcoxon:.4f}')
    sel = ST[(ST.measure == name) & (ST.group == 'fast vs slow')]
    if len(sel):
        r = sel.iloc[0]
        print(f'   fast vs slow: diff {r.savings:+.2f}, Welch t({r.df}) = {r.t:.2f}, '
              f'P = {r.p_ttest:.4f}')
    print()
print('Saved: SavingsWashout32.{png,svg,pdf}  (a = whole washout, b = first two bins)')
print('       SavingsWashout32_initial.{png,svg,pdf}  (first two bins only, standalone)')
print('       savings_washout_32subj_values.csv, savings_washout_32subj_stats.csv')
