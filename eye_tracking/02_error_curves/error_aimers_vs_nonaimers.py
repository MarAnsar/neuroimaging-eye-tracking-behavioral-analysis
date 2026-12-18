#!/usr/bin/env python3
"""
Cursor-error curves and window bars for aimers vs non-aimers.

Same layout as the lower row of error_fpca_curves.py, but with the GMM
aimer / non-aimer groups instead of the fast / slow labels.

Data    exp_1_2_gmm_fixations_final.csv
Groups  Subgroup_id 1 = aimer (n = 11), 3 = non-aimer (n = 8), 2 = excluded
Error   median cursor error per participant, day and 8-trial bin;
        curves show the group mean +/- s.e.m.
Windows B 1-6, EL 7-21, LL 32-46, EW 47-54, LW 55-61 (bins, per day)
Stats   two-sided Welch's t-test per day and window
        (* P < 0.05, ** P < 0.01, *** P < 0.001)

Outputs (next to this script): error_aimers_vs_nonaimers.{png,svg,pdf},
error_aimers_vs_nonaimers_stats.tsv
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats

rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                 'font.size': 11, 'svg.fonttype': 'none', 'pdf.fonttype': 42})

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), 'exp_1_2_gmm_fixations_final.csv')

COLOR_AIM, AIM_LIGHT = '#C1440E', '#F0C3AE'  # aimers
COLOR_NON, NON_LIGHT = '#1F4E79', '#B7C9DD'  # non-aimers
FIRST_LEARNING_BIN, N_EARLY, LAST_LEARNING_BIN = 7, 15, 46
FIRST_WO, WO_SPLIT, LAST_BIN = 47, 55, 61
PHASES = ['B', 'EL', 'LL', 'EW', 'LW']
PHASE_SPANS = {'B': (1, 6), 'EL': (7, 21), 'LL': (32, 46), 'EW': (47, 54), 'LW': (55, 61)}

raw = pd.read_csv(DATA)
grp = raw.drop_duplicates('Subject_id').set_index('Subject_id').Subgroup_id
AIMERS, NONAIMERS = sorted(grp[grp == 1].index), sorted(grp[grp == 3].index)
assert len(AIMERS) == 11 and len(NONAIMERS) == 8
subs = sorted(AIMERS + NONAIMERS)


def phase_of(b):
    for k, (lo, hi) in PHASE_SPANS.items():
        if lo <= b <= hi:
            return k
    return None


def stars(p):
    return '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else ''


err = raw[raw.Subject_id.isin(subs)].dropna(subset=['Error'])
eg = err.groupby(['Subject_id', 'Day', 'Bin']).Error.median().reset_index()
eg['concat'] = (eg.Day - 1) * LAST_BIN + eg.Bin
eg['Phase'] = eg.Bin.map(phase_of)
eg['grp'] = np.where(eg.Subject_id.isin(AIMERS), 1, 3)

# Stats
rows = []
for day in (1, 2):
    for ph in PHASES:
        s = eg[(eg.Day == day) & (eg.Phase == ph)].groupby(['Subject_id', 'grp']).Error.mean().reset_index()
        a, b = s[s.grp == 1].Error.values, s[s.grp == 3].Error.values
        t, p = stats.ttest_ind(a, b, equal_var=False)
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        g = (a.mean() - b.mean()) / sp * (1 - 3 / (4 * (len(a) + len(b)) - 9))
        rows.append(dict(day=day, phase=ph, mean_aim=a.mean(), sem_aim=stats.sem(a), n_aim=len(a),
                         mean_non=b.mean(), sem_non=stats.sem(b), n_non=len(b),
                         welch_t=t, welch_df=df, p_welch=p, hedges_g=g,
                         p_mannwhitney=stats.mannwhitneyu(a, b).pvalue, stars=stars(p)))
ST = pd.DataFrame(rows)
ST.to_csv(os.path.join(HERE, 'error_aimers_vs_nonaimers_stats.tsv'), sep='\t', index=False)
print(ST.round(4).to_string(index=False))

# Figure
nb = 2 * LAST_BIN
lo = hi = 0
for gids in (AIMERS, NONAIMERS):
    d = eg[eg.Subject_id.isin(gids)].groupby('concat').Error
    lo = min(lo, (d.mean() - d.sem()).min()); hi = max(hi, (d.mean() + d.sem()).max())
YLIM = (lo - 4, hi + 6)
YTICKS = [v for v in range(-40, 50, 10) if YLIM[0] <= v <= YLIM[1]]
BOUND = [FIRST_LEARNING_BIN - .5, LAST_LEARNING_BIN + .5,
         LAST_BIN + FIRST_LEARNING_BIN - .5, LAST_BIN + LAST_LEARNING_BIN + .5]
DAYDIV = LAST_BIN + .5

fig = plt.figure(figsize=(15.5, 4.6))
gs = fig.add_gridspec(1, 2, width_ratios=[3.0, 1.5], wspace=0.06, left=0.07, right=0.985, top=0.86, bottom=0.14)
ax, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

for off in (0, LAST_BIN):
    for name, (b0, b1) in PHASE_SPANS.items():
        ax.axvspan(off + b0 - .5, off + b1 + .5, color='0.90', lw=0, zorder=0)
        ax.text(off + (b0 + b1) / 2, YLIM[0] + 0.8, name, ha='center', va='bottom', fontsize=8, color='0.45')
for gids, col, fill, lab in [(AIMERS, COLOR_AIM, AIM_LIGHT, f'Aimers (n={len(AIMERS)})'),
                             (NONAIMERS, COLOR_NON, NON_LIGHT, f'Non-aimers (n={len(NONAIMERS)})')]:
    d = eg[eg.Subject_id.isin(gids)].groupby('concat').Error
    m, se = d.mean(), d.sem()
    ax.plot(m.index, m.values, color=col, lw=1.3, label=lab, zorder=3)
    ax.fill_between(m.index, m - se, m + se, color=fill, alpha=0.75, lw=0, zorder=2)
for xv in BOUND:
    ax.axvline(xv, color='grey', lw=0.5, zorder=1)
ax.axvline(DAYDIV, color='grey', lw=0.7, ls='--', zorder=1)
ax.axhline(0, color='grey', lw=0.4, zorder=1)
ax.set_xlim(0, nb + 1); ax.set_ylim(*YLIM); ax.set_yticks(YTICKS)
ax.set_xticks([1, 20, 40, 61, 81, 101, 122]); ax.set_xticklabels(['1', '20', '40', '61', '20', '40', '61'])
ax.set_ylabel('Error (°)', fontsize=12); ax.set_xlabel('Bin (Day 1 → Day 2)', fontsize=12)
ax.tick_params(labelsize=10); ax.legend(loc='lower right', frameon=False, fontsize=10)
for off in (0, LAST_BIN):
    ax.text(off + 3.5, YLIM[1] - 2, 'baseline', ha='center', color='grey', fontsize=8.5)
    ax.text(off + 26.5, YLIM[1] - 2, 'learning (45° CW)', ha='center', color='grey', fontsize=8.5)
    ax.text(off + 54, YLIM[1] - 2, 'washout', ha='center', color='grey', fontsize=8.5)
ax.text((1 + LAST_BIN) / 2, YLIM[1] + 2.5, 'Day 1', ha='center', color='grey', fontweight='bold', fontsize=13)
ax.text(LAST_BIN + LAST_BIN / 2, YLIM[1] + 2.5, 'Day 2', ha='center', color='grey', fontweight='bold', fontsize=13)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)

width, gap = 0.36, len(PHASES) + 0.6
pos = np.array([di * gap + bi for di in (0, 1) for bi in range(len(PHASES))], float)
for g_, col, offs in ((1, COLOR_AIM, -0.5), (3, COLOR_NON, 0.5)):
    key = 'aim' if g_ == 1 else 'non'
    axb.bar(pos + offs * width, ST[f'mean_{key}'], width=width, yerr=ST[f'sem_{key}'], color=col,
            capsize=2.5, zorder=2, error_kw={'lw': 1.0})
axb.axhline(0, color='grey', lw=0.4, zorder=1)
axb.axvline((len(PHASES) - 1 + gap) / 2, color='grey', lw=0.7, ls='--', zorder=1)
for x_, s_ in zip(pos, ST.stars):
    if s_:
        axb.text(x_, YLIM[1] - 1, s_, ha='center', va='top', fontsize=11)
axb.set_xlim(-0.8, gap + len(PHASES) - 1 + 0.8); axb.set_xticks(pos); axb.set_xticklabels(PHASES * 2, fontsize=9)
axb.set_ylim(*YLIM); axb.set_yticks(YTICKS); axb.set_yticklabels([]); axb.set_xlabel('Phase', fontsize=12)
for s in ('top', 'right'):
    axb.spines[s].set_visible(False)
axb.text((len(PHASES) - 1) / 2, YLIM[1] + 2.5, 'Day 1', ha='center', color='grey', fontweight='bold', fontsize=11)
axb.text(gap + (len(PHASES) - 1) / 2, YLIM[1] + 2.5, 'Day 2', ha='center', color='grey', fontweight='bold', fontsize=11)

for ext in ('png', 'svg', 'pdf'):
    fig.savefig(os.path.join(HERE, f'error_aimers_vs_nonaimers.{ext}'), dpi=600 if ext == 'png' else None)
print('saved')
