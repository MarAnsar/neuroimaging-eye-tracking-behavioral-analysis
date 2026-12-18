"""
Counter-aiming measured from gaze vs from verbal reports during
de-adaptation (washout-report experiment, loaded with lib/exp7.py).

One point per participant: x = mean reported aim over the 240-trial washout
block, y = mean gaze-based aim over the same block. Gaze is only taken from
non-report trials, so the two measures come from different trials. Solid
line: least-squares fit with 95% confidence band; dotted line: unity.

GAZE_RULE sets how the fixation columns are turned into one gaze aim per
trial:
    'zero_fill'      mean of the aim-side and mirror-side fixations; a trial
                     with valid gaze but no off-target fixation counts as 0
                     (default)
    'mean_of_sides'  same, but such trials are left missing
    'mirror_only'    mirror-side fixation only
All three are computed and written to the stats table; the figure uses
GAZE_RULE.

Outputs (next to this script): Fig_gaze_report_correlation.{png,svg,pdf},
Fig_gaze_report_correlation_stats.csv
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
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'lib'))
import exp7  # noqa: E402

rcParams.update({'font.family': 'sans-serif',
                 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                 'font.size': 7, 'axes.linewidth': 0.75,
                 'xtick.major.width': 0.75, 'ytick.major.width': 0.75,
                 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                 'svg.fonttype': 'none', 'pdf.fonttype': 42})

MM = 1 / 25.4
INK = '#2F2F2F'
GAZE_RULE = 'zero_fill'  # 'zero_fill' | 'mean_of_sides' | 'mirror_only'


def gaze_column(W, rule):
    m = W[['ga', 'go']].mean(axis=1)  # mean of the available side(s)
    if rule == 'mean_of_sides':
        return m
    if rule == 'mirror_only':
        return W.go
    g = m.copy()  # zero_fill
    g[(W.gaze_ok == 1) & g.isna()] = 0.0
    return g


def main():
    T, _ = exp7.load()
    W = T[T.block == 4].copy()  # 240-trial de-adaptation block

    rows = []
    for rule in ('zero_fill', 'mean_of_sides', 'mirror_only'):
        W['g'] = gaze_column(W, rule)
        v = W.groupby('subj')[['rep', 'g']].mean().dropna()
        r, p = stats.pearsonr(v.rep, v.g)
        t, pt = stats.ttest_rel(v.g, v.rep)
        sl, ic = np.polyfit(v.rep, v.g, 1)
        rows.append(dict(gaze_rule=rule, n=len(v), report=round(v.rep.mean(), 2),
                         gaze=round(v.g.mean(), 2),
                         difference=round((v.g - v.rep).mean(), 2), p_difference=round(pt, 4),
                         r=round(r, 3), p_r=round(p, 6), slope=round(sl, 2),
                         intercept=round(ic, 2), primary=(rule == GAZE_RULE)))
        if rule == GAZE_RULE:
            V, R, P, SL, IC = v, r, p, sl, ic

    fig, ax = plt.subplots(figsize=(70 * MM, 70 * MM))
    fig.subplots_adjust(left=0.215, right=0.975, top=0.965, bottom=0.165)
    lim = (-12, 24)
    ax.plot(lim, lim, color='0.65', lw=0.75, ls=(0, (2.5, 2)), zorder=1)

    xs = np.linspace(V.rep.min() - 2, V.rep.max() + 2, 100)
    n = len(V)
    yhat = SL * V.rep + IC
    se = np.sqrt(((V.g - yhat) ** 2).sum() / (n - 2))
    sx = ((V.rep - V.rep.mean()) ** 2).sum()
    band = stats.t.ppf(0.975, n - 2) * se * np.sqrt(1 / n + (xs - V.rep.mean()) ** 2 / sx)
    ax.fill_between(xs, SL * xs + IC - band, SL * xs + IC + band, color='0.88', lw=0,
                    zorder=2)
    ax.plot(xs, SL * xs + IC, color=INK, lw=1.1, zorder=3)
    ax.scatter(V.rep, V.g, s=26, color=INK, lw=0, alpha=0.85, zorder=4)

    ps = '$P$ < 0.001' if P < 1e-3 else f'$P$ = {P:.3f}'
    ax.text(0.035, 0.965, f'$r$ = {R:.2f}\n{ps}', transform=ax.transAxes, va='top',
            ha='left', fontsize=7, linespacing=1.5)
    ax.text(0.965, 0.045, f'$n$ = {n}', transform=ax.transAxes, va='bottom', ha='right',
            fontsize=7, color='0.4')
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xticks([-10, 0, 10, 20]); ax.set_yticks([-10, 0, 10, 20])
    ax.set_xlabel('Counter-aiming in the report (°)', fontsize=7.5, labelpad=2)
    ax.set_ylabel('Counter-aiming in the gaze (°)', fontsize=7.5, labelpad=2)
    ax.set_aspect('equal')
    ax.tick_params(labelsize=7, length=2.5)
    # offset axes, trimmed to the tick range
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_position(('outward', 3))
        ax.spines[sp].set_bounds(-10, 20)

    for ext in ('png', 'svg', 'pdf'):
        o = os.path.join(HERE, f'Fig_gaze_report_correlation.{ext}')
        fig.savefig(o, dpi=600 if ext == 'png' else None)
        print('Saved:', os.path.basename(o))
    plt.close(fig)

    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(HERE, 'Fig_gaze_report_correlation_stats.csv'), index=False)
    print()
    print(tab.to_string(index=False))


if __name__ == '__main__':
    main()
