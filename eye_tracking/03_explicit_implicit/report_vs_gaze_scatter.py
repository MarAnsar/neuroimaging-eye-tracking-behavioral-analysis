"""
Reported aim angle vs selected fixation angle, Experiment 1, second half of
the rotation block (bins 28-47), aimpoint fixators only. One point per
participant and day (Day 1 filled, Day 2 open), with the unity line and a
Pearson correlation per day. Black and white so it prints in greyscale.

Reports come from report trials, fixations from no-report trials (bins with
at least two selected fixations).

Needs lib/generate_options.py.

Outputs (next to this script): Fig_report_vs_gaze_scatter_bw.{png,svg,pdf},
report_vs_gaze_scatter_bw.csv
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats

rcParams.update({'font.family': 'sans-serif',
                 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                 'font.size': 7, 'axes.linewidth': 0.75,
                 'xtick.major.width': 0.75, 'ytick.major.width': 0.75,
                 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                 'svg.fonttype': 'none', 'pdf.fonttype': 42})

HERE = os.path.dirname(os.path.abspath(__file__))
_p = os.path.join(os.path.dirname(HERE), 'lib', 'generate_options.py')
NS = {'__file__': _p}
exec(open(_p).read().split('def option_A')[0], NS)

MM = 1 / 25.4
SECOND_HALF = (28, 47)
LAST_BIN = 62


def load():
    """Bin means of reported aim (report trials) and selected fixation (no-report trials)."""
    df = pd.read_csv(NS['EXP1'])
    tr = df[df.Subgroup_id == 1].drop_duplicates(['Subject_id', 'Day', 'Trial_id']).copy()
    tr['Sel'] = np.where(tr.Block == 'Learning', tr.Fixation_angle_closest,
                         np.where(tr.Block == 'Washout', tr.Fixation_angle_opposite, np.nan))
    key = ['Subject_id', 'Day', 'Bin']

    rp = tr[(tr.Report_trial == 1) & tr.Report_angle.notna()]
    rep = rp.groupby(key).Report_angle.mean()

    nr = tr[(tr.Report_trial == 0) & tr.Sel.notna()]
    f = nr.groupby(key).agg(fix=('Sel', 'mean'), n=('Sel', 'size'))
    f = f[f.n >= 2]

    return pd.concat({'Aim': rep, 'Fixation': f.fix}, axis=1).reset_index()


def main():
    m = load()
    g = (m[m.Bin.between(*SECOND_HALF)]
         .groupby(['Subject_id', 'Day'])[['Aim', 'Fixation']].mean()
         .dropna().reset_index())

    lim = (-46, -4)
    fig = plt.figure(figsize=(72 * MM, 72 * MM))
    ax = fig.add_axes([0.195, 0.145, 0.775, 0.745])

    ax.plot(lim, lim, color='0.55', lw=0.75, ls=(0, (3, 2)), zorder=1)

    # Day 1 filled, Day 2 open
    STYLE = {1: dict(marker='o', facecolor='black', edgecolor='black'),
             2: dict(marker='o', facecolor='white', edgecolor='black')}
    txt, rows = [], []
    for day in (1, 2):
        d_ = g[g.Day == day]
        s = STYLE[day]
        ax.scatter(d_.Aim, d_.Fixation, s=17, marker=s['marker'],
                   facecolor=s['facecolor'], edgecolor=s['edgecolor'], lw=0.7,
                   zorder=3 if day == 1 else 4, label=f'Day {day} (n = {len(d_)})')
        r, p = stats.pearsonr(d_.Aim, d_.Fixation)
        txt.append(f'Day {day}: $r$ = {r:.2f}, '
                   + ('$P$ < 0.001' if p < 1e-3 else f'$P$ = {p:.3f}'))
        rows.append(dict(Day=day, n=len(d_), r=round(r, 3), p=p,
                         mean_report=round(d_.Aim.mean(), 2),
                         mean_fixation=round(d_.Fixation.mean(), 2)))

    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([-45, -35, -25, -15, -5])
    ax.set_yticks([-45, -35, -25, -15, -5])
    ax.set_xlabel('Reported aim angle (°)', fontsize=8, labelpad=2.5)
    ax.set_ylabel('Selected fixation angle (°)', fontsize=8, labelpad=2.5)
    ax.set_title(f'Second half of rotation (bins {SECOND_HALF[0]}–{SECOND_HALF[1]})',
                 fontsize=7.5, pad=5)
    ax.text(0.035, 0.965, '\n'.join(txt), transform=ax.transAxes, fontsize=6.5,
            va='top', ha='left', linespacing=1.45)
    ax.legend(frameon=False, fontsize=6.5, loc='lower right', handletextpad=0.3,
              borderpad=0.1, labelspacing=0.3)
    ax.tick_params(labelsize=7)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)

    base = os.path.join(HERE, 'Fig_report_vs_gaze_scatter_bw')
    for ext, kw in (('png', dict(dpi=600)), ('svg', {}), ('pdf', {})):
        fig.savefig(f'{base}.{ext}', **kw)
    plt.close(fig)

    pd.DataFrame(rows).to_csv(os.path.join(HERE, 'report_vs_gaze_scatter_bw.csv'),
                              index=False)
    for r_ in rows:
        print(r_)
    print('Saved Fig_report_vs_gaze_scatter_bw.{png,svg,pdf}  (72 x 72 mm)')


if __name__ == '__main__':
    main()
