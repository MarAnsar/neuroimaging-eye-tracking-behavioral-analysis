"""
Supplementary figure: proportion of participants classified as aimers in the
experiment with verbal aim reports (Experiment 1, exp_1_1_gmm_fixations_final.csv)
and the experiment without reports (Experiment 2, exp_1_2_gmm_fixations_final.csv).

Bars show the proportion with 95% Wilson score intervals; the two experiments
are compared with Fisher's exact test.

Outputs (next to this script): Fig_S_aimers_report_vs_noreport.{png,svg,pdf},
aimers_report_vs_noreport.csv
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
EYE = os.path.dirname(HERE)  # eye_tracking/, where the data files live
MM = 1 / 25.4
DARK, LIGHT = '#404040', '#BFBFBF'


def wilson(k, n, z=1.959963985):
    """95% Wilson score interval for k successes out of n."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def main():
    e1 = pd.read_csv(os.path.join(EYE, 'exp_1_1_gmm_fixations_final.csv')).drop_duplicates('Subject_id')
    e2 = pd.read_csv(os.path.join(EYE, 'exp_1_2_gmm_fixations_final.csv')).drop_duplicates('Subject_id')
    a1, n1 = int((e1.Subgroup_id == 1).sum()), len(e1)
    a2, n2 = int((e2.Subgroup_id == 1).sum()), len(e2)
    odds, p = stats.fisher_exact([[a1, n1 - a1], [a2, n2 - a2]])

    # layout in millimetres: margin | bar | gap | bar | margin
    AX_MM, MARGIN, BAR, GAP = 30.0, 4.0, 7.0, 8.0
    fig = plt.figure(figsize=(56 * MM, 62 * MM))
    ax = fig.add_axes([0.285, 0.265, AX_MM / 56, 0.575])

    w = BAR / AX_MM
    X = (MARGIN / AX_MM + w / 2, 1 - MARGIN / AX_MM - w / 2)  # bar centres
    for x, (k, n, col) in zip(X, ((a1, n1, DARK), (a2, n2, LIGHT))):
        lo, hi = wilson(k, n)
        ax.bar(x, k / n, width=w, color=col, edgecolor='0.20', lw=0.6, zorder=2)
        ax.errorbar(x, k / n, yerr=[[k / n - lo], [hi - k / n]], fmt='none',
                    ecolor='black', elinewidth=0.8, capsize=2.0, capthick=0.8, zorder=4)
        # count label above the CI
        ax.text(x, hi + 0.028, f'{k}/{n}', ha='center', va='bottom',
                fontsize=6.5, color='0.15', zorder=5, clip_on=False)

    # significance bracket, drawn just above the axes
    yb = 1.125
    ax.plot([X[0], X[0], X[1], X[1]], [yb - 0.022, yb, yb, yb - 0.022], color='0.25',
            lw=0.75, solid_capstyle='butt', zorder=5, clip_on=False)
    ax.text(np.mean(X), yb + 0.015, f'$P$ = {p:.3f}', ha='center', va='bottom',
            fontsize=6.5, color='0.15', clip_on=False)

    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(['0', '0.25', '0.50', '0.75', '1.00'])
    ax.set_ylabel('Proportion classified as aimers', fontsize=7.5, labelpad=2.5)
    ax.set_xlim(0, 1)
    ax.set_xticks(list(X))
    # condition labels, with the experiment number underneath
    ax.set_xticklabels(['With aim\nreports', 'Without aim\nreports'], fontsize=7)
    ax.tick_params(axis='x', length=0, pad=3)
    for x, lab in zip(X, ('Experiment 1', 'Experiment 2')):
        ax.annotate(lab, xy=(x, -0.215), xycoords=('data', 'axes fraction'),
                    ha='center', va='top', fontsize=5.5, color='0.45', annotation_clip=False)

    # offset the y axis; the x axis stays at y = 0
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.spines['left'].set_position(('outward', 5))
    ax.text(1.0, -0.345, "Two separate experiments\nFisher's exact test;  whiskers, 95% CI",
            transform=ax.transAxes, ha='right', va='top', fontsize=5.5, color='0.50',
            linespacing=1.5)

    base = os.path.join(HERE, 'Fig_S_aimers_report_vs_noreport')
    for ext, kw in (('png', dict(dpi=600)), ('svg', {}), ('pdf', {})):
        fig.savefig(f'{base}.{ext}', **kw)
    plt.close(fig)

    lo1, hi1 = wilson(a1, n1)
    lo2, hi2 = wilson(a2, n2)
    pd.DataFrame([dict(cohort='Exp1_report', aimers=a1, n=n1, proportion=round(a1 / n1, 4),
                       ci_lo=round(lo1, 4), ci_hi=round(hi1, 4)),
                  dict(cohort='Exp2_no_report', aimers=a2, n=n2, proportion=round(a2 / n2, 4),
                       ci_lo=round(lo2, 4), ci_hi=round(hi2, 4))]) \
        .assign(test="Fisher's exact", odds_ratio=round(odds, 2), p=p) \
        .to_csv(os.path.join(HERE, 'aimers_report_vs_noreport.csv'), index=False)

    print(f'Exp1 {a1}/{n1} = {a1/n1:.3f}  95% CI [{lo1:.3f}, {hi1:.3f}]')
    print(f'Exp2 {a2}/{n2} = {a2/n2:.3f}  95% CI [{lo2:.3f}, {hi2:.3f}]')
    print(f"Fisher's exact P = {p:.4f}, OR = {odds:.2f}")
    print('Saved Fig_S_aimers_report_vs_noreport.{png,svg,pdf}  (56 x 62 mm)')


if __name__ == '__main__':
    main()
