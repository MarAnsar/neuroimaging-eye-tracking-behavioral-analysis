"""
Explicit and implicit components of the hand angle, Experiment 2, aimers only,
computed on matched trials.

Following de Brouwer et al. (2018), the explicit component is estimated from
the selected fixation (the fixation closest to the aim direction during
rotation, the opposite-side fixation during washout), and the implicit
component is hand angle minus explicit. Here all three quantities in a bin
come from the same trials, those with a valid selected fixation; a bin is kept
if it contains at least two of them. (In the standard version the hand angle
is averaged over all no-report trials in the bin.)

Left: hand, explicit and implicit curves over the two days. Right: window
means, each component tested against zero.

Needs lib/generate_options.py (data paths, window definitions and the shared
plotting helpers).

Output (next to this script): Fig3_optA_matched.{png,svg,pdf}
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
_p = os.path.join(os.path.dirname(HERE), 'lib', 'generate_options.py')
NS = {'__file__': _p}
exec(open(_p).read().split('def option_A')[0], NS)

AIM, AIM_LIGHT, HAND, DOT = NS['AIM'], NS['AIM_LIGHT'], NS['HAND'], NS['DOT']
LAST_BIN, FIRST_AD, LAST_AD = NS['LAST_BIN'], NS['FIRST_AD'], NS['LAST_AD']
MM = NS['MM']


def load_matched(path):
    """Bin means of hand, explicit and implicit, computed on the same trials."""
    df = pd.read_csv(path)
    a = df[(df.Report_trial == 0) & (df.Subgroup_id == 1)]
    tr = a.drop_duplicates(['Subject_id', 'Day', 'Trial_id']).copy()
    tr['Sel'] = np.where(tr.Block == 'Learning', tr.Fixation_angle_closest,
                         np.where(tr.Block == 'Washout', tr.Fixation_angle_opposite, np.nan))

    hand = tr.groupby(['Subject_id', 'Day', 'Bin']).Hand_angle.mean().reset_index()

    sel = tr[tr.Sel.notna()]
    g = sel.groupby(['Subject_id', 'Day', 'Bin'])
    m = pd.DataFrame({'Hand_angle': g.Hand_angle.mean(),
                      'Explicit': g.Sel.mean(),
                      'n_sel': g.Sel.count()}).reset_index()
    m = m[m.n_sel >= 2].copy()
    m['Implicit'] = m.Hand_angle - m.Explicit

    for t in (hand, m):
        t['concat'] = (t.Day - 1) * LAST_BIN + t.Bin
        t['Phase'] = t.Bin.map(NS['phase_of'])
    return hand, m


def main():
    hand, m = load_matched(NS['EXP2'])
    n_aim = hand.Subject_id.nunique()
    YL = (-52, 30)

    fig, (ax, ax_b) = plt.subplots(1, 2, figsize=(183 * MM, 72 * MM),
                                   gridspec_kw={'width_ratios': [3.0, 1.5], 'wspace': 0.05})
    fig.subplots_adjust(left=0.065, right=0.985, top=0.88, bottom=0.135)
    NS['frame'](ax, ylim=YL)

    NS['curve'](ax, m, 'Hand_angle', HAND, '0.75', '-', 1.4, 'butt',
                'Hand angle')
    NS['curve'](ax, m, 'Explicit', AIM, AIM_LIGHT, '-', 1.5, 'butt',
                'Explicit (selected fixation)')
    NS['curve'](ax, m, 'Implicit', AIM, AIM_LIGHT, DOT, 2.2, 'round',
                'Implicit (hand − explicit)')

    ax.legend(loc='upper left', bbox_to_anchor=(0.030, 1.005), frameon=False,
          fontsize=6, labelspacing=0.3, handlelength=1.8, handletextpad=0.5)
    for day, off in ((1, 0), (2, LAST_BIN)):
        ax.text(off + (1 + LAST_BIN) / 2, YL[1] + 1.5, f'Day {day}', ha='center',
                color='grey', fontweight='bold', fontsize=9)

    NS['bars'](ax_b, m, n_aim, 'stars: component vs 0', ylim=YL)
    fig.text(0.5, 0.965, 'MATCHED TRIALS — hand angle averaged over the same trials as the '
             f'explicit estimate — Experiment 2, aimers only (n = {n_aim})',
             ha='center', fontsize=8)

    for ext in ('png', 'svg', 'pdf'):
        o = os.path.join(HERE, f'Fig3_optA_matched.{ext}')
        fig.savefig(o, dpi=600 if ext == 'png' else None)
        print('Saved:', o)
    plt.close(fig)


if __name__ == '__main__':
    main()
