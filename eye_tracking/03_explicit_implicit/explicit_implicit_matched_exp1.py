"""
Same analysis as explicit_implicit_matched.py, applied to Experiment 1
(intermittent verbal reports; aimpoint fixators only, Subgroup_id == 1).

Only no-report trials are used. Experiment 1 has one more baseline and one
more washout set than Experiment 2, and each no-report set holds about 6
trials instead of 8 (two trials per set carry a report):

    Experiment 2   baseline 1-6, rotation 7-46, washout 47-61   (61 sets)
    Experiment 1   baseline 1-7, rotation 8-47, washout 48-62   (62 sets)

The windows keep the Experiment 2 lengths, shifted by one set:
EL 8-22, LL 33-47, EW 48-55, LW 56-62.

Needs lib/generate_options.py.

Outputs (next to this script): Fig3_optA_matched_Exp1.{png,svg,pdf},
Fig3_optA_matched_Exp1_phase_means.csv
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

# Experiment 1 block structure
NS['FIRST_AD'], NS['LAST_AD'], NS['LAST_BIN'] = 8, 47, 62
NS['PHASE_SPANS'].clear()
NS['PHASE_SPANS'].update({'B': (1, 7), 'EL': (8, 22), 'LL': (33, 47),
                          'EW': (48, 55), 'LW': (56, 62)})

AIM, AIM_LIGHT, HAND, DOT = NS['AIM'], NS['AIM_LIGHT'], NS['HAND'], NS['DOT']
LAST_BIN = NS['LAST_BIN']
MM = NS['MM']


def load_matched(path):
    """Bin means of hand, explicit and implicit, computed on the same trials."""
    df = pd.read_csv(path)
    a = df[(df.Report_trial == 0) & (df.Subgroup_id == 1)]
    tr = a.drop_duplicates(['Subject_id', 'Day', 'Trial_id']).copy()
    tr['Sel'] = np.where(tr.Block == 'Learning', tr.Fixation_angle_closest,
                         np.where(tr.Block == 'Washout', tr.Fixation_angle_opposite, np.nan))

    sel = tr[tr.Sel.notna()]
    g = sel.groupby(['Subject_id', 'Day', 'Bin'])
    m = pd.DataFrame({'Hand_angle': g.Hand_angle.mean(),
                      'Explicit': g.Sel.mean(),
                      'n_sel': g.Sel.count()}).reset_index()
    m = m[m.n_sel >= 2].copy()
    m['Implicit'] = m.Hand_angle - m.Explicit
    m['concat'] = (m.Day - 1) * LAST_BIN + m.Bin
    m['Phase'] = m.Bin.map(NS['phase_of'])
    return m


def main():
    m = load_matched(NS['EXP1'])
    n_aim = m.Subject_id.nunique()
    YL = (-52, 30)

    fig, (ax, ax_b) = plt.subplots(1, 2, figsize=(183 * MM, 72 * MM),
                                   gridspec_kw={'width_ratios': [3.0, 1.5], 'wspace': 0.05})
    fig.subplots_adjust(left=0.065, right=0.985, top=0.88, bottom=0.135)
    NS['frame'](ax, ylim=YL)

    # frame() sets the Experiment 2 ticks; replace them
    ax.set_xticks([1, 20, 40, 62, 82, 102, 124])
    ax.set_xticklabels(['1', '20', '40', '62', '20', '40', '62'])
    ax.set_xlabel('Bin (of 8 trials, 6 without report; Day 1 \u2192 Day 2)', fontsize=8)

    NS['curve'](ax, m, 'Hand_angle', HAND, '0.75', '-', 1.4, 'butt', 'Hand angle')
    NS['curve'](ax, m, 'Explicit', AIM, AIM_LIGHT, '-', 1.5, 'butt',
                'Explicit (selected fixation)')
    NS['curve'](ax, m, 'Implicit', AIM, AIM_LIGHT, DOT, 2.2, 'round',
                'Implicit (hand − explicit)')

    ax.legend(loc='upper left', bbox_to_anchor=(0.030, 1.005), frameon=False,
              fontsize=6.5, labelspacing=0.3, handlelength=1.8, handletextpad=0.5)
    for day, off in ((1, 0), (2, LAST_BIN)):
        ax.text(off + (1 + LAST_BIN) / 2, YL[1] + 1.5, f'Day {day}', ha='center',
                color='grey', fontweight='bold', fontsize=9)

    NS['bars'](ax_b, m, n_aim, 'stars: component vs 0', ylim=YL)
    ax_b.legend_.set_bbox_to_anchor((0.0, 0.26), transform=ax_b.transAxes)
    fig.text(0.5, 0.965, 'MATCHED TRIALS — hand angle averaged over the same trials as the '
             f'explicit estimate — Experiment 1, aimers only (n = {n_aim})',
             ha='center', fontsize=8)

    for ext in ('png', 'svg', 'pdf'):
        o = os.path.join(HERE, f'Fig3_optA_matched_Exp1.{ext}')
        fig.savefig(o, dpi=600 if ext == 'png' else None)
        print('Saved:', o)
    plt.close(fig)

    # window means behind the bars
    ph = m.groupby(['Subject_id', 'Day', 'Phase'])[['Hand_angle', 'Explicit',
                                                    'Implicit']].mean().reset_index()
    rows = []
    for day in (1, 2):
        for p in ['B', 'EL', 'LL', 'EW', 'LW']:
            g = ph[(ph.Day == day) & (ph.Phase == p)]
            rows.append(dict(Day=day, Phase=p, n=len(g),
                             Hand=round(g.Hand_angle.mean(), 2),
                             Explicit=round(g.Explicit.mean(), 2),
                             Implicit=round(g.Implicit.mean(), 2)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(HERE, 'Fig3_optA_matched_Exp1_phase_means.csv'), index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
