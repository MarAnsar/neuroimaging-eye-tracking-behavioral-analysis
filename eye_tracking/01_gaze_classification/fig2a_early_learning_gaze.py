"""
Figure 2a: each participant's mean gaze angle during early learning
(first 120 learning trials) on Day 1 and Day 2.

Aimers and non-aimers come from the Gaussian-mixture labels in
exp_1_2_gmm_fixations_final.csv (Subgroup_id 1 = aimer, 3 = non-aimer,
2 = classification changed between days, excluded).

Outputs (next to this script): Fig2_A.{png,svg}
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
import json
import os

rcParams['font.family'] = 'DejaVu Sans'
rcParams['svg.fonttype'] = 'none'
rcParams['pdf.fonttype'] = 42

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = None  # look for the data file in the parent folders
_d = HERE
for _ in range(6):
    _d = os.path.dirname(_d)
    _c = os.path.join(_d, 'exp_1_2_gmm_fixations_final.csv')
    if os.path.exists(_c):
        DATA_PATH = _c
        break
if DATA_PATH is None:
    raise SystemExit('exp_1_2_gmm_fixations_final.csv not found above ' + HERE)
N_EARLY_LEARNING_TRIALS = 120

COLOR_AIMER = '#C1440E'  # aimers
COLOR_NONAIMER = '#1F4E79'  # non-aimers
SWITCH_AIM_TO_NON = '#000000'
SWITCH_NON_TO_AIM = '#8C8C8C'  # excluded participants

df = pd.read_csv(DATA_PATH)  # no filtering on Weight here


def early_learning_gaze(day):
    rows = []
    for s in sorted(df.Subject_id.unique()):
        sub = df[(df.Subject_id == s) & (df.Day == day) & (df.Block == 'Learning')]
        tmin = sub.Trial_id.min()
        early = sub[sub.Trial_id < tmin + N_EARLY_LEARNING_TRIALS].dropna(subset=['Fixation_angle'])
        gaze = early.Fixation_angle.mean() if len(early) else np.nan
        rows.append((s, gaze))
    return pd.DataFrame(rows, columns=['Subject_id', 'gaze'])


# GMM classification (same as Subgroup_id in the data file)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data",
                       "participant_groups.json")) as _fh:
    PARTICIPANT_GROUPS = json.load(_fh)  # kept private, not part of the repository
GMM_AIMERS = PARTICIPANT_GROUPS['gmm_aimers']
GMM_NONAIMERS = PARTICIPANT_GROUPS['gmm_nonaimers']
GMM_SWITCHERS = PARTICIPANT_GROUPS['gmm_excluded']  # Subgroup_id 2, excluded


def gmm_subgroup(sid):
    """1 = aimer, 3 = non-aimer, 0 = excluded."""
    if sid in GMM_AIMERS:
        return 1
    if sid in GMM_NONAIMERS:
        return 3
    return 0


def classify(merged):
    """Assign group and colour. The GMM label is the same on both days (participants
    whose classification changed between days are excluded); excluded
    participants are drawn in grey."""
    lab = merged.Subject_id.map(
        lambda s: 'aimer' if s in GMM_AIMERS else ('nonaimer' if s in GMM_NONAIMERS else 'switch'))
    merged['grp_day1'] = lab
    merged['grp_day2'] = lab

    def color_for(row):
        if row.grp_day1 == 'aimer':
            return COLOR_AIMER, 2
        if row.grp_day1 == 'nonaimer':
            return COLOR_NONAIMER, 2
        return SWITCH_NON_TO_AIM, 3
    c = merged.apply(color_for, axis=1)
    merged['color'] = c.apply(lambda x: x[0])
    merged['zorder'] = c.apply(lambda x: x[1])
    return merged


def main():
    r1, r2 = early_learning_gaze(1), early_learning_gaze(2)
    merged = r1.merge(r2, on='Subject_id', suffixes=('_day1', '_day2'))
    merged = classify(merged)

    fig, ax = plt.subplots(figsize=(2.0, 3.8))
    for _, row in merged.iterrows():
        ax.plot([1, 2], [row.gaze_day1, row.gaze_day2], '-o', color=row.color,
                ms=5, lw=1.4, zorder=row.zorder)

    ax.set_xlim(0.80, 2.20)
    ax.set_xticks([1, 2])
    ax.set_xlabel('Day', fontsize=12)
    ax.set_ylabel('Gaze angle (degrees)', fontsize=12)
    ax.set_yticks([0, -10, -20, -30])
    ax.set_ylim(-33, 3)
    ax.tick_params(labelsize=11)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    out_png = os.path.join(HERE, 'Fig2_A.png')
    out_svg = os.path.join(HERE, 'Fig2_A.svg')
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_svg)
    print(f'Saved: {out_png}')
    print(f'Saved: {out_svg}')
    print(merged.sort_values(['grp_day1', 'grp_day2']).to_string(index=False))
    n_aimer = ((merged.grp_day1 == 'aimer') & (merged.grp_day2 == 'aimer')).sum()
    n_nonaimer = ((merged.grp_day1 == 'nonaimer') & (merged.grp_day2 == 'nonaimer')).sum()
    n_switch = (merged.grp_day1 == 'switch').sum()
    print(f'Stable aimers: {n_aimer}, stable non-aimers: {n_nonaimer}, switchers: {n_switch}')


if __name__ == '__main__':
    main()
