"""
Figure 2c: gaze angle over the concatenated Day 1 -> Day 2 timeline for
aimers and non-aimers (median per participant and bin, then group mean
+/- s.e.m.), with the analysis windows shaded, and bar plots of the window
means. Groups are compared with Welch's t-test on per-participant window
means (* P < 0.05, ** P < 0.01, *** P < 0.001).

Aimers and non-aimers come from the Gaussian-mixture labels in
exp_1_2_gmm_fixations_final.csv (Subgroup_id 1 = aimer, 3 = non-aimer,
2 = switched between days, excluded):

    aimers      n = 11: 4, 5, 7, 9, 10, 11, 14, 16, 17, 19, 21
    non-aimers  n =  8: 1, 3, 6, 8, 12, 13, 15, 20
    excluded    n =  2: 2, 18

Analysis windows (8-trial bins, per day): baseline 1-6, early learning 7-21,
late learning 32-46, early washout 47-54, late washout 55-61.

Output (next to this script): Fig2_C_concat_shaded.{png,svg,pdf}
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import ConnectionPatch
from scipy.stats import ttest_ind

rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 11,
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
})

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

COLOR_AIMER = '#C1440E'  # aimers
COLOR_NONAIMER = '#1F4E79'  # non-aimers
AIM_LIGHT = '#F0C3AE'
NON_LIGHT = '#B9CEE2'

FIRST_LEARNING_BIN = 7
N_EARLY_BINS = 15
LAST_LEARNING_BIN = 46
LAST_BIN = 61


# analysis windows (same bins as fig2b_gaze_density.py)
FIRST_WASHOUT_BIN = 47
LAST_WASHOUT_BIN = 61
WASHOUT_SPLIT = 55
PHASES = ['B', 'EL', 'LL', 'EW', 'LW']

# Previously reported Welch P values for the three-block split (B / EL / U).
# All five windows are recomputed below; B and EL are printed next to these as a check.
MANUSCRIPT_P = {(1, 'B'): 0.303, (1, 'EL'): 2.247e-4, (1, 'U'): 9.323e-4,
                (2, 'B'): 0.108, (2, 'EL'): 1.389e-4, (2, 'U'): 2.020e-5}


def stars_for(p):
    if p < 1e-3:
        return '***'
    if p < 1e-2:
        return '**'
    if p < 0.05:
        return '*'
    return ''


# GMM classification (same as Subgroup_id in the data file)
GMM_AIMERS = [4, 5, 7, 9, 10, 11, 14, 16, 17, 19, 21]
GMM_NONAIMERS = [1, 3, 6, 8, 12, 13, 15, 20]
GMM_SWITCHERS = [2, 18]  # Subgroup_id 2, excluded


def gmm_subgroup(sid):
    """1 = aimer, 3 = non-aimer, 0 = excluded."""
    if sid in GMM_AIMERS:
        return 1
    if sid in GMM_NONAIMERS:
        return 3
    return 0


def ms_subgroup(sid):
    if sid in GMM_AIMERS:
        return 1
    if sid in GMM_NONAIMERS:
        return 3
    return 0


def phase5(b):
    if b < FIRST_LEARNING_BIN:
        return 'B'
    if FIRST_LEARNING_BIN <= b < FIRST_LEARNING_BIN + N_EARLY_BINS:
        return 'EL'
    if LAST_LEARNING_BIN - N_EARLY_BINS < b <= LAST_LEARNING_BIN:
        return 'LL'
    if FIRST_WASHOUT_BIN <= b < WASHOUT_SPLIT:
        return 'EW'
    if WASHOUT_SPLIT <= b <= LAST_WASHOUT_BIN:
        return 'LW'
    return None


df = pd.read_csv(DATA_PATH)
df['Subgroup_id'] = df.Subject_id.map(gmm_subgroup)
df = df[df.Subgroup_id != 0].dropna(subset=['Fixation_angle'])

binmed = (df.groupby(['Subject_id', 'Subgroup_id', 'Day', 'Bin'])
            .Fixation_angle.median().reset_index())
binmed['Phase'] = binmed.Bin.apply(phase5)
binmed['concat'] = (binmed.Day - 1) * LAST_BIN + binmed.Bin

# Welch's t-test per Day x phase, on per-subject phase means
STAR_P = {}
for _day in (1, 2):
    for _ph in PHASES:
        _sub = binmed[(binmed.Day == _day) & (binmed.Phase == _ph)]
        _a = _sub[_sub.Subgroup_id == 1].groupby('Subject_id').Fixation_angle.mean().values
        _b = _sub[_sub.Subgroup_id == 3].groupby('Subject_id').Fixation_angle.mean().values
        STAR_P[(_day, _ph)] = ttest_ind(_a, _b, equal_var=False).pvalue

nb = 2 * LAST_BIN
day_div = LAST_BIN + 0.5
BOUNDARY_X = [FIRST_LEARNING_BIN - 0.5, LAST_LEARNING_BIN + 0.5,
              LAST_BIN + FIRST_LEARNING_BIN - 0.5, LAST_BIN + LAST_LEARNING_BIN + 0.5]

YLIM = (-24, 13)
YTICKS = [10, 5, 0, -5, -10, -15, -20]


def draw_boundaries(ax):
    for xv in BOUNDARY_X:
        ax.axvline(xv, color='grey', lw=0.5, zorder=1)
    ax.axvline(day_div, color='grey', lw=0.7, ls='--', zorder=1)
    ax.axhline(0, color='grey', lw=0.4, zorder=1)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


# bin ranges of the analysis windows (as in phase5), used for shading and labels
PHASE_SPANS = {
    'B':  (1, FIRST_LEARNING_BIN - 1),  # 1-6
    'EL': (FIRST_LEARNING_BIN, FIRST_LEARNING_BIN + N_EARLY_BINS - 1),  # 7-21
    'LL': (LAST_LEARNING_BIN - N_EARLY_BINS + 1, LAST_LEARNING_BIN),  # 32-46
    'EW': (FIRST_WASHOUT_BIN, WASHOUT_SPLIT - 1),  # 47-54
    'LW': (WASHOUT_SPLIT, LAST_WASHOUT_BIN),  # 55-61
}


def draw_phase_shading(ax, label_y=None, shade='0.90'):
    """Grey bands over the B / EL / LL / EW / LW windows (bins 22-31 are in no window)."""
    for day_off in (0, LAST_BIN):
        for name, (b0, b1) in PHASE_SPANS.items():
            x0, x1 = day_off + b0 - 0.5, day_off + b1 + 0.5
            ax.axvspan(x0, x1, color=shade, lw=0, zorder=0)
            if label_y is not None:
                ax.text((x0 + x1) / 2, label_y, name, ha='center', va='bottom',
                        fontsize=8, color='0.45')


def main():
    fig, (ax, ax_b) = plt.subplots(1, 2, figsize=(15.5, 5.0),
                                    gridspec_kw={'width_ratios': [3.0, 1.5], 'wspace': 0.06})
    fig.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.12)

    # Panel a: continuous Day1 -> Day2 gaze curve
    # shaded windows first, so they sit behind the curves
    draw_phase_shading(ax, label_y=YLIM[0] + 0.4)

    for grp, col, fill, lab in [(1, COLOR_AIMER, AIM_LIGHT, f'Aimers (n={len(GMM_AIMERS)})'),
                                (3, COLOR_NONAIMER, NON_LIGHT, f'Non-aimers (n={len(GMM_NONAIMERS)})')]:
        g = (binmed[binmed.Subgroup_id == grp].groupby('concat')
             .Fixation_angle.agg(['mean', 'sem']).reset_index())
        ax.plot(g['concat'], g['mean'], color=col, lw=1.3, label=lab, zorder=3)
        ax.fill_between(g['concat'], g['mean'] - g['sem'], g['mean'] + g['sem'],
                        color=fill, alpha=0.75, lw=0, zorder=2)

    draw_boundaries(ax)
    ax.set_xlim(0, nb + 1)
    ax.set_xticks([1, 20, 40, 61, 81, 101, 122])
    ax.set_xticklabels(['1', '20', '40', '61', '20', '40', '61'])
    ax.set_ylim(*YLIM)
    ax.set_yticks(YTICKS)
    ax.set_ylabel('Gaze angle*(degrees)', fontsize=12)
    ax.set_xlabel('Bin (Day 1 → Day 2)', fontsize=12)
    ax.tick_params(labelsize=10)
    ax.legend(loc='lower right', frameon=False, fontsize=10)

    # epoch + day labels along the top
    for day in (1, 2):
        off = 0 if day == 1 else LAST_BIN
        ax.text(off + 3.5, YLIM[1] - 1.2, 'baseline', ha='center', color='grey', fontsize=8.5)
        ax.text(off + 26.5, YLIM[1] - 1.2, 'learning (45° CW)', ha='center', color='grey', fontsize=8.5)
        ax.text(off + 54, YLIM[1] - 1.2, 'washout', ha='center', color='grey', fontsize=8.5)
    ax.text((1 + LAST_BIN) / 2, YLIM[1] + 1.6, 'Day 1', ha='center', color='grey',
            fontweight='bold', fontsize=13)
    ax.text(LAST_BIN + (nb - LAST_BIN) / 2, YLIM[1] + 1.6, 'Day 2', ha='center', color='grey',
            fontweight='bold', fontsize=13)
    fig.text(0.5, 0.975, '* includes target fixations', ha='center', fontsize=10.5)

    # Panel b: phase-averaged bars, Day 1 and Day 2 side by side
    width = 0.36
    gap = len(PHASES) + 0.6  # x-offset between the Day 1 and Day 2 groups
    positions = np.array([di * gap + bi for di in (0, 1) for bi in range(len(PHASES))],
                         dtype=float)
    labels = PHASES * 2

    for grp, col in [(1, COLOR_AIMER), (3, COLOR_NONAIMER)]:
        means, sems, xs = [], [], []
        for di, day in enumerate([1, 2]):
            for bi, ph in enumerate(PHASES):
                v = (binmed[(binmed.Day == day) & (binmed.Phase == ph) &
                            (binmed.Subgroup_id == grp)]
                     .groupby('Subject_id').Fixation_angle.mean())
                means.append(v.mean()); sems.append(v.sem())
                xs.append(di * gap + bi)
        off = (-0.5 if grp == 1 else 0.5) * width
        ax_b.bar(np.asarray(xs) + off, means, width=width, yerr=sems, color=col,
                 capsize=2.5, zorder=2, error_kw={'lw': 1.0})

    ax_b.axhline(0, color='grey', lw=0.4, zorder=1)
    ax_b.axvline((len(PHASES) - 1 + gap) / 2, color='grey', lw=0.7, ls='--', zorder=1)
    idx = 0
    for day in (1, 2):
        for ph in PHASES:
            s = stars_for(STAR_P[(day, ph)])
            if s:
                ax_b.text(positions[idx], YLIM[1] - 1.2, s, ha='center', va='top', fontsize=11)
            idx += 1
    ax_b.set_xlim(-0.8, gap + len(PHASES) - 1 + 0.8)
    ax_b.set_xticks(positions)
    ax_b.set_xticklabels(labels, fontsize=9)
    ax_b.set_ylim(*YLIM)
    ax_b.set_yticks(YTICKS)
    ax_b.set_yticklabels([])
    ax_b.set_xlabel('Phase', fontsize=12)
    ax_b.tick_params(labelsize=10)
    for s_ in ('top', 'right'):
        ax_b.spines[s_].set_visible(False)
    ax_b.text((len(PHASES) - 1) / 2, YLIM[1] + 1.6, 'Day 1', ha='center', color='grey',
              fontweight='bold', fontsize=11)
    ax_b.text(gap + (len(PHASES) - 1) / 2, YLIM[1] + 1.6, 'Day 2', ha='center', color='grey',
              fontweight='bold', fontsize=11)

    print('\nWelch p-values (recomputed) — manuscript values shown where published:')
    for day in (1, 2):
        for ph in PHASES:
            pub = MANUSCRIPT_P.get((day, ph if ph != 'EW' else 'U'))
            note = f'   [manuscript {pub:.3g} for {"U" if ph == "EW" else ph}]' \
                if (ph in ('B', 'EL') and pub is not None) else ''
            print(f'  Day {day} {ph:2s}: p={STAR_P[(day, ph)]:.4g}{note}')

    for ext in ('png', 'svg', 'pdf'):
        out = os.path.join(HERE, f'Fig2_C_concat_shaded.{ext}')
        fig.savefig(out, dpi=600 if ext == 'png' else None)
        print(f'Saved: {out}')


if __name__ == '__main__':
    main()
