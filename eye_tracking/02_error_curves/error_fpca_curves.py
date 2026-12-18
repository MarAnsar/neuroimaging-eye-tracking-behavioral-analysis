"""
Functional PCA of cursor-error curves, Experiment 2 (exp_1_2_gmm_fixations_final.csv).

Per participant, day and 8-trial bin the median error is taken on the
concatenated Day 1 -> Day 2 timeline, smoothed with a B-spline basis and
decomposed with fPCA.

Layout (same page geometry as Fig2_C_concat_shaded, so the two can be stacked):
    top     deformation fan along FPC1 of the error curves
    bottom  group-mean error curves (+/- s.e.m.) with the analysis windows
            shaded, and bar plots of the window means per day
            (B / EL / LL / EW / LW), groups compared with Welch's t-test

Groups are the median-split gaze groups (read from
data/participant_groups.json), labelled as fast / slow learners in the figure. The fPCA is used only
on the error curves, not to define the groups. The colour bar is made separately.

Output (next to this script): error_fpca_curves_aligned_shaded.{png,svg,pdf}
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, ConnectionPatch
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d
from scipy.stats import ttest_ind

rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 11,
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
})

HERE = os.path.dirname(os.path.abspath(__file__))
EYE_DIR = os.path.dirname(HERE)  # eye_tracking/, where the data files live
DATA_PATH = os.path.join(EYE_DIR, 'exp_1_2_gmm_fixations_final.csv')

# fast learners green, slow learners red (same palette as the imaging figures)
COLOR_AIM = '#1D875D'  # fast learners
COLOR_NONAIM = '#A4302C'  # slow learners
AIM_LIGHT = '#C9E7D5'
NON_LIGHT = '#F0C9C3'
FAN_CMAP = LinearSegmentedColormap.from_list(
    'fan', [COLOR_NONAIM, '#C9584B', '#EBB39F', '#F5EEE2',
            '#A7D3B8', '#46A476', COLOR_AIM])

FIRST_LEARNING_BIN = 7
N_EARLY_BINS = 15
LAST_LEARNING_BIN = 46
FIRST_WASHOUT_BIN = 47
LAST_WASHOUT_BIN = 61
WASHOUT_SPLIT = 55
LAST_BIN = 61
PHASES = ['B', 'EL', 'LL', 'EW', 'LW']

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data",
                       "participant_groups.json")) as _fh:
    PARTICIPANT_GROUPS = json.load(_fh)  # kept private, not part of the repository
AIMERS = PARTICIPANT_GROUPS['median_split_aimers']
NONAIMERS = PARTICIPANT_GROUPS['median_split_nonaimers']
subs = sorted(AIMERS + NONAIMERS)


def stars_for(p):
    if p < 1e-3:
        return '***'
    if p < 1e-2:
        return '**'
    if p < 0.05:
        return '*'
    return ''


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


# Data: per-subject/day/bin median Error on the concatenated timeline
raw = pd.read_csv(DATA_PATH)
err = raw.dropna(subset=['Error'])
err = err[err.Subject_id.isin(subs)]
eg = err.groupby(['Subject_id', 'Day', 'Bin']).Error.median().reset_index()

full_idx = pd.MultiIndex.from_product([subs, [1, 2], range(1, LAST_BIN + 1)],
                                       names=['Subject_id', 'Day', 'Bin'])
eg2 = eg.set_index(['Subject_id', 'Day', 'Bin']).reindex(full_idx).reset_index()
eg2['concat'] = (eg2.Day - 1) * LAST_BIN + eg2.Bin
eg2['Phase'] = eg2.Bin.apply(phase5)
eg2['grp'] = np.where(eg2.Subject_id.isin(AIMERS), 1, 3)

mat = eg2.pivot_table(index='Subject_id', columns='concat', values='Error', aggfunc='mean').sort_index(axis=1)
mat = mat.interpolate(axis=1, limit_direction='both').bfill(axis=1).ffill(axis=1)
subs_arr, X = mat.index.to_numpy(), mat.to_numpy()
nb = X.shape[1]

# B-spline fPCA on ERROR
n_basis, k = 17, 3
t = np.linspace(0, 1, nb)
knots = np.concatenate(([0] * k, np.linspace(0, 1, n_basis - k + 1), [1] * k))
Bm = np.nan_to_num(np.stack([BSpline.basis_element(knots[i:i + k + 2], extrapolate=False)(t)
                             for i in range(n_basis)], axis=1))
coef, *_ = np.linalg.lstsq(Bm, X.T, rcond=None)
Xs = (Bm @ coef).T
mean_curve = Xs.mean(0)
U, S, Vt = np.linalg.svd(Xs - mean_curve, full_matrices=False)
fpc1, comp1 = U[:, 0] * S[0], Vt[0]
late_err = (eg2[(eg2.Day == 1) & (eg2.Phase == 'LL')]
            .groupby('Subject_id').Error.mean().reindex(subs_arr).to_numpy())
if np.corrcoef(fpc1, late_err)[0, 1] > 0:
    fpc1, comp1 = -fpc1, -comp1
scale = S[0] / np.sqrt(len(subs_arr) - 1)
xax = np.arange(1, nb + 1)

# Welch's t per Day x phase (error)
STAR_P = {}
for day in (1, 2):
    for ph in PHASES:
        sub = eg2[(eg2.Day == day) & (eg2.Phase == ph)]
        a = sub[sub.grp == 1].groupby('Subject_id').Error.mean().values
        b = sub[sub.grp == 3].groupby('Subject_id').Error.mean().values
        STAR_P[(day, ph)] = ttest_ind(a, b, equal_var=False).pvalue

day_div = LAST_BIN + 0.5
BOUNDARY_X = [FIRST_LEARNING_BIN - 0.5, LAST_LEARNING_BIN + 0.5,
              LAST_BIN + FIRST_LEARNING_BIN - 0.5, LAST_BIN + LAST_LEARNING_BIN + 0.5]

# shared y range for the fan and the curves
comp_s = gaussian_filter1d(comp1, 1.0)
env_full = 1.2 * scale * np.abs(comp_s)
lo, hi = (mean_curve - env_full).min(), (mean_curve + env_full).max()
for gids in (AIMERS, NONAIMERS):
    d = eg2[eg2.Subject_id.isin(gids)].groupby('concat').Error
    lo = min(lo, (d.mean() - d.sem()).min())
    hi = max(hi, (d.mean() + d.sem()).max())
YLIM = (lo - 4, hi + 6)
YTICKS = [v for v in [-30, -20, -10, 0, 10, 20, 30, 40] if YLIM[0] <= v <= YLIM[1]]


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


def draw_boundaries(ax):
    for xv in BOUNDARY_X:
        ax.axvline(xv, color='grey', lw=0.5, zorder=1)
    ax.axvline(day_div, color='grey', lw=0.7, ls='--', zorder=1)
    ax.axhline(0, color='grey', lw=0.4, zorder=1)
    ax.set_xlim(0, nb + 1)
    ax.set_ylim(*YLIM)
    ax.set_yticks(YTICKS)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def main():
    # same geometry as Fig2_C_concat so the two figures line up
    fig = plt.figure(figsize=(15.5, 8.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[3.0, 1.5], height_ratios=[1, 1],
                          wspace=0.06, hspace=0.09,
                          left=0.07, right=0.985, top=0.93, bottom=0.075)
    ax_fan = fig.add_subplot(gs[0, 0])
    ax_cur = fig.add_subplot(gs[1, 0], sharex=ax_fan)
    ax_bar = fig.add_subplot(gs[1, 1])

    # Fan
    norm = plt.Normalize(-1.2, 1.2)
    xf = np.linspace(1, nb, 800)
    yf = np.linspace(*YLIM, 900)
    m_f = np.interp(xf, xax, mean_curve)
    c_f = np.interp(xf, xax, comp_s)
    with np.errstate(divide='ignore', invalid='ignore'):
        F = (yf[:, None] - m_f[None, :]) / (scale * c_f[None, :])
    F = np.nan_to_num(F, nan=0.0, posinf=2.0, neginf=-2.0)
    im = ax_fan.imshow(F, extent=[1, nb, YLIM[0], YLIM[1]], origin='lower', aspect='auto',
                       cmap=FAN_CMAP, norm=norm, interpolation='bilinear', zorder=2)
    env = 1.2 * scale * np.abs(c_f)
    poly = Polygon(np.vstack([np.column_stack([xf, m_f + env]),
                              np.column_stack([xf[::-1], (m_f - env)[::-1]])]),
                   closed=True, transform=ax_fan.transData)
    ax_fan.add_patch(poly); poly.set_visible(False); im.set_clip_path(poly)
    ax_fan.plot(xf, m_f, color='black', lw=1.3, zorder=5)
    # no window shading on the fan
    draw_boundaries(ax_fan)
    ax_fan.tick_params(labelbottom=False, labelsize=10)
    ax_fan.set_ylabel('Error (°)', fontsize=12)
    for day in (1, 2):
        off = 0 if day == 1 else LAST_BIN
        ax_fan.text(off + 3.5, YLIM[1] - 3, 'baseline', ha='center', color='grey', fontsize=8.5)
        ax_fan.text(off + 26.5, YLIM[1] - 3, 'learning (45° CW)', ha='center', color='grey', fontsize=8.5)
        ax_fan.text(off + 54, YLIM[1] - 3, 'washout', ha='center', color='grey', fontsize=8.5)
    ax_fan.text((1 + LAST_BIN) / 2, YLIM[1] + 3, 'Day 1', ha='center', color='grey',
                fontweight='bold', fontsize=13)
    ax_fan.text(LAST_BIN + (nb - LAST_BIN) / 2, YLIM[1] + 3, 'Day 2', ha='center', color='grey',
                fontweight='bold', fontsize=13)

    # the colour bar is saved separately

    # Group-mean error curves
    # groups are the gaze-defined aimers / non-aimers, labelled fast / slow learners
    for gids, col, fill, lab in [(AIMERS, COLOR_AIM, AIM_LIGHT, f'Fast learners (n={len(AIMERS)})'),
                                 (NONAIMERS, COLOR_NONAIM, NON_LIGHT, f'Slow learners (n={len(NONAIMERS)})')]:
        d = eg2[eg2.Subject_id.isin(gids)].groupby('concat').Error
        m, se = d.mean(), d.sem()
        ax_cur.plot(m.index, m.values, color=col, lw=1.3, label=lab, zorder=3)
        ax_cur.fill_between(m.index, m - se, m + se, color=fill, alpha=0.75, lw=0, zorder=2)
    draw_phase_shading(ax_cur, label_y=YLIM[0] + 0.8)
    draw_boundaries(ax_cur)
    ax_cur.set_ylabel('Error (°)', fontsize=12)
    ax_cur.set_xlabel('Bin (Day 1 → Day 2)', fontsize=12)
    ax_cur.set_xticks([1, 20, 40, 61, 81, 101, 122])
    ax_cur.set_xticklabels(['1', '20', '40', '61', '20', '40', '61'])
    ax_cur.tick_params(labelsize=10)
    ax_cur.legend(loc='lower right', frameon=False, fontsize=10)

    # chain epoch lines through the gap between the two left-hand panels
    for xv in BOUNDARY_X:
        fig.add_artist(ConnectionPatch(xyA=(xv, YLIM[0]), coordsA=ax_fan.transData,
                                       xyB=(xv, YLIM[1]), coordsB=ax_cur.transData,
                                       color='grey', lw=0.5, zorder=1))
    fig.add_artist(ConnectionPatch(xyA=(day_div, YLIM[0]), coordsA=ax_fan.transData,
                                   xyB=(day_div, YLIM[1]), coordsB=ax_cur.transData,
                                   color='grey', lw=0.7, linestyle=(0, (4, 3)), zorder=1))

    # Window bars
    width = 0.36
    gap = len(PHASES) + 0.6
    positions = np.array([di * gap + bi for di in (0, 1) for bi in range(len(PHASES))],
                         dtype=float)
    for grp, col in [(1, COLOR_AIM), (3, COLOR_NONAIM)]:
        means, sems, xs = [], [], []
        for di, day in enumerate([1, 2]):
            for bi, ph in enumerate(PHASES):
                v = (eg2[(eg2.Day == day) & (eg2.Phase == ph) & (eg2.grp == grp)]
                     .groupby('Subject_id').Error.mean())
                means.append(v.mean()); sems.append(v.sem())
                xs.append(di * gap + bi)
        off = (-0.5 if grp == 1 else 0.5) * width
        ax_bar.bar(np.asarray(xs) + off, means, width=width, yerr=sems, color=col,
                   capsize=2.5, zorder=2, error_kw={'lw': 1.0})

    ax_bar.axhline(0, color='grey', lw=0.4, zorder=1)
    ax_bar.axvline((len(PHASES) - 1 + gap) / 2, color='grey', lw=0.7, ls='--', zorder=1)
    idx = 0
    for day in (1, 2):
        for ph in PHASES:
            s = stars_for(STAR_P[(day, ph)])
            if s:
                ax_bar.text(positions[idx], YLIM[1] - 2, s, ha='center', va='top', fontsize=11)
            idx += 1
    ax_bar.set_xlim(-0.8, gap + len(PHASES) - 1 + 0.8)
    ax_bar.set_xticks(positions)
    ax_bar.set_xticklabels(PHASES * 2, fontsize=9)
    ax_bar.set_ylim(*YLIM)
    ax_bar.set_yticks(YTICKS)
    ax_bar.set_yticklabels([])
    ax_bar.set_xlabel('Phase', fontsize=12)
    ax_bar.tick_params(labelsize=10)
    for s_ in ('top', 'right'):
        ax_bar.spines[s_].set_visible(False)
    ax_bar.text((len(PHASES) - 1) / 2, YLIM[1] + 3, 'Day 1', ha='center', color='grey',
                fontweight='bold', fontsize=11)
    ax_bar.text(gap + (len(PHASES) - 1) / 2, YLIM[1] + 3, 'Day 2', ha='center', color='grey',
                fontweight='bold', fontsize=11)

    print('Welch p-values (error, per Day x phase):')
    for day in (1, 2):
        for ph in PHASES:
            print(f'  Day {day} {ph:2s}: p={STAR_P[(day, ph)]:.4g}  {stars_for(STAR_P[(day, ph)])}')

    for ext in ('png', 'svg', 'pdf'):
        out = os.path.join(HERE, f'error_fpca_curves_aligned_shaded.{ext}')
        fig.savefig(out, dpi=600 if ext == 'png' else None)
        print(f'Saved: {out}')


if __name__ == '__main__':
    main()
