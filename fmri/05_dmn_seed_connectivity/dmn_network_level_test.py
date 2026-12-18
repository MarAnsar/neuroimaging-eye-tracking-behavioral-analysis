#!/usr/bin/env python3
"""
Network-level test of whole-DMN seed connectivity.

The seed is the set of Default-network regions among the gated regions.
For each subject and epoch (baseline, late learning, washout; the windows
chosen in B_WINDOWS, LL_WINDOWS and WO_WINDOWS, averaged over Day 1 and Day 2) the seed-to-target connectivity is
averaged over all regions of each of the 8 non-DMN target networks, giving one
value per subject, epoch and network. Epochs are compared with paired t-tests
(LL vs B, WO vs LL, WO vs B) across subjects, FDR-corrected over the 8
networks within each contrast.

This is the proper network-level statistic, rather than an average of the
region-wise t values.

Outputs (in SEED_MAPS_DIR, see config.py):
    seed_DMN_network_level_test.tsv         t, p, q per contrast and network
    seed_DMN_network_level_persubject.npz   per-subject network means, reused
                                            by plot_dmn_coupling.py
"""
import os, sys, glob, numpy as np, pandas as pd
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import config  # noqa: E402

CONN = config.CONNECTIVITY_DIR
CACHE = config.SUBJECT_WINDOWS_NPZ
GATE = os.path.join(config.EPOCH_TEST_DIR, "results_7net_full.tsv")
OUT = config.SEED_MAPS_DIR
os.makedirs(OUT, exist_ok=True)

z = np.load(CACHE, allow_pickle=True)
ref_regions = [str(r) for r in z["rois"]]
n2i = {r: i for i, r in enumerate(ref_regions)}
full = pd.read_csv(GATE, sep="\t")
dmn_idx = sorted(n2i[r] for r in full.loc[full["network"] == "Default", "roi"].astype(str) if r in n2i)
print(f"Whole-DMN seed: {len(dmn_idx)} regions")

NET_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Subcortex", "Cerebellum"]
net_target_idx = {net: sorted(n2i[r] for r in full.loc[full["network"] == net, "roi"].astype(str) if r in n2i)
                   for net in NET_ORDER}

SUBS = sorted(set(os.path.basename(p) for p in glob.glob(f"{CONN}/Day1/sub-*")) &
              set(os.path.basename(p) for p in glob.glob(f"{CONN}/Day2/sub-*")))
print(f"Subjects with both days: {len(SUBS)}")

# Windows averaged for each epoch, given as the window numbers in the
# connectivity file names (winNNNN). Fill these in before running.
B_WINDOWS = []   # baseline windows of the rotation run
LL_WINDOWS = []  # late-learning windows of the rotation run
WO_WINDOWS = []  # windows of the washout run

_missing = [n for n, v in (("B_WINDOWS", B_WINDOWS), ("LL_WINDOWS", LL_WINDOWS),
                           ("WO_WINDOWS", WO_WINDOWS)) if not v]
if _missing:
    raise SystemExit("Choose the windows for each epoch first: " + ", ".join(_missing))

B_FILES = [f"win{n:04d}_*_baseline" for n in B_WINDOWS]
LL_FILES = [f"win{n:04d}_*_late" for n in LL_WINDOWS]
WO_FILES = [f"win{n:04d}_*_washout" for n in WO_WINDOWS]
EPOCHS = {"B": ("rotation", B_FILES), "LL": ("rotation", LL_FILES), "WO": ("washout", WO_FILES)}
SESS = {"Day1": "ses-01", "Day2": "ses-02"}


def load_avg_cmat(sub, day, ses, task, win_tags):
    mats = []
    for tag in win_tags:
        pat = f"{CONN}/{day}/{sub}/{sub}_{ses}_task-{task}*w96_step48_{tag}.tsv"
        files = glob.glob(pat)
        if not files:
            return None
        df = pd.read_table(files[0], index_col=0)
        mats.append(df.loc[ref_regions, ref_regions].to_numpy(float))
    return np.mean(mats, axis=0)


def seed_row(cmat):
    return cmat[dmn_idx, :].mean(axis=0)  # seed-to-target connectivity, one value per region


results = {}  # subject -> {epoch: seed row}
for sub in SUBS:
    per_day = {"Day1": {}, "Day2": {}}
    ok = True
    for day, ses in SESS.items():
        for ep, (task, tags) in EPOCHS.items():
            cmat = load_avg_cmat(sub, day, ses, task, tags)
            if cmat is None:
                ok = False
                break
            per_day[day][ep] = seed_row(cmat)
        if not ok:
            break
    if not ok:
        print(f"  missing files for {sub}, skipped")
        continue
    results[sub] = {ep: np.mean([per_day["Day1"][ep], per_day["Day2"][ep]], axis=0) for ep in EPOCHS}

subs_ok = sorted(results.keys())
N = len(subs_ok)
print(f"\nSeed connectivity for {N} subjects (average of both days)")

# network mean of each subject's seed-to-target values, per epoch
net_mean = {net: {ep: np.array([results[s][ep][net_target_idx[net]].mean() for s in subs_ok])
                   for ep in EPOCHS} for net in NET_ORDER}

CONTRASTS = [("LL", "B"), ("WO", "LL"), ("WO", "B")]
rows = []
for a, b in CONTRASTS:
    ts, ps = {}, {}
    for net in NET_ORDER:
        t, p = ttest_rel(net_mean[net][a], net_mean[net][b])
        ts[net] = t
        ps[net] = p
    p_arr = np.array([ps[net] for net in NET_ORDER])
    q_arr = multipletests(p_arr, method="fdr_bh")[1]
    for net, q in zip(NET_ORDER, q_arr):
        rows.append({"contrast": f"{a}vs{b}", "network": net, "N": N,
                      "T": ts[net], "p": ps[net], "q_fdr": q, "sig_fdr": int(q < 0.05)})
    nsig = int((q_arr < 0.05).sum())
    print(f"{a}>{b}: {nsig}/{len(NET_ORDER)} networks FDR-significant (network-level test)")

out_df = pd.DataFrame(rows)
out_path = f"{OUT}/seed_DMN_network_level_test.tsv"
out_df.to_csv(out_path, sep="\t", index=False)
print("\nsaved", out_path)
print(out_df.to_string(index=False))

# keep the per-subject network means for the plotting scripts
cache_path = f"{OUT}/seed_DMN_network_level_persubject.npz"
np.savez(cache_path, subs=np.array(subs_ok),
         **{f"{net}__{ep}": net_mean[net][ep] for net in NET_ORDER for ep in EPOCHS})
print("saved", cache_path)
