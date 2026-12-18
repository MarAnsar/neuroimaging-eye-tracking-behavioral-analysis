#!/usr/bin/env python3
"""
Network-level test of whole-DMN seed connectivity.

The seed is the set of Default-network regions among the 237 gated regions.
For each subject and epoch (baseline, late learning, washout; two windows
each, averaged over Day 1 and Day 2) the seed-to-target connectivity is
averaged over all regions of each of the 8 non-DMN target networks, giving one
value per subject, epoch and network. Epochs are compared with paired t-tests
(LL vs B, WO vs LL, WO vs B) across subjects, FDR-corrected over the 8
networks within each contrast.

This is the proper network-level statistic, rather than an average of the
region-wise t values.

Outputs (in the seed-maps folder):
    seed_DMN_network_level_test.tsv         t, p, q per contrast and network
    seed_DMN_network_level_persubject.npz   per-subject network means, reused
                                            by plot_dmn_coupling.py
"""
import os, glob, numpy as np, pandas as pd
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests

def first(c):
    for p in c:
        if os.path.exists(p): return p
    return c[0]

PROJ = first(["/Users/maryam/Documents/Claude/Projects/Washout project/PC1vsPC2"])
CONN = "/Users/maryam/Desktop/adaptation-manifolds/adaptman/32subjects/washout project/sliding window analysis/Gaussian_96/connectivity"
CACHE = f"{PROJ}/multivariate test/figures/trajectory/_subject_windows.npz"
GATE = f"{PROJ}/multivariate test/results_7net_full.tsv"
OUT = f"{PROJ}/equal windows' numbers/Whole 237 regions (step1)/seed maps"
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

B_FILES = ["win0001_*_baseline", "win0002_*_baseline"]
LL_FILES = ["win0016_*_late", "win0017_*_late"]
WO_FILES = ["win0003_*_washout", "win0004_*_washout"]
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
