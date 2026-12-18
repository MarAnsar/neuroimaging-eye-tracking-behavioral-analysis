# Washout project: brain-network and gaze correlates of sensorimotor de-adaptation

Analysis code for a visuomotor rotation study of de-adaptation (washout). The
repository has two parts:

- **`fmri/`** – the 32-participant imaging cohort: sliding-window functional
  connectivity, connectivity gradients, network trajectories through gradient
  space, default-mode (DMN) seed connectivity, and the behavioural analyses of
  the same cohort (fast vs slow learners, savings).
- **`eye_tracking/`** – the behavioural eye-tracking experiments: classification
  of aimers and non-aimers from gaze, error curves, explicit and implicit
  components of learning, fixation analyses, and counter-aiming during washout.

## Repository layout

```
fmri/
  01_connectivity/            sliding-window FC (Gaussian-tapered, 96 TR) + Riemannian re-centring
    sliding_window_connectivity_day1.py
    sliding_window_connectivity_day2.py
  02_gradients/               PCA gradients aligned to a two-day baseline template
    gradients_common.py
    gradients_day1.py
    gradients_day2.py
  03_epoch_effect/            whole-brain baseline vs early-learning effect
    plot_epoch_effect_regions.py
  04_manifold_trajectories/   network trajectories and return-vs-persist analyses
    plot_network_trajectories_3d.py
    plot_return_vs_persist_heatmaps.py
    plot_state_resemblance.py
  05_dmn_seed_connectivity/   whole-DMN seed connectivity
    dmn_network_level_test.py
    plot_dmn_seed_maps.py
    plot_dmn_seed_maps_fdr.py
    plot_dmn_network_fingerprint.py
    plot_dmn_coupling.py
    plot_learning_vs_washout_tvalues.py
  06_behavior/                behaviour of the imaging cohort
    fast_slow_epoch_bars.py
    fast_slow_error_curves.py
    savings_in_washout.py

config.py                     data and output locations (override in config_local.py)
config_local_example.py

eye_tracking/
  lib/                        shared loaders and helpers (see lib/README.md)
  01_gaze_classification/     aimers vs non-aimers (Figures 1-2)
    fig1_example_participants.py
    fig2a_early_learning_gaze.py
    fig2b_gaze_density.py
    fig2c_gaze_timeline.py
    aimers_report_vs_noreport.py
  02_error_curves/
    error_fpca_curves.py
    error_aimers_vs_nonaimers.py
  03_explicit_implicit/       explicit / implicit decomposition from reports and gaze
    explicit_implicit_matched.py
    explicit_implicit_matched_exp1.py
    explicit_implicit_with_probe.py
    report_vs_gaze_scatter.py
  04_fixation_analyses/
    fixation_hand_angle_paired.py
    fixation_hand_angle_forest.py
    fixation_density_prevalence.py
    fixation_side_preference.py
    deadaptation_fixation_inset.py
  05_counter_aiming/          counter-aiming during washout and the stop-aiming block
    gaze_vs_report_correlation.py
    reported_aim_by_epoch.py
    counter_aim_sustained.py
    stop_aiming_bars.py
```

Every script starts with a short description of what it computes, which data
it reads and which files it writes.

## fMRI pipeline

The scripts are meant to be run in order:

1. `01_connectivity` – for every task run, drop the first 4 and last 8
   volumes, split the run into epochs (baseline, early, middle and late
   learning; washout), and compute covariance matrices in 96-TR
   Gaussian-tapered windows (48-TR step) within each epoch separately, so no
   window crosses an epoch boundary. All matrices are then re-centred on the
   grand mean (Riemannian parallel transport). Run once per day.
2. `02_gradients` – BrainSpace PCA gradients (cosine kernel, 5 components) for
   every window, Procrustes-aligned to a template built from the baseline
   windows of both days.
3. `03_epoch_effect` onwards – statistics and figures built on the gradient
   and connectivity outputs. Scripts that compare specific windows
   (`dmn_network_level_test.py`, `plot_network_trajectories_3d.py`,
   `plot_return_vs_persist_heatmaps.py`). `dmn_network_level_test.py` has to be run before
   the other scripts in `05_dmn_seed_connectivity`.

## Requirements

Python 3.9 or later. Install the dependencies with

```
pip install -r requirements.txt
```

The cortical surface renderings (`plot_epoch_effect_regions.py`,
`plot_dmn_seed_maps*.py`) also need VTK; they were run with Python 3.9,
vtk 9.1.0 and numpy < 2.

## Data and paths

The data are not included in this repository.

- **fMRI scripts** take all input and output locations from `config.py`. By
  default they use `data/` (inputs) and `results/` (outputs) inside the
  repository. To use other folders, copy `config_local_example.py`, fill in
  your paths, and either save it as `config_local.py` in the repository root
  (it is ignored by git) or set the environment variable `WASHOUT_CONFIG` to
  its location.
- **Eye-tracking scripts** expect the data files
  (`exp_1_1_gmm_fixations_final.csv`, `exp_1_2_gmm_fixations_final.csv`) in the
  `eye_tracking/` folder and write their figures next to the script. Several
  of them also use helper modules in `eye_tracking/lib/`.
- Group assignments (aimers / non-aimers, fast / slow learners, the two example
  participants in Figure 1) are read from `data/participant_groups.json`, which
  is kept private and is not part of the repository.
- `plot_learning_vs_washout_tvalues.py` needs `_common.py` in the same folder.

Data, results and figure files are excluded from version control by
`.gitignore`.
