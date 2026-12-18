# Shared modules for the eye-tracking scripts

The analysis scripts import the following modules from this folder:

| File | Used by |
|------|---------|
| `exp7.py` | data loader and aimer classification for the washout-report experiment: `explicit_implicit_with_probe.py`, `gaze_vs_report_correlation.py`, `reported_aim_by_epoch.py`, `counter_aim_sustained.py`, `stop_aiming_bars.py` |
| `generate_deBrouwer_strict_Exp7.py` | `explicit_implicit_with_probe.py` (the `components` function) |
| `generate_options.py` | data paths, window definitions and plotting helpers: `explicit_implicit_matched.py`, `explicit_implicit_matched_exp1.py`, `report_vs_gaze_scatter.py` |
| `blocks/generate.py` | `fixation_density_prevalence.py`, `fixation_side_preference.py` |
| `fixation_validation/generate.py` | `fixation_hand_angle_paired.py`, `fixation_hand_angle_forest.py` |

If these modules locate their data relative to their own folder, check the
paths inside them after copying them here.
