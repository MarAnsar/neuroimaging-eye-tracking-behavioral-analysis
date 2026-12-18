#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Connectivity gradients for every Day 1 window, aligned to the two-day
baseline template (see gradients_common.py). Builds the template first if it
does not exist yet.

Input:  <ROOT>/connectivity/Day1-centered
Output: <ROOT>/PCA_bothdays_template/Day1 and .../template
"""

import os
import sys
from pathlib import Path
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gradients_common import (  # noqa: E402
    DAY1_CENTERED, DAY2_CENTERED, PCA_ROOT, TEMPLATE_DIR, FLOAT_FMT,
    display, load_or_build_reference, window_gradients, collect_cmats)


def run_gaussian96_day1(centered_dir, out_dir, n_jobs_windows):
    centered_dir = Path(centered_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    display("\nDay 1 gradients (96-TR windows, two-day baseline template)")
    display(f"Centered input: {centered_dir}")
    display(f"PCA output:     {out_dir}")

    ref_grad_path = load_or_build_reference(DAY1_CENTERED, DAY2_CENTERED, TEMPLATE_DIR)
    ref_grad_df = pd.read_table(ref_grad_path, index_col=0)
    display(f"Using reference: {ref_grad_path}")

    cmats = collect_cmats(centered_dir)

    # keep a copy of the template next to the results
    ref_grad_df.to_csv(out_dir / "reference_gradient_used.tsv",
                       sep="\t", float_format=FLOAT_FMT)

    Parallel(n_jobs=n_jobs_windows)(
        delayed(window_gradients)(cm, ref_grad_df, out_dir, " Day1") for cm in cmats
    )
    display("Day 1 gradients done.\n")


def main():
    out_dir = os.path.join(PCA_ROOT, "Day1")
    n_jobs_windows = 8
    run_gaussian96_day1(DAY1_CENTERED, out_dir, n_jobs_windows)
    display("All done.")


if __name__ == "__main__":
    main()
