#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Connectivity gradients for every Day 2 window, aligned to the same two-day
baseline template as Day 1 (see gradients_common.py).

Input:  <ROOT>/connectivity/Day2-centered
Output: <ROOT>/PCA_bothdays_template/Day2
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


def run_gaussian96_day2(day2_centered_dir, out_dir, n_jobs_windows):
    day2_centered_dir = Path(day2_centered_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    display("\nDay 2 gradients (96-TR windows, two-day baseline template)")
    display(f"Centered Day2 input: {day2_centered_dir}")
    display(f"PCA Day2 output:     {out_dir}")

    ref_grad_path = load_or_build_reference(DAY1_CENTERED, DAY2_CENTERED, TEMPLATE_DIR)
    ref_grad_df = pd.read_table(ref_grad_path, index_col=0)
    display(f"Using reference: {ref_grad_path}")

    cmats = collect_cmats(day2_centered_dir)

    # keep a copy of the template next to the results
    ref_grad_df.to_csv(out_dir / "reference_gradient_used.tsv",
                       sep="\t", float_format=FLOAT_FMT)

    Parallel(n_jobs=n_jobs_windows)(
        delayed(window_gradients)(cm, ref_grad_df, out_dir, " Day2") for cm in cmats
    )
    display("Day 2 gradients done.\n")


def main():
    out_dir = os.path.join(PCA_ROOT, "Day2")
    n_jobs_windows = 8
    run_gaussian96_day2(DAY2_CENTERED, out_dir, n_jobs_windows)
    display("All done.")


if __name__ == "__main__":
    main()
