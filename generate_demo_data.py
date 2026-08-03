"""
generate_demo_data.py
======================

Reconstruct a per-run ``data/`` tree for the dose-response analysis.

The real per-run NetLogo exports live in the thesis's private repository. To
keep this demo self-contained and fully reproducible, this script rebuilds a
per-run dataset whose per-dose mean and standard error MATCH the *published*
summary table (``tables/published_dose_response_reference.csv``) exactly.

How: for each scenario and outcome it draws n values, then affinely rescales
them so the sample mean and sample standard deviation hit the published mean
and SD (SD = SE * sqrt(n)) to machine precision. The result is NOT the original
simulator output, but ``dose_response.py`` run against it reproduces the
published per-dose summary, which validates the loader and summary code.

Point ``dose_response.py --data-dir`` at the real exports for the exact
trend-test statistics reported in the thesis.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

REF = "tables/published_dose_response_reference.csv"
OUT = "data"

# published-column prefix -> tidy per-run column name expected by the loader
COLMAP = {
    "retention": "retention_rate",
    "motivation": "avg_motivation",
    "cefr": "avg_language_cefr",
    "tie": "cross_group_tie_ratio",
}


def rescale_to(target_mean: float, target_sd: float, n: int, seed: int) -> np.ndarray:
    """Draw n values and affinely map them to exact mean/sd."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    x = (x - x.mean()) / x.std(ddof=1)          # exact 0 mean, unit sd
    return target_mean + target_sd * x           # exact target moments


def main() -> None:
    ref = pd.read_csv(REF)
    print(f"Reconstructing per-run data for {len(ref)} doses from {REF}")
    for i, row in ref.iterrows():
        scenario = row["scenario"]
        n = int(row["n"])
        sdir = os.path.join(OUT, scenario)
        os.makedirs(sdir, exist_ok=True)
        cols = {}
        for j, (pref, tidy) in enumerate(COLMAP.items()):
            mean = float(row[f"{pref}_mean"])
            sd = float(row[f"{pref}_se"]) * np.sqrt(n)
            cols[tidy] = rescale_to(mean, sd, n, seed=1000 * int(row["dose"]) + j)
        df = pd.DataFrame(cols)
        df.to_csv(os.path.join(sdir, "runs.csv"), index=False)
        print(f"  {scenario:<24} n={n}  -> {os.path.join(sdir, 'runs.csv')}")

    # Also drop one example NetLogo-format file so the raw-export parser path
    # is demonstrable (dose_response.parse_netlogo_results_file).
    ex_dir = os.path.join(OUT, "_example_netlogo_export")
    os.makedirs(ex_dir, exist_ok=True)
    with open(os.path.join(ex_dir, "CIM_results_example.csv"), "w") as fh:
        fh.write("# illustrative NetLogo export with a trailing canonical block\n")
        fh.write("metric,value\nretention_rate,40.0\n")  # stale earlier block
        fh.write("metric,value\n")                         # last block = canonical
        fh.write("retention_rate,45.0667\navg_motivation,0.712\n")
        fh.write("avg_language_cefr,1.0461\ncross_group_tie_ratio,0.5019\n")
    print(f"  example NetLogo export -> {ex_dir}/CIM_results_example.csv")
    print("Done.")


if __name__ == "__main__":
    main()
