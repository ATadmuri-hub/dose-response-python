"""
dose_response.py
================

Python reimplementation of the dose-response trend analysis from my
agent-based model of community-sport program design (master's thesis,
Universidad Carlos III de Madrid, 2026). It is a faithful port of the
original R script ``R/24_dose_response.R``.

Research question
-----------------
The program can be run at five "doses" of group composition (locals per
park, 1 through 5). Does each additional local produce a monotone gain in
the four outcomes (retention, motivation, language gain, cross-group ties),
and is the dose-response curve linear or curved?

Method (mirrors the thesis)
---------------------------
1. Per-dose summary: mean, standard error, and 95% confidence interval.
2. Mann-Kendall / Kendall's tau trend test (distribution-free monotonicity).
3. Linear OLS  : outcome ~ dose          (slope = effect per extra local).
4. Quadratic OLS: outcome ~ dose + dose^2 (tests curvature).
5. AIC comparison and a nested F-test for the quadratic term.

The OLS fit, the Gaussian AIC, and the nested F-test are implemented by hand
with NumPy/SciPy, without a heavy modelling dependency. They reproduce R's
``lm()``, ``AIC()`` and ``anova()`` to double-precision round-off; run
``verify_against_r.R`` to check it on your own machine.

Data
----
The real per-run data lives in the thesis's private ``data/`` tree as NetLogo
exports (one file per run, a ``metric,value`` block). This repository ships a
reconstructed ``data/`` whose per-run values match the *published* per-dose
mean and standard error (see ``generate_demo_data.py`` and the README), so the
script runs end to end and reproduces ``tables/published_dose_response_reference.csv``.
Point ``--data-dir`` at the real exports for thesis-exact trend statistics.

Author: Abdullah Tadmuri
"""
from __future__ import annotations

import argparse
import glob
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")  # headless: write files, never open a window
import matplotlib.pyplot as plt

# --- Configuration (mirrors the dose-scenario map in R/24_dose_response.R) ---
DOSE_MAP = [
    (1, "Suboptimal Composition"),
    (2, "Composition2"),
    (3, "Composition3"),
    (4, "Composition4"),
    (5, "Baseline"),
]

# Internal outcome name -> human label used on the figure panels.
OUTCOMES = {
    "retention_rate": "Retention rate (%)",
    "avg_motivation": "Mean motivation (week 52)",
    "avg_language_cefr": "Language CEFR gain",
    "cross_group_tie_ratio": "Cross-group tie ratio",
}

VIRIDIS_PURPLE = "#440154"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def parse_netlogo_results_file(path: str) -> dict[str, float] | None:
    """Parse one NetLogo ``CIM_results_*.csv`` export.

    The simulator appends results, so a file may hold several ``metric,value``
    blocks; only the LAST block is the canonical run (this is the de-duplication
    rule from the thesis loader). Returns a flat {metric: value} dict.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        lines = [ln.rstrip("\n") for ln in fh]
    header_rows = [i for i, ln in enumerate(lines) if ln.strip() == "metric,value"]
    if not header_rows:
        return None
    block = lines[header_rows[-1] + 1 :]
    out: dict[str, float] = {}
    for ln in block:
        if "," not in ln or not ln.strip():
            continue
        key, _, raw = ln.partition(",")
        try:
            out[key.strip()] = float(raw)
        except ValueError:
            continue  # non-numeric trailing rows are ignored, as in R
    return out or None


def load_scenario_results(data_dir: str, scenario: str) -> pd.DataFrame | None:
    """Load every run for one scenario.

    Two on-disk layouts are supported:
      * ``<scenario>/runs.csv``      -- tidy, one row per run (shipped demo data)
      * ``<scenario>/CIM_results_*.csv`` -- raw NetLogo exports (real thesis data)
    """
    sdir = os.path.join(data_dir, scenario)
    tidy = os.path.join(sdir, "runs.csv")
    if os.path.exists(tidy):
        df = pd.read_csv(tidy)
    else:
        files = sorted(glob.glob(os.path.join(sdir, "CIM_results_*.csv")))
        if not files:
            print(f"  [warn] no run files for scenario {scenario!r}")
            return None
        rows = [r for r in (parse_netlogo_results_file(f) for f in files) if r]
        df = pd.DataFrame(rows)
    df["scenario"] = scenario
    return df


def check_design(results: pd.DataFrame) -> None:
    """Fail loudly on a partial design instead of quietly analysing a subset.

    A missing scenario file, or a scenario file with no rows, otherwise yields a
    perfectly plausible-looking slope fitted to four doses instead of five. A
    missing outcome column yields NaN for that dose. Both are caught here.
    """
    missing_doses = [f"{dose} ({scenario})" for dose, scenario in DOSE_MAP
                     if dose not in set(results["dose"])]
    if missing_doses:
        raise ValueError(
            "incomplete design: no runs for dose " + ", ".join(missing_doses) +
            ". Every dose in DOSE_MAP needs run data; fix the input or edit DOSE_MAP."
        )

    absent = [c for c in OUTCOMES if c not in results.columns]
    if absent:
        raise ValueError(f"missing outcome column(s) in the input data: {absent}")

    for col in OUTCOMES:
        empty = sorted(d for d, grp in results.groupby("dose")
                       if grp[col].notna().sum() == 0)
        if empty:
            raise ValueError(
                f"outcome {col!r} has no values at dose(s) {empty}; "
                "the per-dose summary would be NaN there."
            )


def load_all(data_dir: str) -> pd.DataFrame:
    frames = []
    for dose, scenario in DOSE_MAP:
        df = load_scenario_results(data_dir, scenario)
        if df is not None:
            df["dose"] = dose
            frames.append(df)
    if not frames:
        raise FileNotFoundError(
            f"No run data found under {data_dir!r}. Run generate_demo_data.py first."
        )
    out = pd.concat(frames, ignore_index=True)
    check_design(out)
    print(f"Loaded {len(out)} runs across {out['dose'].nunique()} doses")
    return out


# ---------------------------------------------------------------------------
# Per-dose summary statistics
# ---------------------------------------------------------------------------
def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Per-dose mean, SE and 95% CI for each outcome (matches the R summary)."""
    rows = []
    for (dose, scenario), grp in results.groupby(["dose", "scenario"], sort=True):
        row = {"dose": int(dose), "scenario": scenario, "n": len(grp)}
        for col, _label in OUTCOMES.items():
            x = grp[col].dropna().to_numpy()
            mean = x.mean()
            se = x.std(ddof=1) / np.sqrt(len(x))
            short = _short(col)
            row[f"{short}_mean"] = mean
            row[f"{short}_se"] = se
            row[f"{short}_ci_low"] = mean - 1.96 * se
            row[f"{short}_ci_high"] = mean + 1.96 * se
        rows.append(row)
    return pd.DataFrame(rows).sort_values("dose").reset_index(drop=True)


def _short(col: str) -> str:
    return {
        "retention_rate": "retention",
        "avg_motivation": "motivation",
        "avg_language_cefr": "cefr",
        "cross_group_tie_ratio": "tie",
    }[col]


# ---------------------------------------------------------------------------
# OLS by hand (matches R's lm / AIC / anova exactly)
# ---------------------------------------------------------------------------
@dataclass
class OLSFit:
    beta: np.ndarray
    rss: float
    n: int
    k: int  # number of coefficients (including intercept)

    @property
    def aic(self) -> float:
        # Gaussian log-likelihood AIC, identical to stats::AIC.lm in R:
        # AIC = n*(log(2*pi)+1) + n*log(RSS/n) + 2*(k+1)   [+1 = variance param]
        n = self.n
        return n * (np.log(2 * np.pi) + 1) + n * np.log(self.rss / n) + 2 * (self.k + 1)


def ols(X: np.ndarray, y: np.ndarray) -> OLSFit:
    beta, _res, _rank, _sv = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return OLSFit(beta=beta, rss=float(resid @ resid), n=len(y), k=X.shape[1])


def nested_f_test(small: OLSFit, big: OLSFit) -> float:
    """p-value for the extra term(s) in ``big`` vs nested ``small`` (R anova)."""
    df_num = big.k - small.k
    df_den = big.n - big.k
    f = ((small.rss - big.rss) / df_num) / (big.rss / df_den)
    return float(stats.f.sf(f, df_num, df_den))


def trend_tests(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in OUTCOMES:
        d = results[["dose", col]].dropna()
        dose = d["dose"].to_numpy(dtype=float)
        y = d[col].to_numpy(dtype=float)

        tau, tau_p = stats.kendalltau(dose, y)  # tau-b, normal-approx p

        X_lin = np.column_stack([np.ones_like(dose), dose])
        X_quad = np.column_stack([np.ones_like(dose), dose, dose ** 2])
        lin = ols(X_lin, y)
        quad = ols(X_quad, y)

        # slope SE and p for the linear dose coefficient
        sigma2 = lin.rss / (lin.n - lin.k)
        cov = sigma2 * np.linalg.inv(X_lin.T @ X_lin)
        slope_se = np.sqrt(cov[1, 1])
        t_stat = lin.beta[1] / slope_se
        slope_p = 2 * stats.t.sf(abs(t_stat), lin.n - lin.k)
        r2 = 1 - lin.rss / (((y - y.mean()) ** 2).sum())

        rows.append({
            "outcome": col,
            "kendall_tau": tau,
            "kendall_pvalue": tau_p,
            "lr_slope": lin.beta[1],
            "lr_se": slope_se,
            "lr_pvalue": slope_p,
            "lr_r2": r2,
            "aic_linear": lin.aic,
            "aic_quadratic": quad.aic,
            "delta_aic": lin.aic - quad.aic,  # >0 => quadratic preferred
            "lrt_pvalue": nested_f_test(lin, quad),
            "direction": "increasing" if lin.beta[1] > 0 else "decreasing",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def make_figure(summary: pd.DataFrame, path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    n_mean = int(round(summary["n"].mean()))
    for ax, (col, label) in zip(axes.ravel(), OUTCOMES.items()):
        s = _short(col)
        ax.plot(summary["dose"], summary[f"{s}_mean"],
                color=VIRIDIS_PURPLE, lw=1.4, alpha=0.7, zorder=1)
        yerr = [summary[f"{s}_mean"] - summary[f"{s}_ci_low"],
                summary[f"{s}_ci_high"] - summary[f"{s}_mean"]]
        ax.errorbar(summary["dose"], summary[f"{s}_mean"], yerr=yerr,
                    fmt="o", color=VIRIDIS_PURPLE, capsize=3, ms=5, zorder=2)
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels(["1\n(Suboptimal)", "2", "3", "4", "5\n(Baseline)"],
                           fontsize=8)
        ax.grid(True, alpha=0.25)
    fig.supxlabel("Dose: locals per park (average)", fontsize=10)
    fig.suptitle("Dose-response of group-composition manipulation",
                 fontsize=12, fontweight="bold", x=0.5)
    fig.text(0.5, 0.935, f"Each point = mean across {n_mean} runs (95% CI)",
             ha="center", fontsize=9, color="gray")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Figure saved: {path}")


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data",
                    help="directory with per-scenario run data")
    ap.add_argument("--tab-dir", default="tables")
    ap.add_argument("--fig-dir", default="figures")
    args = ap.parse_args()

    os.makedirs(args.tab_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)

    results = load_all(args.data_dir)
    summary = summarise(results)
    summary.to_csv(os.path.join(args.tab_dir, "table_dose_response.csv"), index=False)
    print("\nPer-dose summary:")
    print(summary[["dose", "scenario", "n", "retention_mean",
                   "motivation_mean", "cefr_mean", "tie_mean"]].to_string(index=False))

    trends = trend_tests(results)
    trends.to_csv(os.path.join(args.tab_dir, "table_dose_trend_tests.csv"), index=False)
    print("\nTrend tests:")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(trends.to_string(index=False))

    make_figure(summary, os.path.join(args.fig_dir, "fig_dose_response.png"))
    print("\nDone.")


if __name__ == "__main__":
    main()
