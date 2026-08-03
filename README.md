# Dose-Response Trend Analysis (Python)

A Python reimplementation of the dose-response analysis from my master's thesis,
*Agent-Based Modeling of Migrant Integration Through Community Sport: Testing
Program Design Before Implementation* (Universidad Carlos III de Madrid, 2026).

The original analysis is in R (`R/24_dose_response.R` in the thesis repository).
This project ports it to Python as a self-contained, reproducible example.

## The question

The simulated program can be run at five **doses** of group composition (average
locals per park, 1 to 5). For each additional local, do the four outcomes
improve, and is the dose-response curve **linear or curved**?

| Outcome | Meaning |
|---|---|
| `retention_rate` | % of participants still active at week 52 |
| `avg_motivation` | mean motivation at week 52 |
| `avg_language_cefr` | mean host-language gain (CEFR) |
| `cross_group_tie_ratio` | share of social ties that cross migrant/local lines |

## Method

Faithful port of the thesis method:

1. **Per-dose summary** — mean, standard error, 95% CI.
2. **Kendall's tau / Mann-Kendall** trend test (distribution-free monotonicity).
3. **Linear OLS** `outcome ~ dose` (slope = effect per extra local).
4. **Quadratic OLS** `outcome ~ dose + dose^2` (curvature).
5. **AIC** comparison and a **nested F-test** for the quadratic term.

The OLS fit, the Gaussian AIC, and the nested F-test are implemented by hand with
NumPy/SciPy (no `statsmodels` dependency) and reproduce R's `lm()`, `AIC()`, and
`anova()`.

That claim is checkable rather than asserted. `verify_against_r.R` re-runs the
original R calls on the same input and prints the largest relative difference.
On the shipped data every statistic agrees to at least **eleven significant
figures**, which is double-precision round-off.

## Data and reproducibility

The real per-run data are NetLogo exports in the thesis's private `data/` tree.
This repository ships a **reconstructed** `data/`: per-run values are drawn and
then affinely rescaled so each dose's **mean and standard error match the
published summary table exactly** (`tables/published_dose_response_reference.csv`,
copied unchanged from the thesis repository).

Consequences, stated plainly:

Consequences, measured against the published thesis tables rather than asserted:

- The **per-dose summary** reproduces `published_dose_response_reference.csv`
  to 13 significant figures, i.e. round-off. This validates the loader and the
  summary code.
- The **OLS / AIC / F-test** statistics match the thesis values to **10 to 14
  significant figures**, because they depend only on the per-dose means and
  within-dose variance, and the reconstruction matches both.
- **Kendall's tau does not match**, and cannot. Tau-b depends on the within-dose
  rank ties of the *original* runs, which a reconstruction cannot reproduce.
  The shipped values differ from the thesis by 0.9% to 6.2% (for example
  0.269 against 0.286 for cross-group ties). Sign, ordering and significance are
  unaffected — every tau is positive with p far below any threshold — but the
  digits differ. For thesis-exact tau, point `--data-dir` at the real exports.

The shipped `data/` is therefore a demonstration substitute, not the original
simulator output. `generate_demo_data.py` builds it from the published table.

## Usage

```bash
pip install -r requirements.txt
python generate_demo_data.py      # build the reconstructed data/ tree
python dose_response.py           # run the analysis -> tables/ + figures/

# against the real NetLogo exports:
python dose_response.py --data-dir /path/to/thesis/data

# optional cross-check against R (base R only, no packages):
Rscript verify_against_r.R
```

Outputs:

- `tables/table_dose_response.csv` — per-dose summary statistics
- `tables/table_dose_trend_tests.csv` — Kendall, linear, quadratic, AIC, F-test
- `figures/fig_dose_response.png` — 2x2 panel with 95% CIs

The loader (`load_scenario_results`) accepts either a tidy `runs.csv` per scenario
or raw `CIM_results_*.csv` NetLogo exports; `parse_netlogo_results_file` implements
the simulator's "last canonical block wins" de-duplication rule (see the example
under `data/_example_netlogo_export/`).

## Headline finding

All four outcomes trend upward with dose: Kendall's tau is positive and
significant in every case. Three of them — retention, motivation and language
gain — increase monotonically across all five doses. Cross-group ties do not:
they climb from dose 1 to dose 4 (0.343 to 0.516) and then edge back down at
dose 5 (0.502), a drop whose 95% confidence intervals overlap.

Retention and language gain are well described by a straight line; the quadratic
term is not supported (AIC prefers the linear model, nested F-test n.s.).
Motivation and cross-group ties show significant curvature, motivation flattening
out and ties turning over at the top of the range.

The policy reading: composition matters, but for some outcomes the returns flatten
past a moderate dose rather than continuing to accumulate.

## Author and licence

Abdullah Tadmuri. Thesis model and dataset:
- Code: https://github.com/ATadmuri-hub/CIM-Model
- Dataset: https://doi.org/10.5281/zenodo.20668921

Released under the MIT Licence (see `LICENSE`). The reference table in
`tables/published_dose_response_reference.csv` and the outputs derived from it
come from my own thesis work, cited above.
