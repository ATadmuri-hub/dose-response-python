# Cross-language check: does the Python port reproduce R?
#
# Runs exactly the calls the original thesis script makes
# (R/24_dose_response.R in github.com/ATadmuri-hub/CIM-Model):
#
#   cor.test(..., method = "kendall", exact = FALSE)
#   lm(value ~ dose)
#   lm(value ~ dose + I(dose^2))
#   AIC(); anova()
#
# on the same data the Python reads, then prints the largest relative
# difference against tables/table_dose_trend_tests.csv.
#
# Usage, after python generate_demo_data.py && python dose_response.py:
#   Rscript verify_against_r.R
#
# Base R only. No packages required.

DOSE_MAP <- c("Suboptimal Composition" = 1, "Composition2" = 2, "Composition3" = 3,
              "Composition4" = 4, "Baseline" = 5)
OUTCOMES <- c("retention_rate", "avg_motivation", "avg_language_cefr",
              "cross_group_tie_ratio")

args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args) >= 1) args[1] else "data"

runs_path <- function(scenario) file.path(data_dir, scenario, "runs.csv")
missing <- names(DOSE_MAP)[!file.exists(vapply(names(DOSE_MAP), runs_path, ""))]
if (length(missing)) {
  stop("missing runs.csv for: ", paste(missing, collapse = ", "),
       "\nRun `python generate_demo_data.py` first, or pass a data directory.")
}

all_runs <- do.call(rbind, lapply(names(DOSE_MAP), function(s) {
  d <- read.csv(runs_path(s))
  d$dose <- unname(DOSE_MAP[[s]])
  d
}))

r_results <- do.call(rbind, lapply(OUTCOMES, function(outcome) {
  d <- data.frame(dose = all_runs$dose, value = all_runs[[outcome]])
  d <- d[stats::complete.cases(d), ]

  ct  <- suppressWarnings(cor.test(d$dose, d$value, method = "kendall", exact = FALSE))
  lr  <- lm(value ~ dose, data = d)
  lrq <- lm(value ~ dose + I(dose^2), data = d)
  s   <- summary(lr)
  an  <- anova(lr, lrq)

  data.frame(
    outcome        = outcome,
    kendall_tau    = unname(ct$estimate),
    kendall_pvalue = ct$p.value,
    lr_slope       = unname(coef(lr)[2]),
    lr_se          = s$coefficients[2, 2],
    lr_pvalue      = s$coefficients[2, 4],
    lr_r2          = s$r.squared,
    aic_linear     = AIC(lr),
    aic_quadratic  = AIC(lrq),
    lrt_pvalue     = an$`Pr(>F)`[2],
    stringsAsFactors = FALSE
  )
}))

py_path <- file.path("tables", "table_dose_trend_tests.csv")
if (!file.exists(py_path)) {
  stop("no ", py_path, " to compare against. Run `python dose_response.py` first.")
}
py <- read.csv(py_path, stringsAsFactors = FALSE)

cols <- c("kendall_tau", "kendall_pvalue", "lr_slope", "lr_se", "lr_pvalue",
          "lr_r2", "aic_linear", "aic_quadratic", "lrt_pvalue")

cat(sprintf("R %s vs the Python port, same input data\n\n", getRversion()))
cat(sprintf("%-24s %14s %14s %11s\n", "statistic", "R", "Python", "rel. diff"))
cat(strrep("-", 66), "\n")

worst <- 0
for (outcome in OUTCOMES) {
  cat(sprintf("[%s]\n", outcome))
  rrow <- r_results[r_results$outcome == outcome, ]
  prow <- py[py$outcome == outcome, ]
  for (col in cols) {
    a <- as.numeric(rrow[[col]])
    b <- as.numeric(prow[[col]])
    rel <- abs(a - b) / max(abs(a), 1e-300)
    worst <- max(worst, rel)
    cat(sprintf("  %-22s %14.8g %14.8g %11.1e\n", col, a, b, rel))
  }
}

sig <- if (worst > 0) floor(-log10(worst)) else Inf
cat("\n")
cat(sprintf("Largest relative difference: %.2e\n", worst))
cat(sprintf("Agreement: at least %d significant figures\n", sig))
cat(if (sig >= 6) "PASS\n" else "FAIL: below the six significant figures the README claims\n")
if (sig < 6) quit(status = 1)
