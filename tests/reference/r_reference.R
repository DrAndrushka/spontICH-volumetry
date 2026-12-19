# Reference values from the standard R packages for the hand-written Python statistics:
#   pROC     -> DeLong (AUC variance, paired AUC comparison)
#   logistf  -> firth_logit_fit (Firth slopes, Wald SEs, FLIC intercept)
#   mice     -> _rubin_pool (pool.scalar, with the t-based P and 95% CI)
# Data: first run .venv/bin/python tests/reference/make_reference_data.py (300 spartans, writes tests/fixtures/r_reference_data.csv).
# Writes tests/fixtures/r_reference.json, which tests/test_r_reference.py compares to Python.
# pROC and logistf are not in renv.lock; install them into a separate library and pass it:
#   Rscript tests/reference/r_reference.R ~/.local/share/r-reference-lib
args <- commandArgs(trailingOnly = TRUE)
if (length(args)) .libPaths(c(args[1], .libPaths()))
suppressPackageStartupMessages({library(pROC); library(logistf); library(mice); library(jsonlite)})

d <- read.csv("tests/fixtures/r_reference_data.csv")
out <- list(versions = list(R = paste(R.version$major, R.version$minor, sep = "."),
                            pROC = as.character(packageVersion("pROC")),
                            logistf = as.character(packageVersion("logistf")),
                            mice = as.character(packageVersion("mice"))))

# DeLong: every score oriented so larger means higher grade (direction "<").
roc_of <- function(score) roc(d$y, score, levels = c(0, 1), direction = "<", quiet = TRUE)
scores <- list(diameter = d$diameter, neg_adc = -d$adc, heterogeneous = d$heterogeneous)
out$delong <- lapply(scores, function(s) { r <- roc_of(s); list(auc = as.numeric(auc(r)), var = var(r, method = "delong")) })
cmp <- roc.test(roc_of(d$diameter), roc_of(-d$adc), method = "delong", paired = TRUE)
out$delong_compare <- list(z = unname(cmp$statistic), p = cmp$p.value)

# Firth + FLIC, tight convergence so the comparison is not limited by logistf's defaults.
ctl <- logistf.control(maxit = 500, xconv = 1e-12, gconv = 1e-12)
firth <- function(formula, data) {
  f <- logistf(formula, data = data, control = ctl, pl = FALSE)
  list(coef = unname(coef(f)), se = unname(sqrt(diag(f$var))),
       flic_intercept = unname(coef(flic(f))[1]))
}
two_by_two <- data.frame(x = rep(c(1, 1, 0, 0), c(0, 3, 52, 69)), y = rep(c(1, 0, 1, 0), c(0, 3, 52, 69)))
out$firth <- list(full = firth(y ~ diameter + adc + heterogeneous + age, d),
                  small = firth(y ~ heterogeneous + diameter, d[1:40, ]),
                  zero_cell = firth(y ~ x, two_by_two))

# Rubin's rules (same inputs as tests/test_rubin_pooling.py).
Q <- c(0.41, 0.38, 0.47, 0.35, 0.44, 0.40, 0.39, 0.46, 0.37, 0.43)
U <- c(0.20, 0.21, 0.19, 0.22, 0.20, 0.21, 0.20, 0.19, 0.22, 0.21)^2
r <- pool.scalar(Q = Q, U = U, n = 352, k = 7)
out$pool <- list(qbar = r$qbar, t = r$t, df = r$df,
                 p = 2 * pt(-abs(r$qbar / sqrt(r$t)), r$df),
                 ci_lo = r$qbar - qt(0.975, r$df) * sqrt(r$t), ci_hi = r$qbar + qt(0.975, r$df) * sqrt(r$t))

write_json(out, "tests/fixtures/r_reference.json", auto_unbox = TRUE, digits = NA, pretty = TRUE)
cat("wrote tests/fixtures/r_reference.json\n")
