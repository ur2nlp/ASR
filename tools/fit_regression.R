# Fit a negative binomial GLMM of per-utterance errors, offset by reference length.
#
# errors_i ~ NB2(mu_i, theta). Length enters one of two ways (spec `length:`):
# - `offset` (default): log(mu_i) = log(ref_words_i) + z_i, so exp(z_i) is the expected errors
#   per reference word (expected WER); the offset is added here, never in the spec formula.
# - `predictor`: log(mu_i) = z_i with the formula's own length term, e.g. `log_length`
#   (log(ref_words / median), from tools/regression_frame.py), whose coefficient is the
#   elasticity of errors in length (1 = proportional). No offset is added.
# Either way exp(coefficient) is a rate ratio on expected errors at a given length.
#
# Inputs: the frame from tools/regression_frame.py and a YAML spec:
#   name: nb_example
#   formula: errors ~ exposure_within + exposure_between + transcriber + (1 | dyad/session)
#   lrt_terms: [transcriber, "a + I(a^2)"]      # likelihood-ratio test per term or group of
#                                               # terms, dropped together (optional)
#   factors: [transcriber, sample_rate]         # columns read as factors (optional; default
#                                               # DEFAULT_FACTORS)
#   reference_levels: {transcriber: a5761223}   # optional baseline levels
#   drop_missing: [floor_snr_db]                # drop rows blank in these columns (optional)
#   exclude: {transcriber: ["03915886"]}        # drop rows with these values (optional)
#   length: predictor                           # offset (default) or predictor
#
# Outputs, in --output-dir: coefficients.csv (Wald estimates, rate ratios, 95% CIs),
# random_effects.csv, lrt.csv, summary.json (fit statistics, convergence, DHARMa tests),
# dharma.png and model.rds. Run in the asr-r env (environment-r.yml):
#   Rscript tools/fit_regression.R --frame outputs/regression/frame.csv \
#     --spec configs/regression/<spec>.yaml --output-dir outputs/regression/fits/<spec>
# --optimizer picks the optimizer for the fit and its LRT refits: nlminb (glmmTMB's default),
# bfgs (optim's BFGS) or nelder-mead (optim's Nelder-Mead). It is not part of the model, so it
# is an argument rather than a spec option; try another when a variance at the boundary leaves
# the covariance matrix non-finite (summary.json: standard_errors_finite).
# With --dry-run, nothing is fitted: the spec is checked against the frame (exclusions, the
# formula's variables, missing values, factor levels) and the result is printed.

suppressPackageStartupMessages({
  library(glmmTMB)
  library(DHARMa)
  library(yaml)
  library(jsonlite)
})

DEFAULT_FACTORS <- c(
  "fold", "session", "dyad", "recording", "transcriber", "batch", "sample_rate",
  "bandwidth_class", "is_long_span_piece"
)
SEED <- 1
DHARMA_SIMULATIONS <- 250

parse_args <- function(argv) {
  # read --key value pairs (and bare --flags, as TRUE) into a named list
  args <- list()
  index <- 1
  while (index <= length(argv)) {
    key <- gsub("-", "_", sub("^--", "", argv[index]))
    has_value <- index < length(argv) && !startsWith(argv[index + 1], "--")
    if (has_value) {
      args[[key]] <- argv[index + 1]
      index <- index + 2
    } else {
      args[[key]] <- TRUE
      index <- index + 1
    }
  }
  required_args <- c("frame", "spec")
  if (is.null(args$dry_run)) required_args <- c(required_args, "output_dir")
  for (required in required_args) {
    if (is.null(args[[required]])) stop("missing --", gsub("_", "-", required))
  }
  args
}

read_frame <- function(path, spec) {
  frame <- read.csv(path, stringsAsFactors = FALSE, na.strings = c(""))
  factors <- if (is.null(spec$factors)) DEFAULT_FACTORS else unlist(spec$factors)
  for (column in intersect(factors, names(frame))) {
    frame[[column]] <- factor(frame[[column]])
  }
  for (column in names(spec$exclude)) {
    values <- as.character(unlist(spec$exclude[[column]]))
    unknown <- setdiff(values, as.character(frame[[column]]))
    if (length(unknown) > 0) {
      stop("exclude ", column, ": no rows with ", paste(unknown, collapse = ", "))
    }
    before <- nrow(frame)
    frame <- frame[!(as.character(frame[[column]]) %in% values), ]
    message(sprintf("exclude %s %s: %d rows dropped", column, paste(values, collapse = ","),
                    before - nrow(frame)))
  }
  for (column in unlist(spec$drop_missing)) {
    before <- nrow(frame)
    frame <- frame[!is.na(frame[[column]]), ]
    message(sprintf("drop_missing %s: %d rows dropped", column, before - nrow(frame)))
  }
  # drop the excluded levels from the factors before choosing baselines
  frame <- droplevels(frame)
  for (column in names(spec$reference_levels)) {
    frame[[column]] <- relevel(frame[[column]], ref = spec$reference_levels[[column]])
  }
  frame
}

model_formula <- function(formula_text, length_mode) {
  # add the length offset to the spec's formula, or check that it has its own length term
  formula <- as.formula(formula_text)
  if (any(grepl("offset", deparse(formula)))) stop("the spec formula must not set an offset")
  if (length_mode == "offset") {
    return(update(formula, . ~ . + offset(log(ref_words))))
  }
  if (length_mode != "predictor") stop("length must be offset or predictor, not ", length_mode)
  if (!any(grepl("length|ref_words", all.vars(formula)))) {
    stop("length: predictor needs a length term (e.g. log_length) in the formula")
  }
  formula
}

coefficient_table <- function(fit) {
  table <- summary(fit)$coefficients$cond
  estimate <- table[, "Estimate"]
  standard_error <- table[, "Std. Error"]
  data.frame(
    term = rownames(table),
    estimate = estimate,
    std_error = standard_error,
    z = table[, "z value"],
    p = table[, "Pr(>|z|)"],
    rate_ratio = exp(estimate),
    rate_ratio_lower = exp(estimate - qnorm(0.975) * standard_error),
    rate_ratio_upper = exp(estimate + qnorm(0.975) * standard_error),
    row.names = NULL
  )
}

random_effect_table <- function(fit) {
  rows <- list()
  for (group in names(VarCorr(fit)$cond)) {
    standard_deviations <- attr(VarCorr(fit)$cond[[group]], "stddev")
    rows[[group]] <- data.frame(
      group = group,
      term = names(standard_deviations),
      sd = unname(standard_deviations)
    )
  }
  do.call(rbind, rows)
}

maximized_log_likelihood <- function(fit) {
  # the maximized log-likelihood, from the optimizer's objective; logLik() returns NA whenever
  # the Hessian is not positive-definite, which happens when a variance sits at zero (the
  # likelihood is flat in it) even though the maximum itself is fine
  -fit$fit$objective
}

OPTIMIZERS <- list(
  nlminb = glmmTMBControl(),
  bfgs = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS")),
  "nelder-mead" = glmmTMBControl(optimizer = optim, optArgs = list(method = "Nelder-Mead"))
)

likelihood_ratio_tests <- function(fit, formula, frame, terms, control) {
  # refit without each term (all of a factor's levels at once) and compare maximized
  # log-likelihoods; refit explicitly rather than with update(), which re-evaluates the
  # original call outside this function. A reduced fit with a non-positive-definite Hessian is
  # still tested (the test needs only the maximum, not the curvature) if it converged and its
  # log-likelihood is not above the full model's, which a nested model's cannot be; otherwise
  # its row is NA. reduced_converged and reduced_pd_hessian record which case applied.
  full_log_likelihood <- maximized_log_likelihood(fit)
  full_parameters <- length(fit$fit$par)
  rows <- list()
  for (term in terms) {
    # parenthesized, so a group such as "a + I(a^2)" is dropped as a whole
    reduced_formula <- update(formula, as.formula(paste0(". ~ . - (", term, ")")))
    reduced <- glmmTMB(reduced_formula, data = frame, family = nbinom2, control = control)
    reduced_converged <- reduced$fit$convergence == 0
    reduced_pd_hessian <- isTRUE(reduced$sdr$pdHess)
    df <- full_parameters - length(reduced$fit$par)
    chisq <- 2 * (full_log_likelihood - maximized_log_likelihood(reduced))
    # allow optimizer tolerance below zero (an unchanged likelihood), not a reduced model
    # that genuinely beats the full one
    usable <- reduced_converged && chisq > -1e-6
    if (!usable) {
      warning("LRT for ", term, ": reduced fit unusable (converged ", reduced_converged,
              ", chisq ", signif(chisq, 4), "); reported as NA")
      chisq <- NA_real_
    }
    rows[[term]] <- data.frame(
      term = term,
      df = df,
      chisq = if (is.na(chisq)) NA_real_ else max(chisq, 0),
      p = if (is.na(chisq)) NA_real_ else pchisq(max(chisq, 0), df, lower.tail = FALSE),
      reduced_converged = reduced_converged,
      reduced_pd_hessian = reduced_pd_hessian
    )
  }
  if (length(rows) == 0) {
    return(data.frame(term = character(), df = numeric(), chisq = numeric(), p = numeric(),
                      reduced_converged = logical(), reduced_pd_hessian = logical()))
  }
  do.call(rbind, rows)
}

dharma_checks <- function(fit, output_dir) {
  # simulated-residual diagnostics (conditional on the fitted random effects, DHARMa >= 0.5)
  set.seed(SEED)
  residuals <- simulateResiduals(fit, n = DHARMA_SIMULATIONS)
  png(file.path(output_dir, "dharma.png"), width = 1400, height = 700)
  plot(residuals)
  dev.off()
  uniformity <- testUniformity(residuals, plot = FALSE)
  dispersion <- testDispersion(residuals, plot = FALSE)
  zeros <- testZeroInflation(residuals, plot = FALSE)
  outliers <- testOutliers(residuals, plot = FALSE, type = "bootstrap")
  list(
    uniformity_ks_p = unname(uniformity$p.value),
    dispersion_ratio = unname(dispersion$statistic),
    dispersion_p = unname(dispersion$p.value),
    zero_inflation_ratio = unname(zeros$statistic),
    zero_inflation_p = unname(zeros$p.value),
    # two-sided: compare the frequencies to see whether there are too many or too few
    outliers_p = unname(outliers$p.value),
    outlier_frequency = unname(outliers$estimate),
    outlier_frequency_expected = as.numeric(sub(".*expected: ([0-9.e-]+).*", "\\1",
                                               names(outliers$estimate)))
  )
}

dry_run <- function(frame, formula, spec) {
  # check that the spec can be fitted on the frame, and describe what it would fit on
  variables <- all.vars(formula)
  missing_columns <- setdiff(variables, names(frame))
  if (length(missing_columns) > 0) {
    stop("formula variables not in the frame: ", paste(missing_columns, collapse = ", "))
  }
  cat("formula:", deparse1(formula), "\n")
  cat("rows after exclusions:", nrow(frame), "\n")
  for (variable in variables) {
    values <- frame[[variable]]
    missing <- sum(is.na(values))
    if (is.factor(values)) {
      counts <- table(values)
      cat(sprintf("  %-22s factor, %d levels (baseline %s), %d missing; smallest level %s (%d)\n",
                  variable, nlevels(values), levels(values)[1], missing,
                  names(which.min(counts)), min(counts)))
    } else {
      quantiles <- quantile(values, c(0, 0.01, 0.5, 0.99, 1), na.rm = TRUE)
      cat(sprintf(
        "  %-22s numeric, %d missing; min %.3g, 1%% %.3g, median %.3g, 99%% %.3g, max %.3g\n",
        variable, missing, quantiles[1], quantiles[2], quantiles[3], quantiles[4], quantiles[5]
      ))
    }
  }
  complete <- complete.cases(frame[, variables, drop = FALSE])
  cat("rows a fit would use (complete cases):", sum(complete), "\n")
  for (term in unlist(spec$lrt_terms)) {
    reduced <- update(formula, as.formula(paste0(". ~ . - (", term, ")")))
    cat("LRT", term, "-> reduced:", deparse1(reduced), "\n")
  }
}

main <- function() {
  args <- parse_args(commandArgs(trailingOnly = TRUE))
  spec <- yaml::read_yaml(args$spec)
  frame <- read_frame(args$frame, spec)
  length_mode <- if (is.null(spec$length)) "offset" else spec$length
  formula <- model_formula(spec$formula, length_mode)
  if (isTRUE(args$dry_run)) {
    dry_run(frame, formula, spec)
    return(invisible(NULL))
  }
  dir.create(args$output_dir, recursive = TRUE, showWarnings = FALSE)
  message("fitting ", deparse1(formula), " on ", nrow(frame), " rows")

  started <- Sys.time()
  optimizer <- if (is.null(args$optimizer)) "nlminb" else args$optimizer
  if (!optimizer %in% names(OPTIMIZERS)) {
    stop("--optimizer must be one of: ", paste(names(OPTIMIZERS), collapse = ", "))
  }
  control <- OPTIMIZERS[[optimizer]]
  fit <- glmmTMB(formula, data = frame, family = nbinom2, control = control)
  fit_seconds <- as.numeric(difftime(Sys.time(), started, units = "secs"))

  write.csv(coefficient_table(fit), file.path(args$output_dir, "coefficients.csv"),
            row.names = FALSE)
  write.csv(random_effect_table(fit), file.path(args$output_dir, "random_effects.csv"),
            row.names = FALSE)
  write.csv(likelihood_ratio_tests(fit, formula, frame, unlist(spec$lrt_terms), control),
            file.path(args$output_dir, "lrt.csv"), row.names = FALSE)

  summary_record <- list(
    name = spec$name,
    formula = deparse1(formula),
    family = "nbinom2",
    length = length_mode,
    rows = nrow(frame),
    log_likelihood = as.numeric(logLik(fit)),
    aic = AIC(fit),
    bic = BIC(fit),
    theta = sigma(fit),
    converged = fit$fit$convergence == 0,
    positive_definite_hessian = fit$sdr$pdHess,
    # pdHess can be TRUE while the covariance matrix is still NaN, when a variance sits so
    # close to zero that inverting the Hessian breaks down numerically
    standard_errors_finite = all(is.finite(sqrt(diag(vcov(fit)$cond)))),
    optimizer = optimizer,
    fit_seconds = fit_seconds,
    glmmtmb_version = as.character(packageVersion("glmmTMB")),
    dharma = dharma_checks(fit, args$output_dir)
  )
  write_json(summary_record, file.path(args$output_dir, "summary.json"),
             auto_unbox = TRUE, pretty = TRUE, digits = NA)
  saveRDS(fit, file.path(args$output_dir, "model.rds"))
  message("wrote ", args$output_dir)
}

main()
