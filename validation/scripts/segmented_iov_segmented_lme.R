# Segmented mixed model with a random changepoint (Muggeo et al. 2014) by the CRAN package
# `segmented`, for the segmented IOV comparison (issue #293,
# validation/scripts/segmented_iov_segmented_lme.py). Reads a CSV of `id, t, y`, fits
#
#   y_ij = b0 + (b1 + u_i) t_ij + (delta + d_i) (t_ij - psi_i)_+ + e_ij,  psi_i = psi + g_i,
#
# with (u_i, d_i) correlated and g_i independent of them, and writes a JSON of its estimates.
#
#   Rscript segmented_iov_segmented_lme.R LIB DATA.csv OUT.json

args <- commandArgs(trailingOnly = TRUE)
lib <- args[[1]]
suppressPackageStartupMessages({
  library(nlme)
  library(segmented, lib.loc = lib)
  library(jsonlite)
})
data <- read.csv(args[[2]])
data$id <- factor(data$id)
result <- tryCatch({
  start <- lme(y ~ t, random = list(id = pdSymm(~ 0 + t)), data = data,
               control = lmeControl(opt = "optim"))
  fit <- segmented(start, ~ t, psi = 7.5,
                   random = list(id = pdBlocked(list(pdSymm(~ 0 + t + U), pdSymm(~ G0 - 1)))),
                   control = seg.control(display = FALSE), data = data)
  inner <- fit$lme.fit
  fixed <- fixef(inner)
  random <- ranef(inner)
  covariance <- getVarCov(inner)
  slopes <- as.matrix(covariance)
  names <- rownames(slopes)
  psi_fixed <- unname(fixed[["G0"]])
  list(
    converged = TRUE,
    intercept = unname(fixed[["(Intercept)"]]),
    slope = unname(fixed[["t"]]),
    slope_difference = unname(fixed[["U"]]),
    psi = psi_fixed,
    slope_variance = unname(slopes["t", "t"]),
    difference_variance = unname(slopes["U", "U"]),
    slope_difference_covariance = unname(slopes["t", "U"]),
    psi_variance = unname(slopes["G0", "G0"]),
    sigma = inner$sigma,
    log_likelihood = as.numeric(logLik(inner)),
    subject_psi = setNames(as.list(psi_fixed + random[, "G0"]), rownames(random)),
    package_version = as.character(packageVersion("segmented", lib.loc = lib))
  )
}, error = function(e) list(converged = FALSE, error = conditionMessage(e)))
writeLines(toJSON(result, auto_unbox = TRUE, digits = NA), args[[3]])
