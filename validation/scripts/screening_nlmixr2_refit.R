#!/usr/bin/env Rscript
# Refit one screening candidate with nlmixr2's FOCEI estimator (issue #50, the external comparison).
#
#     Rscript validation/scripts/screening_nlmixr2_refit.R SPEC.json DATA.csv OUT.json
#
# SPEC names the structure (one_cpt_iv, one_cpt_oral, two_cpt_iv, three_cpt_iv), the fixed
# effects' starting values, the random effects by the parameter they act on, the Omega block
# and the residual error; DATA is the replicate's events as ID,TIME,DV,EVID,AMT,CMT,MDV. OUT
# records the objective function value nlmixr2 reports (`objf`, the FOCEI -2 log-likelihood
# without additive constants), the estimates, the seconds and any error. FOCEI is a different
# estimator from `LaplaceContinuous`; the comparison is labeled, never pooled.
suppressPackageStartupMessages({
  library(jsonlite)
  library(nlmixr2)
})
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) stop("usage: SPEC.json DATA.csv OUT.json")
spec <- fromJSON(args[1], simplifyVector = FALSE)
data <- read.csv(args[2], stringsAsFactors = FALSE)
# The data file is the FeRx-style one (`.` for a missing DV or AMT); nlmixr2 wants numbers.
for (column in c("DV", "AMT", "RATE")) data[[column]] <- suppressWarnings(as.numeric(as.character(data[[column]])))
out <- list(spec = spec$id, structure = spec$structure)
started <- proc.time()[["elapsed"]]
tryCatch({
  theta <- spec$theta  # named list, natural values
  etas <- spec$etas    # list of {effect, parameter}
  omega <- spec$omega  # matrix (list of rows) in the order of `etas`
  err <- spec$error    # {kind, add, prop}
  pname <- function(p) paste0("t", tolower(p))
  ini_lines <- c()
  for (p in names(theta)) ini_lines <- c(ini_lines, sprintf("%s <- log(%.17g)", pname(p), theta[[p]]))
  if (length(etas) > 0) {
    enames <- vapply(etas, function(e) paste0("eta.", tolower(e$parameter)), character(1))
    off_diagonal <- FALSE
    n <- length(etas)
    if (n > 1) for (i in 2:n) for (j in 1:(i - 1)) if (omega[[i]][[j]] != 0) off_diagonal <- TRUE
    if (!off_diagonal) {
      for (i in seq_len(n)) ini_lines <- c(ini_lines, sprintf("%s ~ %.17g", enames[i], omega[[i]][[i]]))
    } else {
      lower <- c()
      for (i in seq_len(n)) for (j in 1:i) lower <- c(lower, sprintf("%.17g", omega[[i]][[j]]))
      ini_lines <- c(ini_lines, sprintf("%s ~ c(%s)", paste(enames, collapse = " + "), paste(lower, collapse = ", ")))
    }
  } else {
    enames <- character(0)
  }
  if (err$kind %in% c("additive_normal", "combined_normal")) ini_lines <- c(ini_lines, sprintf("add.sd <- %.17g", err$add))
  if (err$kind %in% c("proportional_normal", "combined_normal")) ini_lines <- c(ini_lines, sprintf("prop.sd <- %.17g", err$prop))
  eta_of <- function(p) {
    for (e in etas) if (e$parameter == p) return(paste0(" + eta.", tolower(p)))
    ""
  }
  model_lines <- c()
  rename <- list(CL = "cl", V = "v", Ka = "ka", Q = "q", VP = "vp", Q2 = "q2", VP2 = "vp2")
  for (p in names(theta)) model_lines <- c(model_lines, sprintf("%s <- exp(%s%s)", rename[[p]], pname(p), eta_of(p)))
  error_expr <- switch(err$kind,
    additive_normal = "add(add.sd)",
    proportional_normal = "prop(prop.sd)",
    combined_normal = "add(add.sd) + prop(prop.sd)",
    stop(paste("residual", err$kind)))
  model_lines <- c(model_lines, sprintf("linCmt() ~ %s", error_expr))
  text <- sprintf("function() {\n  ini({\n    %s\n  })\n  model({\n    %s\n  })\n}",
                  paste(ini_lines, collapse = "\n    "), paste(model_lines, collapse = "\n    "))
  out$model_text <- text
  f <- eval(parse(text = text))
  fit <- suppressMessages(suppressWarnings(nlmixr2(f, data, est = "focei",
    control = foceiControl(print = 0, covMethod = "", addProp = "combined2"))))
  out$objf <- as.numeric(fit$objf)
  out$ofv_kind <- "nlmixr2 focei objf (-2 log-likelihood without additive constants)"
  out$converged <- is.finite(out$objf)
  out$message <- tryCatch(paste(as.character(fit$message), collapse = "; "), error = function(e) "")
  est <- as.list(fit$theta)
  out$estimates <- est
  out$omega <- tryCatch(as.list(as.data.frame(fit$omega)), error = function(e) NULL)
  out$nlmixr2_version <- as.character(packageVersion("nlmixr2"))
  out$rxode2_version <- as.character(packageVersion("rxode2"))
}, error = function(e) {
  out$error <<- conditionMessage(e)
  out$converged <<- FALSE
})
out$seconds <- proc.time()[["elapsed"]] - started
out$r_version <- R.version.string
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"), args[3])
