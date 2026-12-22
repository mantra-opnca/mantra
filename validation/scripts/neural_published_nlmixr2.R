# Issue #448, arm A: the low-dimensional neural ODE under nlmixr2's SAEM.
#
# nlmixr2 is a different tool standing in for Monolix, which the source used and this study does not
# have. A result written here is never "the Monolix result": the two SAEM implementations differ in
# their schedules, annealing, proposals and residual-error handling. The right-hand side is the
# source's exact ReLU form, with an additive normal random effect on every weight and bias.
#
# usage: Rscript neural_published_nlmixr2.R REQUEST.json RESULT.json
# request: {values: {name: start}, random: [name], omega_sd, data: [{id, dose, time, dv}],
#           predict: [{id, dose, time}], nBurn, nEm, seed, cores, sigma_add, sigma_prop,
#           simulate_only}
suppressPackageStartupMessages({library(rxode2); library(nlmixr2); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
request <- fromJSON(args[1])
start <- unlist(request$values)
random <- as.character(request$random)
rxode2::setRxThreads(as.integer(request$cores))

# The source's four networks: a time network's input weight is -w^2 and it has no output bias.
network <- function(net, input, time) {
  w <- function(k, i) sprintf("%s_%s_%d_i", net, k, i)
  slope <- if (time) "-%s*%s" else "%s"
  units <- vapply(1:5, function(i) {
    s <- if (time) sprintf(slope, w("W1", i), w("W1", i)) else sprintf(slope, w("W1", i))
    sprintf("%s*max(0, %s*%s + %s)", w("W2", i), s, input, w("B1", i))
  }, "")
  paste(c(units, if (!time) sprintf("%s_B2_i", net)), collapse = " + ")
}
odes <- c(
  sprintf("fat <- %s", network("AT", "t", TRUE)),
  sprintf("faa <- %s", network("AA", "depot", FALSE)),
  sprintf("fcc <- %s", network("CC", "central", FALSE)),
  sprintf("fct <- %s", network("CT", "t", TRUE)),
  "d/dt(depot) <- -(DOSE*fat + faa)",
  "d/dt(central) <- DOSE*fat + faa + fcc + DOSE*fct")

dosing <- function(d) {
  first <- d[!duplicated(d$id), ]
  data.frame(ID = first$id, TIME = 0, DV = NA, AMT = first$dose, EVID = 1, CMT = "depot",
             DOSE = first$dose)
}
records <- function(d) data.frame(ID = d$id, TIME = d$time, DV = if (is.null(d$dv)) NA else d$dv,
                                  AMT = 0, EVID = 0, CMT = "central", DOSE = d$dose)
events <- function(d) {
  e <- rbind(dosing(d), records(d))
  e[order(e$ID, e$TIME, -e$EVID), ]
}
typical <- function(values, d) {
  model <- rxode2::rxode2(paste(c(sprintf("%s_i <- %s", names(values), names(values)), odes),
                                collapse = "\n"))
  s <- rxode2::rxSolve(model, params = values, events = events(d), addDosing = FALSE,
                       atol = 1e-10, rtol = 1e-10, returnType = "data.frame")
  s$central
}

result <- list(tool = "nlmixr2 SAEM (stands in for Monolix)", R = R.version.string,
               versions = lapply(c(nlmixr2 = "nlmixr2", nlmixr2est = "nlmixr2est", rxode2 = "rxode2"),
                                 function(p) as.character(packageVersion(p))))
predict_at <- as.data.frame(request$predict)
result$start_prediction <- typical(start, predict_at)

if (!isTRUE(request$simulate_only)) {
  line <- function(n) sprintf("%s <- %.17g", n, start[[n]])
  ini <- c(vapply(names(start), line, ""),
           sprintf("eta_%s ~ %.17g", random, request$omega_sd^2),
           sprintf("add_sd <- c(0, %.17g)", request$sigma_add),
           sprintf("prop_sd <- c(0, %.17g)", request$sigma_prop))
  definitions <- vapply(names(start), function(n)
    if (n %in% random) sprintf("%s_i <- %s + eta_%s", n, n, n) else sprintf("%s_i <- %s", n, n), "")
  code <- paste0("function() {\n ini({\n", paste(ini, collapse = "\n"), "\n})\n model({\n",
                 paste(c(definitions, odes, "central ~ add(add_sd) + prop(prop_sd) + combined2()"),
                       collapse = "\n"), "\n})\n}")
  clock <- proc.time()[["elapsed"]]
  fit <- tryCatch(
    nlmixr2(eval(parse(text = code)), events(as.data.frame(request$data)), est = "saem",
            control = saemControl(nBurn = request$nBurn, nEm = request$nEm, seed = request$seed,
                                  print = 0, calcTables = FALSE, logLik = FALSE, covMethod = "")),
    error = function(e) e)
  result$seconds <- proc.time()[["elapsed"]] - clock
  if (inherits(fit, "error")) {
    result$status <- "failed"
    result$reason <- conditionMessage(fit)
  } else {
    result$status <- "completed_schedule"  # a completed schedule is not a convergence test
    estimates <- fixef(fit)
    result$estimates <- as.list(estimates)
    result$omega <- as.list(diag(fit$omega))
    result$prediction <- typical(estimates[names(start)], predict_at)
  }
}
write_json(result, args[2], auto_unbox = TRUE, digits = NA, null = "null", na = "null")
