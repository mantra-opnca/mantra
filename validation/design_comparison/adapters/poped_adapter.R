# PopED adapter for the design comparison (issue #49).
#
#   Rscript poped_adapter.R TRANSLATION.json OUTPUT.json
#
# TRANSLATION.json is written by validation/scripts/design_comparison_evidence.py from a mantra model
# package and request (the adapter reads no mantra file itself): the one-compartment first-order
# absorption model in closed form, exponential inter-individual variability, the residual error, one
# group, and the tasks. For each task it reports PopED's FIM (in PopED's own parameterization: fixed
# effects natural, IIV variances `d` and covariances `D[i,j]`, residual variances `sig_*`), its
# objective (`ofv_calc_type = 4`, ln det FIM), the objective's gradient in the sampling times
# (`gradofv_xt`, PopED's own, internal to 0.7.0), and, when asked, PopED's optimized times
# (`poped_optim`). A task may override PopED's finite-difference steps (`hm1`, `hm2`, `hlf`, `hlg`,
# `hle`, `hgd`): the study reruns each comparison with every step ten times larger, PopED's own estimate
# of its finite-difference error, and a step study of `hlf`. Every setting that shapes a number is
# echoed in the output.
suppressMessages({
  library(PopED)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
tr <- fromJSON(args[1], simplifyVector = TRUE)

ff <- function(model_switch, xt, parameters, poped.db) {
  with(as.list(parameters), {
    k <- CL / V
    y <- DOSE * KA / (V * (KA - k)) * (exp(-k * xt) - exp(-KA * xt))
    list(f = y, poped.db = poped.db)
  })
}
fg <- function(x, a, bpop, b, bocc) {
  c(CL = bpop[1] * exp(b[1]), V = bpop[2] * exp(b[2]), KA = bpop[3] * exp(b[3]), DOSE = a[1])
}

database <- function(times, fim_type, steps = list()) {
  omega <- tr$omega
  residual <- tr$residual
  if (residual$kind == "combined_normal") {
    error <- feps.add.prop
    sigma <- c(prop = residual$sigma_prop^2, add = residual$sigma_add^2)
  } else if (residual$kind == "additive_normal") {
    error <- feps.add
    sigma <- c(add = residual$sigma^2)
  } else {
    stop("unsupported residual error: ", residual$kind)
  }
  covd <- c(omega[2, 1], omega[3, 1], omega[3, 2])
  extra <- if (isTRUE(tr$estimate_covariances)) list(covd = covd, notfixed_covd = c(1, 1, 1)) else list()
  do.call(create.poped.database, c(list(
    ff_fun = ff, fg_fun = fg, fError_fun = error,
    bpop = c(CL = tr$parameters$CL, V = tr$parameters$V, KA = tr$parameters$KA),
    d = c(CL = omega[1, 1], V = omega[2, 2], KA = omega[3, 3]),
    sigma = sigma, notfixed_sigma = rep(1, length(sigma)),
    groupsize = tr$group_size, xt = times, minxt = tr$horizon[1], maxxt = tr$horizon[2],
    a = c(DOSE = tr$dose), iFIMCalculationType = fim_type), extra, steps))
}

results <- list()
for (i in seq_len(nrow(tr$tasks))) {
  task <- tr$tasks[i, ]
  times <- unlist(task$times)
  # Step overrides are columns of the task table, NA where the task keeps PopED's default.
  names_of_steps <- intersect(c("hm1", "hm2", "hlf", "hlg", "hle", "hgd"), names(task))
  steps <- as.list(task[names_of_steps])
  steps <- lapply(steps[!vapply(steps, function(x) is.na(x), logical(1))], as.double)
  db <- database(times, task$fim_type, steps)
  e <- evaluate_design(db)
  p <- db$parameters$param.pt.val
  gradient <- PopED:::gradofv_xt(db$design$model_switch, matrix(1, 1, length(times)), db$design$groupsize,
    db$design$ni, db$design$xt, db$design$x, db$design$a, p$bpop, p$d, db$parameters$sigma, p$docc, db)
  out <- list(labels = rownames(e$fim), fim = unname(e$fim), ofv = e$ofv,
              gradient = as.numeric(gradient$ofv_grad),
              steps = lapply(c(hm1 = "hm1", hm2 = "hm2", hlf = "hlf", hlg = "hlg", hle = "hle", hgd = "hgd"),
                             function(k) db$settings[[k]]))
  if (isTRUE(task$optimize)) {
    set.seed(task$seed)
    o <- poped_optim(db, opt_xt = TRUE, parallel = FALSE, out_file = nullfile(), trace = 0)
    out$optimized_times <- sort(as.numeric(o$poped.db$design$xt))
    out$optimized_ofv <- o$ofv
    out$optimizer <- "poped_optim (default methods ARS, BFGS, LS)"
  }
  results[[task$id]] <- out
}
s <- database(unlist(tr$tasks$times[[1]]), 0)$settings
output <- list(
  tool = "PopED", version = as.character(packageVersion("PopED")), r_version = R.version.string,
  settings = list(ofv_calc_type = s$ofv_calc_type, m1_switch = s$m1_switch, m2_switch = s$m2_switch,
                  hle_switch = s$hle_switch, gradff_switch = s$gradff_switch, gradfg_switch = s$gradfg_switch,
                  default_steps = list(hm1 = s$hm1, hm2 = s$hm2, hlf = s$hlf, hlg = s$hlg, hle = s$hle, hgd = s$hgd)),
  results = results)
writeLines(toJSON(output, auto_unbox = TRUE, digits = NA, pretty = TRUE), args[2])
