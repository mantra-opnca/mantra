# Issue #207, the multinma comparator: multinma's own integration points for each arm's joint law
# of weight and the two subject effects, pushed through the Emax mean written here, in R.
#
#   Rscript aggregate_integration_multinma.R ARMS.csv OUT.csv
#
# ARMS.csv has one row per (cell, arm, budget): the law's parameters and the model's values.
# OUT.csv repeats it with the mean and second moment of the individual mean over the points.
# No Stan model is compiled or sampled: only `add_integration()` is called.
arguments <- commandArgs(trailingOnly = TRUE)
if (!requireNamespace("multinma", quietly = TRUE)) {
  stop("the R package multinma is not installed; this comparator needs it")
}
suppressMessages(library(multinma))
arms <- read.csv(arguments[[1]], stringsAsFactors = FALSE)
out <- arms
out$mean <- NA_real_
out$second <- NA_real_
for (i in seq_len(nrow(arms))) {
  a <- arms[i, ]
  # multinma refuses a study of one arm; the second arm repeats the first and is not read.
  row <- data.frame(study = "S", trt = c("T", "U"), y = 0, se = 1, n = a$n)
  network <- set_agd_arm(row, study = study, trt = trt, y = y, se = se, sample_size = n)
  network <- add_integration(
    network,
    wt = distr(qlnorm, meanlog = a$wt_mean, sdlog = a$wt_sd),
    eta_emax = distr(qnorm, mean = 0, sd = sqrt(a$var_emax)),
    eta_ed50 = distr(qnorm, mean = 0, sd = sqrt(a$var_ed50)),
    cor = diag(3), n_int = as.integer(a$budget)
  )
  wt <- network$agd_arm$.int_wt[[1]]
  ed50 <- a$ED50 * (wt / 70)^a$THETA_WT * exp(network$agd_arm$.int_eta_ed50[[1]])
  m <- a$E0 + a$EMAX * exp(network$agd_arm$.int_eta_emax[[1]]) * a$dose / (ed50 + a$dose)
  out$mean[i] <- mean(m)
  out$second[i] <- mean(m * m)
}
out$multinma_version <- as.character(packageVersion("multinma"))
write.csv(format(out, digits = 17), arguments[[2]], row.names = FALSE, quote = FALSE)
