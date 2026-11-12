# Runs mrgsolve's dynamic-dosing platelet model (issue #326, validation/model_events/README.md)
# for the subjects and random effects `model_events_platelet.py` gives it, and writes what it
# captures.
#
#     Rscript model_events_platelet.R MODEL_DIR ETAS_CSV OUT_CSV SLICE SEED
#
# MODEL_DIR holds `platelet.mod` and `monitor.h`, fetched by the driver at a pinned commit of
# https://github.com/mrgsolve/dynamic-dosing (GPL-2.0; never committed here). ETAS_CSV has one row
# per subject, `ID` and `ETA1`..`ETA8` in the model's `$OMEGA` order. SLICE is `prediction` (no
# residual error: the monitor reads the prediction) or `measured` (the published residual error,
# seeded with SEED: the monitor reads the measured value). The settings are those of the
# repository's `platelets-adjust.R`: `ADJUST = 1`, `BMAX = 100`, `UNTIL = 168 * 52`, 55 weeks at
# a one-hour step.

suppressPackageStartupMessages({
  library(mrgsolve)
})

args <- commandArgs(trailingOnly = TRUE)
model_dir <- args[[1]]
etas <- read.csv(args[[2]])
out <- args[[3]]
slice <- args[[4]]
seed <- as.integer(args[[5]])

mod <- mread(file.path(model_dir, "platelet.mod"), quiet = TRUE)
mod <- param(mod, ADJUST = 1, BMAX = 100, UNTIL = 168 * 52)
mod <- update(mod, end = 168 * 55, delta = 1)
if (slice == "prediction") {
  mod <- zero_re(mod, "sigma")
}

data <- data.frame(ID = etas$ID, time = 0, amt = 0, evid = 2, cmt = 1)
data <- cbind(data, etas[, paste0("ETA", 1:8)])

set.seed(seed)
sims <- mrgsim_df(mod, data = data, etasrc = "data", obsonly = TRUE,
                  outvars = c("PLATELET", "Y", "current_dose", "hold", "epoch", "visit"))
write.csv(sims, out, row.names = FALSE)
