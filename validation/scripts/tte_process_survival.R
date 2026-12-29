# The curves of `tte_process_evidence.py`'s arms by R's `survival` (issue #401):
#   Rscript tte_process_survival.R INPUT.json OUTPUT.json
suppressPackageStartupMessages({library(survival); library(jsonlite)})
paths <- commandArgs(trailingOnly = TRUE)
input <- fromJSON(paths[1], simplifyVector = TRUE)
at <- input$times
read <- function(fit, what) summary(fit, times = at, extend = TRUE)[[what]]
out <- list(survival = as.character(packageVersion("survival")), r = R.version.string)
for (arm in c("entrant", "origin")) {
  d <- input$arms[[arm]]
  out$arms[[arm]]$event_free <- read(survfit(Surv(entry, time, event) ~ 1, d), "surv")
}
d <- input$arms$causes
fit <- survfit(Surv(time, factor(cause, 0:2)) ~ 1, d)
p <- summary(fit, times = at, extend = TRUE)$pstate
out$arms$causes <- list(background = p[, 2], drug = p[, 3])
for (arm in c("recurrent_total", "recurrent_gap")) {
  d <- input$arms[[arm]]
  out$arms[[arm]]$count <- read(survfit(Surv(start, stop, event) ~ 1, d, id = id), "cumhaz")
}
d <- input$arms$assessed
d$high[is.na(d$high)] <- Inf
out$arms$assessed$event_free <- read(survfit(Surv(low, high, type = "interval2") ~ 1, d), "surv")
write_json(out, paths[2], digits = NA, auto_unbox = TRUE)
