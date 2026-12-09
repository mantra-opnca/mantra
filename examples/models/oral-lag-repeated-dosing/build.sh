#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/oral-lag-repeated-dosing/model.json sh examples/models/oral-lag-repeated-dosing/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id oral-lag-repeated-dosing --force
# Disposition and absorption (time in h, amounts in mg), each with an independent log-normal between-subject
# effect: one subject-level block whose declared block-diagonal structure keeps every covariance at a
# structural zero (without it a declared 0 is only a starting value).
q add-structural "$m" CL 5.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-structural "$m" V 50.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
q add-structural "$m" KA 1.0 --unit 1/h --individual KA_i --mapping exponential --effect ETA_KA --block IIV --variance 0.09
q add-structural "$m" TLAG 0.5 --unit h --individual TLAG_i --mapping exponential --effect ETA_TLAG --block IIV --variance 0.04
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/random_effects/0/structure","value":{"kind":"block_diagonal","blocks":[["ETA_CL"],["ETA_V"],["ETA_KA"],["ETA_TLAG"]]}}]'
q add-component "$m" one_compartment_linear PK --set clearance=CL_i --set volume=V_i \
  --set administration=extravascular_first_order --set absorption_rate=KA_i
# Every dose's lag is the model's: the dose record carries none.
q set-dose-value "$m" lag --source individual:TLAG_i
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.05:mg/L:nonnegative \
  --new-residual sigma_prop=SIGMA_PROP=0.1:1:nonnegative --require compiles
