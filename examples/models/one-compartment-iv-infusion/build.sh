#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/one-compartment-iv-infusion/model.json sh examples/models/one-compartment-iv-infusion/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id one-compartment-iv-infusion --force
# Clearance and volume with log-normal between-subject effects (time in h, amounts in mg).
q add-structural "$m" CL 3.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-structural "$m" V 30.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
# The component accepts only infusions: each dose record carries its own rate or duration.
q add-component "$m" one_compartment_linear PK --set clearance=CL_i --set volume=V_i --set administration=infusion
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.2:mg/L:nonnegative \
  --new-residual sigma_prop=SIGMA_PROP=0.1:1:nonnegative --require compiles
