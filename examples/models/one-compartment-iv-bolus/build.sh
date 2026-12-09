#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/one-compartment-iv-bolus/model.json sh examples/models/one-compartment-iv-bolus/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id one-compartment-iv-bolus --force
# Clearance and volume, each with a log-normal between-subject effect (time in h, amounts in mg).
q add-structural "$m" CL 5.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-structural "$m" V 50.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
q add-component "$m" one_compartment_linear PK --set clearance=CL_i --set volume=V_i --set administration=iv_bolus
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood proportional_normal --new-residual sigma_prop=SIGMA_PROP=0.1:1 --require compiles
