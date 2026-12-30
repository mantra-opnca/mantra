#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/iov-lumped/model.json sh examples/models/iov-lumped/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id iov-lumped-one-compartment-oral --force
# Between-subject variability (block IIV): lognormal CL, V and Ka.
q add-structural "$m" CL 2.8 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-structural "$m" V 32.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
q add-structural "$m" Ka 1.5 --unit 1/h --individual Ka_i --mapping exponential --effect ETA_KA --block IIV --variance 0.16
# Between-occasion variability on the same clearance: one effect for each of the three weekly doses,
# with one variance and no covariance with any other effect.
q add-iov-lumped "$m" CL_IOV CL_i --block IIV --variance 0.04 --max-groups 3 \
  --trigger dose --sharing independent --before-first-boundary reject
q add-component "$m" one_compartment_linear PK --set clearance=CL_i --set volume=V_i --set absorption_rate=Ka_i \
  --set administration=extravascular_first_order
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.05:mg/L --new-residual sigma_prop=SIGMA_PROP=0.1:1 --require compiles
