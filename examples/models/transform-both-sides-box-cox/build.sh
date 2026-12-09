#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/transform-both-sides-box-cox/model.json \
#     sh examples/models/transform-both-sides-box-cox/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id transform-both-sides-box-cox --force
# One-compartment oral PK (time in h, amounts in mg, concentrations in mg/L), lognormal IIV on CL and V.
q add-structural "$m" CL 4.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-structural "$m" V 20.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
q add-parameter "$m" Ka 1.2 --unit 1/h
q add-individual "$m" Ka_i --unit 1/h --expression "Ka"
q add-component "$m" one_compartment_linear PK --set clearance=CL_i --set volume=V_i \
  --set absorption_rate=Ka_i --set administration=extravascular_first_order
# Residual: Box-Cox transform of both observation and prediction, g(x) = (x^LAMBDA - 1) / LAMBDA,
# with an additive normal error of SD SIGMA_TBS on the transformed scale.
q add-parameter "$m" LAMBDA 0.3 --unit 1 --domain real --role residual
q add-parameter "$m" SIGMA_TBS 0.2 --unit 1 --domain nonnegative --role residual
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood-json '{"kind":"transform_both_sides","transform":{"kind":"box_cox","lambda":"LAMBDA"},"error":{"kind":"additive_normal","sigma_add":"SIGMA_TBS"}}' \
  --require compiles
