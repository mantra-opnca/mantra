#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/iov-occasions/model.json sh examples/models/iov-occasions/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id iov-occasions-one-compartment-oral --force
# Between-subject variability (block IIV): lognormal CL, V and Ka.
q add-structural "$m" CL 2.8 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-structural "$m" V 32.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
q add-structural "$m" Ka 1.5 --unit 1/h --individual Ka_i --mapping exponential --effect ETA_KA --block IIV --variance 0.16
# Between-occasion variability (block IOV): one fresh draw of KAPPA_CL and KAPPA_KA at every dose.
q add-effect "$m" KAPPA_CL --block IOV --variance 0.04
q add-effect "$m" KAPPA_KA --block IOV --variance 0.09
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/random_effects/1/level","value":{"occasion":{
  "trigger":{"kind":"dose"},"sharing":{"mode":"independent"},"before_first_boundary":"reject"}}}]'
q set-expression "$m" CL_i --expression "CL * exp(ETA_CL + KAPPA_CL)"
q set-expression "$m" Ka_i --expression "Ka * exp(ETA_KA + KAPPA_KA)"
q add-component "$m" one_compartment_linear PK --set clearance=CL_i --set volume=V_i --set absorption_rate=Ka_i \
  --set administration=extravascular_first_order
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.05:mg/L --new-residual sigma_prop=SIGMA_PROP=0.1:1 --require compiles
