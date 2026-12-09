#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/transit-absorption/model.json sh examples/models/transit-absorption/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id transit-absorption --force
# Apparent clearance and volume (F not estimated), the mean input time and the continuous transit shape
# (time in h, amounts in mg).
q add-structural "$m" CL 10.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-structural "$m" V 50.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
q add-structural "$m" MTT 1.5 --unit h --individual MTT_i --mapping exponential --effect ETA_MTT --block IIV --variance 0.09
q add-structural "$m" NN 4.0 --unit 1 --individual NN_i --mapping none
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/random_effects/0/structure","value":{"kind":"block_diagonal","blocks":[["ETA_CL"],["ETA_V"],["ETA_MTT"]]}}]'
# The Gamma(NN, KTR) input density has mean NN / KTR: the transit rate follows from the mean input time.
q add-individual "$m" KTR_i --unit 1/h --expression "NN_i / MTT_i"
q add-component "$m" transit_absorption_linear PK --set central_clearance=CL_i --set central_volume=V_i \
  --set 'absorption={"model":"transit","rate":"KTR_i","n":"NN_i"}' --set 'peripherals=[]'
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.02:mg/L:nonnegative \
  --new-residual sigma_prop=SIGMA_PROP=0.1:1:nonnegative --require compiles
