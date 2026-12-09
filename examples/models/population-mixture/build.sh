#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/population-mixture/model.json sh examples/models/population-mixture/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id population-mixture-metabolizer-phenotype --force
q add-structural "$m" CL 10.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.04
q add-structural "$m" V 50.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
q add-structural "$m" Ka 1.0 --unit 1/h --individual Ka_i --mapping exponential --effect ETA_KA --block IIV --variance 0.09
q add-component "$m" one_compartment_linear PK --set clearance=CL_i --set volume=V_i --set absorption_rate=Ka_i \
  --set administration=extravascular_first_order
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.02:mg/L --new-residual sigma_prop=SIGMA_PROP=0.1:1
# Two metabolizer classes: CL splits into CL_EM and CL_PM, the class weights are fitted.
q add-mixture "$m" PHENOTYPE --class EM --class PM --weights 0.75,0.25 --split CL=10.0,2.0 --require compiles
