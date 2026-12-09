#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/two-compartment-iv/model.json sh examples/models/two-compartment-iv/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id two-compartment-iv --force
# Central clearance and volume with log-normal between-subject effects (time in h, amounts in mg);
# the intercompartmental clearance and peripheral volume are population values only.
q add-structural "$m" CL 10.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-structural "$m" V1 20.0 --unit L --individual V1_i --mapping exponential --effect ETA_V1 --block IIV --variance 0.04
q add-structural "$m" Q 15.0 --unit L/h --individual Q_i --mapping none
q add-structural "$m" V2 60.0 --unit L --individual V2_i --mapping none
q add-component "$m" mammillary_linear PK --set central_clearance=CL_i --set central_volume=V1_i \
  --set 'dosing={"mode":"direct","route":"iv_bolus"}' --set 'peripherals=[{"clearance":"Q_i","volume":"V2_i"}]'
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood proportional_normal --new-residual sigma_prop=SIGMA_PROP=0.1:1 --require compiles
