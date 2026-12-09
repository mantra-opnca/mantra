#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/two-compartment-oral/model.json sh examples/models/two-compartment-oral/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id two-compartment-oral --force
# Apparent (oral, F not estimated) clearance, volumes and the absorption rate constant (time in h, amounts in mg).
q add-structural "$m" CL 5.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-structural "$m" V1 30.0 --unit L --individual V1_i --mapping exponential --effect ETA_V1 --block IIV --variance 0.04
q add-structural "$m" Q 8.0 --unit L/h --individual Q_i --mapping none
q add-structural "$m" V2 100.0 --unit L --individual V2_i --mapping none
q add-structural "$m" KA 1.5 --unit 1/h --individual KA_i --mapping exponential --effect ETA_KA --block IIV --variance 0.09
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/random_effects/0/structure","value":{"kind":"block_diagonal","blocks":[["ETA_CL","ETA_V1"],["ETA_KA"]]}}]'
# One first-order depot receives each extravascular dose as a bolus.
q add-component "$m" mammillary_linear PK --set central_clearance=CL_i --set central_volume=V1_i \
  --set 'dosing={"mode":"depot","depots":[{"rate_constant":"KA_i","dosing":"bolus","dose_fraction":null}]}' \
  --set 'peripherals=[{"clearance":"Q_i","volume":"V2_i"}]'
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.02:mg/L:nonnegative \
  --new-residual sigma_prop=SIGMA_PROP=0.1:1:nonnegative --require compiles
