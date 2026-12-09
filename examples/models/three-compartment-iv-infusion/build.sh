#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/three-compartment-iv-infusion/model.json sh examples/models/three-compartment-iv-infusion/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id three-compartment-iv-infusion --force
# Schnider et al. (1998) propofol typical values at the model's reference covariates (time in min, amounts in mg,
# concentrations in mg/L = ug/mL). Clearance and the central and fast peripheral volumes vary between subjects.
q add-structural "$m" CL 1.89 --unit L/min --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.04
q add-structural "$m" V1 4.27 --unit L --individual V1_i --mapping exponential --effect ETA_V1 --block IIV --variance 0.09
q add-structural "$m" Q2 1.29 --unit L/min --individual Q2_i --mapping none
q add-structural "$m" V2 18.9 --unit L --individual V2_i --mapping exponential --effect ETA_V2 --block IIV --variance 0.09
q add-structural "$m" Q3 0.836 --unit L/min --individual Q3_i --mapping none
q add-structural "$m" V3 238.0 --unit L --individual V3_i --mapping none
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/random_effects/0/structure","value":{"kind":"block_diagonal","blocks":[["ETA_CL"],["ETA_V1"],["ETA_V2"]]}}]'
q add-component "$m" mammillary_linear PK --set central_clearance=CL_i --set central_volume=V1_i \
  --set 'dosing={"mode":"direct","route":"infusion"}' \
  --set 'peripherals=[{"clearance":"Q2_i","volume":"V2_i"},{"clearance":"Q3_i","volume":"V3_i"}]'
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood proportional_normal --new-residual sigma_prop=SIGMA_PROP=0.1:1 --require compiles
