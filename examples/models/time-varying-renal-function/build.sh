#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/time-varying-renal-function/model.json sh examples/models/time-varying-renal-function/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id time-varying-renal-function-vancomycin --force
# Clearance linear in creatinine clearance (after Matzke et al. 1984: 0.689 CrCL + 3.66 mL/min).
q add-parameter "$m" CLNR 0.22 --unit L/h
q add-parameter "$m" SLOPE 0.0413 --unit "L/h/(mL/min)"
q add-structural "$m" V 50.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
q add-effect "$m" ETA_CL --block IIV --variance 0.06
q add-individual "$m" CL_i --unit L/h --expression "(CLNR + SLOPE * covariate(CRCL)) * exp(ETA_CL)"
# CRCL is read with its unit (an input port) and, where the events declare it as a series, between
# its measurements by last observation carried forward (declared, never defaulted silently).
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[
  {"id":"CRCL_IN","covariate":"CRCL","unit":{"symbol":"mL/min"}}],"outputs":[]}},
  {"op":"add","path":"/scientific_model/covariates","value":[{"id":"CRCL","imputation":"step_forward"}]}]'
q add-component "$m" one_compartment_linear PK --set clearance=CL_i --set volume=V_i --set administration=infusion
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=1.0:mg/L --new-residual sigma_prop=SIGMA_PROP=0.1:1 --require compiles
