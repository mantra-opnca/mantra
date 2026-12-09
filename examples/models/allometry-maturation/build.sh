#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/allometry-maturation/model.json sh examples/models/allometry-maturation/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id allometry-maturation-paracetamol-iv --force
# Standardized to a 70 kg adult (L/h/70 kg, L/70 kg), after Anderson & Holford's IV paracetamol model.
q add-structural "$m" CL 16.2 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.185
q add-structural "$m" V1 35.4 --unit L --individual V1_i --mapping exponential --effect ETA_V1 --block IIV --variance 0.315
q add-parameter "$m" Q 21.1 --unit L/h
q add-parameter "$m" V2 27.8 --unit L
q add-parameter "$m" TM50 52.2 --unit wk
q add-parameter "$m" HILL 3.43 --unit 1
# The reference weight is a parameter because a literal carries no unit; the fit holds it
# (held-request.json), so it is a declared constant, not an estimate.
q add-parameter "$m" WT_REF 70.0 --unit kg
# Size: allometric exponents 3/4 (clearances) and 1 (volumes), fixed by theory; maturation: a Hill
# function of postmenstrual age on CL.
q add-individual "$m" FSIZE_CL --unit 1 --expression "(covariate(WT) / WT_REF) ^ 0.75"
q add-individual "$m" FSIZE_V --unit 1 --expression "covariate(WT) / WT_REF"
q add-individual "$m" MF --unit 1 --expression "(covariate(PMA) / TM50) ^ HILL / (1 + (covariate(PMA) / TM50) ^ HILL)"
q set-expression "$m" CL_i --expression "CL * FSIZE_CL * MF * exp(ETA_CL)"
q set-expression "$m" V1_i --expression "V1 * FSIZE_V * exp(ETA_V1)"
q add-individual "$m" Q_i --unit L/h --expression "Q * FSIZE_CL"
q add-individual "$m" V2_i --unit L --expression "V2 * FSIZE_V"
q add-component "$m" mammillary_linear PK --set central_clearance=CL_i --set central_volume=V1_i \
  --set 'peripherals=[{"clearance":"Q_i","volume":"V2_i"}]' --set 'dosing={"mode":"direct","route":"infusion"}'
# Input ports give the covariates their units: the unit check reads WT in kg and PMA in weeks, and
# events that record either in another unit are refused unless a data binding converts them.
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[
  {"id":"WT_IN","covariate":"WT","unit":{"symbol":"kg"}},{"id":"PMA_IN","covariate":"PMA","unit":{"symbol":"wk"}}],"outputs":[]}}]'
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.53:mg/L --new-residual sigma_prop=SIGMA_PROP=0.105:1 --require compiles
