#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/binary-logistic-exposure-response/model.json \
#     sh examples/models/binary-logistic-exposure-response/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id binary-logistic-exposure-response --force
# Exposure: each subject's own one-compartment oral PK, its CL, V and KA read from the data (the
# individual estimates of an earlier PK analysis; time in h, amounts in mg, concentrations in mg/L).
q add-individual "$m" CL_i --unit L/h --expression "covariate(CLI)"
q add-individual "$m" V_i --unit L --expression "covariate(VI)"
q add-individual "$m" KA_i --unit 1/h --expression "covariate(KAI)"
q add-component "$m" generic_ode PK --state depot --state central \
  --derivative "depot=-KA_i * depot" \
  --derivative "central=KA_i * depot - CL_i / V_i * central" \
  --set 'dosing={"mode":"routes","extravascular":{"kind":"direct","compartment":"depot","shapes":{"instantaneous":true,"finite":false}}}' \
  --set 'state_units={"depot":{"symbol":"mg"},"central":{"symbol":"mg"}}'
# Response: logit P(event at t) = logit(P0) + ETA_B0 + SLOPE * C(t).
q add-parameter "$m" P0 0.08 --unit 1 --domain bounded:0,1
q add-effect "$m" ETA_B0 --block IIV --variance 1.0
q add-individual "$m" B0_i --unit 1 --expression "logit(P0) + ETA_B0"
q add-parameter "$m" SLOPE 0.8 --unit L/mg --domain real
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"LOGIT_P","unit":{"symbol":"1"},"expression":{"op":"add","args":[{"op":"individual","id":"B0_i"},
   {"op":"multiply","args":[{"op":"fixed","id":"SLOPE"},
    {"op":"divide","numerator":{"op":"state","id":"central"},"denominator":{"op":"individual","id":"V_i"}}]}]}}]}}]'
q add-endpoint "$m" AE --component PK --prediction output=LOGIT_P --unit 1 \
  --likelihood-json '{"kind":"distribution","family":"bernoulli","parameters":{"theta":{"prediction":{"link":"logit"}}}}' \
  --require compiles
