#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/ordinal-proportional-odds/model.json \
#     sh examples/models/ordinal-proportional-odds/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id ordinal-proportional-odds --force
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
# Latent location: an Emax drug effect of the concentration plus a subject effect.
q add-parameter "$m" EMAX 4.0 --unit 1
q add-parameter "$m" EC50 1.0 --unit mg/L
q add-effect "$m" ETA_U --block IIV --variance 1.0
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"LOCATION","unit":{"symbol":"1"},"expression":{"op":"add","args":[{"op":"random_effect","id":"ETA_U"},
   {"op":"divide",
    "numerator":{"op":"multiply","args":[{"op":"fixed","id":"EMAX"},{"op":"state","id":"central"}]},
    "denominator":{"op":"add","args":[{"op":"multiply","args":[{"op":"fixed","id":"EC50"},{"op":"individual","id":"V_i"}]},
                                       {"op":"state","id":"central"}]}}]}}]}}]'
# Cutpoints c1, c2 = c1 + D2, c3 = c1 + D2 + D3 between the four categories 1..4 (scores 0..3).
q add-parameter "$m" C1 1.0 --unit 1 --domain real --role residual
q add-parameter "$m" D2 1.5 --unit 1 --role residual
q add-parameter "$m" D3 1.5 --unit 1 --role residual
q add-endpoint "$m" RELIEF --component PK --prediction output=LOCATION --unit 1 \
  --likelihood-json '{"kind":"distribution","family":"ordered_logistic","parameters":{"eta":{"prediction":{"link":"identity"}},"c1":{"residual":{"id":"C1"}},"d2":{"residual":{"id":"D2"}},"d3":{"residual":{"id":"D3"}}}}' \
  --require compiles
