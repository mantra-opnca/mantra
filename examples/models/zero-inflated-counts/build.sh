#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/zero-inflated-counts/model.json sh examples/models/zero-inflated-counts/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id zero-inflated-counts --force
# Exposure: each subject's own one-compartment oral PK, its CL, V and KA read from the data (the
# individual estimates of an earlier PK analysis; time in d, amounts in mg, concentrations in mg/L).
q add-individual "$m" CL_i --unit L/d --expression "covariate(CLI)"
q add-individual "$m" V_i --unit L --expression "covariate(VI)"
q add-individual "$m" KA_i --unit 1/d --expression "covariate(KAI)"
# Seizure rate on a day the subject is at risk: lambda(t) = BASE_i * IC50 / (IC50 + C(t)) (full
# inhibition). EXPECTED integrates it over one diary day and is reset to zero after the day's count.
q add-structural "$m" BASE 2.0 --unit 1/d --individual BASE_i --mapping exponential --effect ETA_BASE --block IIV --variance 0.3
q add-parameter "$m" IC50 2.0 --unit mg/L
q add-component "$m" generic_ode PK --state depot --state central --state EXPECTED \
  --derivative "depot=-KA_i * depot" \
  --derivative "central=KA_i * depot - CL_i / V_i * central" \
  --derivative "EXPECTED=BASE_i * IC50 * V_i / (IC50 * V_i + central)" \
  --set 'dosing={"mode":"routes","extravascular":{"kind":"direct","compartment":"depot","shapes":{"instantaneous":true,"finite":false}}}' \
  --set 'state_units={"depot":{"symbol":"mg"},"central":{"symbol":"mg"},"EXPECTED":{"symbol":"1"}}'
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"MEAN_COUNT","unit":{"symbol":"1"},"expression":{"op":"state","id":"EXPECTED"}}]}}]'
# A day's count: zero-inflated Poisson. With probability w0 = expit(LOGIT_ZERO) the day is a
# structural zero (no seizure possible); otherwise the count is Poisson with mean EXPECTED.
q add-parameter --unit 1 --domain real --role residual -- "$m" LOGIT_ZERO -0.5
q add-endpoint "$m" SEIZURES --component PK --prediction output=MEAN_COUNT --unit 1 \
  --likelihood-json '{"kind":"mixed_likelihood","components":[
    {"kind":"distribution","family":"poisson","parameters":{"lambda":{"prediction":{}}}},
    {"kind":"point_mass","value":0.0,"weight":{"residual":{"id":"LOGIT_ZERO"}}}]}' \
  --require compiles
