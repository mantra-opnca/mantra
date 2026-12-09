#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/seizure-counts/model.json sh examples/models/seizure-counts/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id seizure-counts --force
# Exposure: each subject's own one-compartment oral PK, its CL, V and KA read from the data (the
# individual estimates of an earlier PK analysis; time in d, amounts in mg, concentrations in mg/L).
q add-individual "$m" CL_i --unit L/d --expression "covariate(CLI)"
q add-individual "$m" V_i --unit L --expression "covariate(VI)"
q add-individual "$m" KA_i --unit 1/d --expression "covariate(KAI)"
# Seizure rate: lambda(t) = BASE_i * IC50 / (IC50 + C(t)) (full inhibition); EXPECTED integrates it over a
# diary period and is reset to zero at the end of each period, after the period's count is read.
q add-structural "$m" BASE 1.5 --unit 1/d --individual BASE_i --mapping exponential --effect ETA_BASE --block IIV --variance 0.5
q add-parameter "$m" IC50 2.0 --unit mg/L
q add-component "$m" generic_ode PK --state depot --state central --state EXPECTED \
  --derivative "depot=-KA_i * depot" \
  --derivative "central=KA_i * depot - CL_i / V_i * central" \
  --derivative "EXPECTED=BASE_i * IC50 * V_i / (IC50 * V_i + central)" \
  --set 'dosing={"mode":"routes","extravascular":{"kind":"direct","compartment":"depot","shapes":{"instantaneous":true,"finite":false}}}' \
  --set 'state_units={"depot":{"symbol":"mg"},"central":{"symbol":"mg"},"EXPECTED":{"symbol":"1"}}'
# A period's seizure count: negative binomial with mean EXPECTED and overdispersion PHI
# (variance mu + mu^2 / PHI).
q add-parameter "$m" PHI 4.0 --unit 1 --role residual
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"MEAN_COUNT","unit":{"symbol":"1"},"expression":{"op":"state","id":"EXPECTED"}}]}}]'
q add-endpoint "$m" SEIZURES --component PK --prediction output=MEAN_COUNT --unit 1 \
  --likelihood-json '{"kind":"distribution","family":"neg_binomial_2","parameters":{"mu":{"prediction":{"link":"identity"}},"phi":{"residual":{"id":"PHI"}}}}' \
  --require compiles
