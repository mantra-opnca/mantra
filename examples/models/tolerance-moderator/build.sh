#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/tolerance-moderator/model.json sh examples/models/tolerance-moderator/build.sh
# A turnover response whose production the drug stimulates and a moderator M, following the response with a
# first-order rate KTOL, divides that production: tolerance while the drug is present, rebound once it is gone.
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id tolerance-moderator --force
# One-compartment plasma kinetics (chosen values).
q add-structural "$m" CL 10.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-parameter "$m" V 20.0 --unit L
# Response turnover: production KIN, first-order loss KOUT, baseline R0 = KIN / KOUT.
q add-structural "$m" KIN 100.0 --unit 1/h --individual KIN_i --mapping exponential --effect ETA_KIN --block IIV --variance 0.04
q add-parameter "$m" KOUT 1.0 --unit 1/h
# Drug action on production: S(C) = 1 + EMAX * C / (EC50 + C).
q add-parameter "$m" EMAX 3.0 --unit 1
q add-structural "$m" EC50 2.0 --unit mg/L --individual EC50_i --mapping exponential --effect ETA_EC50 --block IIV --variance 0.09
# Moderator: dimensionless, 1 at baseline, follows R / R0 with rate constant KTOL.
q add-parameter "$m" KTOL 0.07 --unit 1/h
q add-individual "$m" R0_i --unit 1 --expression "KIN_i / KOUT"
q add-component "$m" generic_ode TOLERANCE --state A --state R --state M \
  --derivative "A=-(CL_i / V) * A" \
  --derivative "R=KIN_i * (1.0 + EMAX * (A / V) / (EC50_i + A / V)) / M - KOUT * R" \
  --derivative "M=KTOL * (R / R0_i - M)" \
  --dosing direct:A \
  --set 'initial_state={"R":{"source":"individual","id":"R0_i"},"M":{"source":"literal","value":1.0}}' \
  --set 'state_units={"A":{"symbol":"mg"},"R":{"symbol":"1"},"M":{"symbol":"1"}}'
# Observed quantities: plasma concentration and the response.
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"CP","unit":{"symbol":"mg/L"},"expression":{"op":"divide","numerator":{"op":"state","id":"A"},"denominator":{"op":"fixed","id":"V"}}},
  {"id":"RESP","unit":{"symbol":"1"},"expression":{"op":"state","id":"R"}}]}}]'
q add-endpoint "$m" CONC --component TOLERANCE --prediction output=CP --unit mg/L \
  --likelihood proportional_normal --new-residual sigma_prop=PROP_CP=0.1:1
q add-endpoint "$m" RESPONSE --component TOLERANCE --prediction output=RESP --unit 1 \
  --likelihood proportional_normal --new-residual sigma_prop=PROP_R=0.08:1 --require compiles
