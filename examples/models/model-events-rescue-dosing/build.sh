#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/model-events-rescue-dosing/model.json sh examples/models/model-events-rescue-dosing/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id model-events-concentration-triggered-rescue --force
q add-structural "$m" CL 5.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.04
q add-structural "$m" V 50.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.01
q add-component "$m" generic_ode PK --state A --derivative "A=-(CL_i / V_i) * A" --dosing direct:A \
  --set 'state_units={"A":{"symbol":"mg"}}'
# The observed quantity: the concentration, an output port (the grammar has no text form for one).
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"CONC","unit":{"symbol":"mg/L"},"expression":{"op":"divide","numerator":{"op":"state","id":"A"},"denominator":{"op":"individual","id":"V_i"}}}]}}]'
q add-endpoint "$m" DV --component PK --prediction output=CONC --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.3:mg/L --new-residual sigma_prop=SIGMA_PROP=0.1:1
# The rule: the first time the concentration falls through 10 mg/L, a 500 mg IV rescue dose is given
# 1 h later (`lifecycle: once`). It is part of the model; the supplied events never change.
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/model_events","value":[{"id":"rescue","lifecycle":"once",
  "trigger":{"kind":"threshold","direction":"falling","threshold":{"source":"literal","value":10.0},
    "expression":{"op":"divide","numerator":{"op":"state","id":"A"},"denominator":{"op":"individual","id":"V_i"}}},
  "events":[{"delay":{"source":"literal","value":1.0},"unit":{"symbol":"h"},
    "action":{"kind":"dose","administration":"iv","amount":{"source":"literal","value":500.0}}}]}]}]' --require compiles
