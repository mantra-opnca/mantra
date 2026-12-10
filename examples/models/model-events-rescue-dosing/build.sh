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
# The observed quantity: the concentration, an output port.
q add-output "$m" CONC --expression "A / V_i" --unit mg/L
q add-endpoint "$m" DV --component PK --prediction output=CONC --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.3:mg/L --new-residual sigma_prop=SIGMA_PROP=0.1:1
# The rule: the first time the concentration falls through 10 mg/L, a 500 mg IV rescue dose is given
# 1 h later (`lifecycle: once`). It is part of the model; the supplied events never change.
q add-model-event "$m" --rule '{id = rescue, lifecycle = once,
  trigger = threshold(direction = falling, expression = A / V_i, threshold = 10.0),
  events = [{action = dose(administration = iv, amount = 500.0), delay = 1.0, unit = {symbol = h}}]}' \
  --require compiles
