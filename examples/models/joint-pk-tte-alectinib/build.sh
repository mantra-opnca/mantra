#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/joint-pk-tte-alectinib/model.json sh examples/models/joint-pk-tte-alectinib/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id joint-pk-tte-alectinib --force
# Apparent oral disposition (F folded in), time in days, amounts in mg, concentrations in mg/L.
q add-structural "$m" CL 1966.0 --unit L/d --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.12
q add-structural "$m" V 4016.0 --unit L --individual V_i --mapping none
# Hazard of progression: H0 at the reference concentration 0.6 mg/L, log hazard ratio BETA per mg/L.
q add-parameter "$m" H0 0.0027 --unit 1/d --domain positive
q add-parameter --unit L/mg --domain real -- "$m" BETA -3.0
# One generic_ode: the central amount A (dosed by a zero-order input) and the cumulative hazard CH.
q add-component "$m" generic_ode PKTTE --state A --state CH \
  --derivative "A=-CL_i / V_i * A" \
  --derivative "CH=H0 * exp(BETA * (A / V_i - 0.6))" \
  --dosing direct:A
q add-output "$m" CONC --expression "A / V_i"
q add-output "$m" HAZ --expression "H0 * exp(BETA * (A / V_i - 0.6))"
q add-endpoint "$m" CONC --component PKTTE --prediction output=CONC --unit mg/L \
  --likelihood proportional_normal --new-residual sigma_prop=PROP=0.15:1
# Progression-free survival: a record at the event time scores -ln f(t) = CH(t) - ln h(t); a
# right-censored record at the censoring time scores -ln S(t) = CH(t).
q add-endpoint "$m" PFS --component PKTTE --prediction output=HAZ --unit 1/d --likelihood-json '{
  "kind": "custom", "parameters": [],
  "observed_nll": {"op": "subtract", "left": {"op": "state", "id": "CH"}, "right": {"op": "log", "arg": {"op": "prediction"}}},
  "right_censored_nll": {"op": "state", "id": "CH"}}'
"$MANTRA" model check "$m" > /dev/null
