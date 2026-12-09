#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/tmdd-full/model.json sh examples/models/tmdd-full/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id tmdd-full-two-compartment --force
# Disposition and binding constants (time in days, concentrations in nmol/L, amounts in nmol).
q add-structural "$m" V 3.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
q add-structural "$m" KEL 0.1 --unit 1/d --individual KEL_i --mapping exponential --effect ETA_KEL --block IIV --variance 0.09
q add-parameter "$m" K12 0.2 --unit 1/d
q add-parameter "$m" K21 0.15 --unit 1/d
q add-parameter "$m" KON 80.0 --unit "L/(nmol.d)"
q add-parameter "$m" KOFF 8.0 --unit 1/d
q add-parameter "$m" KINT 0.5 --unit 1/d
q add-parameter "$m" KDEG 1.5 --unit 1/d
q add-structural "$m" KSYN 1.5 --unit "nmol/(L.d)" --individual KSYN_i --mapping exponential --effect ETA_KSYN --block IIV --variance 0.09
q add-individual "$m" R0_i --unit nmol --expression "KSYN_i / KDEG * V_i"
q add-component "$m" generic_ode TMDD --state A --state AP --state R --state RC \
  --derivative "A=-KEL_i * A - K12 * A + K21 * AP - KON * A * R / V_i + KOFF * RC" \
  --derivative "AP=K12 * A - K21 * AP" \
  --derivative "R=KSYN_i * V_i - KDEG * R - KON * A * R / V_i + KOFF * RC" \
  --derivative "RC=KON * A * R / V_i - (KOFF + KINT) * RC" \
  --dosing direct:A \
  --set 'initial_state={"R":{"source":"individual","id":"R0_i"}}'
# Observed quantities: free drug and total target concentrations (output ports; the grammar has no text form for them).
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"CFREE","expression":{"op":"divide","numerator":{"op":"state","id":"A"},"denominator":{"op":"individual","id":"V_i"}}},
  {"id":"RTOT","expression":{"op":"divide","numerator":{"op":"add","args":[{"op":"state","id":"R"},{"op":"state","id":"RC"}]},"denominator":{"op":"individual","id":"V_i"}}}]}}]'
q add-endpoint "$m" FREE_DRUG --component TMDD --prediction output=CFREE --unit nmol/L \
  --likelihood proportional_normal --new-residual sigma_prop=PROP_C=0.15:1
q add-endpoint "$m" TOTAL_TARGET --component TMDD --prediction output=RTOT --unit nmol/L \
  --likelihood proportional_normal --new-residual sigma_prop=PROP_RTOT=0.1:1 --require compiles
