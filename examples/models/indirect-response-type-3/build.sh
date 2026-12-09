#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/indirect-response-type-3/model.json sh examples/models/indirect-response-type-3/build.sh
# Dayneka, Garg & Jusko (1993) model III: the drug STIMULATES the PRODUCTION (kin) of the response.
# The four indirect-response examples are written line for line in parallel: diff their build.sh files.
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id indirect-response-type-3 --force
# Pharmacokinetics (Dayneka Table I, methylprednisolone-like): V = 86 L, kel = 0.29 1/h, so CL = 0.29 * 86 L/h.
q add-structural "$m" CL 24.94 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-parameter "$m" V 86.0 --unit L
# Response turnover: kin and kout (model II/III values); the baseline R0 = kin / kout.
q add-structural "$m" KIN 6.10 --unit 1/h --individual KIN_i --mapping exponential --effect ETA_KIN --block IIV --variance 0.04
q add-parameter "$m" KOUT 1.22 --unit 1/h
# Drug action: stimulation S(C) = 1 + EMAX * C / (EC50 + C).
q add-parameter "$m" EMAX 4.0 --unit 1
q add-structural "$m" EC50 8.06 --unit ug/L --individual EC50_i --mapping exponential --effect ETA_D50 --block IIV --variance 0.09
q add-individual "$m" R0_i --unit 1 --expression "KIN_i / KOUT"
q add-component "$m" generic_ode IDR --state A --state R \
  --derivative "A=-(CL_i / V) * A" \
  --derivative "R=KIN_i * (1.0 + EMAX * (A / V) / (EC50_i + A / V)) - KOUT * R" \
  --dosing direct:A \
  --set 'initial_state={"R":{"source":"individual","id":"R0_i"}}' \
  --set 'state_units={"A":{"symbol":"ug"},"R":{"symbol":"1"}}'
# Observed quantities: plasma concentration in ug/L (= ng/mL; amounts and doses are in ug) and the response.
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"CP","unit":{"symbol":"ug/L"},"expression":{"op":"divide","numerator":{"op":"state","id":"A"},"denominator":{"op":"fixed","id":"V"}}},
  {"id":"RESP","unit":{"symbol":"1"},"expression":{"op":"state","id":"R"}}]}}]'
q add-endpoint "$m" CONC --component IDR --prediction output=CP --unit ug/L \
  --likelihood proportional_normal --new-residual sigma_prop=PROP_CP=0.1:1
q add-endpoint "$m" RESPONSE --component IDR --prediction output=RESP --unit 1 \
  --likelihood proportional_normal --new-residual sigma_prop=PROP_R=0.08:1 --require compiles
