#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/carbamazepine-autoinduction/model.json sh examples/models/carbamazepine-autoinduction/build.sh
# Autoinduction by enzyme turnover: clearance is proportional to an enzyme pool ENZ (1 before treatment), whose
# production the drug stimulates through an Emax function and which is lost by first-order turnover KENZ.
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id carbamazepine-autoinduction --force
# Oral one-compartment kinetics, apparent (divided by the unknown bioavailability): chosen carbamazepine-like values.
q add-parameter "$m" KA 0.5 --unit 1/h
q add-structural "$m" V 90.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
q add-structural "$m" CL0 1.8 --unit L/h --individual CL0_i --mapping exponential --effect ETA_CL0 --block IIV --variance 0.09
# Enzyme turnover: KENZ from a 70 h enzyme half-life (ln 2 / 70 h); induction Emax and EC50 chosen.
q add-parameter "$m" KENZ 0.0099 --unit 1/h
q add-parameter "$m" EMAX 2.0 --unit 1
q add-parameter "$m" EC50 5.0 --unit mg/L
q add-component "$m" generic_ode AUTOINDUCTION --state DEPOT --state CENT --state ENZ \
  --derivative "DEPOT=-KA * DEPOT" \
  --derivative "CENT=KA * DEPOT - (CL0_i * ENZ / V_i) * CENT" \
  --derivative "ENZ=KENZ * (1.0 + EMAX * (CENT / V_i) / (EC50 + CENT / V_i)) - KENZ * ENZ" \
  --set 'dosing={"mode":"routes","extravascular":{"kind":"direct","compartment":"DEPOT"}}' \
  --set 'initial_state={"ENZ":{"source":"literal","value":1.0}}' \
  --set 'state_units={"DEPOT":{"symbol":"mg"},"CENT":{"symbol":"mg"},"ENZ":{"symbol":"1"}}'
# Observed quantity: plasma concentration only (the enzyme pool is latent).
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"CP","unit":{"symbol":"mg/L"},"expression":{"op":"divide","numerator":{"op":"state","id":"CENT"},"denominator":{"op":"individual","id":"V_i"}}}]}}]'
q add-endpoint "$m" CONC --component AUTOINDUCTION --prediction output=CP --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SD_ADD=0.2:mg/L --new-residual sigma_prop=PROP=0.08:1 --require compiles
