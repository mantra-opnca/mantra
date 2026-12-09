#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/friberg-myelosuppression/model.json sh examples/models/friberg-myelosuppression/build.sh
# Friberg et al. (2002): a proliferating compartment, three transit compartments and circulating neutrophils,
# k_tr = 4 / MTT, feedback (CIRC0 / CIRC)^GAMMA on proliferation and a linear drug effect E = SLOPE * C.
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id friberg-myelosuppression --force
# One-compartment plasma kinetics: a stand-in chosen to give a docetaxel-like exposure, not a docetaxel PK model.
q add-parameter "$m" CL 35.0 --unit L/h
q add-parameter "$m" V 50.0 --unit L
# System parameters (Friberg et al. 2002, docetaxel, neutrophils): baseline, mean transit time, feedback exponent.
q add-structural "$m" CIRC0 5.05 --unit "10*9/L" --individual CIRC0_i --mapping exponential --effect ETA_CIRC0 --block IIV --variance 0.16
q add-parameter "$m" MTT 88.7 --unit h
q add-parameter "$m" GAMMA 0.161 --unit 1
# Drug parameter: the linear slope of the effect on proliferation (10.6 mL/ug = 10.6 L/mg).
q add-structural "$m" SLOPE 10.6 --unit L/mg --individual SLOPE_i --mapping exponential --effect ETA_SLOPE --block IIV --variance 0.3
q add-individual "$m" KTR_i --unit 1/h --expression "4.0 / MTT"
q add-component "$m" generic_ode MYELO --state A --state PROL --state T1 --state T2 --state T3 --state CIRC \
  --derivative "A=-(CL / V) * A" \
  --derivative "PROL=KTR_i * PROL * (1.0 - SLOPE_i * (A / V)) * (CIRC0_i / CIRC) ^ GAMMA - KTR_i * PROL" \
  --derivative "T1=KTR_i * (PROL - T1)" \
  --derivative "T2=KTR_i * (T1 - T2)" \
  --derivative "T3=KTR_i * (T2 - T3)" \
  --derivative "CIRC=KTR_i * (T3 - CIRC)" \
  --dosing direct:A \
  --set 'initial_state={"PROL":{"source":"individual","id":"CIRC0_i"},"T1":{"source":"individual","id":"CIRC0_i"},"T2":{"source":"individual","id":"CIRC0_i"},"T3":{"source":"individual","id":"CIRC0_i"},"CIRC":{"source":"individual","id":"CIRC0_i"}}' \
  --set 'state_units={"A":{"symbol":"mg"},"PROL":{"symbol":"10*9/L"},"T1":{"symbol":"10*9/L"},"T2":{"symbol":"10*9/L"},"T3":{"symbol":"10*9/L"},"CIRC":{"symbol":"10*9/L"}}'
# Observed quantities: plasma concentration and the absolute neutrophil count.
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"CP","unit":{"symbol":"mg/L"},"expression":{"op":"divide","numerator":{"op":"state","id":"A"},"denominator":{"op":"fixed","id":"V"}}},
  {"id":"ANC","unit":{"symbol":"10*9/L"},"expression":{"op":"state","id":"CIRC"}}]}}]'
q add-endpoint "$m" CONC --component MYELO --prediction output=CP --unit mg/L \
  --likelihood proportional_normal --new-residual sigma_prop=PROP_CP=0.15:1
q add-endpoint "$m" NEUTROPHILS --component MYELO --prediction output=ANC --unit "10*9/L" \
  --likelihood proportional_normal --new-residual sigma_prop=PROP_ANC=0.273:1 --require compiles
