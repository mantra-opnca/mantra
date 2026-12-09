#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/simeoni-tumor-growth/model.json sh examples/models/simeoni-tumor-growth/build.sh
# Time in days, tumour weight in g, paclitaxel amounts in mg/kg, concentration in ng/mL.
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id simeoni-tumor-growth-inhibition --force
# Tumour growth and drug action (Simeoni et al. 2004, paclitaxel experiment 1).
q add-structural "$m" W0 0.055 --unit g --individual W0_i --mapping exponential --effect ETA_W0 --block IIV --variance 0.04
q add-structural "$m" LAMBDA0 0.273 --unit 1/d --individual LAMBDA0_i --mapping none
q add-structural "$m" LAMBDA1 0.814 --unit g/d --individual LAMBDA1_i --mapping exponential --effect ETA_LAMBDA1 --block IIV --variance 0.04
q add-structural "$m" K2 0.000629 --unit "mL/(ng.d)" --individual K2_i --mapping exponential --effect ETA_K2 --block IIV --variance 0.09
q add-parameter "$m" K1 0.968 --unit 1/d
# The three effects are independent: a block-diagonal structure keeps their covariances at zero.
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/random_effects/0/structure","value":{"kind":"block_diagonal","blocks":[["ETA_W0"],["ETA_LAMBDA1"],["ETA_K2"]]}}]'
# Paclitaxel plasma pharmacokinetics in nude mice: the two-compartment model Simeoni et al. fitted
# separately (V1 = 0.81 L/kg, k10 = 0.868 1/h, k12 = 0.0060 1/h, k21 = 0.0838 1/h), held as constants
# here in 1/d: k10 = 20.832, k12 = 0.144, k21 = 2.0112. Concentration in ng/mL is 1000 * A / 0.81.
# psi = 20 is the paper's fixed switch sharpness between exponential and linear growth.
q add-component "$m" generic_ode TGI --state A --state AP --state X1 --state X2 --state X3 --state X4 \
  --derivative "A=-(20.832 + 0.144) * A + 2.0112 * AP" \
  --derivative "AP=0.144 * A - 2.0112 * AP" \
  --derivative "X1=LAMBDA0_i * X1 / (1 + (LAMBDA0_i / LAMBDA1_i * (X1 + X2 + X3 + X4)) ^ 20) ^ (1 / 20) - K2_i * (1000 * A / 0.81) * X1" \
  --derivative "X2=K2_i * (1000 * A / 0.81) * X1 - K1 * X2" \
  --derivative "X3=K1 * (X2 - X3)" \
  --derivative "X4=K1 * (X3 - X4)" \
  --dosing direct:A \
  --set 'initial_state={"X1":{"source":"individual","id":"W0_i"}}'
# Observed quantity: total tumour weight (an output port; the grammar has no text form for one).
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"WTUMOR","expression":{"op":"add","args":[{"op":"state","id":"X1"},{"op":"state","id":"X2"},{"op":"state","id":"X3"},{"op":"state","id":"X4"}]}}]}}]'
q add-endpoint "$m" TUMOR_WEIGHT --component TGI --prediction output=WTUMOR --unit g \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.01:g --new-residual sigma_prop=SIGMA_PROP=0.1:1 --require compiles
