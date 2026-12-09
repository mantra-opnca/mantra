#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/hmm-fev1/model.json sh examples/models/hmm-fev1/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id hmm-fev1-two-state --force
# The individual remission FEV1 (L), lognormal between subjects, raised by treatment (TRT = 1 on drug,
# 0 on placebo) by the fraction E_TRT. Time is in weeks.
q add-parameter "$m" FEV1R 2.0 --unit L --domain positive
q add-parameter "$m" E_TRT 0.1 --unit 1 --domain real
q add-effect "$m" ETA_FEV1R --block IIV --variance 0.03
q add-individual "$m" FEV1R_i --unit L --expression "FEV1R * exp(ETA_FEV1R) * (1 + E_TRT * covariate(TRT))"
# A doseless generic_ode with one inert state; the prediction is the output port FEV1R, the
# remission mean.
q add-component "$m" generic_ode DISEASE --state T --derivative "T=1" --dosing direct:T
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"FEV1R","expression":{"op":"individual","id":"FEV1R_i"}}]}}]'
# The hidden chain's parameters (residual role: they belong to the endpoint's likelihood).
q add-parameter --unit L --domain real --role residual -- "$m" SHIFT_E -0.25
q add-parameter "$m" SIGMA 0.1225 --unit L --domain positive --role residual
q add-parameter --unit 1 --domain real --role residual -- "$m" PI_E -2.197225
q add-parameter --unit 1 --domain real --role residual -- "$m" T_RE -2.944439
q add-parameter --unit 1 --domain real --role residual -- "$m" T_ER -1.734601
q add-endpoint "$m" FEV1 --component DISEASE --prediction output=FEV1R --unit L --likelihood-json '{
  "kind": "hidden_markov_likelihood",
  "states": [
    {"id": "remission", "emission": {"kind": "distribution", "family": "normal", "parameters": {
      "mu": {"shifted": {"link": "identity", "shift": {"constant": {"value": 0.0}}}},
      "sigma": {"residual": {"id": "SIGMA"}}}}},
    {"id": "exacerbation", "emission": {"kind": "distribution", "family": "normal", "parameters": {
      "mu": {"shifted": {"link": "identity", "shift": {"residual": {"id": "SHIFT_E"}}}},
      "sigma": {"residual": {"id": "SIGMA"}}}}}],
  "initial": [{"state": "remission"}, {"state": "exacerbation", "logit": {"residual": {"id": "PI_E"}}}],
  "transitions": [
    {"from": "remission", "to": [{"state": "remission"}, {"state": "exacerbation", "logit": {"residual": {"id": "T_RE"}}}]},
    {"from": "exacerbation", "to": [{"state": "remission", "logit": {"residual": {"id": "T_ER"}}}, {"state": "exacerbation"}]}]}'
"$MANTRA" model check "$m" > /dev/null
