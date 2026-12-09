#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/hmm-fev1-arm-split/model.json sh examples/models/hmm-fev1-arm-split/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id hmm-fev1-arm-split --force
# The individual remission FEV1 (L), lognormal between subjects. Time is in weeks.
q add-structural "$m" FEV1R 2.0 --unit L --individual FEV1R_i --mapping exponential --effect ETA_FEV1R --block IIV --variance 0.03
q add-component "$m" generic_ode DISEASE --state T --derivative "T=1" --dosing direct:T
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"FEV1R","expression":{"op":"individual","id":"FEV1R_i"}}]}}]'
# One endpoint per arm: each arm's records name FEV1_PBO or FEV1_TRT. Endpoints own disjoint residual
# parameters (issue #46), so each declares its own chain parameters and `same` relations tie every
# one but the remission-to-exacerbation logit T_RE, where the treatment acts.
chain() {  # $1 = arm suffix, $2 = T_RE value
  q add-parameter --unit L --domain real --role residual -- "$m" SHIFT_E_$1 -0.25
  q add-parameter "$m" SIGMA_$1 0.1225 --unit L --domain positive --role residual
  q add-parameter --unit 1 --domain real --role residual -- "$m" PI_E_$1 -2.197225
  q add-parameter --unit 1 --domain real --role residual -- "$m" T_RE_$1 "$2"
  q add-parameter --unit 1 --domain real --role residual -- "$m" T_ER_$1 -0.847298
  q add-endpoint "$m" FEV1_$1 --component DISEASE --prediction output=FEV1R --unit L --likelihood-json "{
    \"kind\": \"hidden_markov_likelihood\",
    \"states\": [
      {\"id\": \"remission\", \"emission\": {\"kind\": \"distribution\", \"family\": \"normal\", \"parameters\": {
        \"mu\": {\"shifted\": {\"link\": \"identity\", \"shift\": {\"constant\": {\"value\": 0.0}}}},
        \"sigma\": {\"residual\": {\"id\": \"SIGMA_$1\"}}}}},
      {\"id\": \"exacerbation\", \"emission\": {\"kind\": \"distribution\", \"family\": \"normal\", \"parameters\": {
        \"mu\": {\"shifted\": {\"link\": \"identity\", \"shift\": {\"residual\": {\"id\": \"SHIFT_E_$1\"}}}},
        \"sigma\": {\"residual\": {\"id\": \"SIGMA_$1\"}}}}}],
    \"initial\": [{\"state\": \"remission\"}, {\"state\": \"exacerbation\", \"logit\": {\"residual\": {\"id\": \"PI_E_$1\"}}}],
    \"transitions\": [
      {\"from\": \"remission\", \"to\": [{\"state\": \"remission\"}, {\"state\": \"exacerbation\", \"logit\": {\"residual\": {\"id\": \"T_RE_$1\"}}}]},
      {\"from\": \"exacerbation\", \"to\": [{\"state\": \"remission\", \"logit\": {\"residual\": {\"id\": \"T_ER_$1\"}}}, {\"state\": \"exacerbation\"}]}]}"
}
# Brekkan et al.'s doubled-rate scenario: on placebo P(remission -> exacerbation) = 0.10 and
# P(exacerbation -> remission) = 0.30 per week; on drug the first logit is lower by 1 (their SLP = 1):
# expit(-3.197) = 0.039.
chain PBO -2.197225
chain TRT -3.197225
for p in SHIFT_E SIGMA PI_E T_ER; do
  q relate "$m" TIE_$p same --dependent ${p}_TRT --source ${p}_PBO
done
"$MANTRA" model check "$m" > /dev/null
