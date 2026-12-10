#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/hmm-fev1/model.json sh examples/models/hmm-fev1/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id hmm-fev1-two-state --force
# The individual remission FEV1 (L), lognormal between subjects. Time is in weeks.
q add-parameter "$m" FEV1R 2.0 --unit L --domain positive
q add-effect "$m" ETA_FEV1R --block IIV --variance 0.03
q add-individual "$m" FEV1R_i --unit L --expression "FEV1R * exp(ETA_FEV1R)"
# A doseless generic_ode with one inert state; the prediction is the output port FEV1R, the
# remission mean.
q add-component "$m" generic_ode DISEASE --state T --derivative "T=1" --dosing direct:T
q add-output "$m" FEV1R --expression "FEV1R_i"
# The remission-to-exacerbation logit (issue #385): its intercept T_RE, the treatment's effect SLP
# (TRT = 1 on drug, 0 on placebo) and the subject's own ETA_RE, as in the source. A logit that is an
# expression reads its parameters through `fixed`, so they are structural.
q add-parameter --unit 1 --domain real -- "$m" T_RE -2.944439
q add-parameter "$m" SLP 0.5 --unit 1 --domain real
q add-effect "$m" ETA_RE --block IIV --variance 0.06
# The effects are independent, as in the source: a block-diagonal structure keeps their covariances at zero.
q set-block-structure "$m" IIV --group ETA_FEV1R --group ETA_RE
# The chain's other parameters (residual role: they belong to the endpoint's likelihood).
q add-parameter --unit L --domain real --role residual -- "$m" SHIFT_E -0.25
q add-parameter "$m" SIGMA 0.1225 --unit L --domain positive --role residual
q add-parameter --unit 1 --domain real --role residual -- "$m" PI_E -2.197225
q add-parameter --unit 1 --domain real --role residual -- "$m" T_ER -1.734601
q add-endpoint "$m" FEV1 --component DISEASE --prediction output=FEV1R --unit L --likelihood '
  hidden_markov_likelihood(
    states = [
      {id = remission, emission = distribution(family = normal,
        parameters = {mu = prediction(), sigma = SIGMA})},
      {id = exacerbation, emission = distribution(family = normal,
        parameters = {mu = shifted(shift = SHIFT_E), sigma = SIGMA})}],
    initial = [{state = remission}, {state = exacerbation, logit = PI_E}],
    transitions = [
      {from = remission, to = [{state = remission},
        {state = exacerbation, logit = expression(T_RE + ETA_RE - SLP * covariate(TRT))}]},
      {from = exacerbation, to = [{state = remission, logit = T_ER}, {state = exacerbation}]}])'
"$MANTRA" model check "$m" > /dev/null
