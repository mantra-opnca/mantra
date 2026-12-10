#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/hmm-fev1-pro-bivariate/model.json sh examples/models/hmm-fev1-pro-bivariate/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id hmm-fev1-pro-bivariate --force
# Each subject's remission FEV1 (L, lognormal between subjects) and remission PRO (a score, normal
# between subjects). Time is in weeks.
q add-parameter "$m" FEV1R 2.0 --unit L --domain positive
q add-effect "$m" ETA_FEV1R --block IIV --variance 0.03
q add-individual "$m" FEV1R_i --unit L --expression "FEV1R * exp(ETA_FEV1R)"
q add-parameter "$m" PROR 2.5 --unit 1 --domain real
q add-effect "$m" ETA_PROR --block IIV --variance 0.09
q add-individual "$m" PROR_i --unit 1 --expression "PROR + ETA_PROR"
# A doseless generic_ode with one inert state; the two predictions are the output ports, the
# remission means.
q add-component "$m" generic_ode DISEASE --state T --derivative "T=1" --dosing direct:T
q add-output "$m" FEV1R --expression "FEV1R_i" --unit L
q add-output "$m" PROR --expression "PROR_i" --unit 1
# The remission-to-exacerbation logit (issue #385): intercept T_RE, the treatment's effect SLP
# (TRT = 1 on drug, 0 on placebo) and the subject's ETA_RE. Read through `fixed`, so structural.
q add-parameter --unit 1 --domain real -- "$m" T_RE -2.944439
q add-parameter "$m" SLP 0.5 --unit 1 --domain real
q add-effect "$m" ETA_RE --block IIV --variance 0.06
# The effects are independent, as in the source: a block-diagonal structure keeps their covariances at zero.
q set-block-structure "$m" IIV --group ETA_FEV1R --group ETA_PROR --group ETA_RE
# The chain both outcomes share (issue #386), with its own parameters: the initial and
# exacerbation-to-remission logits and the within-state correlations of the two outcomes.
q add-parameter --unit 1 --domain real --role residual -- "$m" PI_E -2.197225
q add-parameter --unit 1 --domain real --role residual -- "$m" T_ER -1.734601
q add-parameter --unit 1 --domain bounded:-1,1 --role residual -- "$m" RHO_R -0.33
q add-parameter --unit 1 --domain bounded:-1,1 --role residual -- "$m" RHO_E -0.33
q add-hidden-chain "$m" --chain '{id = copd, states = [remission, exacerbation],
  initial = [{state = remission}, {state = exacerbation, logit = PI_E}],
  transitions = [
    {from = remission, to = [{state = remission},
      {state = exacerbation, logit = expression(T_RE + ETA_RE - SLP * covariate(TRT))}]},
    {from = exacerbation, to = [{state = remission, logit = T_ER}, {state = exacerbation}]}],
  correlations = [{members = [FEV1, PRO], states = [
    {state = remission, rho = RHO_R}, {state = exacerbation, rho = RHO_E}]}]}'
# Each outcome's emissions: normal about its remission mean, shifted in exacerbation.
q add-parameter --unit L --domain real --role residual -- "$m" SHIFT_F -0.25
q add-parameter "$m" SIG_F 0.122474 --unit L --domain positive --role residual
q add-endpoint "$m" FEV1 --component DISEASE --prediction output=FEV1R --unit L --likelihood '
  hidden_markov_member(chain = copd, emissions = [
    {state = remission, emission = distribution(family = normal,
      parameters = {mu = prediction(), sigma = SIG_F})},
    {state = exacerbation, emission = distribution(family = normal,
      parameters = {mu = shifted(shift = SHIFT_F), sigma = SIG_F})}])'
q add-parameter "$m" SHIFT_P 0.5 --unit 1 --domain real --role residual
q add-parameter "$m" SIG_P 0.223607 --unit 1 --domain positive --role residual
q add-endpoint "$m" PRO --component DISEASE --prediction output=PROR --unit 1 --likelihood '
  hidden_markov_member(chain = copd, emissions = [
    {state = remission, emission = distribution(family = normal,
      parameters = {mu = prediction(), sigma = SIG_P})},
    {state = exacerbation, emission = distribution(family = normal,
      parameters = {mu = shifted(shift = SHIFT_P), sigma = SIG_P})}])' \
  --require compiles
