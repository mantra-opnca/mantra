#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/weibull-tte-exposure/model.json sh examples/models/weibull-tte-exposure/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id weibull-tte-exposure --force
# Exposure: steady-state AUC over a dosing interval, AUC_i = DOSE / CL_i, from the subject's daily
# dose and the individual clearance of an earlier PK analysis (both covariates; mg, L/d, mg.d/L).
q add-individual "$m" CL_i --unit L/d --expression "covariate(CLI)"
# The compiler requires one subject-level random-effect block; ETA_V acts on the volume, which no
# record reads, so the Laplace objective is the exact likelihood of the event times (see README).
q add-effect "$m" ETA_V --block IIV --variance 0.04
q add-individual "$m" V_i --unit L --expression "covariate(VI) * exp(ETA_V)"
q add-individual "$m" AUC_i --unit mg.d/L --expression "covariate(DOSE) / CL_i"
# The grammar's one structural component: the subject's one-compartment disposition. The event-time
# record reads no state of it, only the exposure the individual parameters carry.
q add-component "$m" generic_ode PK --state central \
  --derivative "central=-CL_i / V_i * central" \
  --dosing direct:central --set 'state_units={"central":{"symbol":"mg"}}'
# Weibull proportional hazards, h(t) = lambda_i k t^(k - 1), with
# ln lambda_i = ln LAMBDA0 + BETA * AUC_i (LAMBDA0 the hazard scale with no drug, time in days).
q add-parameter "$m" LAMBDA0 0.0004 --unit 1
q add-parameter "$m" BETA 0.48 --unit "L/(mg.d)" --domain real
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"LOG_LAMBDA","unit":{"symbol":"1"},"expression":{"op":"add","args":[{"op":"log","arg":{"op":"fixed","id":"LAMBDA0"}},
   {"op":"multiply","args":[{"op":"fixed","id":"BETA"},{"op":"individual","id":"AUC_i"}]}]}}]}}]'
q add-parameter "$m" K 1.3 --unit 1 --role residual
q add-endpoint "$m" AE_ONSET --component PK --prediction output=LOG_LAMBDA --unit 1 \
  --likelihood-json '{"kind":"distribution","family":"weibull_ph","parameters":{"lambda":{"prediction":{"link":"log"}},"k":{"residual":{"id":"K"}}}}' \
  --require compiles
