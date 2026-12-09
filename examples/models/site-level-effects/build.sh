#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/site-level-effects/model.json sh examples/models/site-level-effects/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id site-level-effects-one-compartment-iv --force
q add-structural "$m" CL 5.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.04
q add-structural "$m" V 20.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
# One draw of KAPPA_SITE per site, shared by every subject at that site (block IOG at the group level,
# membership read from the categorical covariate SITE).
q add-effect "$m" KAPPA_SITE --block IOG --variance 0.09
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/random_effects/1/level","value":{"group":{"covariate":"SITE"}}}]'
q set-expression "$m" CL_i --expression "CL * exp(ETA_CL + KAPPA_SITE)"
q add-component "$m" one_compartment_linear PK --set clearance=CL_i --set volume=V_i --set administration=iv_bolus
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.05:mg/L --new-residual sigma_prop=SIGMA_PROP=0.1:1 --require compiles
# The naive control beside it: the same model without the site tier (CL_i = CL * exp(ETA_CL)).
naive="$(dirname "$m")/naive.model.json"
q remove-effect "$m" KAPPA_SITE --output "$naive"
q set-expression "$naive" CL_i --expression "CL * exp(ETA_CL)"
q patch "$naive" --patch '[{"op":"replace","path":"/scientific_model/id","value":"site-level-effects-naive-no-site-tier"}]' --require compiles
