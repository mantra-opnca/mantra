#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/ordinal-proportional-odds/model.json \
#     sh examples/models/ordinal-proportional-odds/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id ordinal-proportional-odds --force
# Exposure: each subject's own one-compartment oral PK, its CL, V and KA read from the data (the
# individual estimates of an earlier PK analysis; time in h, amounts in mg, concentrations in mg/L).
q add-individual "$m" CL_i --unit L/h --expression "covariate(CLI)"
q add-individual "$m" V_i --unit L --expression "covariate(VI)"
q add-individual "$m" KA_i --unit 1/h --expression "covariate(KAI)"
q add-component "$m" one_compartment_linear PK --set clearance=CL_i --set volume=V_i --set absorption_rate=KA_i \
  --set administration=extravascular_first_order
# Latent location: an Emax drug effect of the concentration plus a subject effect.
q add-parameter "$m" EMAX 4.0 --unit 1
q add-parameter "$m" EC50 1.0 --unit mg/L
q add-effect "$m" ETA_U --block IIV --variance 1.0
q add-output "$m" LOCATION --expression "ETA_U + EMAX * central / (EC50 * V_i + central)" --unit 1
# Cutpoints c1, c2 = c1 + D2, c3 = c1 + D2 + D3 between the four categories 1..4 (scores 0..3).
q add-parameter "$m" C1 1.0 --unit 1 --domain real --role residual
q add-parameter "$m" D2 1.5 --unit 1 --role residual
q add-parameter "$m" D3 1.5 --unit 1 --role residual
q add-endpoint "$m" RELIEF --component PK --prediction output=LOCATION --unit 1 \
  --likelihood-json '{"kind":"distribution","family":"ordered_logistic","parameters":{"eta":{"prediction":{"link":"identity"}},"c1":{"residual":{"id":"C1"}},"d2":{"residual":{"id":"D2"}},"d3":{"residual":{"id":"D3"}}}}' \
  --require compiles
