#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/zero-first-order-absorption/model.json sh examples/models/zero-first-order-absorption/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id zero-first-order-absorption --force
# Holford et al. (1992) K0KA* mean values for cefetamet (ascending-dose study, Table I), as apparent oral values
# (F not estimated; time in h, amounts in mg). Clearance, volume and the zero-order duration vary between subjects.
q add-structural "$m" CL 16.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.04
q add-structural "$m" V 53.4 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
q add-structural "$m" FK0 0.73 --unit 1 --domain bounded:0,1 --individual FK0_i --mapping none
q add-structural "$m" TK0 3.0 --unit h --individual TK0_i --mapping exponential --effect ETA_TK0 --block IIV --variance 0.04
q add-structural "$m" TLAG 0.9 --unit h --individual TLAG_i --mapping none
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/random_effects/0/structure","value":{"kind":"block_diagonal","blocks":[["ETA_CL"],["ETA_V"],["ETA_TK0"]]}}]'
# After the lag, fraction FK0 of each dose enters at a constant rate over TK0; the rest is then absorbed by a
# first-order process whose rate constant is linked, FK0 / ((1 - FK0) TK0), so the input rate is continuous at the
# switch (k0ka_star).
q add-component "$m" mammillary_linear PK --set central_clearance=CL_i --set central_volume=V_i --set 'peripherals=[]' \
  --set 'dosing={"mode":"absorption","model":{"model":"k0ka_star","amount":{"source":"event"},"zero_order_fraction":{"source":"individual","id":"FK0_i"},"duration":{"source":"individual","id":"TK0_i"},"lag":{"source":"individual","id":"TLAG_i"},"bioavailability":{"source":"literal","value":1.0}}}'
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.1:mg/L:nonnegative \
  --new-residual sigma_prop=SIGMA_PROP=0.1:1:nonnegative --require compiles
