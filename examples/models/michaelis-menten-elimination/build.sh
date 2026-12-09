#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/michaelis-menten-elimination/model.json sh examples/models/michaelis-menten-elimination/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id michaelis-menten-elimination --force
# Maximum elimination rate and volume vary between subjects (time in h, amounts in mg); KM is a concentration.
q add-structural "$m" VMAX 20.0 --unit mg/h --individual VMAX_i --mapping exponential --effect ETA_VMAX --block IIV --variance 0.09
q add-structural "$m" V 20.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
q add-parameter "$m" KM 2.0 --unit mg/L
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/random_effects/0/structure","value":{"kind":"block_diagonal","blocks":[["ETA_VMAX"],["ETA_V"]]}}]'
# The kernel's Km is an amount: the concentration KM times the subject's volume.
q add-individual "$m" KMA_i --unit mg --expression "KM * V_i"
q add-component "$m" one_compartment_michaelis_menten PK --set vmax=VMAX_i --set km=KMA_i --set volume=V_i
q add-endpoint "$m" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.05:mg/L:nonnegative \
  --new-residual sigma_prop=SIGMA_PROP=0.1:1:nonnegative --require compiles
