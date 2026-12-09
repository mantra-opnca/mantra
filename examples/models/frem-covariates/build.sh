#!/bin/sh
# Authors model.json: the base model with `mantra model` commands, then `mantra frem construct`, which
# adds the covariates' rows to the subject block from the events. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/frem-covariates/model.json sh examples/models/frem-covariates/build.sh
set -eu
m="$MODEL"
dir=examples/models/frem-covariates
q() { "$MANTRA" model "$@" > /dev/null; }
base="$(dirname "$m")/base.model.json"
q new "$base" --id frem-covariates-one-compartment-oral --force
q add-structural "$base" CL 4.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-structural "$base" V 20.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
q add-structural "$base" Ka 1.2 --unit 1/h --individual Ka_i --mapping exponential --effect ETA_KA --block IIV --variance 0.16
q add-component "$base" one_compartment_linear PK --set clearance=CL_i --set volume=V_i --set absorption_rate=Ka_i \
  --set administration=extravascular_first_order
q add-endpoint "$base" DV --component PK --prediction central_concentration --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.05:mg/L --new-residual sigma_prop=SIGMA_PROP=0.1:1 --require compiles
# WT (log, reference 70 kg) and AGE (identity, reference 40 a) join ETA_CL and ETA_V's block; ETA_KA stays apart.
"$MANTRA" frem construct "$base" "$dir/events.json" --request "$dir/construction-request.json" --package "$m" \
  --overwrite > /dev/null
rm -f "$base"
