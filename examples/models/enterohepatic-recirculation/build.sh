#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/enterohepatic-recirculation/model.json sh examples/models/enterohepatic-recirculation/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id enterohepatic-recirculation --force
# Typical values from Okusanya et al. (2007) Table 2 medians for amprenavir, per kg scaled to 70 kg, as apparent
# oral values (F not estimated). Time in h, amounts in mg.
q add-structural "$m" KA 1.0 --unit 1/h --individual KA_i --mapping none
q add-structural "$m" CL 64.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-structural "$m" VC 69.0 --unit L --individual VC_i --mapping exponential --effect ETA_VC --block IIV --variance 0.09
q add-structural "$m" CLD 22.4 --unit L/h --individual CLD_i --mapping none
q add-structural "$m" VP 393.0 --unit L --individual VP_i --mapping none
# Clearance into the recycling (gallbladder-like) store, its release rate and the time the release starts.
q add-structural "$m" CLB 6.3 --unit L/h --individual CLB_i --mapping exponential --effect ETA_CLB --block IIV --variance 0.09
q add-structural "$m" KB 5.0 --unit 1/h --individual KB_i --mapping none
q add-structural "$m" TREC 7.9 --unit h --individual TREC_i --mapping none
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/random_effects/0/structure","value":{"kind":"block_diagonal","blocks":[["ETA_CL"],["ETA_VC"],["ETA_CLB"]]}}]'
# The store empties into the gut only from TREC on: a select on the time clock whose instant moves with TREC.
# One dose at time 0, so time is time since the dose.
q add-component "$m" generic_ode PK --state GUT --state CENT --state PERI --state REC \
  --derivative "GUT=select(cmp=ge, lhs=time(h), rhs=TREC_i, then=KB_i * REC, otherwise=0.0) - KA_i * GUT" \
  --derivative "CENT=KA_i * GUT - (CL_i + CLB_i + CLD_i) / VC_i * CENT + CLD_i / VP_i * PERI" \
  --derivative "PERI=CLD_i / VC_i * CENT - CLD_i / VP_i * PERI" \
  --derivative "REC=CLB_i / VC_i * CENT - select(cmp=ge, lhs=time(h), rhs=TREC_i, then=KB_i * REC, otherwise=0.0)" \
  --set 'dosing={"mode":"routes","extravascular":{"kind":"direct","compartment":"GUT"}}'
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"CP","expression":{"op":"divide","numerator":{"op":"state","id":"CENT"},"denominator":{"op":"individual","id":"VC_i"}}}]}}]'
q add-endpoint "$m" DV --component PK --prediction output=CP --unit mg/L \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=0.01:mg/L:nonnegative \
  --new-residual sigma_prop=SIGMA_PROP=0.1:1:nonnegative --require compiles
