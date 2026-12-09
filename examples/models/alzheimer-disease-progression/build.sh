#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/alzheimer-disease-progression/model.json sh examples/models/alzheimer-disease-progression/build.sh
# Time in days, ADAS-cog in score points (written as the dimensionless unit 1), tacrine in mg and mg/d.
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id alzheimer-disease-progression --force
# Natural history: baseline score and linear progression rate (Holford and Peace 1992: S0 = 28.7, alpha = 6.17 /year).
q add-structural "$m" S0 28.7 --unit 1 --individual S0_i --mapping exponential --effect ETA_S0 --block IIV --variance 0.1
q add-structural "$m" ALPHA 0.01689 --unit 1/d --individual ALPHA_i --mapping exponential --effect ETA_ALPHA --block IIV --variance 0.09
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/random_effects/0/structure","value":{"kind":"block_diagonal","blocks":[["ETA_S0"],["ETA_ALPHA"]]}}]'
# Drug: equilibration rate of the effect compartment (t1/2 = 20.9 d), symptomatic offset at 80 mg/d
# (beta_a = -2.99 points), and a protective fraction of the progression rate at 80 mg/d (an assumption of
# this example, not a tacrine estimate).
q add-parameter "$m" KEQ 0.03316 --unit 1/d
q add-parameter "$m" EOFF 2.99 --unit 1
q add-parameter "$m" EPROT 0.5 --unit 1
# A: amount in the effect compartment; its outflow KEQ * A is the equilibrated dose rate (mg/d), which
# follows a constant-rate input R as KEQ * A -> R with half-time ln 2 / KEQ.
# P: the progression accumulated since baseline, slowed by the protective effect.
q add-component "$m" generic_ode DISEASE --state A --state P \
  --derivative "A=-KEQ * A" \
  --derivative "P=ALPHA_i * (1 - EPROT * KEQ * A / 80)" \
  --dosing direct:A
# The observed score: baseline + progression - symptomatic offset (output port; no text form for one).
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"ADAS","expression":{"op":"add","args":[{"op":"individual","id":"S0_i"},{"op":"state","id":"P"},
   {"op":"negate","arg":{"op":"multiply","args":[{"op":"fixed","id":"EOFF"},{"op":"fixed","id":"KEQ"},{"op":"state","id":"A"},{"op":"constant","value":0.0125}]}}]}}]}}]'
q add-endpoint "$m" ADAS_COG --component DISEASE --prediction output=ADAS --unit 1 \
  --likelihood additive_normal --new-residual sigma_add=SIGMA_ADAS=3.14:1 --require compiles
