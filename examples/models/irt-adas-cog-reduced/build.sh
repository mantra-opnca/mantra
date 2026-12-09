#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/irt-adas-cog-reduced/model.json sh examples/models/irt-adas-cog-reduced/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id irt-adas-cog-reduced --force
# The latent disability D_i(t) = ETA_D0 + (SLOPE + ETA_S) t, in units of the baseline population's
# standard deviation (time in years; higher D = more impairment). Its location is fixed by construction
# (no population mean at baseline: mean 0) and its scale by holding Var(ETA_D0) = 1 in a fit (held.json).
q add-effect "$m" ETA_D0 --block IIV --variance 1.0
q add-individual "$m" D0_i --unit 1 --expression "ETA_D0"
q add-structural "$m" SLOPE 0.35 --unit 1/a --domain real --individual S_i --mapping additive --effect ETA_S --block IIV --variance 0.15
# Item parameters: discrimination A_* (positive) and, for binary items, difficulty B_* (the latent
# disability at which an error has probability 1/2).
for item in ORI:1.5:-0.5 NAM:1.0:1.0 CMD:2.0:0.5 PRX:1.2:0.0; do
  id=${item%%:*}; rest=${item#*:}; a=${rest%%:*}; b=${rest#*:}
  q add-parameter "$m" A_$id "$a" --unit 1 --domain positive
  q add-parameter --unit 1 --domain real -- "$m" B_$id "$b"
done
q add-parameter "$m" A_LNG 1.5 --unit 1 --domain positive
q add-parameter "$m" A_WFD 1.0 --unit 1 --domain positive
# A doseless generic_ode carries the study time T (dT/dt = 1 from T(0) = 0, in years). A state is an
# amount and must stay non-negative, so the latent D, which takes either sign, is not a state: each
# output port computes it from T.
q add-component "$m" generic_ode DISEASE --state T --derivative "T=1" --dosing direct:T
# Cut points of the two ordered items on the item's own logit scale: c1, c2 = c1 + d2, c3 = c2 + d3
# (residual parameters, each owned by its item's endpoint).
q add-parameter --unit 1 --domain real --role residual -- "$m" C1_LNG -0.5
q add-parameter "$m" D2_LNG 1.5 --unit 1 --domain positive --role residual
q add-parameter "$m" D3_LNG 1.5 --unit 1 --domain positive --role residual
q add-parameter "$m" C1_WFD 0.0 --unit 1 --domain real --role residual
q add-parameter "$m" D2_WFD 1.2 --unit 1 --domain positive --role residual
q add-parameter "$m" D3_WFD 1.2 --unit 1 --domain positive --role residual
# One output port per item, its linear predictor: a_j (D - b_j) for a binary item, a_j D for an ordered
# one, with D = D0_i + S_i T (the grammar has no text form for output ports).
D='{"op":"add","args":[{"op":"individual","id":"D0_i"},{"op":"multiply","args":[{"op":"individual","id":"S_i"},{"op":"state","id":"T"}]}]}'
binary() { printf '{"id":"%s","expression":{"op":"multiply","args":[{"op":"fixed","id":"A_%s"},{"op":"subtract","left":%s,"right":{"op":"fixed","id":"B_%s"}}]}}' "$1" "$1" "$D" "$1"; }
ordered() { printf '{"id":"%s","expression":{"op":"multiply","args":[{"op":"fixed","id":"A_%s"},%s]}}' "$1" "$1" "$D"; }
q patch "$m" --patch "[{\"op\":\"add\",\"path\":\"/scientific_model/interface\",\"value\":{\"inputs\":[],\"outputs\":[
  $(binary ORI),$(binary NAM),$(binary CMD),$(binary PRX),$(ordered LNG),$(ordered WFD)]}}]"
# Binary items: y = 1 is an error, P(y = 1) = expit(a_j (D - b_j)).
for id in ORI NAM CMD PRX; do
  q add-endpoint "$m" $id --component DISEASE --prediction output=$id --unit 1 --likelihood-json \
    '{"kind":"distribution","family":"bernoulli","parameters":{"theta":{"prediction":{"link":"logit"}}}}'
done
# Ordered items, categories 1..4 (1 = no impairment): P(y <= k) = expit(c_k - a_j D).
for id in LNG WFD; do
  q add-endpoint "$m" $id --component DISEASE --prediction output=$id --unit 1 --likelihood-json \
    "{\"kind\":\"distribution\",\"family\":\"ordered_logistic\",\"parameters\":{\"eta\":{\"prediction\":{\"link\":\"identity\"}},\"c1\":{\"residual\":{\"id\":\"C1_$id\"}},\"d2\":{\"residual\":{\"id\":\"D2_$id\"}},\"d3\":{\"residual\":{\"id\":\"D3_$id\"}}}}"
done
"$MANTRA" model check "$m" > /dev/null
