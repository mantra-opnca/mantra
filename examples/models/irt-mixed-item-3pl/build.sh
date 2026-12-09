#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/irt-mixed-item-3pl/model.json sh examples/models/irt-mixed-item-3pl/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id irt-mixed-item-3pl --force
# The latent disability D_i(t) = ETA_D0 + (SLOPE + ETA_S) t (time in years; higher D = more impairment),
# located by construction (mean 0 at baseline) and scaled by holding Var(ETA_D0) = 1 in a fit (held.json).
q add-effect "$m" ETA_D0 --block IIV --variance 1.0
q add-individual "$m" D0_i --unit 1 --expression "ETA_D0"
q add-structural "$m" SLOPE 0.35 --unit 1/a --domain real --individual S_i --mapping additive --effect ETA_S --block IIV --variance 0.15
# Binary items: discrimination A_*, difficulty B_* and, as residual parameters of each item's own
# likelihood, the logit LC_* of its lower asymptote c (the error probability of an unimpaired subject).
for item in REC:1.5:0.0:-2.197225 CMD:2.0:0.5:-2.944439 NAM:1.2:1.0:-1.386294; do
  id=${item%%:*}; rest=${item#*:}; a=${rest%%:*}; rest=${rest#*:}; b=${rest%%:*}; lc=${rest#*:}
  q add-parameter "$m" A_$id "$a" --unit 1 --domain positive
  q add-parameter --unit 1 --domain real -- "$m" B_$id "$b"
  q add-parameter --unit 1 --domain real --role residual -- "$m" LC_$id "$lc"
done
q add-parameter "$m" A_LNG 1.5 --unit 1 --domain positive
q add-parameter "$m" A_WFD 1.0 --unit 1 --domain positive
q add-parameter --unit 1 --domain real --role residual -- "$m" C1_LNG -0.5
q add-parameter "$m" D2_LNG 1.5 --unit 1 --domain positive --role residual
q add-parameter "$m" D3_LNG 1.5 --unit 1 --domain positive --role residual
q add-parameter "$m" C1_WFD 0.0 --unit 1 --domain real --role residual
q add-parameter "$m" D2_WFD 1.2 --unit 1 --domain positive --role residual
q add-parameter "$m" D3_WFD 1.2 --unit 1 --domain positive --role residual
# A doseless generic_ode carries the study time T (dT/dt = 1, years); a state is an amount and must
# stay non-negative, so D, which takes either sign, is computed in each output port from T.
q add-component "$m" generic_ode DISEASE --state T --derivative "T=1" --dosing direct:T
D='{"op":"add","args":[{"op":"individual","id":"D0_i"},{"op":"multiply","args":[{"op":"individual","id":"S_i"},{"op":"state","id":"T"}]}]}'
binary() { printf '{"id":"%s","expression":{"op":"multiply","args":[{"op":"fixed","id":"A_%s"},{"op":"subtract","left":%s,"right":{"op":"fixed","id":"B_%s"}}]}}' "$1" "$1" "$D" "$1"; }
ordered() { printf '{"id":"%s","expression":{"op":"multiply","args":[{"op":"fixed","id":"A_%s"},%s]}}' "$1" "$1" "$D"; }
q patch "$m" --patch "[{\"op\":\"add\",\"path\":\"/scientific_model/interface\",\"value\":{\"inputs\":[],\"outputs\":[
  $(binary REC),$(binary CMD),$(binary NAM),$(ordered LNG),$(ordered WFD)]}}]"
# 3PL items as a mixture, exactly: with probability c an error (a point mass at y = 1), otherwise a 2PL
# response, so P(y = 1) = c + (1 - c) expit(a (D - b)). The 2PL component is the reference
# (logit 0) and the point mass's relative logit is LC, so c = expit(LC).
for id in REC CMD NAM; do
  q add-endpoint "$m" $id --component DISEASE --prediction output=$id --unit 1 --likelihood-json "{
    \"kind\": \"mixed_likelihood\", \"components\": [
      {\"kind\": \"distribution\", \"family\": \"bernoulli\", \"parameters\": {\"theta\": {\"prediction\": {\"link\": \"logit\"}}}},
      {\"kind\": \"point_mass\", \"value\": 1.0, \"weight\": {\"residual\": {\"id\": \"LC_$id\"}}}]}"
done
# Ordered items, categories 1..4 (1 = no impairment): P(y <= k) = expit(c_k - a_j D).
for id in LNG WFD; do
  q add-endpoint "$m" $id --component DISEASE --prediction output=$id --unit 1 --likelihood-json \
    "{\"kind\":\"distribution\",\"family\":\"ordered_logistic\",\"parameters\":{\"eta\":{\"prediction\":{\"link\":\"identity\"}},\"c1\":{\"residual\":{\"id\":\"C1_$id\"}},\"d2\":{\"residual\":{\"id\":\"D2_$id\"}},\"d3\":{\"residual\":{\"id\":\"D3_$id\"}}}}"
done
"$MANTRA" model check "$m" > /dev/null
