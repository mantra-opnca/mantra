#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/sigmoid-emax-effect-compartment/model.json sh examples/models/sigmoid-emax-effect-compartment/build.sh
# Sheiner et al. (1979): two-compartment plasma kinetics, a hypothetical effect compartment linked to plasma by
# ke0, and a sigmoid Emax (Hill) relation between the effect-site concentration and the effect (time in min).
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id sigmoid-emax-effect-compartment --force
# Plasma kinetics (chosen, d-tubocurarine-like scale for a 70 kg adult; not estimates from the source).
q add-structural "$m" CL 0.15 --unit L/min --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-structural "$m" V1 7.0 --unit L --individual V1_i --mapping exponential --effect ETA_V1 --block IIV --variance 0.04
q add-parameter "$m" Q 0.5 --unit L/min
q add-parameter "$m" V2 14.0 --unit L
# Effect-site link and Hill relation: ke0 and Ce50 are the source's mean estimates (0.13 1/min, 0.37 ug/mL); the
# Hill coefficient is chosen. EMAX is complete paralysis, 100 %, estimated like any other parameter.
q add-structural "$m" KE0 0.13 --unit 1/min --individual KE0_i --mapping exponential --effect ETA_KE0 --block IIV --variance 0.09
q add-structural "$m" CE50 0.37 --unit mg/L --individual CE50_i --mapping exponential --effect ETA_CE50 --block IIV --variance 0.04
q add-parameter "$m" GAMMA 4.0 --unit 1
q add-parameter "$m" EMAX 100.0 --unit %
q add-component "$m" generic_ode PKPD --state A1 --state A2 --state CE \
  --derivative "A1=-(CL_i / V1_i) * A1 - (Q / V1_i) * A1 + (Q / V2) * A2" \
  --derivative "A2=(Q / V1_i) * A1 - (Q / V2) * A2" \
  --derivative "CE=KE0_i * (A1 / V1_i - CE)" \
  --dosing direct:A1 \
  --set 'state_units={"A1":{"symbol":"mg"},"A2":{"symbol":"mg"},"CE":{"symbol":"mg/L"}}'
# Observed quantities: plasma concentration and the effect (twitch depression, %),
# EFFECT = EMAX * (CE / CE50)^GAMMA / (1 + (CE / CE50)^GAMMA), the Hill equation written on a dimensionless base.
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"CP","unit":{"symbol":"mg/L"},"expression":{"op":"divide","numerator":{"op":"state","id":"A1"},"denominator":{"op":"individual","id":"V1_i"}}},
  {"id":"EFFECT","unit":{"symbol":"%"},"expression":{"op":"divide",
    "numerator":{"op":"multiply","args":[{"op":"fixed","id":"EMAX"},{"op":"pow","base":{"op":"divide","numerator":{"op":"state","id":"CE"},"denominator":{"op":"individual","id":"CE50_i"}},"exponent":{"op":"fixed","id":"GAMMA"}}]},
    "denominator":{"op":"add","args":[{"op":"constant","value":1.0},{"op":"pow","base":{"op":"divide","numerator":{"op":"state","id":"CE"},"denominator":{"op":"individual","id":"CE50_i"}},"exponent":{"op":"fixed","id":"GAMMA"}}]}}}]}}]'
q add-endpoint "$m" CONC --component PKPD --prediction output=CP --unit mg/L \
  --likelihood proportional_normal --new-residual sigma_prop=PROP_CP=0.1:1
q add-endpoint "$m" PARALYSIS --component PKPD --prediction output=EFFECT --unit % \
  --likelihood additive_normal --new-residual sigma_add=SD_EFFECT=3.0:% --require compiles
