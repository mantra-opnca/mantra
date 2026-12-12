#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/qsp-ligand-receptor-signal/model.json \
#     sh examples/models/qsp-ligand-receptor-signal/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id qsp-ligand-receptor-signal --force
# Mass-action binding and receptor turnover (time in h, amounts in nmol, concentrations in
# nmol/L in a system of volume V).
q add-parameter "$m" V 1.0 --unit L
q add-parameter "$m" KON 0.5 --unit "L/(nmol.h)"
q add-parameter "$m" KOFF 0.5 --unit 1/h
q add-parameter "$m" KINT 0.1 --unit 1/h
q add-parameter "$m" KSYN 0.2 --unit "nmol/(L.h)"
q add-parameter "$m" KDEG 0.1 --unit 1/h
# Downstream signal: activated by the complex, inhibited by a fraction FI when the inhibitor is
# present, and decaying first order.
q add-parameter "$m" KACT 1.0 --unit "L/(nmol.h)"
q add-parameter "$m" KS 0.3 --unit 1/h
q add-parameter "$m" FI 0.8 --unit 1 --domain bounded:0,1
# The condition: the ligand's starting level and whether the inhibitor is present.
q add-individual "$m" L0_i --unit nmol --expression "covariate(L0) * V"
q add-individual "$m" R0_i --unit nmol --expression "KSYN / KDEG * V"
q add-individual "$m" KACT_i --unit "L/(nmol.h)" --expression "KACT * (1 - covariate(INHIB) * FI)"
q add-component "$m" generic_ode LRS --state L --state R --state C --state S \
  --derivative "L=-KON * L * R / V + KOFF * C" \
  --derivative "R=KSYN * V - KDEG * R - KON * L * R / V + KOFF * C" \
  --derivative "C=KON * L * R / V - (KOFF + KINT) * C" \
  --derivative "S=KACT_i * C / V - KS * S" \
  --dosing direct:L \
  --set 'initial_state={"L":{"source":"individual","id":"L0_i"},"R":{"source":"individual","id":"R0_i"}}'
q add-output "$m" COMPLEX --expression "C / V"
q add-output "$m" SIGNAL --expression "S"
q add-endpoint "$m" COMPLEX --component LRS --prediction output=COMPLEX --unit nmol/L \
  --likelihood proportional_normal --new-residual sigma_prop=PROP_C=0.1:1
q add-endpoint "$m" SIGNAL --component LRS --prediction output=SIGNAL --unit 1 \
  --likelihood proportional_normal --new-residual sigma_prop=PROP_S=0.1:1 --require compiles
