#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/parent-metabolite/model.json sh examples/models/parent-metabolite/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id parent-metabolite --force
# Parent: first-order absorption, one compartment, all of its clearance forms the metabolite (fm = 1 assumed:
# with fm unknown only VM/fm and CLM/fm are identifiable). Time in h, amounts in mg, metabolite in parent mass units.
q add-structural "$m" KA 1.0 --unit 1/h --individual KA_i --mapping none
q add-structural "$m" CL 10.0 --unit L/h --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
q add-structural "$m" V 50.0 --unit L --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.04
q add-structural "$m" CLM 20.0 --unit L/h --individual CLM_i --mapping exponential --effect ETA_CLM --block IIV --variance 0.09
q add-structural "$m" VM 30.0 --unit L --individual VM_i --mapping none
q set-block-structure "$m" IIV --group ETA_CL --group ETA_V --group ETA_CLM
q add-component "$m" generic_ode PK --state GUT --state AP --state AM \
  --derivative "GUT=-KA_i * GUT" \
  --derivative "AP=KA_i * GUT - CL_i / V_i * AP" \
  --derivative "AM=CL_i / V_i * AP - CLM_i / VM_i * AM" \
  --set 'dosing={"mode":"routes","extravascular":{"kind":"direct","compartment":"GUT"}}'
# Observed quantities: the two concentrations (output ports).
q add-output "$m" CP --expression "AP / V_i"
q add-output "$m" CM --expression "AM / VM_i"
q add-endpoint "$m" PARENT --component PK --prediction output=CP --unit mg/L \
  --likelihood proportional_normal --new-residual sigma_prop=PROP_P=0.1:1
q add-endpoint "$m" METABOLITE --component PK --prediction output=CM --unit mg/L \
  --likelihood proportional_normal --new-residual sigma_prop=PROP_M=0.1:1 --require compiles
