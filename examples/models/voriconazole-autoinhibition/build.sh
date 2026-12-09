#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/voriconazole-autoinhibition/model.json sh examples/models/voriconazole-autoinhibition/build.sh
# Auto-inhibition after Kim et al. (2019): clearance CL0 * INH, INH = RCLF + (1 - RCLF) * (1 - CINH / (IC50 + CINH)),
# CINH the concentration in an empirical inhibition compartment; CYP2C19 phenotype on CL0 and RCLF.
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id voriconazole-autoinhibition --force
# Disposition and absorption (Kim et al. Table 2; the second peripheral compartment and the random effect on V2 are left out).
q add-parameter "$m" KA 1.23 --unit 1/h
q add-parameter "$m" V2 35.7 --unit L
q add-parameter "$m" Q 10.9 --unit L/h
q add-parameter "$m" V3 58.9 --unit L
# CYP2C19 phenotype effects (exponential, reference NM = Kim's EM). RM has no effect of its own: Kim et al.
# analysed their one *1/*17 subject with the EMs, so the example reads RM like NM.
q add-parameter "$m" B_CL_IM --unit 1 --domain real -- -0.186
q add-parameter "$m" B_CL_PM --unit 1 --domain real -- -0.746
q add-parameter "$m" B_RCLF_IM --unit 1 --domain real -- -0.51
q add-parameter "$m" B_RCLF_PM --unit 1 --domain real -- -0.44
# Initial clearance and the fraction of it that cannot be inhibited.
q add-parameter "$m" CL0 45.3 --unit L/h
q add-effect "$m" ETA_CL --block IIV --variance 0.0448
q add-individual "$m" CL0_i --unit L/h --expression 'CL0 * exp(B_CL_IM * categorical_covariate_equals(id=CYP2C19, value="IM") + B_CL_PM * categorical_covariate_equals(id=CYP2C19, value="PM") + ETA_CL)'
q add-parameter "$m" RCLF 0.162 --unit 1
q add-effect "$m" ETA_RCLF --block IIV --variance 0.259
q add-individual "$m" RCLF_i --unit 1 --expression 'RCLF * exp(B_RCLF_IM * categorical_covariate_equals(id=CYP2C19, value="IM") + B_RCLF_PM * categorical_covariate_equals(id=CYP2C19, value="PM") + ETA_RCLF)'
# Inhibition compartment: rate constant KIC; IC50 is held at 0.01 mg/L when fitting, as Kim et al. fixed it.
q add-parameter "$m" KIC 0.002 --unit 1/h
q add-parameter "$m" IC50 0.01 --unit mg/L
# Oral doses enter DEPOT after a 0.237 h lag with bioavailability 0.876: Kim et al.'s estimates, written as literals
# on the route (fixed, not parameters), since an oral-only design cannot inform F.
q add-component "$m" generic_ode VORICONAZOLE --state DEPOT --state CENT --state PERI --state CINH \
  --derivative "DEPOT=-KA * DEPOT" \
  --derivative "CENT=KA * DEPOT - (CL0_i / V2) * (RCLF_i + (1.0 - RCLF_i) * (1.0 - CINH / (IC50 + CINH))) * CENT - (Q / V2) * CENT + (Q / V3) * PERI" \
  --derivative "PERI=(Q / V2) * CENT - (Q / V3) * PERI" \
  --derivative "CINH=KIC * (CENT / V2 - CINH)" \
  --set 'dosing={"mode":"routes","extravascular":{"kind":"direct","compartment":"DEPOT","dose_values":{"bioavailability":{"source":"literal","value":0.876},"lag":{"source":"literal","value":0.237}}}}' \
  --set 'state_units={"DEPOT":{"symbol":"mg"},"CENT":{"symbol":"mg"},"PERI":{"symbol":"mg"},"CINH":{"symbol":"mg/L"}}'
# Observed quantity: plasma concentration.
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"CP","unit":{"symbol":"mg/L"},"expression":{"op":"divide","numerator":{"op":"state","id":"CENT"},"denominator":{"op":"fixed","id":"V2"}}}]}}]'
q add-endpoint "$m" CONC --component VORICONAZOLE --prediction output=CP --unit mg/L \
  --likelihood additive_normal --new-residual sigma_add=SD_ADD=0.208:mg/L --require compiles
