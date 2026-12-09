#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/glucose-insulin-minimal-model/model.json sh examples/models/glucose-insulin-minimal-model/build.sh
# Time in min, glucose mass per body weight in mg/kg, glucose concentration in mg/dL, insulin in pmol/L.
# Plasma insulin INS is the measured input (forcing function), read from the events as a series and
# interpolated linearly between its samples; FPG and INS_BL are each subject's basal glucose and insulin.
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id glucose-minimal-model-ivgtt --force
# Population values: Denti et al. 2010, covariate-free reference values of the Bergman minimal model.
# Their P2 variability (and its 0.876 correlation with SI) is left out: 16 subjects do not inform it.
q add-structural "$m" SG 0.0192 --unit 1/min --individual SG_i --mapping exponential --effect ETA_SG --block IIV --variance 0.0441
q add-structural "$m" VOL 1.70 --unit dL/kg --individual VOL_i --mapping exponential --effect ETA_VOL --block IIV --variance 0.0108
q add-structural "$m" SI 0.0000583 --unit "L/(pmol.min)" --individual SI_i --mapping exponential --effect ETA_SI --block IIV --variance 0.2256
q add-structural "$m" P2 0.0254 --unit 1/min --individual P2_i --mapping none
q set-covariance "$m" ETA_SG ETA_VOL -- -0.01701
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/random_effects/0/structure","value":{"kind":"block_diagonal","blocks":[["ETA_SG","ETA_VOL"],["ETA_SI"]]}}]'
# The basal state: glucose mass FPG * VOL, held there by production SG * FPG * VOL when X = 0.
q add-individual "$m" GB_i --unit mg/kg --expression "covariate(FPG) * VOL_i"
# G: glucose mass per body weight; X: remote insulin action. The bolus doses G.
q add-component "$m" generic_ode MINMOD --state G --state X \
  --derivative "G=SG_i * covariate(FPG) * VOL_i - (SG_i + X) * G" \
  --derivative "X=-P2_i * X + P2_i * SI_i * (covariate(INS) - covariate(INS_BL))" \
  --dosing direct:G \
  --set 'initial_state={"G":{"source":"individual","id":"GB_i"}}'
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/interface","value":{"inputs":[],"outputs":[
  {"id":"GLUCOSE","expression":{"op":"divide","numerator":{"op":"state","id":"G"},"denominator":{"op":"individual","id":"VOL_i"}}}]}}]'
q add-endpoint "$m" PLASMA_GLUCOSE --component MINMOD --prediction output=GLUCOSE --unit mg/dL \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=4.28:mg/dL --new-residual sigma_prop=SIGMA_PROP=0.0227:1
# Insulin is read between its samples by linear interpolation, as the minimal model's forcing function.
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/covariates","value":[{"id":"INS","imputation":{"smooth":{"curve":"linear"}}}]}]' --require compiles
