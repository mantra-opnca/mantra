#!/bin/sh
# Authors model.json with `mantra model` commands only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=examples/models/claret-tumor-size/model.json sh examples/models/claret-tumor-size/build.sh
# Time in weeks from the first dose, tumour size (sum of longest diameters) in mm, exposure EXPO a
# dimensionless dose intensity read from the events as a time-varying series (1 = the full dose
# during a treatment week, 0 off treatment).
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id claret-tumor-size-dynamics --force
q add-structural "$m" Y0 100.0 --unit mm --individual Y0_i --mapping exponential --effect ETA_Y0 --block IIV --variance 0.09
q add-structural "$m" KL 0.021 --unit 1/wk --individual KL_i --mapping exponential --effect ETA_KL --block IIV --variance 0.16
q add-structural "$m" KD0 0.1 --unit 1/wk --individual KD0_i --mapping exponential --effect ETA_KD0 --block IIV --variance 0.16
q add-parameter "$m" LAMBDA 0.053 --unit 1/wk
# Y: tumour size. R: the fraction of the initial kill rate left, exp(-LAMBDA t), carried as a state so
# KD(t) = KD0 * R(t) needs no clock. The kill term reads the dose intensity series EXPO.
q add-component "$m" generic_ode TSD --state Y --state R \
  --derivative "Y=KL_i * Y - KD0_i * R * covariate(EXPO) * Y" \
  --derivative "R=-LAMBDA * R" \
  --dosing direct:Y \
  --set 'initial_state={"Y":{"source":"individual","id":"Y0_i"},"R":{"source":"literal","value":1.0}}'
q add-endpoint "$m" TUMOR_SIZE --component TSD --prediction compartment=Y --unit mm \
  --likelihood combined_normal --new-residual sigma_add=SIGMA_ADD=2.0:mm --new-residual sigma_prop=SIGMA_PROP=0.08:1
# The three effects are independent: a block-diagonal structure keeps their covariances at zero.
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/random_effects/0/structure","value":{"kind":"block_diagonal","blocks":[["ETA_Y0"],["ETA_KL"],["ETA_KD0"]]}}]'
# EXPO is a step function: each value holds from its own record until the next (last observation carried forward).
q patch "$m" --patch '[{"op":"add","path":"/scientific_model/covariates","value":[{"id":"EXPO","imputation":"step_forward"}]}]' --require compiles
