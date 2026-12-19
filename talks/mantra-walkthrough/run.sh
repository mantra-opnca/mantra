#!/usr/bin/env bash
# Runs every command the walkthrough shows, in order, into run/ (not committed), then writes the
# figures and tables the slides read into figures/ and outputs/.
#
#   cd talks/mantra-walkthrough && ./run.sh            # under ten minutes on a laptop
#   MANTRA=/path/to/mantra ./run.sh                     # another build of the binary
set -euo pipefail
cd "$(dirname "$0")"
M=${MANTRA:-../../target/release/mantra}
PY=(uv run --project ../.. python3)
rm -rf run && mkdir -p run/p1/plots run/p2 figures outputs
q() { "$M" "$@" > /dev/null; }          # run a command, keep its files, drop its stdout

########## Part 1: one study from CSV to VPC ##########
P1=run/p1; F=$P1/oral.model.json; E=run/study.events.json

# Data: a NONMEM-style CSV and a binding profile -> canonical events
"$M" bind-data inputs/study.csv --binding inputs/study.binding.json \
  --output "$E" --report-output $P1/bind.report.json > /dev/null

# Model: six edits from nothing
q model new $F --id oral-1cmt --force
q model add-structural $F CL 4.2 --unit 'L/h' --domain positive --individual CL_i \
  --mapping exponential --effect ETA_CL --block IIV --variance 0.05
q model add-structural $F V 19 --unit L --domain positive --individual V_i \
  --mapping exponential --effect ETA_V --block IIV --variance 0.05
q model add-structural $F Ka 1.1 --unit '1/h' --domain positive --individual Ka_i \
  --mapping exponential --effect ETA_KA --block IIV --variance 0.05
q model add-component $F one_compartment_linear PK --set administration=extravascular_first_order \
  --set clearance=CL_i --set volume=V_i --set absorption_rate=Ka_i
q model add-endpoint $F DV --component PK --prediction central_concentration \
  --likelihood combined_normal --new-residual 'sigma_add=SIGMA_ADD=0.04:mg/L:nonnegative' \
  --new-residual 'sigma_prop=SIGMA_PROP=0.05:1:nonnegative'
"$M" model show $F > $P1/model.txt
"$M" model review $F --events "$E" --evaluate > $P1/review.json

# Before fitting: the objective at the start
"$M" evaluate-population $F "$E" > $P1/eval.json

# Fit, with residual-free individual and typical curves for the profile plot
q fit $F "$E" --bundle $P1/fit \
  --output-trace-request inputs/individual.trace.json --output-trace-request inputs/typical.trace.json
"$M" verify-bundle $P1/fit > $P1/verify.json

# Diagnostics and uncertainty, all from the bundle
plot() { q plot "$@"; }
render() { q plot render "$1.plot.json" --format png --output "$1.png" "${@:2}"; }
plot forest $P1/fit/parameter-uncertainty.json --output $P1/plots/forest.plot.json
render $P1/plots/forest --width 900 --height 600
plot residuals $P1/fit/diagnostics.json --kind cwres --against time --output $P1/plots/cwres_time.plot.json
render $P1/plots/cwres_time
plot residuals $P1/fit/diagnostics.json --kind cwres --against prediction --output $P1/plots/cwres_pred.plot.json
render $P1/plots/cwres_pred
plot residual-qq $P1/fit/diagnostics.json --output $P1/plots/qq.plot.json
render $P1/plots/qq
plot observations "$E" --diagnostics $P1/fit --curve-source trace --trace $P1/fit \
  --subject 1 --subject 8 --subject 17 --subject 40 --record-predictions --output $P1/plots/obs.plot.json
render $P1/plots/obs --width 1000 --height 620

# Prediction-corrected VPC: simulate the fitted model, summarize, plot
q simulate $F "$E" --fit $P1/fit --replicates 200 --seed 87 --bundle $P1/sim
q vpc $F "$E" --fit $P1/fit --simulation $P1/sim --request inputs/vpc.request.json --output $P1/vpc.json
plot vpc $P1/vpc.json --points --unit mg/L --output $P1/plots/vpc.plot.json
render $P1/plots/vpc --width 1000 --height 600

########## Part 2: covariates, then who gets which dose ##########
I=inputs/p2; P2=run/p2; E2=$I/population.events.json; B=$I/base.model.json

# Base fit, then a score screen at it (no refits)
q fit $B $E2 --bundle $P2/base --max-iterations 300

# The NONMEM-style route on the same study: ITS, then importance EM with proposals at each mode
# (IMPMAP-like), then LaplaceContinuous, as one pipeline. Part 1's study is not used: ITS refuses
# censored records by name (issue #440).
q fit-pipeline $B $E2 inputs/pipeline.request.json --bundle $P2/pipeline
q screen-covariates $B $E2 --fit-result $P2/base/estimates.json --request $I/screen-request.json \
  --output $P2/screen.json

# COSSAC: forward and backward on LaplaceContinuous refits
q search-covariates $B $E2 --fit-result $P2/base/estimates.json \
  --request $I/covariate-search-request.json --bundle $P2/search

# PostRe: one draw bank at the base fit, then the full covariate model on it (no refits)
POSTRE=($B $E2 --fit-result $P2/base/estimates.json --request $I/postre-request.json)
q postre bank "${POSTRE[@]}" --output $P2/bank.json
q postre full-model "${POSTRE[@]}" --bank $P2/bank.json --bundle $P2/full-model

# FREM: weight and sex modelled jointly with the random effects
q frem construct $B $E2 --request $I/frem-construction-request.json --package $P2/frem.model.json --overwrite
q fit $P2/frem.model.json $E2 --output $P2/frem.fit.json --max-iterations 300
q uncertainty $P2/frem.model.json $E2 --fit-result $P2/frem.fit.json --draws 300 \
  --output $P2/frem.uncertainty.json
q frem report $P2/frem.model.json $E2 --fit-result $P2/frem.fit.json \
  --uncertainty $P2/frem.uncertainty.json --request $I/frem-report-request.json --bundle $P2/frem-report

# The selected structure, written by authoring commands and refitted
cp $B $P2/final.model.json
q model add-covariate-term $P2/final.model.json CL_i WT --term linear --entry multiplicative --chart log \
  --reference 70 --coefficient THETA_CL_WT=0:1
q model add-covariate-term $P2/final.model.json V_i WT --term linear --entry multiplicative --chart log \
  --reference 70 --coefficient THETA_V_WT=0:1
q model add-covariate-term $P2/final.model.json CL_i SEX --term treatment_contrasts --entry multiplicative \
  --levels F,M --reference-level F --coefficient THETA_CL_SEX_M=0:1
q fit $P2/final.model.json $E2 --bundle $P2/final --max-iterations 300
for fit in base final; do
  q simulate $P2/$fit/model/package.json $E2 --fit $P2/$fit --replicates 200 --seed 380 --bundle $P2/$fit-sim
done

# One project holds every run; plotsets are written from it and rendered
PR=$P2/project
q project init $PR --name covariates-to-dosing
for name in base search final base-sim final-sim full-model frem-report; do
  q project record-attempt --project $PR --bundle $P2/$name --name $name
done
"$M" project starter-plotset --project $PR --kind covariate-search --search search --fit base --refit final \
  --simulation base-sim --refit-simulation final-sim --full-model full-model --vpc-request $I/vpc-request.json \
  > $P2/ps-search.json
"$M" project starter-plotset --project $PR --kind covariate-frem --frem-report frem-report --fit base \
  --simulation base-sim --vpc-request $I/vpc-request.json > $P2/ps-frem.json
for k in search frem; do
  q project add-plotset --project $PR $P2/ps-$k.json --name covariates-$k
  q project render-plotset --project $PR covariates-$k --export-dir $P2/figs/covariates-$k
done

# Compare base and final, and record the decision
"$M" project compare --project $PR base final --name base-vs-final > $P2/compare.json
CMP=$("${PY[@]}" -c "import json;print(json.load(open('$P2/compare.json'))['comparison_id'])")
DROP=$("${PY[@]}" -c "import json;o=lambda f:json.load(open(f))['objective'];\
print(f\"{o('$P2/base/estimates.json')-o('$P2/final/estimates.json'):.1f}\")")
"$M" project decide --project $PR --comparison "$CMP" --select final --name covariate-model \
  --criterion "commensurate comparison; objective drop $DROP for 3 parameters" \
  --rationale "COSSAC selected CL~WT, V~WT and CL~SEX; PostRe and FREM agree on direction and size; \
matched VPC improves in every WT stratum" > $P2/decide.json

# The final estimates, carried into the model by a recorded transfer and extracted
REV=$("$M" project runs --project $PR | "${PY[@]}" -c "import json,sys;print([r['revision_id'] \
  for r in json.load(sys.stdin)['rows'] if 'final' in r['attempt_names']][0])")
"$M" project transfer --project $PR --from-attempt final --to "$REV" --name final-estimates > $P2/transfer.json
REV2=$("${PY[@]}" -c "import json;print(json.load(open('$P2/transfer.json'))['revision_id'])")
q project extract --project $PR "$REV2" --model-file $P2/fitted.model.json

# Who gets which dose: one dose per weight band, at the estimates and over parameter draws
q design $P2/fitted.model.json $I/virtual-population.events.json $I/dosing.request.json --output $P2/dosing.json
q uncertainty $P2/final.model.json $E2 --fit-result $P2/final/estimates.json --draws 50 \
  --output $P2/final.uncertainty.json
q design $P2/final.model.json $I/virtual-population.events.json $I/dosing-uncertain.request.json \
  --parameter-uncertainty-report $P2/final.uncertainty.json --output $P2/dosing-uncertain.json
"$M" project lineage --project $PR "$REV2" > $P2/lineage.json

########## What the slides read ##########
"${PY[@]}" tools/summarize.py
