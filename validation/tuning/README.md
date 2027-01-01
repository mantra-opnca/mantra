# Tuning sweeps (issue #176)

This is the evidence for `mantra project tune` (`docs/tuning.md`). A sweep runs declared modeling
and analysis choices inside a project. Its candidates are exact revisions with exact analyses, and
its trials are ordinary attempts. It scores them under a protocol pinned before anything runs, and
selects under a rule frozen in the same request, recorded as a project comparison and decision. A
selected-run export carries the sweep's records by digest, and verifies without the project.

Every scenario runs through the release binary on one population. That population is 30 subjects
on the basic oral design, simulated once from `validation/basic/fixtures/simple_truth.model.json`
(`fixtures/tuning/population30.events.json`, written by `validation/scripts/tuning_inputs.py`). The
base model is `validation/basic/fixtures/simple_initial.model.json`.
`validation/scripts/tuning_evidence.py` checks every claim and fails on the first that does not
hold. It writes `reports/tuning.json`, naming attempts and records by stable aliases.
`validation/scripts/render_tuning.py` renders the tables below from that report, and
`validation/scripts/plot_tuning.py` draws the figure. All three run in `just validation`.

![Each candidate of the held-out sweep: its full-data objective, its held-out score where one was computed, and its status.](assets/tuning-sweep.svg)

## Claims

<!-- claims:start -->
| Scenario | Claim | Result |
|---|---|---|
| dry_run | candidates, duplicates and infeasible tuples are every tuple | holds |
| dry_run | one adaptive node is the Laplace objective: the tuple is a duplicate, evaluated once | holds |
| dry_run | the fitter refuses non-centered coordinates outside the joint optimizer, in its own words | holds |
| dry_run | the declared exclusion names its reason | holds |
| dry_run | every transformation compiles: the two-compartment candidates are not base models | holds |
| dry_run | the dry run says before anything runs that the objectives cannot all be ranked | holds |
| dry_run | the dry run records nothing and runs nothing | holds |
| sweep | counts by status reconcile to the frozen inventory | holds |
| sweep | the transformed model whose fit cannot run fails by name and is kept | holds |
| sweep | every ineligible candidate names the gate it failed | holds |
| sweep | a held-out score left unscored says why, and is never a value | holds |
| sweep | the selected candidate has the best held-out score among the eligible | holds |
| sweep | every score is named after its law: held_out(LaplaceContinuous, 3 folds), aic(LaplaceContinuous) | holds |
| sweep | the decision selects the report's attempt from the comparison of every full-data attempt | holds |
| sweep | the decision excludes the ineligible candidates with their reasons | holds |
| sweep | the project verifies, the report held to every attempt's activity link | holds |
| rerun_export | the rerun is a new attempt of the same resolved analysis, linked to the one it repeats | holds |
| rerun_export | the report and the earlier attempt are untouched | holds |
| rerun_export | the export verifies with the project moved away | holds |
| rerun_export | the export carries the report and inventory by digest, the report as the store holds it | holds |
| rerun_export | the export is a new bundle naming the selected run's | holds |
| storage | the data is stored once however many trials read it | holds |
| storage | each standalone bundle carries its own copy of the data the store holds once | holds |
| determinism | a fresh execution one trial at a time on one thread gives the same outcome digest | holds |
| determinism | cancelling the driver cancelled its trial in flight | holds |
| determinism | the resume kept every completed trial once and every cancelled attempt on record | holds |
| determinism | the resumed report has the same outcome digest | holds |
| selection_rules | a tie within the declared tolerance goes to the first in canonical order | holds |
| selection_rules | a tie under the indeterminate rule selects nothing, with a recorded decision | holds |
| selection_rules | no eligible candidate is an indeterminate decision, never a fallback | holds |
| selection_rules | Laplace and adaptive-quadrature objectives are never ranked together | holds |
| selection_rules | a declared objective class ranks one of them, the other ineligible by name | holds |
| selection_rules | a tolerance sweep is an accuracy/cost study: its objectives are never ordered | holds |
| selection_rules | it selects by cost among the settings that agree within the declared amount | holds |
| stopping | the stopping rule stopped the sweep on completed evidence in canonical order | holds |
| stopping | candidates after the stop are never run, and never compared | holds |
| stopping | more trials in flight change who was launched past the stop, never the outcome digest | holds |
| stopping | the budget is its own stop condition and status | holds |
| mixture_count | the mixture candidate counts its class weight among its estimated coordinates | holds |
| mixture_count | both class counts are ranked by BIC, one selected | holds |
| cancelled | the cancelled candidate is its own status, counted, never selected | holds |
<!-- claims:end -->

## 1. A dry run of a mixed sweep

The sweep's axes are: one or two compartments (a `model` axis, by `add_peripheral`), Laplace, AGQ
with 1 node or AGQ with 3 nodes (`fit.marginal_approximation`), and centered or non-centered latent
coordinates (`fit.latent_coordinates`). One cross-axis exclusion is declared. The dry run plans
every tuple and records and runs nothing.

<!-- dry-run:start -->
12 tuples: 3 candidates, 2 duplicates, 7 infeasible. Running them would take 3 attempts (1 per candidate).

| Tuple | Values | Resolves to |
|---:|---|---|
| 0 | one / laplace / centered | candidate (c1) |
| 1 | one / laplace / noncentered | infeasible: refused_by_fitter |
| 2 | one / agq1 / centered | duplicate (c1) |
| 3 | one / agq1 / noncentered | infeasible: refused_by_fitter |
| 4 | one / agq3 / centered | candidate (c2) |
| 5 | one / agq3 / noncentered | infeasible: refused_by_fitter |
| 6 | two / laplace / centered | candidate (c3) |
| 7 | two / laplace / noncentered | infeasible: refused_by_fitter |
| 8 | two / agq1 / centered | duplicate (c3) |
| 9 | two / agq1 / noncentered | infeasible: refused_by_fitter |
| 10 | two / agq3 / centered | infeasible: constraint_excluded |
| 11 | two / agq3 / noncentered | infeasible: constraint_excluded |

The plan's notes:

- the candidates are fitted under 2 objective declarations (AdaptiveGaussHermiteContinuous: c2; LaplaceContinuous: c1 c3): an objective, AIC or BIC order over more than one is incompatible unless a gate declares one class
<!-- dry-run:end -->

## 2. A held-out sweep

The model axis is one compartment, two compartments, or a "broken" transform. The broken value
compiles, but its initial clearance of `1e300` makes the fit fail at run time. The optimizer axis
is RTR or BFGS. The candidates are ranked by a three-fold leave-subjects-out held-out score under
`LaplaceContinuous`, with AIC and BIC (`n` = informative records) computed beside it. Three trials
run at a time.

<!-- sweep:start -->
Outcome: **selected** c2 (selection; stop `completed`). The decision recorded 2 exclusions over the comparison of every full-data attempt (standings: 4 compared, 2 failed).

| Candidate | Status | Objective (nats) | AIC | BIC | Held-out (nats) | k | Trials | Why |
|---|---|---:|---:|---:|---:|---:|---|---|
| c1 | eligible_not_selected | -57.8124 | -93.6247 | -55.3377 | -42.2360001 | 11 | full:completed x1, score0:completed x1, score1:completed x1, score2:completed x1, train0:completed x1, train1:completed x1, train2:completed x1 |  |
| c2 | selected | -57.8124 | -93.6247 | -55.3377 | -42.2360271 | 11 | full:completed x1, score0:completed x1, score1:completed x1, score2:completed x1, train0:completed x1, train1:completed x1, train2:completed x1 |  |
| c3 | ineligible | -53.7032 | -81.4065 | -36.1582 | -41.8384852 | 13 | full:completed x1, score0:completed x1, score1:completed x1, score2:completed x1, train0:completed x1, train1:completed x1, train2:completed x1 | failed converged (false) |
| c4 | ineligible | -57.8153 | -89.6306 | -44.3823 |  | 13 | full:completed x1, train0:completed x1 | failed converged (false), metric held_out_objective (held-out fold 0: the training fit <attempt> did not converge and the protocol scores only converged training fits) |
| c5 | failed |  |  |  |  | 0 | full:failed x1 | the full-data attempt <attempt> failed: numerical failure: subject s01 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite |
| c6 | failed |  |  |  |  | 0 | full:failed x1 | the full-data attempt <attempt> failed: numerical failure: subject s01 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite |
<!-- sweep:end -->

`k` is the number of estimated coordinates the information criteria counted, each named in the
report (`counted_coordinates`).

## 3. Selection rules

Each row is its own sweep under one rule. It shows a tie under both tie rules, a sweep with no
eligible candidate (gated on a qualified uncertainty report the fits never computed), Laplace
against three-node AGQ ranked by BIC, the same with a declared objective class, and a
gradient-tolerance sweep, which is an accuracy/cost study.

<!-- rules:start -->
| Rule | Study | Outcome | Selected or why | Decision recorded | Statuses |
|---|---|---|---|---|---|
| accuracy_cost | accuracy_cost | selected | c2 | yes | c1 eligible_not_selected, c2 selected |
| accuracy_objective | accuracy_cost | indeterminate | incompatible_objectives | yes | c1 eligible_not_selected, c2 eligible_not_selected |
| incompatible | selection | indeterminate | incompatible_objectives | yes | c1 eligible_not_selected, c2 eligible_not_selected |
| no_eligible | selection | indeterminate | no_eligible_candidate | yes | c1 ineligible, c2 ineligible |
| objective_class | selection | selected | c1 | yes | c1 selected, c2 ineligible |
| tie_canonical | selection | selected | c1 | yes | c1 selected, c2 eligible_not_selected |
| tie_indeterminate | selection | indeterminate | tie | yes | c1 eligible_not_selected, c2 eligible_not_selected |
<!-- rules:end -->

## 4. Early stopping and the budget

Six candidates are run: one or two compartments, under RTR, BFGS or L-BFGS. The `no_improvement`
rule has patience 1. It runs once with one trial in flight and once with three, and the budget
variant runs three candidates.

<!-- stopping:start -->
| Run | Stop | Considered | Not considered after stop | Selected | Outcome digest |
|---|---|---:|---:|---|---|
| budget | budget | 3 | 0 | c1 | D3 |
| stop_concurrent | stopping_rule | 3 | 3 | c1 | D2 |
| stop_serial | stopping_rule | 3 | 3 | c1 | D2 |
<!-- stopping:end -->

With three trials in flight, more candidates may be launched before the rule fires. Each of those
is `past_stop_point` (cancelled, or ended), never compared, and hashes as one not considered after
the stop. So the outcome digest is the serial run's.

## 5. A mixture's class count

The model axis is one class, or two classes by the typed `add_population_mixture` operation
(`docs/model-authoring.md`). That operation splits `CL` into `CL_SLOW` and `CL_FAST` with fitted
weights. The two are ranked by BIC. The two-class candidate counts its split clearance and its one
free class weight among its estimated coordinates.

<!-- mixture:start -->
Outcome: **selected** c1.

| Candidate | Status | Objective (nats) | BIC | k |
|---|---|---:|---:|---:|
| c1 | selected | -57.8124 | -55.3377 | 11 |
| c2 | eligible_not_selected | -60.0022 | -48.7562 | 13 |
<!-- mixture:end -->

## 6. Determinism and resume

The held-out sweep is run three ways: fresh at another concurrency and thread count; and
interrupted by cancelling its driver mid-run, then resumed (`project tune-resume`).

<!-- determinism:start -->
Cancelling the driver cancelled the trial it had in flight; the resume kept the cancelled attempt on record and ran it again, and duplicated 0 completed trials.

| Execution | Outcome digest |
|---|---|
| concurrency 3, `--threads 2` | D1 |
| fresh, concurrency 1, `--threads 1` | D1 (equal) |
| interrupted (driver cancelled) and resumed | D1 (equal) |
<!-- determinism:end -->

An inventory frozen under another engine is refused as a resume by name. The test is
`crates/mantra-cli/tests/tuning.rs` (`a_sweep_selects_reruns_exports_and_agrees_with_a_fresh_execution`).
That test also covers a rerun from pinned inputs, which is repeated here in section 2's project.

## 7. Storage and the selected-run export

<!-- storage:start -->
| Quantity | Value |
|---|---|
| events document | 43321 bytes |
| copies of it in the project store | 1 |
| run records (every trial) | 24 |
| completed full-data runs | 4 |
| copies of it if each were a standalone bundle | 4 |
| export: artifacts | fit_configuration, fit_estimates, fit_stage_request_source, parameter_uncertainty_report, parameter_uncertainty_request, population_diagnostics, population_evaluation, tuning_export, tuning_inventory, tuning_report |
| export: verifies with the project moved away | yes |
<!-- storage:end -->

The candidate runs stay project run records over the project's one copy of the data. A standalone
bundle of any of them is made on demand (`project materialize`). Only the selected run is exported,
as a new bundle, with the report and inventory as two more digest-checked artifacts.
