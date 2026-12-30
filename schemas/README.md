# Schemas

Run `just schemas` to regenerate the type-derived Draft 2020-12 JSON schemas, or
`just schemas-check` to meta-validate them, detect checked-in drift, and validate
the model, current event, standalone data-binding profile/report, geometry, explicit
parameter-uncertainty request/report, derived-metric request/report (issue #64), output-trace request/report (issue #100), model-event trace (issue #194; `mantra model-events`), decision request/report (issue #66), surface-exploration request/report/point-row (issue #65), population search request, archive row and archive header (issue #306; `mantra fit --optimizer gage|cma-es --search-request`), identifiability request/report (issue #61), event-process VPC request/summary (issue #401; `mantra vpc`), model source and expansion report (issue #19; `mantra model expand`), fit benchmark request/report (issue #86; `mantra benchmark-fit`), causal exposure-response request/report (issue #281; `mantra causal-er`), effect sample request, typed effect samples, effect proposal request, effect proposal, and effect refit request/report (issue #227, research; `mantra propose-effect sample|propose|lower|refit`), PostRe request, subject-surface bank, bank check, surface report, selection, recycled stepwise, recycled LASSO and refit reports (issue #318, research; `mantra postre bank|check|surface|select|stepwise|lasso|refit`), MIE bioequivalence request/report (issue #237; `mantra mie-be`), model-averaging request/report (issue #322; `mantra average-models`), Model Master File request, evidence plan, assessment and export manifest (issue #328; `mantra mmf check|build|verify`), population description, aggregation request and the aggregation check, moments, evaluation and fit reports (issue #207, research; `mantra aggregate check|moments|evaluate|fit|simulate`), model discrimination request, check, report and mapped-power report (issue #238, research; `mantra discriminate check|apply|study|mapped`), local-sensitivity request/report and output-trace sensitivity report (issue #65), model composition, composition record, and composition stage request/record (issue #34; `mantra compose`, `mantra compose-stage`), and
uncertainty-driven simulation artifacts, the project contract's manifests (issue #274, Stage 0:
project, refs, model revision, data artifact, data view, analysis, attempt, run record, step and
step receipt; `validation/project/fixtures/`; the step analysis request of issue #288,
`validation/project/fixtures/store/steps/step-001/source/analysis.json`; and the Stage 2 records
of issue #290: the comparison, the decision, the run table and the project archive; and the worked
example's records: the data correction, the staleness report and the lineage; and the garbage
collection report), the job records (issue
#189: request, supervisor, exit), the plot specification (`mantra.plot-spec/v1alpha2`; v1alpha1 is a
read-only migration input), the plot theme and the plot rendering record (issue #87;
`validation/plotting/fixtures/`), and the model screening request,
mechanism catalog, candidate graph and report (issue #50; `fixtures/screening/`,
`crates/mantra-screening/catalog/v1.json`), and the covariate screening request and report
(issue #85; `fixtures/screening/wt_covariates.*`), and the FREM construction request and report,
report request and report, and simulation report (issue #212; `fixtures/frem/`), and the
objective decomposition report (issue #225; `mantra objective-decomposition`,
`validation/multi_endpoint_likelihood_contributions/reports/`), and the tuning request, plan,
inventory and report (issue #176; `docs/tuning.md`, `fixtures/tuning/`), and the model map
(issue #223; `docs/model-map.md`, `mantra model show --view map --format json`) and its flat
tables (issue #334; `--format tables`), both `v1alpha2`; their `v1alpha1` schemas
(`model-map-v1alpha1.schema.json`, `model-map-tables-v1alpha1.schema.json`) are kept for the
read-only migration inputs and validate `validation/model_map/fixtures/v1alpha1/`, and the
model intent review (issue #336, `v1alpha2` since #407; `docs/model-authoring.md`, `mantra model
review`; `validation/model_authoring/reports/review_*.json`), whose `v1alpha1` schema
(`model-review-v1alpha1.schema.json`) is kept read-only and validates
`validation/model_authoring/fixtures/v1alpha1/`, and the document service's own contracts
(issue #384; `docs/document-authoring.md`): the catalog listing, check, view, draft, edit,
status, guided-entry step and export reports (`document-*.schema.json`), and the status snapshot a
run keeps for `mantra status` (issue #417; `docs/cli-output.md`), and the terminal workspace's
diagnostic record, agent request (`v1alpha2`) and agent response (issue #335; `docs/agents.md`), and
the machine-readable command surfaces of issue #430: the command catalog (`mantra commands`),
`project show`'s document, a `fit-pipeline` step's submission and the run its driver writes.
Every schema here is an
entry of the one document catalog `mantra schema` writes from; `mantra document schemas` lists
them with their roles and the commands that read them. Legacy
v1alpha1-v1alpha3 event inputs migrate to the
current v1alpha5 unified-dose document and are not valid against its generated schema.
The retained v1alpha1 through v1alpha4 model packages are likewise migration
evidence; generated model schemas describe v1alpha5 output only (the dose-route set,
`routes`, issue #259, is an additive v1alpha5 field that older versions cannot declare).

## Project manifest changes for the worked example (issue #274)

The project manifests are pre-release `v1alpha1` documents, and these changes keep their schema
versions. A store written before them does not load where it used the old shapes. The committed
store is regenerated by `just project-fixtures`.

- `mantra.model-revision/v1alpha1`: `transformed_from.operation` (untyped JSON) is replaced by
  `operations`, a list of typed transform operations, and `diff` is a typed structural diff.
  `composed_from` gains an optional `composition` (the document and flattening record digests).
  `initialized_from` gains a required `base`, the revision whose structure is kept, and its
  `transfer` records every value taken, renames, kept and untransferred ids and the source's
  standing. `imported_from` gains `retained`, the source artifacts the store keeps. Issue #59 adds
  the authoring operations to the list (`add_parameter`, `set_parameter`, `remove_parameter`,
  `add_random_effect`, `remove_random_effect`, `add_individual`, `set_expression`,
  `remove_individual`, `set_component`, `add_endpoint`, `remove_endpoint`, `rename`,
  `set_dose_value`), an additive change: a recorded revision stays valid.
- `mantra.attempt/v1alpha1` gains an optional `failure`, the command's terminal failure message.
- `mantra.project-refs/v1alpha1` gains the ref kind `correction`.
- New: `mantra.data-correction/v1alpha1`, `mantra.staleness-report/v1alpha1`,
  `mantra.lineage/v1alpha1`.
- Garbage collection (`docs/project-contract.md` section 18): new `mantra.project-gc/v1alpha1`;
  `mantra.project-archive/v1alpha1` gains the payload disposition `collected` (`recorded_at`,
  `runs`), additive, so an archive written before it still loads.

## The objective decomposition (issue #225)

A population evaluation, a subject evaluation, an occasion-level and a group-level evaluation and
every fit result gain an optional `objective_decomposition`, and a population mixture's class an
optional `mixture_marginalization_nll`: additive v1alpha changes, with no schema version moved. A
document written before them reads as before (the fields are absent); a binary from before them
cannot read a document that carries them, since the evaluation types refuse unknown fields. The
variability diagnostic's derived moments (`natural_mean`, `natural_variance`, ...) read `null` as
`NaN`, so a fit whose moment overflowed reads back.

## Virtual population events (issue #470)

- New: `mantra.virtual-population-request/v1alpha1` and `mantra.virtual-population-report/v1alpha1`
  (`docs/virtual-population-events.md`).
- `mantra.data-artifact/v1alpha1` gains the kinds `virtual_population_request` and
  `virtual_population_report` and an optional `generated_from`: additive, so a recorded artifact
  stays valid; a binary from before them cannot read an artifact that carries them.

## Shortest-distance residuals (issue #501)

- New: `mantra.geometric-residual-request/v1alpha1` and `mantra.geometric-residual-report/v1alpha1`
  (`docs/geometric-residuals.md`).
- `mantra.model-package/v1alpha5` gains the likelihood kind `geometric_distance`: additive, so a
  recorded package stays valid and keeps its hash; a binary from before it refuses a package that
  declares it.

## The ODE solver a fit chose (issue #476)

An execution record gains an optional `ode_solver`, absent wherever the declared solver ran, so a
document written before it reads as before.
