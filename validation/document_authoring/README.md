# Documents built with `mantra document`, with no handwritten JSON (issue #384)

Analysts used to write the JSON that MANTRA's commands read by hand. That covers binding profiles,
VPC requests, figures, themes, plotsets and every other request. `mantra document`
([`docs/document-authoring.md`](../../docs/document-authoring.md)) builds them from typed
operations, or from plain answers to guided questions, for every contract the schema catalog
registers. The result is ordinary JSON, read by the same commands as before.

This page is the evidence that the builder reproduces real documents, and that each export is
accepted by the command that reads it. It shows the same for R, and that every refusal the issue
names is reported by name and writes nothing. It also holds the coverage matrix over every
registered contract.

**No moderated usability study was run.** The owner decided this on issue #384. The scripted CLI
and R transcripts below are the evidence; no analyst was observed using the commands.

## How the study works

`validation/scripts/document_authoring.py` takes ten documents that other studies commit and
read, and rebuilds each one from `mantra document new`:

- one `choose` where the schema has a union;
- one `set` per value, with the value's kind said (`--string`, `--number`, `--integer`,
  `--boolean`, `--null`);
- one `insert` per array element.

The script reads which command to type from `mantra document show --schema` at each pointer,
never from the target file's layout. The walk is the same for every contract: none of the code
names a field. A contract the catalog registers is therefore built the same way, with no new
command and no new code. The model-integrated-evidence request (the "generality" row) is that
case: nothing in the builder was written for it.

The script holds each export to its target and passes it to its consumer. The R package then
builds each document from R values (`mantra_document_fill()`, the generated script below), and
its export must be the CLI's byte for byte. A guided session (`mantra document prompt`) answers
the binless VPC request in plain words, and its export must match the typed build's bytes.

<!-- summary:start -->
| Workflow | Contract | Committed target | Typed edits | Integers widened | R export identical | Consumer |
|---|---|---|---:|---:|---|---|
| binding | `data-binding` | `fixtures/one_compartment_oral.binding.json` | 33 | 0 | yes | `bind-data` |
| vpc | `vpc-request` | `validation/vpc/fixtures/requests/vpc.json` | 13 | 0 | yes | `vpc` |
| vpc-binless | `vpc-request` | `validation/vpc/fixtures/requests/binless_kernel.json` | 15 | 0 | yes | `vpc` |
| vpc-categorical | `categorical-vpc-request` | `validation/vpc/fixtures/requests/categorical_counts_stratified.json` | 16 | 3 | yes | `vpc` |
| vpc-survival | `survival-vpc-request` | `validation/vpc/fixtures/requests/survival.json` | 22 | 0 | yes | `vpc` |
| vpc-derived | `derived-metric-vpc-request` | `validation/vpc/fixtures/requests/derived.json` | 199 | 0 | yes | `vpc` |
| figure | `plot-spec` | `validation/plotting/figures/shrinkage.figure.json` | 55 | 0 | yes | `plot render` |
| theme | `plot-theme` | `validation/plotting/fixtures/theme_light.json` | 196 | 0 | yes | `plot render` |
| plotset | `plotset` | `validation/plotsets/fixtures/plotset.json` | 125 | 0 | yes | `project validate-plotset` |
| generality | `mie-bioequivalence-request` | `validation/mie_bioequivalence/fixtures/typical.mie-request.json` | 70 | 0 | yes | `mie-be` |
<!-- summary:end -->

"Typed edits" counts the `set`, `choose` and `insert` commands. "Integers widened" counts the
whole numbers a target writes as integers (`6`) in fields that hold a double. There the export
writes `6.0`, as the field's owner writes it; the consumer reads both the same:

<!-- widened:start -->
| Workflow | Pointers |
|---|---|
| vpc-categorical | `/binning/edges/0`, `/binning/edges/2`, `/binning/edges/3` |
<!-- widened:end -->

## Claims

<!-- claims:start -->
| Workflow | Claim | Result |
|---|---|---|
| binding | the draft is complete | holds |
| binding | the export is the committed document, value for value and kind for kind | holds |
| vpc | the draft is complete | holds |
| vpc | the export is the committed document, value for value and kind for kind | holds |
| vpc-binless | the draft is complete | holds |
| vpc-binless | the export is the committed document, value for value and kind for kind | holds |
| vpc-categorical | the draft is complete | holds |
| vpc-categorical | the export is the committed document, value for value and kind for kind | holds |
| vpc-survival | the draft is complete | holds |
| vpc-survival | the export is the committed document, value for value and kind for kind | holds |
| vpc-derived | the draft is complete | holds |
| vpc-derived | the export is the committed document, value for value and kind for kind | holds |
| figure | the draft is complete | holds |
| figure | the export is the committed document, value for value and kind for kind | holds |
| theme | the draft is complete | holds |
| theme | the export is the committed document, value for value and kind for kind | holds |
| plotset | the draft is complete | holds |
| plotset | the export is the committed document, value for value and kind for kind | holds |
| plotset | the plotset's context layer runs against the project and passes | holds |
| generality | the draft is complete | holds |
| generality | the export is the committed document, value for value and kind for kind | holds |
| guided | the session ends on :done with nothing left to ask | holds |
| guided | the guided export is the typed build's export byte for byte | holds |
| guided | no answer was JSON | holds |
<!-- claims:end -->

Every export was read by its consumer. Each command below ran on the export and exited 0. The
plotset's consumer and its context check ran against a project the study builds from the
committed golden fit and two simulations of it:

<!-- consumers:start -->
```text
mantra bind-data fixtures/one_compartment_oral.csv --binding '$SCRATCH/binding.json' --output '$SCRATCH/bound.events.json'
mantra vpc validation/plotting/fixtures/golden_bundle/model/package.json validation/plotting/fixtures/golden_bundle/events.json --fit validation/plotting/fixtures/golden_bundle --simulation '$SCRATCH/golden.simulation.json' --request '$SCRATCH/vpc.json' --output '$SCRATCH/vpc.summary.json'
mantra vpc validation/plotting/fixtures/golden_bundle/model/package.json validation/plotting/fixtures/golden_bundle/events.json --fit validation/plotting/fixtures/golden_bundle --simulation '$SCRATCH/golden.simulation.json' --request '$SCRATCH/vpc-binless.json' --output '$SCRATCH/vpc-binless.summary.json'
mantra vpc validation/custom_likelihood/fixtures/one_compartment_poisson.model.json validation/vpc/fixtures/counts.events.json --simulation '$SCRATCH/counts.simulation.json' --request '$SCRATCH/vpc-categorical.json' --output '$SCRATCH/vpc-categorical.summary.json'
mantra vpc validation/tte/fixtures/weibull_ph_right_censored.model.json validation/vpc/fixtures/event_times.events.json --simulation '$SCRATCH/events.simulation.json' --request '$SCRATCH/vpc-survival.json' --output '$SCRATCH/vpc-survival.summary.json'
mantra vpc validation/vpc/fixtures/derived_endpoints.model.json validation/vpc/fixtures/derived_endpoints.events.json --simulation '$SCRATCH/derived.simulation.json' --request '$SCRATCH/vpc-derived.json' --output '$SCRATCH/vpc-derived.summary.json'
mantra plot render '$SCRATCH/figure.json' --format svg --output '$SCRATCH/figure.svg'
mantra plot render '$SCRATCH/figure.json' --theme '$SCRATCH/theme.json' --format svg --output '$SCRATCH/figure-themed.svg'
mantra project validate-plotset --project '$SCRATCH/project' '$SCRATCH/plotset.json'
mantra mie-be validation/mie_bioequivalence/fixtures/analysis.model.json validation/mie_bioequivalence/fixtures/study_n24_rich.events.json '$SCRATCH/generality.json' --fit validation/mie_bioequivalence/fixtures/study_n24_rich.fit.json --scenario validation/mie_bioequivalence/fixtures/scenario.events.json --output '$SCRATCH/mie.json'
```
<!-- consumers:end -->

## What is refused

Each row was refused by name. The draft's bytes are the same before and after, and no output file
exists. The two binding rows are the context layer: the binding's own binder reads a CSV with
the error in it, and nothing is bound or written.

<!-- refusals:start -->
| Refused | Named in the message | Wrote nothing | Result |
|---|---|---|---|
| a number given as a string | `/interval`, `--number` | yes | holds |
| a fraction where the field is an integer | `/minimum_records` | yes | holds |
| an integer beyond 64 bits | `64 bits` | yes | holds |
| a number JSON does not write | `not a JSON number` | yes | holds |
| a field the contract does not have | `/intervals`, `interval` | yes | holds |
| a value outside the listed ones | `/quantile_type`, `type7` | yes | holds |
| an alternative switched with values that would be lost | `/binning/grid_points`, `--discard` | yes | holds |
| an edit against a stale digest | `digest` | yes | holds |
| an export of an incomplete draft | `not written`, `schema_required` | yes | holds |
| an export over an existing file | `--force` | yes | holds |
| a guided build with no terminal | `document prompt` | yes | holds |
| a model package built here | `mantra model` | yes | holds |
| a report built here | `not built by hand`, `a command writes it` | yes | holds |
| a version two contracts share, with no key | `composition-stage`, `composition-stage-record`, `--schema` | yes | holds |
| binding context: ambiguous simultaneous events | `ambiguous` | yes | holds |
| binding context: contradictory observation state | `MDV` | yes | holds |
<!-- refusals:end -->

<details><summary>The messages</summary>

<!-- refusal-messages:start -->
- a number given as a string:

  ```text
  mantra document set '$SCRATCH/refusals.draft.json' /interval --string 0.9
  Error: wrong_value at /interval: a string cannot go here (expected number) (give it as a number: mantra document set $SCRATCH/refusals.draft.json '/interval' --number 0.9)
  ```

- a fraction where the field is an integer:

  ```text
  mantra document set '$SCRATCH/refusals.draft.json' /minimum_records --number 5.5
  Error: wrong_value at /minimum_records: a number cannot go here (expected integer): 5.5 is not a whole number
  ```

- an integer beyond 64 bits:

  ```text
  mantra document set '$SCRATCH/refusals.draft.json' /minimum_records --integer 18446744073709551616
  Error: --integer "18446744073709551616" is not an integer within 64 bits (-9223372036854775808 to 18446744073709551615)
  ```

- a number JSON does not write:

  ```text
  mantra document set '$SCRATCH/refusals.draft.json' /interval --number .9
  error: invalid value '.9' for '--number <NUMBER>': ".9" is not a JSON number (write it as JSON does: `7`, `0.5`, `-1e-3`)
  
  For more information, try '--help'.
  ```

- a field the contract does not have:

  ```text
  mantra document set '$SCRATCH/refusals.draft.json' /intervals --number 0.9
  Error: not_allowed at /intervals: "intervals" is not a field here; the fields are: schema_version, x, binning, quantiles, quantile_type, interval, correction, minimum_records, design_assumptions, failure_policy, endpoint, reference_prediction, select, simulated_lloq, stratify
  ```

- a value outside the listed ones:

  ```text
  mantra document set '$SCRATCH/refusals.draft.json' /quantile_type --string type10
  Error: wrong_value at /quantile_type: this string is not allowed here: one of: type1, type2, type3, type4, type5, type6, type7, type8, type9
  ```

- an alternative switched with values that would be lost:

  ```text
  mantra document choose '$SCRATCH/refusals.draft.json' /binning edges
  Error: choice_discards at /binning: choosing edges drops values it does not admit: /binning/grid_points (mantra document choose $SCRATCH/refusals.draft.json '/binning' edges --discard)
  ```

- an edit against a stale digest:

  ```text
  mantra document set '$SCRATCH/refusals.draft.json' /interval --number 0.9 --expect-digest 0000000000000000000000000000000000000000000000000000000000000000
  Error: the draft this edit writes has digest 82149d2645df6fa2b86395bbc208435279a59f12998b16adb8a8928fb6ddd2d8, not the expected 0000000000000000000000000000000000000000000000000000000000000000: the draft or the operation changed since the preview; nothing was written
  ```

- an export of an incomplete draft:

  ```text
  mantra document export '$SCRATCH/refusals.draft.json' --output '$SCRATCH/never.json'
  not written: $SCRATCH/never.json did not pass its check (10 problem(s); first: schema_required at (document): "x" is a required property)
  ```

- an export over an existing file:

  ```text
  mantra document export '$SCRATCH/vpc.draft.json' --output '$SCRATCH/vpc.json'
  Error: $SCRATCH/vpc.json exists; give --force to replace it (--preview shows what changes)
  ```

- a guided build with no terminal:

  ```text
  mantra document build --schema vpc-request --interactive --output '$SCRATCH/never.json'
  Error: guided entry needs a terminal on stdin and stderr; off one, drive it with `mantra document prompt DRAFT --answer TEXT` or build with the typed operations (`mantra document new`, `set`, `choose`, ...)
  ```

- a model package built here:

  ```text
  mantra document new --schema model-package --draft '$SCRATCH/never.draft.json'
  Error: model-package is built with `mantra model`, which knows its grammar; `mantra document show` and `check` read it
  ```

- a report built here:

  ```text
  mantra document new --schema vpc-summary --draft '$SCRATCH/never.draft.json'
  Error: vpc-summary is not built by hand: a command writes it
  ```

- a version two contracts share, with no key:

  ```text
  mantra document check --file '$SCRATCH/stage.json'
  Error: ambiguous_identification at /schema_version: the version "mantra.composition-stage/v1alpha1" is held by 2 registered contracts: composition-stage, composition-stage-record (name one with --schema (composition-stage or composition-stage-record))
  ```

- binding context: ambiguous simultaneous events:

  ```text
  mantra document check --file '$SCRATCH/binding.json' --context 'data=$SCRATCH/ambiguous simultaneous events.csv'
  validation error: subject subject-1 has ambiguous action/observation ordering at time 0.5
  ```

- binding context: contradictory observation state:

  ```text
  mantra document check --file '$SCRATCH/binding.json' --context 'data=$SCRATCH/contradictory observation state.csv'
  data row 1: validation error: MDV marks a missing observation but DV is present
  ```
<!-- refusal-messages:end -->

</details>

## Guided entry

Every answer is a plain word or number; none is JSON. `:done` ends a list, and `:include` adds an
optional field.

<!-- guided:start -->
| State | Asked | Kind | Answer typed |
|---|---|---|---|
| ask | `/x` | choice | `1` |
| ask | `/binning` | choice | `binless` |
| ask | `/binning/method` | choice | `kernel_quantile` |
| ask | `/binning/method/bandwidth` | choice | `silverman` |
| ask | `/binning/grid_points` | integer | `49` |
| ask | `/quantiles` | element | `0.05` |
| ask | `/quantiles` | element | `0.5` |
| ask | `/quantiles` | element | `0.95` |
| ask | `/quantiles` | element | `:done` |
| ask | `/quantile_type` | string | `type7` |
| ask | `/interval` | number | `0.9` |
| ask | `/correction` | choice | `none` |
| ask | `/minimum_records` | integer | `5` |
| ask | `/design_assumptions` | string | `dosing and sampling as recorded; no dropout; no adaptive dosing` |
| ask | `/failure_policy` | choice | `keep_in_denominator` |
| complete |  |  | `:include /simulated_lloq` |
| ask | `/simulated_lloq` | number | `0.05` |
| complete |  |  | `:done` |
<!-- guided:end -->

## R

<!-- r:start -->
<details><summary>The R script</summary>

```r
library(mantra)
args <- commandArgs(trailingOnly = TRUE)
scratch <- args[[1]]
# binding: data-binding
d <- mantra_document_new("data-binding", file.path(scratch, "binding.r.draft.json"))
d <- mantra_document_fill(d, list(id = "one-compartment-oral-long-form", columns = list(id = "ID", time = "TIME", evid = "EVID", amt = "AMT", dv = "DV", mdv = "MDV", cens = "CENS", lloq = "LLOQ", order = "ORDER"), event_codes = list(`0` = "observation", `1` = "dose"), mdv_mapping = mantra_choice("BooleanStateMapping", true_values = mantra_array("1"), false_values = mantra_array("0"), blank_is_false = FALSE), cens_mapping = mantra_choice("BooleanStateMapping", true_values = mantra_array("1"), false_values = mantra_array("0"), blank_is_false = FALSE), default_route = "extravascular", units = list(time = list(source_unit = "h", canonical_unit = "h", factor = 1.0), amount = list(source_unit = "mg", canonical_unit = "mg", factor = 1.0), concentration = list(source_unit = "mg/L", canonical_unit = "mg/L", factor = 1.0), rate = list(source_unit = "mg/h", canonical_unit = "mg/h", factor = 1.0))))
invisible(mantra_document_export(d, file.path(scratch, "binding.r.json")))
# vpc: vpc-request
d <- mantra_document_new("vpc-request", file.path(scratch, "vpc.r.draft.json"))
d <- mantra_document_fill(d, list(x = mantra_choice("time"), binning = mantra_choice("distinct_x", maximum = 20L), quantiles = mantra_array(0.05, 0.5, 0.95), quantile_type = "type7", interval = 0.9, correction = mantra_choice("none"), simulated_lloq = 0.05, minimum_records = 5L, design_assumptions = "dosing and sampling as recorded; no dropout; no adaptive dosing", failure_policy = "keep_in_denominator"))
invisible(mantra_document_export(d, file.path(scratch, "vpc.r.json")))
# vpc-binless: vpc-request
d <- mantra_document_new("vpc-request", file.path(scratch, "vpc-binless.r.draft.json"))
d <- mantra_document_fill(d, list(x = mantra_choice("time"), binning = mantra_choice("binless", grid_points = 49L, method = mantra_choice("kernel_quantile", bandwidth = mantra_choice("silverman"))), quantiles = mantra_array(0.05, 0.5, 0.95), quantile_type = "type7", interval = 0.9, correction = mantra_choice("none"), simulated_lloq = 0.05, minimum_records = 5L, design_assumptions = "dosing and sampling as recorded; no dropout; no adaptive dosing", failure_policy = "keep_in_denominator"))
invisible(mantra_document_export(d, file.path(scratch, "vpc-binless.r.json")))
# vpc-categorical: categorical-vpc-request
d <- mantra_document_new("categorical-vpc-request", file.path(scratch, "vpc-categorical.r.draft.json"))
d <- mantra_document_fill(d, list(x = mantra_choice("time"), binning = mantra_choice("edges", edges = mantra_array(0L, 1.5, 6L, 24L), closed = "left"), categories = mantra_choice("counts", maximum = 2L), quantile_type = "type7", interval = 0.9, minimum_records = 5L, design_assumptions = "doses and sampling as recorded; no dropout", failure_policy = "keep_in_denominator", stratify = mantra_choice("Stratify", covariate = "DOSEGRP")))
invisible(mantra_document_export(d, file.path(scratch, "vpc-categorical.r.json")))
# vpc-survival: survival-vpc-request
d <- mantra_document_new("survival-vpc-request", file.path(scratch, "vpc-survival.r.draft.json"))
d <- mantra_document_fill(d, list(times = mantra_array(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0), administrative_censoring = 8.0, quantile_type = "type7", interval = 0.9, design_assumptions = "every subject followed for 8 h; no other dropout", failure_policy = "keep_in_denominator"))
invisible(mantra_document_export(d, file.path(scratch, "vpc-survival.r.json")))
# vpc-derived: derived-metric-vpc-request
d <- mantra_document_new("derived-metric-vpc-request", file.path(scratch, "vpc-derived.r.draft.json"))
d <- mantra_document_fill(d, list(schema_version = "mantra.derived-metric-vpc-request/v1alpha1", derived = mantra_array(list(endpoint = "BIO", interpolation = "linear_trapezoid", series = mantra_array(list(id = "cfb", transform = mantra_choice("absolute_change_from_reference", direction = "increase", reference = mantra_choice("observed_schedule_value", time = 0.0))), list(id = "pct", transform = mantra_choice("percent_change_from_reference", direction = "increase", reference = mantra_choice("observed_schedule_value", time = 0.0)))), metrics = mantra_array(mantra_choice("first_sustained_attainment", id = "fall_25", sustained_for = 4.0, detection = "visit_time", condition = list(series = "pct", comparison = "less_than_or_equal", threshold = -25.0)), mantra_choice("condition_at_time", id = "responder_8h", time = 8.0, condition = list(series = "cfb", comparison = "less_than_or_equal", threshold = -30.0)))), list(endpoint = "CP", interpolation = "linear_trapezoid", simulated_lloq = 0.2, metrics = mantra_array(mantra_choice("episodes", id = "cp_episode", detection = "visit_time", prevalent = "count_as_incident", condition = list(comparison = "greater_than_or_equal", threshold = 3.0), events = mantra_choice("EventDefinition", exit_threshold = 2.4, minimum_dwell = 3.0)), mantra_choice("maximum", id = "cmax"), mantra_choice("duration_above", id = "time_above_2", threshold = 2.0, boundary = "strict"))), list(endpoint = "GRADE", interpolation = "linear_trapezoid", metrics = mantra_array(mantra_choice("first_attainment", id = "grade_3", detection = "visit_time", prevalent = "count_as_incident", condition = list(comparison = "greater_than_or_equal", threshold = 3.0)), mantra_choice("episode_count", id = "grade_episodes", detection = "visit_time", prevalent = "count_as_incident", condition = list(comparison = "greater_than_or_equal", threshold = 3.0))))), views = mantra_array(mantra_choice("series", name = "cfb", endpoint = "BIO", series = "cfb", x = mantra_choice("time"), binning = mantra_choice("distinct_x", maximum = 10L), quantiles = mantra_array(0.05, 0.5, 0.95), minimum_records = 5L), mantra_choice("incidence", name = "fall_25", event = list(name = "25% fall held 4 h", source = mantra_choice("metric", metric = "fall_25")), competing = mantra_array(list(name = "dropout", source = mantra_choice("endpoint_event_time", endpoint = "DROP"))), times = mantra_array(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0), administrative_censoring = 24.0), mantra_choice("incidence", name = "grade_3_or_dropout", event = list(name = "grade 3 or dropout", source = mantra_choice("first_of", sources = mantra_array(mantra_choice("metric", metric = "grade_3"), mantra_choice("endpoint_event_time", endpoint = "DROP")))), times = mantra_array(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0), administrative_censoring = 24.0), mantra_choice("incidence", name = "cp_episode", event = list(name = "CP >= 3 episode", source = mantra_choice("metric", metric = "cp_episode")), times = mantra_array(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0), administrative_censoring = 24.0), mantra_choice("proportion", name = "responder_8h", metric = "responder_8h"), mantra_choice("distribution", name = "cmax", metric = "cmax", quantiles = mantra_array(0.1, 0.5, 0.9)), mantra_choice("distribution", name = "time_above_2", metric = "time_above_2", quantiles = mantra_array(0.1, 0.5, 0.9)), mantra_choice("distribution", name = "grade_episodes", metric = "grade_episodes", quantiles = mantra_array(0.5, 0.9))), follow_up_ends_at = mantra_array("DROP"), quantile_type = "type7", interval = 0.9, design_assumptions = "visits as recorded to each subject's dropout; dropout drawn by the model", failure_policy = "keep_in_denominator"))
invisible(mantra_document_export(d, file.path(scratch, "vpc-derived.r.json")))
# figure: plot-spec
d <- mantra_document_new("plot-spec", file.path(scratch, "figure.r.draft.json"))
d <- mantra_document_fill(d, list(title = "Eta shrinkage (SD, percent)", analysis = "eta_shrinkage", tables = mantra_array(list(id = "t0", columns = mantra_array(list(name = "x", values = mantra_choice("category", levels = mantra_array("ETA_CL", "ETA_V", "ETA_KA"), codes = mantra_array(0L, 1L, 2L))), list(name = "y", values = mantra_choice("number", data = mantra_array(-4.4357343407704475, -0.7965221705566128, -2.4607845378372906))), list(name = "label", role = "label", values = mantra_choice("text", data = mantra_array("ETA_CL: empirical SD 0.1202, population SD 0.1151", "ETA_V: empirical SD 0.1444, population SD 0.1433", "ETA_KA: empirical SD 0.2853, population SD 0.2784")))))), layers = mantra_array(list(id = "l0", name = "sd shrinkage", role = "other", geom = mantra_choice("bar", baseline = 0.0), table = "t0", mapping = list(x = "x", y = "y", label = "label"))), x = mantra_choice("discrete", label = "random effect", levels = mantra_array("ETA_CL", "ETA_V", "ETA_KA")), y = mantra_choice("continuous", label = "shrinkage %"), notes = mantra_array("epsilon SD shrinkage 17.8% over 64 observations"), provenance = list(model_id = "simple-population-initial", model_semantic_hash = "9d59519220c15581a7295c7bdc5d34974fe693c9797e5537c25180b764f0521b", bundle_id = "run-20261101170310", run_id = "run-20261101170310", builder = mantra_choice("BuilderId", name = "mantra-plot::eta_shrinkage", version = "0.1.0"), sources = mantra_array(list(kind = "run_bundle:population_diagnostics", id = "run-20261101170310", digest = "sha256:14222c025718f787283c13e8e3729ef911d31599eca3d2c078845ba0b9967f66")))))
invisible(mantra_document_export(d, file.path(scratch, "figure.r.json")))
# theme: plot-theme
d <- mantra_document_new("plot-theme", file.path(scratch, "theme.r.draft.json"))
d <- mantra_document_fill(d, list(name = "light", typography = list(family = "DejaVu Sans", fallback = mantra_array("Helvetica", "Arial", "sans-serif"), title = 15.0, axis_title = 12.0, tick = 10.5, legend = 11.0, strip = 11.0, note = 10.0, footer = 9.0), colors = list(background = "#FFFFFF", panel = "#FFFFFF", text = "#1A1A1A", muted = "#555555", axis = "#444444", grid = "#E3E3E3", strip_background = "#EFEFEF", strip_text = "#1A1A1A", footer = "#555555", watermark = "#9A9A9A"), palette = list(qualitative = mantra_array("#000000", "#0072B2", "#D55E00", "#009E73", "#CA73A3", "#5A5A5A"), sequential = mantra_array("#F7FBFF", "#9ECAE1", "#4292C6", "#08519C", "#08306B"), diverging = mantra_array("#B2182B", "#EF8A62", "#F7F7F7", "#67A9CF", "#2166AC")), lines = list(axis = 1.0, grid = 0.6, data = 1.6, reference = 1.0, interval = 1.2), spacing = list(margin = 14.0, panel_gap = 14.0, legend_gap = 16.0, marker_size = 6.0), major_grid = TRUE, interval_opacity = 0.22, legend = "right", roles = mantra_array(list(role = "observed", color = 0L, shape = "circle", dash = "solid", opacity = 1.0), list(role = "predicted", color = 1L, shape = "none", dash = "solid", opacity = 1.0), list(role = "population_predicted", color = 2L, shape = "none", dash = "dashed", opacity = 1.0), list(role = "censored", color = 4L, shape = "triangle", dash = "solid", opacity = 1.0), list(role = "excluded", color = 2L, shape = "cross", dash = "solid", opacity = 1.0), list(role = "missing", color = 5L, shape = "square", dash = "solid", opacity = 1.0), list(role = "aggregate", color = 3L, shape = "diamond", dash = "solid", opacity = 1.0), list(role = "dose", color = 0L, shape = "arrow", dash = "solid", opacity = 1.0), list(role = "reset", color = 5L, shape = "ring", dash = "solid", opacity = 1.0), list(role = "event", color = 5L, shape = "plus", dash = "solid", opacity = 1.0), list(role = "covariate_measurement", color = 3L, shape = "ring", dash = "solid", opacity = 1.0), list(role = "iteration", color = 1L, shape = "none", dash = "solid", opacity = 1.0), list(role = "rejected_iteration", color = 2L, shape = "cross", dash = "solid", opacity = 1.0), list(role = "eigenvalue", color = 1L, shape = "disc", dash = "solid", opacity = 1.0), list(role = "failed", color = 2L, shape = "cross", dash = "solid", opacity = 1.0), list(role = "estimate", color = 1L, shape = "filled_diamond", dash = "solid", opacity = 1.0), list(role = "simulated", color = 5L, shape = "disc", dash = "solid", opacity = 0.35), list(role = "observed_statistic", color = 0L, shape = "disc", dash = "solid", opacity = 1.0), list(role = "simulated_statistic", color = 1L, shape = "none", dash = "dashed", opacity = 1.0), list(role = "reference", color = 5L, shape = "none", dash = "dotted", opacity = 1.0), list(role = "distribution", color = 1L, shape = "none", dash = "solid", opacity = 1.0), list(role = "other", color = 3L, shape = "filled_square", dash = "dash_dot", opacity = 1.0)), footer = list(visible = TRUE, fields = mantra_array("title", "model", "run", "revision", "endpoint", "objective", "status", "figure_id"), separator = " · "), watermark = list(visible = TRUE, opacity = 0.12, angle = 30.0, size = 64.0)))
invisible(mantra_document_export(d, file.path(scratch, "theme.r.json")))
# plotset: plotset
d <- mantra_document_new("plotset", file.path(scratch, "plotset.r.draft.json"))
d <- mantra_document_fill(d, list(name = "report", description = "The figures of the oral one-compartment fit: observations and predictions, residuals, estimates, the fit trace and its VPC (validation/plotsets).", theme = list(base = "house", patches = mantra_array(list(footer = list(fields = mantra_array("title", "model", "run", "endpoint", "objective", "status", "figure_id"))))), size = list(width = 720.0, height = 480.0, dpi = 144.0), formats = mantra_array("svg", "png"), sources = list(fit = mantra_choice("ref", name = "fit"), latest_fit = mantra_choice("latest", analysis = "fit-analysis"), sim = mantra_choice("ref", name = "sim"), sim_threads4 = mantra_choice("ref", name = "sim-threads4")), documents = list(vpc_request = list(schema_version = "mantra.vpc-request/v1alpha1", x = list(kind = "time"), binning = list(kind = "distinct_x", maximum = 20L), quantiles = mantra_array(0.05, 0.5, 0.95), quantile_type = "type7", interval = 0.9, correction = list(kind = "none"), simulated_lloq = 0.05, minimum_records = 5L, design_assumptions = "dosing and sampling as recorded; no dropout; no adaptive dosing", failure_policy = "keep_in_denominator")), plots = mantra_array(list(name = "observations", builder = "observations", arguments = mantra_array(mantra_choice("InputArgument", source = "fit"), "--diagnostics", mantra_choice("InputArgument", source = "fit"))), list(name = "cwres", builder = "residuals", arguments = mantra_array(mantra_choice("InputArgument", source = "latest_fit"), "--kind", "cwres", "--against", "prediction")), list(name = "forest", builder = "forest", arguments = mantra_array(mantra_choice("InputArgument", source = "fit")), size = mantra_choice("PlotSize", width = 720.0, height = 360.0, dpi = 144.0)), list(name = "trace", builder = "trace", arguments = mantra_array(mantra_choice("InputArgument", source = "fit")), formats = mantra_array("svg"), theme_patches = mantra_array(list(footer = list(visible = FALSE)))), list(name = "vpc", builder = "vpc", check = mantra_choice("CheckStep", command = "vpc", arguments = mantra_array(mantra_choice("InputArgument", source = "fit", part = "model"), mantra_choice("InputArgument", source = "fit", part = "events"), "--fit", mantra_choice("InputArgument", source = "fit"), "--simulation", mantra_choice("InputArgument", source = "sim"), "--request", mantra_choice("InputArgument", document = "vpc_request"))), arguments = mantra_array(mantra_choice("InputArgument", summary = TRUE))), list(name = "vpc-threads4", builder = "vpc", check = mantra_choice("CheckStep", command = "vpc", arguments = mantra_array(mantra_choice("InputArgument", source = "fit", part = "model"), mantra_choice("InputArgument", source = "fit", part = "events"), "--fit", mantra_choice("InputArgument", source = "fit"), "--simulation", mantra_choice("InputArgument", source = "sim_threads4"), "--request", mantra_choice("InputArgument", document = "vpc_request"))), arguments = mantra_array(mantra_choice("InputArgument", summary = TRUE)))), aliases = list(`run-20261101170310` = "base fit")))
invisible(mantra_document_export(d, file.path(scratch, "plotset.r.json")))
# generality: mie-bioequivalence-request
d <- mantra_document_new("mie-bioequivalence-request", file.path(scratch, "generality.r.draft.json"))
d <- mantra_document_fill(d, list(design = list(kind = "two_by_two_crossover", formulation = list(covariate = "TRT", test = 1.0, reference = 0.0), period = list(covariate = "PER", levels = mantra_array(0.0, 1.0), reference = 0.0), sequence = list(covariate = "SEQ", reference = 0.0, levels = mantra_array(list(value = 0.0, order = mantra_array("reference", "test")), list(value = 1.0, order = mantra_array("test", "reference"))))), effects = list(treatment = mantra_array("LF_TRT", "LKA_TRT"), period = mantra_array("LF_PER", "LKA_PER"), sequence = mantra_array("LF_SEQ", "LKA_SEQ"), absorption_parameters = mantra_array("F_i", "Ka_i")), endpoint = "DV", metrics = mantra_array(list(primary = TRUE, trajectory = mantra_choice("continuous_prediction", window = list(start = 0.0, end = 24.0), event_side = "after", end_event_side = "before"), metric = mantra_choice("maximum", id = "cmax")), list(primary = TRUE, trajectory = mantra_choice("continuous_prediction", window = list(start = 0.0, end = 24.0), event_side = "after", end_event_side = "before"), metric = mantra_choice("integral", id = "auc_0_24")), list(primary = TRUE, trajectory = mantra_choice("continuous_prediction", window = list(start = 0.0, end = 24.0), event_side = "after", end_event_side = "before"), metric = mantra_choice("integral_to_infinity", id = "auc_0_inf"))), target = mantra_choice("typical"), interval = list(confidence_level = 0.9, quantile_type = "type7"), limits = list(lower = 0.8, upper = 1.25, boundary = "exclusive"), combination = "all_primary", monte_carlo = list(resolution = "required", level = 0.95), failures = list(max_failed_draw_fraction = 0.0), numerics = list(absolute_tolerance = 1e-10, relative_tolerance = 1e-09, maximum_refinements = 30L), seed = 237L, prespecification = list(declared = TRUE, statement = "the analysis model, effects, metrics, limits and rule were fixed before the simulated study was generated")))
invisible(mantra_document_export(d, file.path(scratch, "generality.r.json")))
```

</details>
<!-- r:end -->

## Coverage matrix

Every contract the catalog registers falls into one of four authoring classes:

- **Built here:** with these commands.
- **Built by another command:** the model package is built by `mantra model`, which knows its
  graph.
- **Read only:** reports, records and stream rows, which a command writes.
- **Refused:** a contract whose schema uses a keyword the builder does not support.

The matrix comes from `mantra document schemas --format json`.

<!-- coverage-summary:start -->
| Role | Built here | Built by another command | Read only | Refused | Entries |
|---|---:|---:|---:|---:|---:|
| both | 5 | 1 | 1 | 0 | 7 |
| input | 103 | 0 | 0 | 0 | 103 |
| legacy | 0 | 0 | 3 | 0 | 3 |
| output | 0 | 0 | 154 | 0 | 154 |
| record | 0 | 0 | 26 | 0 | 26 |
| stream_header | 0 | 0 | 3 | 0 | 3 |
| stream_row | 0 | 0 | 4 | 0 | 4 |
| all | 108 | 1 | 191 | 0 | 300 |
<!-- coverage-summary:end -->

<!-- descriptions:start -->
Of the 108 contracts built here, 20 describe every field. Over all 300 contracts, 32061 of 57735 fields carry a description.
<!-- descriptions:end -->

The contracts that are inputs. "Owner layers" lists the checks the contract's owner adds after
the schema:

- `typed`: the owning type reads it;
- `owner_reader`: the owner's own reader, beyond the type's;
- `standalone`: the owner's rules;
- `context`: the owner's checks against `--context` artifacts;
- `migrate`: a legacy version migrated by the owner.

The `execution` layer is never run here; only the consumer runs.

<!-- coverage-authorable:start -->
| Contract | Role | Built | Owner layers | Context | Read by | Described fields |
|---|---|---|---|---|---|---:|
| `model-package` | both | by `mantra model` | typed, owner_reader | none | `* --model`; `* --model-a`; `* --model-b`; `frem construct --package`; `benchmark-fit --start-package`; `reduce limit --reduced-package`; `postre decide --exported-model`; `* --grouping-model` | 797 of 1427 |
| `model-composition` | input | generic | typed | none | `* --composition` | 244 of 326 |
| `composition-stage` | input | generic | typed | none | `compose-stage --request` | 3 of 4 |
| `events` | both | generic | typed, owner_reader, standalone | none | `* --events`; `vpc --reference-events`; `mie-be --scenario`; `generate-events --resample-from`; `* --grouping-events` | 87 of 137 |
| `data-binding` | input | generic | typed, standalone, context | data, unit_definitions | `bind-data --binding`; `project add-data --binding` | 166 of 166 |
| `adppk-import` | input | generic | typed, standalone, context | data, unit_definitions | `bind-data --adppk-request` | 232 of 259 |
| `identifiability-request` | input | generic | typed | none | `identifiability --request` | 56 of 87 |
| `structural-identifiability-request` | input | generic | typed | none | `structural-identifiability --request` | 8 of 9 |
| `effect-sample-request` | input | generic | typed | none | `propose-effect sample --request` | 26 of 44 |
| `effect-proposal-request` | input | generic | typed | none | `propose-effect propose --request` | 27 of 57 |
| `effect-refit-request` | input | generic | typed | none | `propose-effect refit --request` | 9 of 27 |
| `network-edit` | input | generic | typed | none | `model apply-network --request` | 152 of 338 |
| `transform-operations` | input | generic | typed, standalone, context | model | `project transform --operations`; `model apply --operations` | 636 of 1285 |
| `model-source` | input | generic | typed | none | `model expand --source`; `* --model-source` | 9 of 15 |
| `network-replay-request` | input | generic | typed | none | `propose-effect replay --request` | 30 of 37 |
| `network-proposals` | input | generic | typed | none | `propose-effect replay --proposals` | 157 of 347 |
| `population-description` | input | generic | typed | none | `* --population` | 20 of 39 |
| `aggregation-request` | input | generic | typed | none | `aggregate check --request`; `aggregate moments --request`; `aggregate evaluate --request`; `aggregate fit --request`; `aggregate simulate --request` | 18 of 29 |
| `qsp-protocol` | input | generic | typed | none | `qsp compile --protocol`; `qsp simulate --protocol`; `qsp fit --protocol`; `qsp profile --protocol`; `qsp cohort --protocol`; `qsp surrogate-cohort --protocol`; `qsp abc --protocol`; `qsp posterior --protocol`; `qsp pareto --protocol`; `qsp sensitivity --protocol`; `reduce trace --protocol`; `reduce limit --protocol`; `exchange omex-export --protocol` | 42 of 61 |
| `qsp-measurements` | input | generic | typed | none | `qsp compile --measurements`; `qsp simulate --measurements`; `qsp fit --measurements`; `qsp profile --measurements`; `qsp abc --measurements`; `qsp posterior --measurements`; `qsp pareto --measurements`; `exchange omex-export --measurements`; `pbpk calibrate --measurements` | 27 of 37 |
| `qsp-calibration-request` | input | generic | typed | none | `qsp compile --request`; `qsp simulate --request`; `qsp fit --request`; `qsp profile --request`; `exchange omex-export --request` | 128 of 198 |
| `qsp-cohort-request` | input | generic | typed | none | `qsp cohort --request` | 138 of 327 |
| `pbpk-system` | input | generic | typed | none | `pbpk compile --system`; `pbpk audit --system`; `pbpk trial --system`; `pbpk population --system`; `pbpk calibrate --system`; `pbpk credibility --system` | 38 of 58 |
| `pbpk-compound` | input | generic | typed | none | `pbpk compile --compounds`; `pbpk audit --compounds`; `pbpk trial --compounds`; `pbpk population --compounds`; `pbpk calibrate --compounds`; `pbpk credibility --compounds` | 73 of 110 |
| `pbpk-model` | input | generic | typed | none | `pbpk compile --model`; `pbpk audit --model`; `pbpk trial --model`; `pbpk population --model`; `pbpk calibrate --model`; `pbpk credibility --model` | 39 of 55 |
| `pbpk-protocol` | input | generic | typed | none | `pbpk audit --protocol`; `pbpk trial --protocol`; `pbpk population --protocol`; `pbpk calibrate --protocol`; `pbpk credibility --protocol` | 24 of 42 |
| `pbpk-population` | input | generic | typed | none | `pbpk population --population` | 139 of 327 |
| `pbpk-analysis-request` | input | generic | typed | none | `pbpk calibrate --request` | 11 of 16 |
| `pbpk-credibility-plan` | input | generic | typed | none | `pbpk credibility --plan` | 15 of 36 |
| `qsp-surrogate-cohort-request` | input | generic | typed | none | `qsp surrogate-cohort --request` | 146 of 336 |
| `qsp-abc-request` | input | generic | typed | none | `qsp abc --request` | 142 of 329 |
| `qsp-posterior-request` | input | generic | typed | none | `qsp posterior --request` | 135 of 237 |
| `qsp-pareto-request` | input | generic | typed | none | `qsp pareto --request` | 30 of 60 |
| `reduction-request` | input | generic | typed | none | `reduce trace --request`; `reduce limit --request` | 25 of 56 |
| `reduction-limit` | input | generic | typed | none | `reduce limit --limit` | 10 of 25 |
| `qsp-vpop-request` | input | generic | typed | none | `qsp vpop --request` | 7 of 23 |
| `model-discrimination-request` | input | generic | typed | none | `discriminate check --request`; `discriminate apply --request`; `discriminate study --request`; `discriminate mapped --request`; `discriminate parametric --request`; `discriminate geometry --request` | 159 of 289 |
| `causal-er-request` | input | generic | typed | none | `causal-er --request` | 236 of 483 |
| `postre-request` | input | generic | typed | none | `postre bank --request`; `postre surface --request`; `postre select --request`; `postre stepwise --request`; `postre lasso --request`; `postre full-model --request`; `postre frem --request`; `postre search --request`; `postre projpred --request`; `postre library --request`; `postre refit --request`; `postre export --request`; `postre decide --request` | 271 of 440 |
| `held-out-density-request` | input | generic | typed | none | `held-out-density --request` | 8 of 10 |
| `conventional-trust-region` | input | generic | typed | none | `fit --trust-region-bounds`; `dsl fit --trust-region-bounds`; `model coordinates --trust-region-bounds` | 11 of 21 |
| `evaluation-point` | input | generic | typed | none | `evaluate-point --point` | 4 of 4 |
| `group-lasso-request` | input | generic | typed | none | `fit --group-lasso-request`; `dsl fit --group-lasso-request` | 3 of 7 |
| `mie-bioequivalence-request` | input | generic | typed, standalone | none | `mie-be --request` | 255 of 255 |
| `model-averaging-request` | input | generic | typed, standalone | none | `average-models --request` | 373 of 492 |
| `geometric-residual-request` | input | generic | typed, standalone | none | `geometric-residuals --request` | 13 of 23 |
| `mmf-request` | input | generic | typed, standalone | none | `mmf check --request`; `mmf build --request` | 18 of 66 |
| `mmf-evidence-plan` | input | generic | typed, standalone | none | `mmf check --plan`; `mmf build --plan` | 32 of 55 |
| `mmf-assessment` | input | generic | typed, standalone | none | `mmf check --assessment`; `mmf build --assessment` | 55 of 188 |
| `mie-bioequivalence-design-request` | input | generic | typed | none | `design-mie-be --request` | 307 of 355 |
| `fit-benchmark-request` | input | generic | typed | none | `benchmark-fit --request` | 28 of 37 |
| `geometry-request` | input | generic | typed | none | `geometry --request` | 21 of 43 |
| `derived-metric-request` | input | generic | typed | none | `metrics --request`; `qsp simulate --metrics`; `qsp sensitivity --metrics` | 302 of 337 |
| `simulation-draws` | input | generic | typed | none | `simulate --supplied-draws` | 1 of 9 |
| `output-trace-request` | input | generic | typed | none | `outputs --request`; `fit --output-trace-request`; `dsl fit --output-trace-request` | 58 of 116 |
| `decision-request` | input | generic | typed | none | `design --request` | 452 of 544 |
| `surface-exploration-request` | input | generic | typed | none | `explore --request`; `qsp profile --exploration`; `qsp sensitivity --exploration` | 367 of 466 |
| `unit-definitions` | input | generic | typed | none | `* --unit-definitions` | 13 of 16 |
| `population-prior` | both | generic | typed, context | model | `fit --population-prior`; `dsl export --population-prior`; `prior check --request`; `prior predictive --request`; `prior policy --base` | 96 of 180 |
| `prior-policy` | input | generic | typed | none | `prior policy --request` | 79 of 147 |
| `global-search-request` | input | generic | typed | none | `fit --search-request`; `dsl fit --search-request`; `model coordinates --search-request` | 100 of 154 |
| `local-sensitivity-request` | input | generic | typed | none | `explore-sensitivity --request` | 367 of 470 |
| `experimental-design-request` | input | generic | typed | none | `design-sampling --request` | 604 of 832 |
| `parameter-uncertainty-request` | input | generic | typed | none | `uncertainty --request`; `fit --uncertainty-request`; `dsl fit --uncertainty-request` | 11 of 32 |
| `sir-request` | input | generic | typed | none | `sir --request` | 20 of 44 |
| `held-parameter-request` | input | generic | typed | none | `* --held-request` | 5 of 13 |
| `occasion-diagnostics-request` | input | generic | typed | none | `diagnostics --occasion-diagnostics-request` | 4 of 4 |
| `group-diagnostics-request` | input | generic | typed | none | `diagnostics --group-diagnostics-request` | 3 of 3 |
| `group-occasion-diagnostics-request` | input | generic | typed | none | `diagnostics --group-occasion-diagnostics-request` | 4 of 5 |
| `occasion-parameter-uncertainty-request` | input | generic | typed | none | `uncertainty --request`; `fit --uncertainty-request`; `dsl fit --uncertainty-request` | 10 of 25 |
| `group-parameter-uncertainty-request` | input | generic | typed | none | `uncertainty --request`; `fit --uncertainty-request`; `dsl fit --uncertainty-request` | 11 of 26 |
| `group-occasion-parameter-uncertainty-request` | input | generic | typed | none | `uncertainty --request`; `fit --uncertainty-request`; `dsl fit --uncertainty-request` | 11 of 26 |
| `segmentation-request` | input | generic | typed | none | `* --segmentation-request` | 13 of 18 |
| `ordered-time-request` | input | generic | typed | none | `inspect-segmentation --ordered-time` | 2 of 2 |
| `imm-request` | input | generic | typed | none | `imm --imm-request` | 6 of 8 |
| `screening-request` | input | generic | typed | none | `screen-models --request` | 1263 of 2233 |
| `covariate-screening-request` | input | generic | typed | none | `screen-covariates --request` | 61 of 87 |
| `covariate-search-request` | input | generic | typed | none | `search-covariates --request` | 89 of 127 |
| `frem-construction-request` | input | generic | typed | none | `frem construct --request` | 18 of 21 |
| `frem-report-request` | input | generic | typed | none | `frem report --request` | 6 of 6 |
| `frem-prediction-request` | input | generic | typed | none | `frem predict --request` | 5 of 8 |
| `screening-catalog` | input | generic | typed | none | none | 7 of 19 |
| `execution-profile` | input | generic | typed | none | `* --profile` | 27 of 31 |
| `virtual-population-request` | input | generic | typed, standalone, context | model | `generate-events --request`; `project add-data --request` | 48 of 69 |
| `plot-spec` | both | generic | typed, owner_reader, standalone, migrate | none | `plot render --spec`; `plot validate --spec`; `plot migrate --spec`; `plot frames --spec` | 272 of 272 |
| `plot-theme` | both | generic | typed, standalone | none | `project add-theme --theme` | 81 of 81 |
| `plotset` | both | generic | typed, standalone, context | project | `project validate-plotset --plotset`; `project add-plotset --plotset` | 58 of 58 |
| `vpc-request` | input | generic | typed, standalone, context | model, events | `vpc --request`; `project starter-plotset --vpc-request` | 74 of 74 |
| `categorical-vpc-request` | input | generic | typed, standalone, context | model, events | `vpc --request`; `project starter-plotset --vpc-request` | 62 of 62 |
| `state-occupancy-vpc-request` | input | generic | typed, standalone, context | model, events | `vpc --request`; `project starter-plotset --vpc-request` | 39 of 39 |
| `survival-vpc-request` | input | generic | typed, standalone, context | model, events | `vpc --request`; `project starter-plotset --vpc-request` | 33 of 33 |
| `event-process-vpc-request` | input | generic | typed, standalone, context | model, events | `vpc --request`; `project starter-plotset --vpc-request` | 32 of 32 |
| `derived-metric-vpc-request` | input | generic | typed, standalone, context | model, events | `vpc --request`; `project starter-plotset --vpc-request` | 353 of 353 |
| `score-definition` | input | generic | typed | none | `score --definition` | 51 of 51 |
| `nca-check-request` | input | generic | typed | none | `nca-check --request` | 32 of 37 |
| `fit-pipeline-request` | input | generic | typed | none | `fit-pipeline --request` | 18 of 23 |
| `fit-stage-request` | input | generic | typed | none | `fit --stage-request`; `dsl fit --stage-request` | 7 of 11 |
| `tuning-request` | input | generic | typed | none | `project tune --request` | 680 of 1344 |
| `step-analysis` | input | generic | typed | none | none | 4 of 4 |
| `ui-agent-response` | input | generic | typed | none | none | 5 of 6 |
| `louis-request` | input | generic | typed, standalone | none | `information --louis-request` | 9 of 10 |
| `fisher-rao-request` | input | generic | typed, standalone | none | `fit --fisher-rao-request`; `dsl fit --fisher-rao-request` | 8 of 12 |
| `iterative-two-stage-request` | input | generic | typed, standalone | none | `fit --its-request`; `dsl fit --its-request` | 4 of 4 |
| `saem-request` | input | generic | typed, standalone | none | `fit --saem-request`; `dsl fit --saem-request` | 20 of 20 |
| `importance-sampling-request` | input | generic | typed, standalone | none | `fit --importance-request`; `dsl fit --importance-request` | 11 of 14 |
| `importance-em-request` | input | generic | typed, standalone | none | `fit --importance-em-request`; `dsl fit --importance-em-request` | 31 of 37 |
| `variational-request` | input | generic | typed | none | `fit --variational-request`; `dsl fit --variational-request` | 64 of 82 |
| `posterior-sampling-request` | input | generic | typed | none | `fit --sampling-request`; `dsl fit --sampling-request` | 28 of 34 |
| `support-distribution-request` | input | generic | typed | none | `fit --support-request`; `dsl fit --support-request` | 24 of 29 |
<!-- coverage-authorable:end -->

<!-- coverage-rest:start -->
<details><summary>The 191 read-only contracts</summary>

| Contract | Role | Why it is not built here | Owner layers | Described fields |
|---|---|---|---|---:|
| `progress-event` | stream_row | a line of a stream a command writes | typed | 26 of 36 |
| `composition-stage-record` | output | a command writes it | typed | 8 of 11 |
| `composition-record` | output | a command writes it | typed | 233 of 302 |
| `data-binding-report` | output | a command writes it | typed | 23 of 73 |
| `adppk-import-report` | output | a command writes it | typed | 223 of 260 |
| `identifiability-report` | output | a command writes it | typed | 83 of 269 |
| `structural-identifiability-report` | output | a command writes it | typed | 12 of 21 |
| `effect-samples` | output | a command writes it | typed | 42 of 77 |
| `effect-proposal` | output | a command writes it | typed | 209 of 489 |
| `effect-refit-report` | output | a command writes it | typed | 655 of 1355 |
| `model-expansion` | output | a command writes it | typed | 644 of 1310 |
| `network-replay-report` | output | a command writes it | typed | 80 of 138 |
| `qsp-compilation` | output | a command writes it | typed | 19 of 38 |
| `qsp-trajectories` | output | a command writes it | typed | 51 of 84 |
| `qsp-fit-result` | output | a command writes it | typed | 118 of 202 |
| `qsp-profile-result` | output | a command writes it | typed | 24 of 54 |
| `qsp-cohort-report` | output | a command writes it | typed | 4 of 12 |
| `qsp-cohort-ledger` | stream_header | a line of a stream a command writes | typed | 3 of 6 |
| `qsp-cohort-ledger-row` | stream_row | a line of a stream a command writes | typed | 10 of 32 |
| `pbpk-credibility-report` | output | a command writes it | typed | 8 of 28 |
| `pbpk-population-report` | output | a command writes it | typed | 8 of 28 |
| `pbpk-trial-report` | output | a command writes it | typed | 4 of 69 |
| `pbpk-audit` | output | a command writes it | typed | 9 of 37 |
| `pbpk-certificate` | output | a command writes it | typed | 9 of 34 |
| `qsp-surrogate-cohort-report` | output | a command writes it | typed | 7 of 26 |
| `qsp-abc-report` | output | a command writes it | typed | 14 of 41 |
| `qsp-posterior-result` | output | a command writes it | typed | 270 of 515 |
| `qsp-pareto-result` | output | a command writes it | typed | 68 of 135 |
| `reduction-trace` | output | a command writes it | typed | 17 of 65 |
| `reduction-report` | output | a command writes it | typed | 16 of 97 |
| `qsp-vpop` | output | a command writes it | typed | 12 of 32 |
| `qsp-vpop-simulation` | output | a command writes it | typed | 72 of 155 |
| `qsp-sensitivity-result` | output | a command writes it | typed | 82 of 252 |
| `model-discrimination-report` | output | a command writes it | typed | 98 of 243 |
| `model-discrimination-mapped-report` | output | a command writes it | typed | 48 of 96 |
| `model-discrimination-parametric-report` | output | a command writes it | typed | 23 of 67 |
| `model-discrimination-geometry-report` | output | a command writes it | typed | 16 of 48 |
| `model-discrimination-check` | output | a command writes it | schema only | 18 of 44 |
| `aggregation-check` | output | a command writes it | schema only | 5 of 14 |
| `aggregation-moments` | output | a command writes it | typed | 10 of 20 |
| `aggregation-evaluation` | output | a command writes it | typed | 2 of 13 |
| `aggregation-fit` | output | a command writes it | typed | 9 of 35 |
| `causal-er-report` | output | a command writes it | typed | 352 of 750 |
| `postre-bank` | output | a command writes it | typed | 61 of 129 |
| `postre-draw-bank` | output | a command writes it | typed | 53 of 84 |
| `postre-surface-report` | output | a command writes it | typed | 27 of 65 |
| `postre-selection` | output | a command writes it | typed | 67 of 147 |
| `postre-stepwise` | output | a command writes it | typed | 72 of 147 |
| `postre-lasso` | output | a command writes it | typed | 60 of 123 |
| `postre-full-model` | output | a command writes it | typed | 33 of 80 |
| `postre-frem-bank` | output | a command writes it | typed | 71 of 110 |
| `postre-projpred` | output | a command writes it | typed | 62 of 159 |
| `postre-export` | output | a command writes it | typed | 36 of 65 |
| `postre-decision` | output | a command writes it | typed | 16 of 51 |
| `held-out-density` | output | a command writes it | typed | 20 of 36 |
| `point-evaluation` | output | a command writes it | typed | 21 of 26 |
| `postre-library-search` | output | a command writes it | typed | 88 of 187 |
| `covariate-search` | output | a command writes it | typed | 96 of 204 |
| `postre-refit` | output | a command writes it | typed | 29 of 60 |
| `postre-bank-check` | output | a command writes it | typed | 5 of 25 |
| `mie-bioequivalence-report` | output | a command writes it | typed | 296 of 371 |
| `model-averaging-report` | output | a command writes it | typed | 405 of 576 |
| `geometric-residual-report` | output | a command writes it | typed | 39 of 105 |
| `mmf-export-manifest` | output | a command writes it | typed | 8 of 29 |
| `mie-bioequivalence-design-report` | output | a command writes it | typed | 339 of 470 |
| `fit-benchmark-report` | output | a command writes it | typed | 91 of 197 |
| `geometry-report` | output | a command writes it | typed | 112 of 409 |
| `laplace-adequacy-report` | output | a command writes it | typed | 31 of 94 |
| `derived-metric-report` | output | a command writes it | typed | 437 of 584 |
| `model-event-trace` | output | a command writes it | typed | 32 of 74 |
| `output-trace-report` | output | a command writes it | typed | 84 of 188 |
| `decision-report` | output | a command writes it | typed | 587 of 883 |
| `decision-sensitivity-report` | output | a command writes it | typed | 24 of 48 |
| `surface-exploration-report` | output | a command writes it | typed | 79 of 237 |
| `surface-exploration-point` | stream_row | a line of a stream a command writes | typed | 15 of 33 |
| `surface-exploration-stream` | stream_header | a line of a stream a command writes | typed | 10 of 13 |
| `population-prior-check` | output | a command writes it | typed | 22 of 53 |
| `population-prior-predictive` | output | a command writes it | typed | 67 of 136 |
| `posterior-predictive` | output | a command writes it | typed | 71 of 148 |
| `global-search-candidate` | stream_row | a line of a stream a command writes | typed | 32 of 40 |
| `global-search-stream` | stream_header | a line of a stream a command writes | typed | 2 of 6 |
| `local-sensitivity-report` | output | a command writes it | typed | 18 of 54 |
| `output-trace-sensitivity-report` | output | a command writes it | typed | 67 of 153 |
| `experimental-design-report` | output | a command writes it | typed | 743 of 1309 |
| `design-comparison-certificate` | output | a command writes it | typed | 21 of 50 |
| `simulation-report` | output | a command writes it | typed | 62 of 127 |
| `parameter-uncertainty-report` | output | a command writes it | typed | 145 of 371 |
| `sir-report` | output | a command writes it | typed | 311 of 896 |
| `occasion-parameter-uncertainty-report` | output | a command writes it | typed | 135 of 335 |
| `simulation-report-with-parameter-uncertainty` | output | a command writes it | typed | 62 of 148 |
| `group-parameter-uncertainty-report` | output | a command writes it | typed | 136 of 329 |
| `group-occasion-parameter-uncertainty-report` | output | a command writes it | typed | 136 of 329 |
| `occasion-schedule-report` | output | a command writes it | typed | 24 of 54 |
| `segmentation-report` | output | a command writes it | typed | 26 of 59 |
| `ordered-time-report` | output | a command writes it | typed | 16 of 33 |
| `imm-report` | output | a command writes it | typed | 15 of 31 |
| `diagnostics-report` | output | a command writes it | typed | 230 of 614 |
| `state-decoding-report` | output | a command writes it | typed | 20 of 52 |
| `mixture-classification-report` | output | a command writes it | typed | 5 of 8 |
| `run-bundle-manifest` | output | a command writes it | typed | 16 of 47 |
| `project` | record | a command keeps it | typed | 4 of 7 |
| `project-refs` | record | a command keeps it | typed | 2 of 5 |
| `model-revision` | record | a command keeps it | typed | 691 of 1374 |
| `data-artifact` | record | a command keeps it | typed | 10 of 23 |
| `data-view` | record | a command keeps it | typed | 13 of 29 |
| `analysis` | record | a command keeps it | typed | 10 of 18 |
| `attempt` | record | a command keeps it | typed | 25 of 49 |
| `run-record` | record | a command keeps it | typed | 24 of 57 |
| `step` | record | a command keeps it | typed | 8 of 25 |
| `step-receipt` | record | a command keeps it | typed | 5 of 13 |
| `pipeline-submission` | record | a command keeps it | typed | 5 of 5 |
| `project-pipeline-run` | output | a command writes it | typed | 6 of 15 |
| `project-show` | output | a command writes it | typed | 5 of 5 |
| `command-spec` | output | a command writes it | typed | 27 of 47 |
| `bibliography` | record | a command keeps it | typed | 25 of 25 |
| `method-attribution` | record | a command keeps it | typed | 28 of 28 |
| `references` | output | a command writes it | typed | 46 of 46 |
| `comparison` | record | a command keeps it | typed | 59 of 162 |
| `decision` | record | a command keeps it | typed | 16 of 24 |
| `run-table` | output | a command writes it | typed | 4 of 23 |
| `frem-construction-report` | output | a command writes it | typed | 39 of 74 |
| `frem-report` | output | a command writes it | typed | 91 of 161 |
| `frem-prediction-report` | output | a command writes it | typed | 18 of 37 |
| `frem-simulation-report` | output | a command writes it | typed | 69 of 144 |
| `covariate-screening-report` | output | a command writes it | typed | 221 of 384 |
| `screening-report` | output | a command writes it | typed | 1437 of 3204 |
| `screening-candidate-graph` | output | a command writes it | typed | 889 of 1625 |
| `project-archive` | record | a command keeps it | typed | 23 of 36 |
| `data-correction` | record | a command keeps it | typed | 9 of 9 |
| `staleness-report` | output | a command writes it | typed | 25 of 47 |
| `registered-build` | output | a command writes it | typed | 6 of 9 |
| `lineage` | record | a command keeps it | typed | 26 of 61 |
| `project-gc` | output | a command writes it | typed | 16 of 40 |
| `job-request` | record | a command keeps it | typed | 20 of 32 |
| `job-supervisor` | record | a command keeps it | typed | 3 of 7 |
| `job-exit` | record | a command keeps it | typed | 10 of 15 |
| `job-status` | output | a command writes it | typed | 69 of 112 |
| `job-remote` | record | a command keeps it | typed | 23 of 28 |
| `site-check` | output | a command writes it | typed | 31 of 47 |
| `request-preview` | output | a command writes it | typed | 31 of 40 |
| `command-outcome` | output | a command writes it | typed | 17 of 17 |
| `virtual-population-report` | output | a command writes it | typed | 20 of 46 |
| `plot-render` | output | a command writes it | typed | 28 of 44 |
| `theme-record` | record | a command keeps it | typed | 90 of 92 |
| `figure` | record | a command keeps it | typed | 54 of 84 |
| `project-find` | output | a command writes it | typed | 10 of 15 |
| `figure-list` | output | a command writes it | typed | 13 of 25 |
| `plotset-check` | output | a command writes it | schema only | 8 of 14 |
| `plotset-render` | output | a command writes it | schema only | 18 of 40 |
| `starter-kinds` | output | a command writes it | schema only | 9 of 12 |
| `figure-verification` | output | a command writes it | schema only | 2 of 11 |
| `figure-resolution` | output | a command writes it | schema only | 13 of 22 |
| `vpc-summary` | output | a command writes it | typed | 111 of 177 |
| `categorical-vpc-summary` | output | a command writes it | typed | 91 of 160 |
| `state-occupancy-vpc-summary` | output | a command writes it | typed | 53 of 75 |
| `survival-vpc-summary` | output | a command writes it | typed | 47 of 99 |
| `event-process-vpc-summary` | output | a command writes it | typed | 55 of 82 |
| `composite-score-report` | output | a command writes it | typed | 14 of 29 |
| `derived-metric-vpc-summary` | output | a command writes it | typed | 487 of 647 |
| `nca-check-summary` | output | a command writes it | typed | 57 of 102 |
| `fit-pipeline-result` | output | a command writes it | typed | 1979 of 3518 |
| `tuning-plan` | output | a command writes it | typed | 28 of 58 |
| `tuning-inventory` | output | a command writes it | typed | 33 of 63 |
| `tuning-report` | output | a command writes it | typed | 33 of 56 |
| `stage-result` | output | a command writes it | typed | 1943 of 3451 |
| `first-order-evaluation` | output | a command writes it | typed | 27 of 89 |
| `objective-decomposition-report` | output | a command writes it | typed | 89 of 191 |
| `model-map` | output | a command writes it | typed | 30 of 46 |
| `model-map-tables` | output | a command writes it | typed | 11 of 64 |
| `model-map-v1alpha1` | legacy | a read-only migration input | typed | 28 of 44 |
| `model-map-tables-v1alpha1` | legacy | a read-only migration input | typed | 9 of 62 |
| `model-review` | output | a command writes it | typed | 111 of 210 |
| `model-coordinates` | output | a command writes it | typed | 17 of 27 |
| `model-review-v1alpha1` | legacy | a read-only migration input | typed | 57 of 112 |
| `status-snapshot` | record | a command keeps it | typed | 34 of 45 |
| `ui-diagnostic` | record | a command keeps it | typed | 55 of 80 |
| `ui-agent-request` | output | a command writes it | typed | 82 of 118 |
| `model-text-check` | output | a command writes it | schema only | 38 of 69 |
| `model-text-build` | output | a command writes it | schema only | 677 of 1362 |
| `model-text-expansion` | output | a command writes it | schema only | 8 of 22 |
| `post-fit-figures` | output | a command writes it | schema only | 36 of 75 |
| `model-text-association` | output | a command writes it | schema only | 8 of 14 |
| `extension-lock` | output | a command writes it | typed | 3 of 8 |
| `document-check` | output | a command writes it | typed | 25 of 30 |
| `document-view` | output | a command writes it | typed | 91 of 175 |
| `document-catalog` | output | a command writes it | typed | 19 of 36 |
| `document-draft` | both | written by `mantra document new` or `open` and changed by its operations | typed | 27 of 45 |
| `document-edit` | output | a command writes it | typed | 59 of 95 |
| `document-status` | output | a command writes it | typed | 32 of 48 |
| `document-prompt` | output | a command writes it | typed | 41 of 56 |
| `document-export` | output | a command writes it | typed | 30 of 43 |

</details>
<!-- coverage-rest:end -->

Every schema keyword the contracts use, and whether the builder supports it. An unsupported
keyword would make its contract `refused`, with the keyword and its pointer named:

<!-- vocabulary:start -->
| Keyword | Supported | Schema nodes | Contracts |
|---|---|---:|---:|
| `$defs` | yes | 294 | 294 |
| `$id` | yes | 300 | 300 |
| `$ref` | yes | 15862 | 294 |
| `$schema` | yes | 300 | 300 |
| `additionalProperties` | yes | 13569 | 293 |
| `anyOf` | yes | 3228 | 205 |
| `const` | yes | 13095 | 296 |
| `default` | yes | 1699 | 131 |
| `description` | yes | 33777 | 300 |
| `enum` | yes | 1230 | 198 |
| `format` | yes | 13034 | 272 |
| `format:double` | yes | 8588 | 230 |
| `format:int32` | yes | 61 | 40 |
| `format:int64` | yes | 28 | 15 |
| `format:int8` | yes | 7 | 4 |
| `format:uint` | yes | 3503 | 216 |
| `format:uint16` | yes | 4 | 2 |
| `format:uint32` | yes | 200 | 63 |
| `format:uint64` | yes | 617 | 142 |
| `format:uint8` | yes | 26 | 19 |
| `items` | yes | 6221 | 278 |
| `maxItems` | yes | 248 | 80 |
| `maximum` | yes | 37 | 23 |
| `minItems` | yes | 248 | 80 |
| `minimum` | yes | 4357 | 251 |
| `oneOf` | yes | 3297 | 252 |
| `patternProperties` | yes | 9 | 5 |
| `prefixItems` | yes | 69 | 29 |
| `properties` | yes | 14221 | 300 |
| `required` | yes | 13831 | 300 |
| `title` | yes | 331 | 300 |
| `type` | yes | 64456 | 300 |
| `unevaluatedProperties` | yes | 2 | 2 |
| `uniqueItems` | yes | 1 | 1 |
<!-- vocabulary:end -->

## Transcripts

<!-- transcripts:start -->
<details><summary>binding: <code>data-binding</code>, 37 commands</summary>

```text
mantra document new --schema data-binding --draft '$SCRATCH/binding.draft.json'
mantra document set '$SCRATCH/binding.draft.json' /id --string one-compartment-oral-long-form
mantra document set '$SCRATCH/binding.draft.json' /columns/id --string ID
mantra document set '$SCRATCH/binding.draft.json' /columns/time --string TIME
mantra document set '$SCRATCH/binding.draft.json' /columns/evid --string EVID
mantra document set '$SCRATCH/binding.draft.json' /columns/amt --string AMT
mantra document set '$SCRATCH/binding.draft.json' /columns/dv --string DV
mantra document set '$SCRATCH/binding.draft.json' /columns/mdv --string MDV
mantra document set '$SCRATCH/binding.draft.json' /columns/cens --string CENS
mantra document set '$SCRATCH/binding.draft.json' /columns/lloq --string LLOQ
mantra document set '$SCRATCH/binding.draft.json' /columns/order --string ORDER
mantra document set '$SCRATCH/binding.draft.json' /event_codes/0 --string observation
mantra document set '$SCRATCH/binding.draft.json' /event_codes/1 --string dose
mantra document choose '$SCRATCH/binding.draft.json' /mdv_mapping BooleanStateMapping
mantra document insert '$SCRATCH/binding.draft.json' /mdv_mapping/true_values/- --string 1
mantra document insert '$SCRATCH/binding.draft.json' /mdv_mapping/false_values/- --string 0
mantra document set '$SCRATCH/binding.draft.json' /mdv_mapping/blank_is_false --boolean false
mantra document choose '$SCRATCH/binding.draft.json' /cens_mapping BooleanStateMapping
mantra document insert '$SCRATCH/binding.draft.json' /cens_mapping/true_values/- --string 1
mantra document insert '$SCRATCH/binding.draft.json' /cens_mapping/false_values/- --string 0
mantra document set '$SCRATCH/binding.draft.json' /cens_mapping/blank_is_false --boolean false
mantra document set '$SCRATCH/binding.draft.json' /default_route --string extravascular
mantra document set '$SCRATCH/binding.draft.json' /units/time/source_unit --string h
mantra document set '$SCRATCH/binding.draft.json' /units/time/canonical_unit --string h
mantra document set '$SCRATCH/binding.draft.json' /units/time/factor --number 1.0
mantra document set '$SCRATCH/binding.draft.json' /units/amount/source_unit --string mg
mantra document set '$SCRATCH/binding.draft.json' /units/amount/canonical_unit --string mg
mantra document set '$SCRATCH/binding.draft.json' /units/amount/factor --number 1.0
mantra document set '$SCRATCH/binding.draft.json' /units/concentration/source_unit --string mg/L
mantra document set '$SCRATCH/binding.draft.json' /units/concentration/canonical_unit --string mg/L
mantra document set '$SCRATCH/binding.draft.json' /units/concentration/factor --number 1.0
mantra document set '$SCRATCH/binding.draft.json' /units/rate/source_unit --string mg/h
mantra document set '$SCRATCH/binding.draft.json' /units/rate/canonical_unit --string mg/h
mantra document set '$SCRATCH/binding.draft.json' /units/rate/factor --number 1.0
mantra document status '$SCRATCH/binding.draft.json'
mantra document export '$SCRATCH/binding.draft.json' --output '$SCRATCH/binding.json'
mantra bind-data fixtures/one_compartment_oral.csv --binding '$SCRATCH/binding.json' --output '$SCRATCH/bound.events.json'
```

</details>

<details><summary>vpc: <code>vpc-request</code>, 17 commands</summary>

```text
mantra document new --schema vpc-request --draft '$SCRATCH/vpc.draft.json'
mantra document choose '$SCRATCH/vpc.draft.json' /x time
mantra document choose '$SCRATCH/vpc.draft.json' /binning distinct_x
mantra document set '$SCRATCH/vpc.draft.json' /binning/maximum --integer 20
mantra document insert '$SCRATCH/vpc.draft.json' /quantiles/- --number 0.05
mantra document insert '$SCRATCH/vpc.draft.json' /quantiles/- --number 0.5
mantra document insert '$SCRATCH/vpc.draft.json' /quantiles/- --number 0.95
mantra document set '$SCRATCH/vpc.draft.json' /quantile_type --string type7
mantra document set '$SCRATCH/vpc.draft.json' /interval --number 0.9
mantra document choose '$SCRATCH/vpc.draft.json' /correction none
mantra document set '$SCRATCH/vpc.draft.json' /simulated_lloq --number 0.05
mantra document set '$SCRATCH/vpc.draft.json' /minimum_records --integer 5
mantra document set '$SCRATCH/vpc.draft.json' /design_assumptions --string 'dosing and sampling as recorded; no dropout; no adaptive dosing'
mantra document set '$SCRATCH/vpc.draft.json' /failure_policy --string keep_in_denominator
mantra document status '$SCRATCH/vpc.draft.json'
mantra document export '$SCRATCH/vpc.draft.json' --output '$SCRATCH/vpc.json'
mantra vpc validation/plotting/fixtures/golden_bundle/model/package.json validation/plotting/fixtures/golden_bundle/events.json --fit validation/plotting/fixtures/golden_bundle --simulation '$SCRATCH/golden.simulation.json' --request '$SCRATCH/vpc.json' --output '$SCRATCH/vpc.summary.json'
```

</details>

<details><summary>vpc-binless: <code>vpc-request</code>, 19 commands</summary>

```text
mantra document new --schema vpc-request --draft '$SCRATCH/vpc-binless.draft.json'
mantra document choose '$SCRATCH/vpc-binless.draft.json' /x time
mantra document choose '$SCRATCH/vpc-binless.draft.json' /binning binless
mantra document set '$SCRATCH/vpc-binless.draft.json' /binning/grid_points --integer 49
mantra document choose '$SCRATCH/vpc-binless.draft.json' /binning/method kernel_quantile
mantra document choose '$SCRATCH/vpc-binless.draft.json' /binning/method/bandwidth silverman
mantra document insert '$SCRATCH/vpc-binless.draft.json' /quantiles/- --number 0.05
mantra document insert '$SCRATCH/vpc-binless.draft.json' /quantiles/- --number 0.5
mantra document insert '$SCRATCH/vpc-binless.draft.json' /quantiles/- --number 0.95
mantra document set '$SCRATCH/vpc-binless.draft.json' /quantile_type --string type7
mantra document set '$SCRATCH/vpc-binless.draft.json' /interval --number 0.9
mantra document choose '$SCRATCH/vpc-binless.draft.json' /correction none
mantra document set '$SCRATCH/vpc-binless.draft.json' /simulated_lloq --number 0.05
mantra document set '$SCRATCH/vpc-binless.draft.json' /minimum_records --integer 5
mantra document set '$SCRATCH/vpc-binless.draft.json' /design_assumptions --string 'dosing and sampling as recorded; no dropout; no adaptive dosing'
mantra document set '$SCRATCH/vpc-binless.draft.json' /failure_policy --string keep_in_denominator
mantra document status '$SCRATCH/vpc-binless.draft.json'
mantra document export '$SCRATCH/vpc-binless.draft.json' --output '$SCRATCH/vpc-binless.json'
mantra vpc validation/plotting/fixtures/golden_bundle/model/package.json validation/plotting/fixtures/golden_bundle/events.json --fit validation/plotting/fixtures/golden_bundle --simulation '$SCRATCH/golden.simulation.json' --request '$SCRATCH/vpc-binless.json' --output '$SCRATCH/vpc-binless.summary.json'
```

</details>

<details><summary>vpc-categorical: <code>categorical-vpc-request</code>, 20 commands</summary>

```text
mantra document new --schema categorical-vpc-request --draft '$SCRATCH/vpc-categorical.draft.json'
mantra document choose '$SCRATCH/vpc-categorical.draft.json' /x time
mantra document choose '$SCRATCH/vpc-categorical.draft.json' /binning edges
mantra document insert '$SCRATCH/vpc-categorical.draft.json' /binning/edges/- --integer 0
mantra document insert '$SCRATCH/vpc-categorical.draft.json' /binning/edges/- --number 1.5
mantra document insert '$SCRATCH/vpc-categorical.draft.json' /binning/edges/- --integer 6
mantra document insert '$SCRATCH/vpc-categorical.draft.json' /binning/edges/- --integer 24
mantra document set '$SCRATCH/vpc-categorical.draft.json' /binning/closed --string left
mantra document choose '$SCRATCH/vpc-categorical.draft.json' /categories counts
mantra document set '$SCRATCH/vpc-categorical.draft.json' /categories/maximum --integer 2
mantra document set '$SCRATCH/vpc-categorical.draft.json' /quantile_type --string type7
mantra document set '$SCRATCH/vpc-categorical.draft.json' /interval --number 0.9
mantra document set '$SCRATCH/vpc-categorical.draft.json' /minimum_records --integer 5
mantra document set '$SCRATCH/vpc-categorical.draft.json' /design_assumptions --string 'doses and sampling as recorded; no dropout'
mantra document set '$SCRATCH/vpc-categorical.draft.json' /failure_policy --string keep_in_denominator
mantra document choose '$SCRATCH/vpc-categorical.draft.json' /stratify Stratify
mantra document set '$SCRATCH/vpc-categorical.draft.json' /stratify/covariate --string DOSEGRP
mantra document status '$SCRATCH/vpc-categorical.draft.json'
mantra document export '$SCRATCH/vpc-categorical.draft.json' --output '$SCRATCH/vpc-categorical.json'
mantra vpc validation/custom_likelihood/fixtures/one_compartment_poisson.model.json validation/vpc/fixtures/counts.events.json --simulation '$SCRATCH/counts.simulation.json' --request '$SCRATCH/vpc-categorical.json' --output '$SCRATCH/vpc-categorical.summary.json'
```

</details>

<details><summary>vpc-survival: <code>survival-vpc-request</code>, 26 commands</summary>

```text
mantra document new --schema survival-vpc-request --draft '$SCRATCH/vpc-survival.draft.json'
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 0.0
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 0.5
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 1.0
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 1.5
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 2.0
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 2.5
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 3.0
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 3.5
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 4.0
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 4.5
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 5.0
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 5.5
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 6.0
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 6.5
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 7.0
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 7.5
mantra document insert '$SCRATCH/vpc-survival.draft.json' /times/- --number 8.0
mantra document set '$SCRATCH/vpc-survival.draft.json' /administrative_censoring --number 8.0
mantra document set '$SCRATCH/vpc-survival.draft.json' /quantile_type --string type7
mantra document set '$SCRATCH/vpc-survival.draft.json' /interval --number 0.9
mantra document set '$SCRATCH/vpc-survival.draft.json' /design_assumptions --string 'every subject followed for 8 h; no other dropout'
mantra document set '$SCRATCH/vpc-survival.draft.json' /failure_policy --string keep_in_denominator
mantra document status '$SCRATCH/vpc-survival.draft.json'
mantra document export '$SCRATCH/vpc-survival.draft.json' --output '$SCRATCH/vpc-survival.json'
mantra vpc validation/tte/fixtures/weibull_ph_right_censored.model.json validation/vpc/fixtures/event_times.events.json --simulation '$SCRATCH/events.simulation.json' --request '$SCRATCH/vpc-survival.json' --output '$SCRATCH/vpc-survival.summary.json'
```

</details>

<details><summary>vpc-derived: <code>derived-metric-vpc-request</code>, 203 commands</summary>

```text
mantra document new --schema derived-metric-vpc-request --draft '$SCRATCH/vpc-derived.draft.json'
mantra document set '$SCRATCH/vpc-derived.draft.json' /schema_version --string mantra.derived-metric-vpc-request/v1alpha1
mantra document insert '$SCRATCH/vpc-derived.draft.json' /derived/- --object
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/endpoint --string BIO
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/interpolation --string linear_trapezoid
mantra document insert '$SCRATCH/vpc-derived.draft.json' /derived/0/series/- --object
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/series/0/id --string cfb
mantra document choose '$SCRATCH/vpc-derived.draft.json' /derived/0/series/0/transform absolute_change_from_reference
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/series/0/transform/direction --string increase
mantra document choose '$SCRATCH/vpc-derived.draft.json' /derived/0/series/0/transform/reference observed_schedule_value
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/series/0/transform/reference/time --number 0.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /derived/0/series/- --object
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/series/1/id --string pct
mantra document choose '$SCRATCH/vpc-derived.draft.json' /derived/0/series/1/transform percent_change_from_reference
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/series/1/transform/direction --string increase
mantra document choose '$SCRATCH/vpc-derived.draft.json' /derived/0/series/1/transform/reference observed_schedule_value
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/series/1/transform/reference/time --number 0.0
mantra document choose '$SCRATCH/vpc-derived.draft.json' /derived/0/metrics/- first_sustained_attainment
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/metrics/0/id --string fall_25
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/metrics/0/sustained_for --number 4.0
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/metrics/0/detection --string visit_time
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/metrics/0/condition/series --string pct
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/metrics/0/condition/comparison --string less_than_or_equal
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/metrics/0/condition/threshold --number -25.0
mantra document choose '$SCRATCH/vpc-derived.draft.json' /derived/0/metrics/- condition_at_time
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/metrics/1/id --string responder_8h
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/metrics/1/time --number 8.0
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/metrics/1/condition/series --string cfb
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/metrics/1/condition/comparison --string less_than_or_equal
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/0/metrics/1/condition/threshold --number -30.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /derived/- --object
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/1/endpoint --string CP
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/1/interpolation --string linear_trapezoid
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/1/simulated_lloq --number 0.2
mantra document choose '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/- episodes
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/0/id --string cp_episode
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/0/detection --string visit_time
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/0/prevalent --string count_as_incident
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/0/condition/comparison --string greater_than_or_equal
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/0/condition/threshold --number 3.0
mantra document choose '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/0/events EventDefinition
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/0/events/exit_threshold --number 2.4
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/0/events/minimum_dwell --number 3.0
mantra document choose '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/- maximum
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/1/id --string cmax
mantra document choose '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/- duration_above
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/2/id --string time_above_2
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/2/threshold --number 2.0
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/1/metrics/2/boundary --string strict
mantra document insert '$SCRATCH/vpc-derived.draft.json' /derived/- --object
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/2/endpoint --string GRADE
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/2/interpolation --string linear_trapezoid
mantra document choose '$SCRATCH/vpc-derived.draft.json' /derived/2/metrics/- first_attainment
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/2/metrics/0/id --string grade_3
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/2/metrics/0/detection --string visit_time
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/2/metrics/0/prevalent --string count_as_incident
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/2/metrics/0/condition/comparison --string greater_than_or_equal
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/2/metrics/0/condition/threshold --number 3.0
mantra document choose '$SCRATCH/vpc-derived.draft.json' /derived/2/metrics/- episode_count
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/2/metrics/1/id --string grade_episodes
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/2/metrics/1/detection --string visit_time
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/2/metrics/1/prevalent --string count_as_incident
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/2/metrics/1/condition/comparison --string greater_than_or_equal
mantra document set '$SCRATCH/vpc-derived.draft.json' /derived/2/metrics/1/condition/threshold --number 3.0
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/- series
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/0/name --string cfb
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/0/endpoint --string BIO
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/0/series --string cfb
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/0/x time
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/0/binning distinct_x
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/0/binning/maximum --integer 10
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/0/quantiles/- --number 0.05
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/0/quantiles/- --number 0.5
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/0/quantiles/- --number 0.95
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/0/minimum_records --integer 5
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/- incidence
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/1/name --string fall_25
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/1/event/name --string '25% fall held 4 h'
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/1/event/source metric
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/1/event/source/metric --string fall_25
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/competing/- --object
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/1/competing/0/name --string dropout
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/1/competing/0/source endpoint_event_time
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/1/competing/0/source/endpoint --string DROP
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 0.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 1.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 2.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 3.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 4.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 5.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 6.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 7.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 8.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 9.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 10.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 11.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 12.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 13.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 14.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 15.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 16.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 17.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 18.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 19.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 20.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 21.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 22.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 23.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/1/times/- --number 24.0
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/1/administrative_censoring --number 24.0
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/- incidence
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/2/name --string grade_3_or_dropout
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/2/event/name --string 'grade 3 or dropout'
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/2/event/source first_of
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/2/event/source/sources/- metric
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/2/event/source/sources/0/metric --string grade_3
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/2/event/source/sources/- endpoint_event_time
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/2/event/source/sources/1/endpoint --string DROP
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 0.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 1.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 2.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 3.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 4.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 5.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 6.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 7.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 8.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 9.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 10.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 11.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 12.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 13.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 14.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 15.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 16.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 17.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 18.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 19.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 20.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 21.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 22.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 23.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/2/times/- --number 24.0
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/2/administrative_censoring --number 24.0
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/- incidence
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/3/name --string cp_episode
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/3/event/name --string 'CP >= 3 episode'
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/3/event/source metric
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/3/event/source/metric --string cp_episode
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 0.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 1.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 2.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 3.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 4.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 5.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 6.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 7.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 8.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 9.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 10.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 11.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 12.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 13.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 14.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 15.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 16.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 17.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 18.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 19.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 20.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 21.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 22.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 23.0
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/3/times/- --number 24.0
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/3/administrative_censoring --number 24.0
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/- proportion
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/4/name --string responder_8h
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/4/metric --string responder_8h
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/- distribution
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/5/name --string cmax
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/5/metric --string cmax
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/5/quantiles/- --number 0.1
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/5/quantiles/- --number 0.5
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/5/quantiles/- --number 0.9
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/- distribution
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/6/name --string time_above_2
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/6/metric --string time_above_2
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/6/quantiles/- --number 0.1
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/6/quantiles/- --number 0.5
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/6/quantiles/- --number 0.9
mantra document choose '$SCRATCH/vpc-derived.draft.json' /views/- distribution
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/7/name --string grade_episodes
mantra document set '$SCRATCH/vpc-derived.draft.json' /views/7/metric --string grade_episodes
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/7/quantiles/- --number 0.5
mantra document insert '$SCRATCH/vpc-derived.draft.json' /views/7/quantiles/- --number 0.9
mantra document insert '$SCRATCH/vpc-derived.draft.json' /follow_up_ends_at/- --string DROP
mantra document set '$SCRATCH/vpc-derived.draft.json' /quantile_type --string type7
mantra document set '$SCRATCH/vpc-derived.draft.json' /interval --number 0.9
mantra document set '$SCRATCH/vpc-derived.draft.json' /design_assumptions --string 'visits as recorded to each subject'\''s dropout; dropout drawn by the model'
mantra document set '$SCRATCH/vpc-derived.draft.json' /failure_policy --string keep_in_denominator
mantra document status '$SCRATCH/vpc-derived.draft.json'
mantra document export '$SCRATCH/vpc-derived.draft.json' --output '$SCRATCH/vpc-derived.json'
mantra vpc validation/vpc/fixtures/derived_endpoints.model.json validation/vpc/fixtures/derived_endpoints.events.json --simulation '$SCRATCH/derived.simulation.json' --request '$SCRATCH/vpc-derived.json' --output '$SCRATCH/vpc-derived.summary.json'
```

</details>

<details><summary>figure: <code>plot-spec</code>, 59 commands</summary>

```text
mantra document new --schema plot-spec --draft '$SCRATCH/figure.draft.json'
mantra document set '$SCRATCH/figure.draft.json' /title --string 'Eta shrinkage (SD, percent)'
mantra document set '$SCRATCH/figure.draft.json' /analysis --string eta_shrinkage
mantra document insert '$SCRATCH/figure.draft.json' /tables/- --object
mantra document set '$SCRATCH/figure.draft.json' /tables/0/id --string t0
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/- --object
mantra document set '$SCRATCH/figure.draft.json' /tables/0/columns/0/name --string x
mantra document choose '$SCRATCH/figure.draft.json' /tables/0/columns/0/values category
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/0/values/levels/- --string ETA_CL
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/0/values/levels/- --string ETA_V
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/0/values/levels/- --string ETA_KA
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/0/values/codes/- --integer 0
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/0/values/codes/- --integer 1
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/0/values/codes/- --integer 2
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/- --object
mantra document set '$SCRATCH/figure.draft.json' /tables/0/columns/1/name --string y
mantra document choose '$SCRATCH/figure.draft.json' /tables/0/columns/1/values number
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/1/values/data/- --number -4.4357343407704475
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/1/values/data/- --number -0.7965221705566128
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/1/values/data/- --number -2.4607845378372906
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/- --object
mantra document set '$SCRATCH/figure.draft.json' /tables/0/columns/2/name --string label
mantra document set '$SCRATCH/figure.draft.json' /tables/0/columns/2/role --string label
mantra document choose '$SCRATCH/figure.draft.json' /tables/0/columns/2/values text
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/2/values/data/- --string 'ETA_CL: empirical SD 0.1202, population SD 0.1151'
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/2/values/data/- --string 'ETA_V: empirical SD 0.1444, population SD 0.1433'
mantra document insert '$SCRATCH/figure.draft.json' /tables/0/columns/2/values/data/- --string 'ETA_KA: empirical SD 0.2853, population SD 0.2784'
mantra document insert '$SCRATCH/figure.draft.json' /layers/- --object
mantra document set '$SCRATCH/figure.draft.json' /layers/0/id --string l0
mantra document set '$SCRATCH/figure.draft.json' /layers/0/name --string 'sd shrinkage'
mantra document set '$SCRATCH/figure.draft.json' /layers/0/role --string other
mantra document choose '$SCRATCH/figure.draft.json' /layers/0/geom bar
mantra document set '$SCRATCH/figure.draft.json' /layers/0/geom/baseline --number 0.0
mantra document set '$SCRATCH/figure.draft.json' /layers/0/table --string t0
mantra document set '$SCRATCH/figure.draft.json' /layers/0/mapping/x --string x
mantra document set '$SCRATCH/figure.draft.json' /layers/0/mapping/y --string y
mantra document set '$SCRATCH/figure.draft.json' /layers/0/mapping/label --string label
mantra document choose '$SCRATCH/figure.draft.json' /x discrete
mantra document set '$SCRATCH/figure.draft.json' /x/label --string 'random effect'
mantra document insert '$SCRATCH/figure.draft.json' /x/levels/- --string ETA_CL
mantra document insert '$SCRATCH/figure.draft.json' /x/levels/- --string ETA_V
mantra document insert '$SCRATCH/figure.draft.json' /x/levels/- --string ETA_KA
mantra document choose '$SCRATCH/figure.draft.json' /y continuous
mantra document set '$SCRATCH/figure.draft.json' /y/label --string 'shrinkage %'
mantra document insert '$SCRATCH/figure.draft.json' /notes/- --string 'epsilon SD shrinkage 17.8% over 64 observations'
mantra document set '$SCRATCH/figure.draft.json' /provenance/model_id --string simple-population-initial
mantra document set '$SCRATCH/figure.draft.json' /provenance/model_semantic_hash --string 9d59519220c15581a7295c7bdc5d34974fe693c9797e5537c25180b764f0521b
mantra document set '$SCRATCH/figure.draft.json' /provenance/bundle_id --string run-20261101170310
mantra document set '$SCRATCH/figure.draft.json' /provenance/run_id --string run-20261101170310
mantra document choose '$SCRATCH/figure.draft.json' /provenance/builder BuilderId
mantra document set '$SCRATCH/figure.draft.json' /provenance/builder/name --string mantra-plot::eta_shrinkage
mantra document set '$SCRATCH/figure.draft.json' /provenance/builder/version --string 0.1.0
mantra document insert '$SCRATCH/figure.draft.json' /provenance/sources/- --object
mantra document set '$SCRATCH/figure.draft.json' /provenance/sources/0/kind --string run_bundle:population_diagnostics
mantra document set '$SCRATCH/figure.draft.json' /provenance/sources/0/id --string run-20261101170310
mantra document set '$SCRATCH/figure.draft.json' /provenance/sources/0/digest --string sha256:14222c025718f787283c13e8e3729ef911d31599eca3d2c078845ba0b9967f66
mantra document status '$SCRATCH/figure.draft.json'
mantra document export '$SCRATCH/figure.draft.json' --output '$SCRATCH/figure.json'
mantra plot render '$SCRATCH/figure.json' --format svg --output '$SCRATCH/figure.svg'
```

</details>

<details><summary>theme: <code>plot-theme</code>, 200 commands</summary>

```text
mantra document new --schema plot-theme --draft '$SCRATCH/theme.draft.json'
mantra document set '$SCRATCH/theme.draft.json' /name --string light
mantra document set '$SCRATCH/theme.draft.json' /typography/family --string 'DejaVu Sans'
mantra document insert '$SCRATCH/theme.draft.json' /typography/fallback/- --string Helvetica
mantra document insert '$SCRATCH/theme.draft.json' /typography/fallback/- --string Arial
mantra document insert '$SCRATCH/theme.draft.json' /typography/fallback/- --string sans-serif
mantra document set '$SCRATCH/theme.draft.json' /typography/title --number 15.0
mantra document set '$SCRATCH/theme.draft.json' /typography/axis_title --number 12.0
mantra document set '$SCRATCH/theme.draft.json' /typography/tick --number 10.5
mantra document set '$SCRATCH/theme.draft.json' /typography/legend --number 11.0
mantra document set '$SCRATCH/theme.draft.json' /typography/strip --number 11.0
mantra document set '$SCRATCH/theme.draft.json' /typography/note --number 10.0
mantra document set '$SCRATCH/theme.draft.json' /typography/footer --number 9.0
mantra document set '$SCRATCH/theme.draft.json' /colors/background --string #FFFFFF
mantra document set '$SCRATCH/theme.draft.json' /colors/panel --string #FFFFFF
mantra document set '$SCRATCH/theme.draft.json' /colors/text --string #1A1A1A
mantra document set '$SCRATCH/theme.draft.json' /colors/muted --string #555555
mantra document set '$SCRATCH/theme.draft.json' /colors/axis --string #444444
mantra document set '$SCRATCH/theme.draft.json' /colors/grid --string #E3E3E3
mantra document set '$SCRATCH/theme.draft.json' /colors/strip_background --string #EFEFEF
mantra document set '$SCRATCH/theme.draft.json' /colors/strip_text --string #1A1A1A
mantra document set '$SCRATCH/theme.draft.json' /colors/footer --string #555555
mantra document set '$SCRATCH/theme.draft.json' /colors/watermark --string #9A9A9A
mantra document insert '$SCRATCH/theme.draft.json' /palette/qualitative/- --string #000000
mantra document insert '$SCRATCH/theme.draft.json' /palette/qualitative/- --string #0072B2
mantra document insert '$SCRATCH/theme.draft.json' /palette/qualitative/- --string #D55E00
mantra document insert '$SCRATCH/theme.draft.json' /palette/qualitative/- --string #009E73
mantra document insert '$SCRATCH/theme.draft.json' /palette/qualitative/- --string #CA73A3
mantra document insert '$SCRATCH/theme.draft.json' /palette/qualitative/- --string #5A5A5A
mantra document insert '$SCRATCH/theme.draft.json' /palette/sequential/- --string #F7FBFF
mantra document insert '$SCRATCH/theme.draft.json' /palette/sequential/- --string #9ECAE1
mantra document insert '$SCRATCH/theme.draft.json' /palette/sequential/- --string #4292C6
mantra document insert '$SCRATCH/theme.draft.json' /palette/sequential/- --string #08519C
mantra document insert '$SCRATCH/theme.draft.json' /palette/sequential/- --string #08306B
mantra document insert '$SCRATCH/theme.draft.json' /palette/diverging/- --string #B2182B
mantra document insert '$SCRATCH/theme.draft.json' /palette/diverging/- --string #EF8A62
mantra document insert '$SCRATCH/theme.draft.json' /palette/diverging/- --string #F7F7F7
mantra document insert '$SCRATCH/theme.draft.json' /palette/diverging/- --string #67A9CF
mantra document insert '$SCRATCH/theme.draft.json' /palette/diverging/- --string #2166AC
mantra document set '$SCRATCH/theme.draft.json' /lines/axis --number 1.0
mantra document set '$SCRATCH/theme.draft.json' /lines/grid --number 0.6
mantra document set '$SCRATCH/theme.draft.json' /lines/data --number 1.6
mantra document set '$SCRATCH/theme.draft.json' /lines/reference --number 1.0
mantra document set '$SCRATCH/theme.draft.json' /lines/interval --number 1.2
mantra document set '$SCRATCH/theme.draft.json' /spacing/margin --number 14.0
mantra document set '$SCRATCH/theme.draft.json' /spacing/panel_gap --number 14.0
mantra document set '$SCRATCH/theme.draft.json' /spacing/legend_gap --number 16.0
mantra document set '$SCRATCH/theme.draft.json' /spacing/marker_size --number 6.0
mantra document set '$SCRATCH/theme.draft.json' /major_grid --boolean true
mantra document set '$SCRATCH/theme.draft.json' /interval_opacity --number 0.22
mantra document set '$SCRATCH/theme.draft.json' /legend --string right
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/0/role --string observed
mantra document set '$SCRATCH/theme.draft.json' /roles/0/color --integer 0
mantra document set '$SCRATCH/theme.draft.json' /roles/0/shape --string circle
mantra document set '$SCRATCH/theme.draft.json' /roles/0/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/0/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/1/role --string predicted
mantra document set '$SCRATCH/theme.draft.json' /roles/1/color --integer 1
mantra document set '$SCRATCH/theme.draft.json' /roles/1/shape --string none
mantra document set '$SCRATCH/theme.draft.json' /roles/1/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/1/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/2/role --string population_predicted
mantra document set '$SCRATCH/theme.draft.json' /roles/2/color --integer 2
mantra document set '$SCRATCH/theme.draft.json' /roles/2/shape --string none
mantra document set '$SCRATCH/theme.draft.json' /roles/2/dash --string dashed
mantra document set '$SCRATCH/theme.draft.json' /roles/2/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/3/role --string censored
mantra document set '$SCRATCH/theme.draft.json' /roles/3/color --integer 4
mantra document set '$SCRATCH/theme.draft.json' /roles/3/shape --string triangle
mantra document set '$SCRATCH/theme.draft.json' /roles/3/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/3/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/4/role --string excluded
mantra document set '$SCRATCH/theme.draft.json' /roles/4/color --integer 2
mantra document set '$SCRATCH/theme.draft.json' /roles/4/shape --string cross
mantra document set '$SCRATCH/theme.draft.json' /roles/4/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/4/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/5/role --string missing
mantra document set '$SCRATCH/theme.draft.json' /roles/5/color --integer 5
mantra document set '$SCRATCH/theme.draft.json' /roles/5/shape --string square
mantra document set '$SCRATCH/theme.draft.json' /roles/5/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/5/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/6/role --string aggregate
mantra document set '$SCRATCH/theme.draft.json' /roles/6/color --integer 3
mantra document set '$SCRATCH/theme.draft.json' /roles/6/shape --string diamond
mantra document set '$SCRATCH/theme.draft.json' /roles/6/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/6/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/7/role --string dose
mantra document set '$SCRATCH/theme.draft.json' /roles/7/color --integer 0
mantra document set '$SCRATCH/theme.draft.json' /roles/7/shape --string arrow
mantra document set '$SCRATCH/theme.draft.json' /roles/7/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/7/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/8/role --string reset
mantra document set '$SCRATCH/theme.draft.json' /roles/8/color --integer 5
mantra document set '$SCRATCH/theme.draft.json' /roles/8/shape --string ring
mantra document set '$SCRATCH/theme.draft.json' /roles/8/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/8/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/9/role --string event
mantra document set '$SCRATCH/theme.draft.json' /roles/9/color --integer 5
mantra document set '$SCRATCH/theme.draft.json' /roles/9/shape --string plus
mantra document set '$SCRATCH/theme.draft.json' /roles/9/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/9/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/10/role --string covariate_measurement
mantra document set '$SCRATCH/theme.draft.json' /roles/10/color --integer 3
mantra document set '$SCRATCH/theme.draft.json' /roles/10/shape --string ring
mantra document set '$SCRATCH/theme.draft.json' /roles/10/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/10/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/11/role --string iteration
mantra document set '$SCRATCH/theme.draft.json' /roles/11/color --integer 1
mantra document set '$SCRATCH/theme.draft.json' /roles/11/shape --string none
mantra document set '$SCRATCH/theme.draft.json' /roles/11/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/11/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/12/role --string rejected_iteration
mantra document set '$SCRATCH/theme.draft.json' /roles/12/color --integer 2
mantra document set '$SCRATCH/theme.draft.json' /roles/12/shape --string cross
mantra document set '$SCRATCH/theme.draft.json' /roles/12/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/12/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/13/role --string eigenvalue
mantra document set '$SCRATCH/theme.draft.json' /roles/13/color --integer 1
mantra document set '$SCRATCH/theme.draft.json' /roles/13/shape --string disc
mantra document set '$SCRATCH/theme.draft.json' /roles/13/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/13/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/14/role --string failed
mantra document set '$SCRATCH/theme.draft.json' /roles/14/color --integer 2
mantra document set '$SCRATCH/theme.draft.json' /roles/14/shape --string cross
mantra document set '$SCRATCH/theme.draft.json' /roles/14/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/14/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/15/role --string estimate
mantra document set '$SCRATCH/theme.draft.json' /roles/15/color --integer 1
mantra document set '$SCRATCH/theme.draft.json' /roles/15/shape --string filled_diamond
mantra document set '$SCRATCH/theme.draft.json' /roles/15/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/15/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/16/role --string simulated
mantra document set '$SCRATCH/theme.draft.json' /roles/16/color --integer 5
mantra document set '$SCRATCH/theme.draft.json' /roles/16/shape --string disc
mantra document set '$SCRATCH/theme.draft.json' /roles/16/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/16/opacity --number 0.35
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/17/role --string observed_statistic
mantra document set '$SCRATCH/theme.draft.json' /roles/17/color --integer 0
mantra document set '$SCRATCH/theme.draft.json' /roles/17/shape --string disc
mantra document set '$SCRATCH/theme.draft.json' /roles/17/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/17/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/18/role --string simulated_statistic
mantra document set '$SCRATCH/theme.draft.json' /roles/18/color --integer 1
mantra document set '$SCRATCH/theme.draft.json' /roles/18/shape --string none
mantra document set '$SCRATCH/theme.draft.json' /roles/18/dash --string dashed
mantra document set '$SCRATCH/theme.draft.json' /roles/18/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/19/role --string reference
mantra document set '$SCRATCH/theme.draft.json' /roles/19/color --integer 5
mantra document set '$SCRATCH/theme.draft.json' /roles/19/shape --string none
mantra document set '$SCRATCH/theme.draft.json' /roles/19/dash --string dotted
mantra document set '$SCRATCH/theme.draft.json' /roles/19/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/20/role --string distribution
mantra document set '$SCRATCH/theme.draft.json' /roles/20/color --integer 1
mantra document set '$SCRATCH/theme.draft.json' /roles/20/shape --string none
mantra document set '$SCRATCH/theme.draft.json' /roles/20/dash --string solid
mantra document set '$SCRATCH/theme.draft.json' /roles/20/opacity --number 1.0
mantra document insert '$SCRATCH/theme.draft.json' /roles/- --object
mantra document set '$SCRATCH/theme.draft.json' /roles/21/role --string other
mantra document set '$SCRATCH/theme.draft.json' /roles/21/color --integer 3
mantra document set '$SCRATCH/theme.draft.json' /roles/21/shape --string filled_square
mantra document set '$SCRATCH/theme.draft.json' /roles/21/dash --string dash_dot
mantra document set '$SCRATCH/theme.draft.json' /roles/21/opacity --number 1.0
mantra document set '$SCRATCH/theme.draft.json' /footer/visible --boolean true
mantra document insert '$SCRATCH/theme.draft.json' /footer/fields/- --string title
mantra document insert '$SCRATCH/theme.draft.json' /footer/fields/- --string model
mantra document insert '$SCRATCH/theme.draft.json' /footer/fields/- --string run
mantra document insert '$SCRATCH/theme.draft.json' /footer/fields/- --string revision
mantra document insert '$SCRATCH/theme.draft.json' /footer/fields/- --string endpoint
mantra document insert '$SCRATCH/theme.draft.json' /footer/fields/- --string objective
mantra document insert '$SCRATCH/theme.draft.json' /footer/fields/- --string status
mantra document insert '$SCRATCH/theme.draft.json' /footer/fields/- --string figure_id
mantra document set '$SCRATCH/theme.draft.json' /footer/separator --string ' · '
mantra document set '$SCRATCH/theme.draft.json' /watermark/visible --boolean true
mantra document set '$SCRATCH/theme.draft.json' /watermark/opacity --number 0.12
mantra document set '$SCRATCH/theme.draft.json' /watermark/angle --number 30.0
mantra document set '$SCRATCH/theme.draft.json' /watermark/size --number 64.0
mantra document status '$SCRATCH/theme.draft.json'
mantra document export '$SCRATCH/theme.draft.json' --output '$SCRATCH/theme.json'
mantra plot render '$SCRATCH/figure.json' --theme '$SCRATCH/theme.json' --format svg --output '$SCRATCH/figure-themed.svg'
```

</details>

<details><summary>plotset: <code>plotset</code>, 130 commands</summary>

```text
mantra document new --schema plotset --draft '$SCRATCH/plotset.draft.json'
mantra document set '$SCRATCH/plotset.draft.json' /name --string report
mantra document set '$SCRATCH/plotset.draft.json' /description --string 'The figures of the oral one-compartment fit: observations and predictions, residuals, estimates, the fit trace and its VPC (validation/plotsets).'
mantra document set '$SCRATCH/plotset.draft.json' /theme/base --string house
mantra document insert '$SCRATCH/plotset.draft.json' /theme/patches/- --object
mantra document set '$SCRATCH/plotset.draft.json' /theme/patches/0/footer --object
mantra document set '$SCRATCH/plotset.draft.json' /theme/patches/0/footer/fields --array
mantra document insert '$SCRATCH/plotset.draft.json' /theme/patches/0/footer/fields/- --string title
mantra document insert '$SCRATCH/plotset.draft.json' /theme/patches/0/footer/fields/- --string model
mantra document insert '$SCRATCH/plotset.draft.json' /theme/patches/0/footer/fields/- --string run
mantra document insert '$SCRATCH/plotset.draft.json' /theme/patches/0/footer/fields/- --string endpoint
mantra document insert '$SCRATCH/plotset.draft.json' /theme/patches/0/footer/fields/- --string objective
mantra document insert '$SCRATCH/plotset.draft.json' /theme/patches/0/footer/fields/- --string status
mantra document insert '$SCRATCH/plotset.draft.json' /theme/patches/0/footer/fields/- --string figure_id
mantra document set '$SCRATCH/plotset.draft.json' /size/width --number 720.0
mantra document set '$SCRATCH/plotset.draft.json' /size/height --number 480.0
mantra document set '$SCRATCH/plotset.draft.json' /size/dpi --number 144.0
mantra document insert '$SCRATCH/plotset.draft.json' /formats/- --string svg
mantra document insert '$SCRATCH/plotset.draft.json' /formats/- --string png
mantra document choose '$SCRATCH/plotset.draft.json' /sources/fit ref
mantra document set '$SCRATCH/plotset.draft.json' /sources/fit/name --string fit
mantra document choose '$SCRATCH/plotset.draft.json' /sources/latest_fit latest
mantra document set '$SCRATCH/plotset.draft.json' /sources/latest_fit/analysis --string fit-analysis
mantra document choose '$SCRATCH/plotset.draft.json' /sources/sim ref
mantra document set '$SCRATCH/plotset.draft.json' /sources/sim/name --string sim
mantra document choose '$SCRATCH/plotset.draft.json' /sources/sim_threads4 ref
mantra document set '$SCRATCH/plotset.draft.json' /sources/sim_threads4/name --string sim-threads4
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request --object
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/schema_version --string mantra.vpc-request/v1alpha1
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/x --object
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/x/kind --string time
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/binning --object
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/binning/kind --string distinct_x
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/binning/maximum --integer 20
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/quantiles --array
mantra document insert '$SCRATCH/plotset.draft.json' /documents/vpc_request/quantiles/- --number 0.05
mantra document insert '$SCRATCH/plotset.draft.json' /documents/vpc_request/quantiles/- --number 0.5
mantra document insert '$SCRATCH/plotset.draft.json' /documents/vpc_request/quantiles/- --number 0.95
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/quantile_type --string type7
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/interval --number 0.9
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/correction --object
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/correction/kind --string none
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/simulated_lloq --number 0.05
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/minimum_records --integer 5
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/design_assumptions --string 'dosing and sampling as recorded; no dropout; no adaptive dosing'
mantra document set '$SCRATCH/plotset.draft.json' /documents/vpc_request/failure_policy --string keep_in_denominator
mantra document insert '$SCRATCH/plotset.draft.json' /plots/- --object
mantra document set '$SCRATCH/plotset.draft.json' /plots/0/name --string observations
mantra document set '$SCRATCH/plotset.draft.json' /plots/0/builder --string observations
mantra document choose '$SCRATCH/plotset.draft.json' /plots/0/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/0/arguments/0/source --string fit
mantra document insert '$SCRATCH/plotset.draft.json' /plots/0/arguments/- --string --diagnostics
mantra document choose '$SCRATCH/plotset.draft.json' /plots/0/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/0/arguments/2/source --string fit
mantra document insert '$SCRATCH/plotset.draft.json' /plots/- --object
mantra document set '$SCRATCH/plotset.draft.json' /plots/1/name --string cwres
mantra document set '$SCRATCH/plotset.draft.json' /plots/1/builder --string residuals
mantra document choose '$SCRATCH/plotset.draft.json' /plots/1/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/1/arguments/0/source --string latest_fit
mantra document insert '$SCRATCH/plotset.draft.json' /plots/1/arguments/- --string --kind
mantra document insert '$SCRATCH/plotset.draft.json' /plots/1/arguments/- --string cwres
mantra document insert '$SCRATCH/plotset.draft.json' /plots/1/arguments/- --string --against
mantra document insert '$SCRATCH/plotset.draft.json' /plots/1/arguments/- --string prediction
mantra document insert '$SCRATCH/plotset.draft.json' /plots/- --object
mantra document set '$SCRATCH/plotset.draft.json' /plots/2/name --string forest
mantra document set '$SCRATCH/plotset.draft.json' /plots/2/builder --string forest
mantra document choose '$SCRATCH/plotset.draft.json' /plots/2/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/2/arguments/0/source --string fit
mantra document choose '$SCRATCH/plotset.draft.json' /plots/2/size PlotSize
mantra document set '$SCRATCH/plotset.draft.json' /plots/2/size/width --number 720.0
mantra document set '$SCRATCH/plotset.draft.json' /plots/2/size/height --number 360.0
mantra document set '$SCRATCH/plotset.draft.json' /plots/2/size/dpi --number 144.0
mantra document insert '$SCRATCH/plotset.draft.json' /plots/- --object
mantra document set '$SCRATCH/plotset.draft.json' /plots/3/name --string trace
mantra document set '$SCRATCH/plotset.draft.json' /plots/3/builder --string trace
mantra document choose '$SCRATCH/plotset.draft.json' /plots/3/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/3/arguments/0/source --string fit
mantra document insert '$SCRATCH/plotset.draft.json' /plots/3/formats/- --string svg
mantra document insert '$SCRATCH/plotset.draft.json' /plots/3/theme_patches/- --object
mantra document set '$SCRATCH/plotset.draft.json' /plots/3/theme_patches/0/footer --object
mantra document set '$SCRATCH/plotset.draft.json' /plots/3/theme_patches/0/footer/visible --boolean false
mantra document insert '$SCRATCH/plotset.draft.json' /plots/- --object
mantra document set '$SCRATCH/plotset.draft.json' /plots/4/name --string vpc
mantra document set '$SCRATCH/plotset.draft.json' /plots/4/builder --string vpc
mantra document choose '$SCRATCH/plotset.draft.json' /plots/4/check CheckStep
mantra document set '$SCRATCH/plotset.draft.json' /plots/4/check/command --string vpc
mantra document choose '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/0/source --string fit
mantra document set '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/0/part --string model
mantra document choose '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/1/source --string fit
mantra document set '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/1/part --string events
mantra document insert '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/- --string --fit
mantra document choose '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/3/source --string fit
mantra document insert '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/- --string --simulation
mantra document choose '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/5/source --string sim
mantra document insert '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/- --string --request
mantra document choose '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/4/check/arguments/7/document --string vpc_request
mantra document choose '$SCRATCH/plotset.draft.json' /plots/4/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/4/arguments/0/summary --boolean true
mantra document insert '$SCRATCH/plotset.draft.json' /plots/- --object
mantra document set '$SCRATCH/plotset.draft.json' /plots/5/name --string vpc-threads4
mantra document set '$SCRATCH/plotset.draft.json' /plots/5/builder --string vpc
mantra document choose '$SCRATCH/plotset.draft.json' /plots/5/check CheckStep
mantra document set '$SCRATCH/plotset.draft.json' /plots/5/check/command --string vpc
mantra document choose '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/0/source --string fit
mantra document set '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/0/part --string model
mantra document choose '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/1/source --string fit
mantra document set '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/1/part --string events
mantra document insert '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/- --string --fit
mantra document choose '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/3/source --string fit
mantra document insert '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/- --string --simulation
mantra document choose '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/5/source --string sim_threads4
mantra document insert '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/- --string --request
mantra document choose '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/5/check/arguments/7/document --string vpc_request
mantra document choose '$SCRATCH/plotset.draft.json' /plots/5/arguments/- InputArgument
mantra document set '$SCRATCH/plotset.draft.json' /plots/5/arguments/0/summary --boolean true
mantra document set '$SCRATCH/plotset.draft.json' /aliases/run-20261101170310 --string 'base fit'
mantra document status '$SCRATCH/plotset.draft.json'
mantra document export '$SCRATCH/plotset.draft.json' --output '$SCRATCH/plotset.json'
mantra project validate-plotset --project '$SCRATCH/project' '$SCRATCH/plotset.json'
mantra document check --file '$SCRATCH/plotset.json' --context 'project=$SCRATCH/project'
```

</details>

<details><summary>generality: <code>mie-bioequivalence-request</code>, 74 commands</summary>

```text
mantra document new --schema mie-bioequivalence-request --draft '$SCRATCH/generality.draft.json'
mantra document set '$SCRATCH/generality.draft.json' /design/kind --string two_by_two_crossover
mantra document set '$SCRATCH/generality.draft.json' /design/formulation/covariate --string TRT
mantra document set '$SCRATCH/generality.draft.json' /design/formulation/test --number 1.0
mantra document set '$SCRATCH/generality.draft.json' /design/formulation/reference --number 0.0
mantra document set '$SCRATCH/generality.draft.json' /design/period/covariate --string PER
mantra document insert '$SCRATCH/generality.draft.json' /design/period/levels/- --number 0.0
mantra document insert '$SCRATCH/generality.draft.json' /design/period/levels/- --number 1.0
mantra document set '$SCRATCH/generality.draft.json' /design/period/reference --number 0.0
mantra document set '$SCRATCH/generality.draft.json' /design/sequence/covariate --string SEQ
mantra document set '$SCRATCH/generality.draft.json' /design/sequence/reference --number 0.0
mantra document insert '$SCRATCH/generality.draft.json' /design/sequence/levels/- --object
mantra document set '$SCRATCH/generality.draft.json' /design/sequence/levels/0/value --number 0.0
mantra document insert '$SCRATCH/generality.draft.json' /design/sequence/levels/0/order/- --string reference
mantra document insert '$SCRATCH/generality.draft.json' /design/sequence/levels/0/order/- --string test
mantra document insert '$SCRATCH/generality.draft.json' /design/sequence/levels/- --object
mantra document set '$SCRATCH/generality.draft.json' /design/sequence/levels/1/value --number 1.0
mantra document insert '$SCRATCH/generality.draft.json' /design/sequence/levels/1/order/- --string test
mantra document insert '$SCRATCH/generality.draft.json' /design/sequence/levels/1/order/- --string reference
mantra document insert '$SCRATCH/generality.draft.json' /effects/treatment/- --string LF_TRT
mantra document insert '$SCRATCH/generality.draft.json' /effects/treatment/- --string LKA_TRT
mantra document insert '$SCRATCH/generality.draft.json' /effects/period/- --string LF_PER
mantra document insert '$SCRATCH/generality.draft.json' /effects/period/- --string LKA_PER
mantra document insert '$SCRATCH/generality.draft.json' /effects/sequence/- --string LF_SEQ
mantra document insert '$SCRATCH/generality.draft.json' /effects/sequence/- --string LKA_SEQ
mantra document insert '$SCRATCH/generality.draft.json' /effects/absorption_parameters/- --string F_i
mantra document insert '$SCRATCH/generality.draft.json' /effects/absorption_parameters/- --string Ka_i
mantra document set '$SCRATCH/generality.draft.json' /endpoint --string DV
mantra document insert '$SCRATCH/generality.draft.json' /metrics/- --object
mantra document set '$SCRATCH/generality.draft.json' /metrics/0/primary --boolean true
mantra document choose '$SCRATCH/generality.draft.json' /metrics/0/trajectory continuous_prediction
mantra document set '$SCRATCH/generality.draft.json' /metrics/0/trajectory/window/start --number 0.0
mantra document set '$SCRATCH/generality.draft.json' /metrics/0/trajectory/window/end --number 24.0
mantra document set '$SCRATCH/generality.draft.json' /metrics/0/trajectory/event_side --string after
mantra document set '$SCRATCH/generality.draft.json' /metrics/0/trajectory/end_event_side --string before
mantra document choose '$SCRATCH/generality.draft.json' /metrics/0/metric maximum
mantra document set '$SCRATCH/generality.draft.json' /metrics/0/metric/id --string cmax
mantra document insert '$SCRATCH/generality.draft.json' /metrics/- --object
mantra document set '$SCRATCH/generality.draft.json' /metrics/1/primary --boolean true
mantra document choose '$SCRATCH/generality.draft.json' /metrics/1/trajectory continuous_prediction
mantra document set '$SCRATCH/generality.draft.json' /metrics/1/trajectory/window/start --number 0.0
mantra document set '$SCRATCH/generality.draft.json' /metrics/1/trajectory/window/end --number 24.0
mantra document set '$SCRATCH/generality.draft.json' /metrics/1/trajectory/event_side --string after
mantra document set '$SCRATCH/generality.draft.json' /metrics/1/trajectory/end_event_side --string before
mantra document choose '$SCRATCH/generality.draft.json' /metrics/1/metric integral
mantra document set '$SCRATCH/generality.draft.json' /metrics/1/metric/id --string auc_0_24
mantra document insert '$SCRATCH/generality.draft.json' /metrics/- --object
mantra document set '$SCRATCH/generality.draft.json' /metrics/2/primary --boolean true
mantra document choose '$SCRATCH/generality.draft.json' /metrics/2/trajectory continuous_prediction
mantra document set '$SCRATCH/generality.draft.json' /metrics/2/trajectory/window/start --number 0.0
mantra document set '$SCRATCH/generality.draft.json' /metrics/2/trajectory/window/end --number 24.0
mantra document set '$SCRATCH/generality.draft.json' /metrics/2/trajectory/event_side --string after
mantra document set '$SCRATCH/generality.draft.json' /metrics/2/trajectory/end_event_side --string before
mantra document choose '$SCRATCH/generality.draft.json' /metrics/2/metric integral_to_infinity
mantra document set '$SCRATCH/generality.draft.json' /metrics/2/metric/id --string auc_0_inf
mantra document choose '$SCRATCH/generality.draft.json' /target typical
mantra document set '$SCRATCH/generality.draft.json' /interval/confidence_level --number 0.9
mantra document set '$SCRATCH/generality.draft.json' /interval/quantile_type --string type7
mantra document set '$SCRATCH/generality.draft.json' /limits/lower --number 0.8
mantra document set '$SCRATCH/generality.draft.json' /limits/upper --number 1.25
mantra document set '$SCRATCH/generality.draft.json' /limits/boundary --string exclusive
mantra document set '$SCRATCH/generality.draft.json' /combination --string all_primary
mantra document set '$SCRATCH/generality.draft.json' /monte_carlo/resolution --string required
mantra document set '$SCRATCH/generality.draft.json' /monte_carlo/level --number 0.95
mantra document set '$SCRATCH/generality.draft.json' /failures/max_failed_draw_fraction --number 0.0
mantra document set '$SCRATCH/generality.draft.json' /numerics/absolute_tolerance --number 1e-10
mantra document set '$SCRATCH/generality.draft.json' /numerics/relative_tolerance --number 1e-09
mantra document set '$SCRATCH/generality.draft.json' /numerics/maximum_refinements --integer 30
mantra document set '$SCRATCH/generality.draft.json' /seed --integer 237
mantra document set '$SCRATCH/generality.draft.json' /prespecification/declared --boolean true
mantra document set '$SCRATCH/generality.draft.json' /prespecification/statement --string 'the analysis model, effects, metrics, limits and rule were fixed before the simulated study was generated'
mantra document status '$SCRATCH/generality.draft.json'
mantra document export '$SCRATCH/generality.draft.json' --output '$SCRATCH/generality.json'
mantra mie-be validation/mie_bioequivalence/fixtures/analysis.model.json validation/mie_bioequivalence/fixtures/study_n24_rich.events.json '$SCRATCH/generality.json' --fit validation/mie_bioequivalence/fixtures/study_n24_rich.fit.json --scenario validation/mie_bioequivalence/fixtures/scenario.events.json --output '$SCRATCH/mie.json'
```

</details>
<!-- transcripts:end -->

## Reproduce

```sh
cargo build --release -p mantra-cli
R CMD INSTALL bindings/r
uv run python3 validation/scripts/document_authoring.py .
uv run python3 validation/scripts/render_document_authoring.py .
uv run python3 validation/scripts/verify_document_authoring.py .
```
