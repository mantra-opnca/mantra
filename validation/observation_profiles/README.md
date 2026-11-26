# Observation–prediction profiles (issue #327)

`mantra plot observations --curve-source trace` draws a declared set of subjects' observations, by
record state, with residual-free prediction curves read from verified output traces
(`docs/plotting.md`, "Observation–prediction profiles"; `docs/output-traces.md`): the **individual
curve** from a `conditional_modes` trace (the fitted package at the fit's modes) and the **typical
curve** from a `typical_for_subject` trace (every random effect zero, the subject's own covariates and
events). The curves are sampled model evaluations at declared probe times, joined only within segments
that end at every dose, infusion change, reset, series event and occasion change and at every probe that
did not evaluate. This page holds that to what the documents say.

`validation/scripts/observation_profiles_evidence.py` writes the fixtures under `fixtures/` (the basic
population cut to four sampling times that miss the absorption peak, with one subject's records turned
into a missing, a censored and an excluded one; a one-subject design with an IV bolus, an IV infusion, a
reset, two simultaneous boluses in a declared order and an oral dose; and the output-trace requests,
each a `union` of a `grid`, the `before` and `after` sides of every boundary record and the
observation-class records). It fits the sparse design once with both requests
(`mantra fit --output-trace-request` twice, `LaplaceContinuous`), evaluates the same requests at the
finished fit with `mantra outputs --fit` at 1 and at 4 threads, traces the event design, the
parent–metabolite model, an occasion-level model, a step series covariate and a subject whose
evaluation failed, and draws each profile. Figures are built from the files the fit's bundle holds (a
bundle's id is new every run and a figure names it); the figure built from the bundle itself, and the
one a project plotset records over the fit's run, are compared to them layer by layer and table by
table. `validation/scripts/verify_observation_profiles.py` asserts every statement below from the
report and from the committed figures' own tables; `render_observation_profiles.py` renders the tables.
It takes a few seconds and runs in `just validation` (`just observation-profiles-evidence` alone).

<!-- summary:start -->
|  |  |
|---|---|
| Trace at the fitted records against IPRED and PRED | 68 records, largest relative gap 3.7e-15 (bound 1.0e-09) |
| Sampled peak between two observation times | yes (2 subjects) |
| Bolus, infusion, reset and simultaneous-dose sides as stated | yes |
| Line groups spanning a boundary (events, occasion, series) | 0 |
| Groups holding one subject and one endpoint (multi-endpoint) | yes |
| Failed subject's probes kept, none drawn | 303 kept, 0 with a value |
| `outputs --fit` rows equal the fit's own trace | yes |
| `outputs --fit` rows at 1 and 4 threads | identical |
| Figure from the bundle against the figure from its files | same layers and tables |
| Project plotset's recorded figure against the command's | same layers and tables |
| Default `--curve-source record` figure against the committed one | byte-identical |
| Mismatches refused by name | 10 |
| MANTRA revision | a working tree based at `df82214e07` with uncommitted changes to the code |
<!-- summary:end -->

## A sparse design and its sampled peak

Each subject was sampled at 0.25, 8, 12 and 24 h, so no observation falls near the absorption peak.
At every fitted record the trace's value is the diagnostics report's own (IPRED for the individual
curve, PRED for the typical one), to rounding: the trace and the report evaluate the same kernel at
the same point, and the trace's records are the probes its request anchored on them.

<!-- agreement:start -->
| Curve | Diagnostics value | Records | Largest relative gap |
|---|---|---:|---:|
| individual (`conditional_modes`) | IPRED | 34 | 3.7e-15 |
| typical (`typical_for_subject`) | PRED | 34 | 3.6e-15 |
<!-- agreement:end -->

The dense grid (0.2 h) reveals the peak between the first two observations. The marked point is the
largest probe value of its curve, a **sampled-grid maximum**: the true maximum may lie between probes,
and it is not Cmax.

<!-- peaks:start -->
| Subject | Observations either side (h) | Sampled-grid maximum at (h) | Its value | Largest IPRED at a record |
|---|---|---:|---:|---:|
| `simple-01` | 0.25 and 8 | 2.2 | 2.856 | 1.197 |
| `simple-02` | 0.25 and 8 | 2.6 | 2.978 | 2.726 |
<!-- peaks:end -->

![Two subjects' profiles: observations by state, the individual and typical curves, IPRED and PRED at the fitted records, and each curve's sampled-grid maximum](assets/sparse_oral.png)

## Doses, an infusion, a reset and simultaneous doses

The typical trace's two sides of each boundary record (`record_side` `before` and `after`):

<!-- sides:start -->
| Source row | Record | Time (h) | Before | After | Jump | Expected jump |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `dose` | 0 | 0 | 5 | 5 | 5 |
| 3 | `dose` | 4 | 2.247 | 2.247 | 0 | 0 |
| 6 | `reset` | 10 | 2.528 | 0 | -2.528 | — |
| 8 | `dose` | 12 | 0 | 2.5 | 2.5 | 2.5 |
| 9 | `dose` | 12 | 2.5 | 5 | 2.5 | 2.5 |
| 11 | `dose` | 16 | 2.247 | 2.247 | 0 | 0 |

The expected jump of an IV bolus is its amount over V = 20 L; an infusion start, an oral dose and a reset's input are continuous in the concentration, and a reset ends at zero. Segments drawn: 7 (individual), 7 (typical); line groups holding probes on both sides of a boundary: 0 and 0.
<!-- sides:end -->

![The event design: the curves broken at each bolus and at the reset, continuous through the infusion and the oral dose](assets/events.png)

## Endpoints, occasions and a series covariate

<!-- structure:start -->
| Fixture | What the figure shows | No line across a boundary |
|---|---|---|
| Two endpoints, two subjects | panels by subject, endpoint (free y); x in h, y in mg | yes |
| Occasions (`conditional_modes` of an occasion-level evaluation) | 3 occasions, changes at 24, 48 h; 4 segments | yes |
| A step series covariate (`WT`) | CL_i 3.184 before and 3.439 after 6.1 h | yes |
<!-- structure:end -->

![Two subjects and two endpoints, a panel each](assets/multi_endpoint.png)

![The metabolite against the parent's typical curve, a path in time order](assets/multi_endpoint_path.png)

![An occasion-level model's individual curve, broken at each occasion](assets/occasion.png)

![A step series covariate: the curve broken where the weight changes](assets/covariate.png)

## A subject that failed

A subject whose evaluation failed has no mode, so the `conditional_modes` trace fails it: its probes
stay in the trace and in the figure's table with status `failed` and no value, and no line is drawn
through them.

<!-- failure:start -->
|  |  |
|---|---|
| Subjects failed in the evaluation | `subject-13` |
| Trace: failed subjects, failed rows, requested rows | 1, 101, 1505 |
| Failed subject's probes in the figure's table (three endpoints) | 303 of 303 |
| Of those, drawn with a value | 0 |
| Its panels naming the failure | 3: no individual curve for subject-13: it failed in the trace |

The figure's notes:

- individual curve: 303 of 654 probes have no value (303 failed) and break the line: validation error: the supplied evaluation has no converged record for subject subject-13
- individual curve: subject `subject-13` failed in the conditional_modes trace: validation error: the supplied evaluation has no converged record for subject subject-13
<!-- failure:end -->

![A good subject beside the failed one, whose panels hold its observations and no curve](assets/failure.png)

## Refused by name

<!-- refusals:start -->
| Request | Message |
|---|---|
| Diagnostics of another model | the diagnostics report is of model e9f7b43d136dcae754d412f769e843b426fc3649c17fa97288bbd80091cd2dec and the traces of model cf53c3d1587057d57651e752733f8d528290622cca4400dbe04e0700715c3187: a fit's diagnostics and its traces are of its fitted model |
| Traces of other events | the conditional_modes trace was evaluated on events 93e61a135213844366d23b6f7d09492b9a2890763427b7bca23f7ca24aa20bff, not the given events (bfadb9387ea31f1d28a81450c576ef534b6848a4d2f9666f15e7b5fcb6966d94) |
| A subject not in the events | subject `simple-99` has no record in the events |
| An endpoint no trace predicts | the conditional_modes trace predicts no endpoint `PD` (it predicts DV) |
| Both curves requested, one trace given | the individual curve was requested and no conditional_modes trace was given: a missing curve is never replaced by the other |
| A trace option on the record source | --trace is read with `--curve-source trace`; the record source draws the diagnostics report's predictions at its records |
| A typical trace of another fit | the conditional_modes trace is of model cf53c3d1587057d57651e752733f8d528290622cca4400dbe04e0700715c3187 and the typical_for_subject trace of model 9d7c4abb03a4089ba0c5ecde5ed53456b975cb03f9d7c04b23be2c8124118482 |
| A curve not monotone in its x quantity | `parent` is not monotone along the typical curve of subject `subject-01`, endpoint `DV_Metabolite`: a prediction curve against it would not be single-valued; draw it as a path in time order or as points |
| Subjects and endpoints both overlaid | the subjects and the endpoints cannot both be overlaid: the colours show one of them; draw the other in panels |
| A time-varying series as an annotation | `WT` is a time-varying series: it is read through its declared mapping as an evaluated trace quantity (an individual parameter or expression), never annotated as one value |
| The figure built in a project plotset | valid: yes, outcome `written` |
<!-- refusals:end -->

The default `--curve-source record` is unchanged: the committed figure of `validation/plotting`
(`observations.figure.json`) is drawn again byte for byte. The unit and integration tests are
`crates/mantra-plot/src/profiles.rs`, `crates/mantra-engine/src/output_trace/request.rs` (the grid),
`crates/mantra-engine/src/occasions.rs` (a probe before the first dose joins the first occasion),
`crates/mantra-cli/tests/observation_profiles_cli.rs` and `crates/mantra-tui/tests/observation_profiles.rs`
(the workspace's `curves trace` draws the command's layers and tables).

<!-- evidence-tier: full -->
