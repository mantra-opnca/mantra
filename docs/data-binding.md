# Executable CSV data bindings

`mantra.data-binding/v1alpha2` is a standalone executable artifact. It maps common
long-form pharmacometric CSV columns to `mantra.events/v1alpha5` without becoming part of
the scientific model package or its semantic hash. `v1alpha1` profiles remain read-only
inputs; they bind identically and cannot declare series or dose-tag columns.

The profile declares column roles, EVID classes, boolean MDV/CENS codes, route and
compartment codes, simultaneous-event priorities, and multiplicative unit conversions.
Every conversion names its source unit, canonical unit, and positive finite factor. Empty
units, unsupported codes, malformed or nonfinite numbers, inconsistent infusion triples,
contradictory observation states, and ambiguous simultaneous actions/observations are fatal.
Unknown profile fields are rejected.

Each observation source row compiles to exactly one observed, censored, missing, or excluded
event. A censored row has a **direction** (issue #82): `left` (`y < lloq`, the default and the only
one before this issue), `right` (`y > uloq`, e.g. an event-free time-to-event record) or `interval`
(`lloq < y < uloq`); exactly the limits the direction names are present, finite, positive, and
ordered for `interval`. Without a `cens_direction` column every censored row is left-censored; with
one (`columns.cens_direction` plus `cens_direction_mapping`, source code -> `left|right|interval`,
and `columns.uloq` for the upper limit) an unmapped code or a missing limit fails the whole binding
rather than defaulting to a left censor. A limit is converted with the concentration (DV) unit, so
for a time-to-event endpoint it is in the same units as the observed event time. Newly written
`censored_observation` records omit `direction` when it is `left`, so earlier documents and their
semantic fingerprints are unchanged. Every dose row compiles to exactly one `dose` event using the common `amount`, `rate`, and
`duration` fields; its `administration` is `iv` or `extravascular`. With AMT plus either RATE or
DUR, the missing quantity is derived; a supplied triple must agree within a scale-aware numerical
tolerance. AMT alone is retained for a model-resolved dose. No source row is skipped. A route of
`infusion` derives `iv` administration for a finite dose; `extravascular_infusion` derives
`extravascular` administration instead, for a finite dose the model must route to a
zero-order-eligible depot rather than a central compartment.

**The signed timeline (issue #303).** TIME may be negative only when the profile declares a
`timeline` (`{"origin": {"name": "first_dose", "description": "..."}}`, what TIME zero is); the
bound document carries it. An EVID class `state_start` marks the row whose TIME is where the
subject's state begins (at most one per subject, before or at every dose and observation row of
the subject); without one the state begins at zero. A negative TIME under no timeline, two
state-start rows, or a dose or observation row before the state start fails the binding by name.

**Scheduled times and anchors (issue #303, Stage 4).** `columns.nominal_time` (a `NOMTIME`
column, otherwise refused as an unsupported semantic column) is read like TIME, in TIME's unit and
conversion, and written as each observation or dose record's `nominal_time`; a blank cell declares
none, and it is never filled from TIME. `anchor_columns` (`[{"column": "BIRTH", "series":
"BIRTH"}]`) each hold one subject's anchor time, read like TIME: the binding declares the marker
series and emits one occurrence per subject that fills the column, so a model reads an age as
`time_since` that marker. A subject whose rows give an anchor column two different values fails the
binding by name; a subject that leaves it blank has no such anchor.

**Additional doses (issue #318).** `columns.addl` and `columns.ii` (an `ADDL` and an `II`
column, bound together or not at all, and otherwise refused as unsupported semantic columns) bind
a dose row with `ADDL = n` and `II = d` as the row's dose plus `n` further identical dose records
at `t + d, ..., t + n d`. Each repeat copies the route, amount, rate and duration, and the explicit
order. A blank ADDL is zero. II is read in TIME's source unit and converted with it. These are
refused by name:

- a non-integer or negative ADDL;
- ADDL without a positive II;
- a negative II;
- ADDL on a row that is not a dose;
- ADDL on a row with a nominal time, since a repeat's nominal time is never synthesized.

A steady-state row's repeats are ordinary doses after it ("Steady-state doses" below). Every record keeps a row of its own, because the engine names a record by its
row: the repeats carry rows numbered after the last data row, in the order the expansion makes
them (data row, then dose index). The report's `dose_expansion` table maps each repeat to its data
row and index. The data row's lineage lists the repeats' canonical indices and an `ADDL n at II d`
derivation. A repeat is bound like any other dose, so a repeat that ties an observation needs an
explicit order or a declared event priority, as a written-out dose would.

**Calendar timestamps (issue #303, Stage 4).** A `calendar` block (`{"format": "%Y-%m-%d %H:%M",
"time_zone": "America/New_York", "ambiguous": "earlier" | "later" | "reject", "origin_column":
"ORIGIN"}`) says TIME, the nominal time and every anchor column hold local readings in `format`
(a `strftime` pattern without an offset). Each reading is made an instant through `time_zone`, from
the tz database bundled with the build (never the machine's): a reading inside a fall-back fold,
which occurs twice, is the first occurrence under `earlier`, the second under `later`, and fails the
binding under `reject`; a reading inside a spring-forward gap, which never occurs, always fails it.
TIME is then the reading's elapsed time from the subject's `origin_column` reading (the same on each
of its rows, else the binding fails by name), as integer nanoseconds converted once to the canonical
time unit, so no large epoch numbers are subtracted in floating point; the profile's TIME conversion
is not applied. Each subject gets a `calendar_origin` record at TIME zero carrying the origin's UTC
instant and the zone, which calendar clocks read, and each row's lineage records how a fold was
resolved. DUR stays a number in TIME's source unit.

`mantra bind-data SOURCE.csv --binding PROFILE.json` writes canonical events to stdout, or
atomically to `--output`. `--report-output` atomically writes a
`mantra.data-binding-report/v1alpha1` report with hashes, state and conversion counts,
zero-based lineage, diagnostics, and a semantic event fingerprint. The fingerprint excludes
source-row layout but includes canonical units, multiplicity, event order, routes, values,
and observation states. A fatal binding emits no partial event document and exits nonzero;
the failure report is still written when requested.

**Observation units per row (issue #428).** `columns.observation_unit` names a unit column and
`observation_units` gives a conversion for each of its codes, all to one canonical unit. A row's DV
and its limits are converted by the row's own code, in place of the profile's concentration
conversion. An unlisted code is fatal, and a blank one is accepted only where the row has no
value and is not censored. The report counts each conversion as `observation_and_lloq[CODE]`.

**A state start by rule (issue #428).** `state_start: {"rule": "earliest_record"}` or `{"rule":
"fixed", "time": -1.0}` places each subject's state start with no marker row, for a source whose
predose samples have negative times. Both fields need `mantra.data-binding/v1alpha2`.

**CDISC ADPPK tables (issue #428).** `mantra bind-data SOURCE.csv --adppk-request REQUEST.json`
expands a declared request into a profile of this kind and binds through it: `docs/adppk-import.md`.

## Declared series and dose-tag columns

A v1alpha2 profile may bind source columns to **declared event series** (`series_columns`) and
**declared categorical dose tags** (`dose_tag_columns`), issue #52. Each binding carries its full
declaration — value type (`marker`, `categorical` levels, or `numeric` unit and bounds) and an
explicit missingness policy — and those declarations are written into the event document header.
A `numeric` unit is a UCUM code the unit engine reads (`mL/min/{1.73_m2}`, not `mL/min/1.73m2`), so
a model's input port can be compared with it whatever either spells it.

- **Series columns are lowered, never read as running values.** For each subject, in time then
  source-row order, a `series_event` is emitted at the first row and at every change of value
  (for a marker series, at every row the declared `occurrence` mapping marks). Rows repeating
  the value in force emit nothing and are counted in the report's `series_lowering` entries.
- **An `OCC` column is bound this way.** `OCC` remains a rejected semantic column unless a series
  binding maps it. Reusing an earlier OCC value is lowered as a change back to that level; whether
  those occasions share a random effect is the model's occasion rule (`pooled_by_key` versus
  `independent`), not a binding decision.
- **Codes are declared.** `level_codes` and `missing_codes` map source codes (including the blank
  cell `""`) to declared levels and declared missing states. An unmapped code, or a blank cell
  without a declared missing code, is fatal. Numeric series require a unit conversion whose
  canonical unit equals the declared unit, and bounds violations are fatal.
- **Dose tags** are read from dose rows only; every dose must resolve every declared tag.
- **Ordering.** A value read from a row is in force for that row's record and every later
  record. The emitted series event takes its row's resolved order (from the order column or the
  dose/observation priority) and sorts immediately before the row's own record, so a predose
  trough explicitly ordered before a dose at the same timestamp stays in the earlier occasion.
  Where that order is absent and the timestamp mixes series events with actions or
  observations, the ambiguity is fatal.

## Declared summary statistics

An event document may declare **summary statistics** (`summary_statistics`, issue #206): the
further numbers an aggregate (MBMA) record reports about the underlying sample it summarizes — its
size `n`, a reported SD or SE, a count below a reporting threshold, that threshold, an IQR bound.
Each declaration carries an id, a `numeric` value type with its canonical unit and optional bounds,
and an explicit missingness policy, exactly as a series or dose-tag declaration does. A marker or
categorical declaration is rejected: a summary statistic enters likelihood expressions as a number.

Every `aggregate_observation` record must resolve every declared statistic, either as a value
inside its declared bounds or as an explicit declared missing state — absence is never read as
missing, and an out-of-bounds value is fatal, never clamped. A model may only ever *name* a
statistic (`{"op": "summary", "id": "n"}`, or a `sample_size_scaled` likelihood's
`"n": {"kind": "event", "statistic": "n"}`); the value is data and lives here, which is what keeps
a dataset-bound quantity out of the model artifact.

CSV binding does not yet emit aggregate records: they are authored in the canonical event
document. A summary-statistic column binding is separately scoped.

## Declared record values

An event document may declare **record values** (`record_values`, issue #329): numbers an
individual observation carries beside its measurement, such as the known standard deviation of an
assay at that record. A declaration has the shape of a summary statistic's (an id, a `numeric`
value type with its unit and optional bounds, an explicit missingness policy) and may name the
`endpoints` it applies to; with none named it applies to every endpoint. An id is one meaning: one
also declared as a series, covariate, summary statistic or measured covariate is refused.

An `observation`, `censored_observation`, `missing_observation` or `excluded_observation` record
carries them as `record_values: {"sd": 0.12}`, each a value inside its bounds or an explicit
declared missing state (`{"missing": "NOT_REPORTED"}`). Every declaration that applies to the
record's endpoint must be resolved on it: absence is never read as missing. A value for another
endpoint, an undeclared value, and record values on a dose, covariate, aggregate (whose further
numbers are its summary statistics) or covariate-measurement record are refused by name. A model
reads them only in a likelihood, through `record_value` and `has_record_value`
([`model-ir.md`](model-ir.md)). Both fields are omitted when empty, so a document without them
keeps its bytes and fingerprint.

CSV binding reads them through `record_value_columns` (issue #416). Each entry has the `column`,
the `declaration` written into the bound document, a multiplicative `unit_conversion` whose
canonical unit is the declared one, and optional `missing_codes`:

```json
"record_value_columns": [{
  "column": "SD",
  "declaration": {"id": "sd", "value": {"type": "numeric", "unit": "mg/L", "lower": 0.0},
                  "missingness": {"policy": "explicit_states", "states": ["not_reported"]},
                  "endpoints": ["CP"]},
  "missing_codes": {"NR": "not_reported"},
  "unit_conversion": {"source_unit": "ug/L", "canonical_unit": "mg/L", "factor": 0.001}
}]
```

The value goes on the row's observed, censored, missing or excluded record, where the declaration
applies to that record's endpoint. Refused by name: a blank cell there unless `""` is a declared
missing code, a number on any other row (a dose row, or a row of an endpoint the declaration does
not cover), a value outside the declared bounds, and a declared endpoint no `endpoint_mappings`
code maps to. A declared missing code on a row that carries no value is read as no value. A
covariate measurement of the same row never takes it. Aggregate records are still not bound, so a
summary-statistic column remains separately scoped (above).

## Order of simultaneous records

A row's `order` cell orders records at one time, lower first; a blank cell takes its kind's
`event_priorities` entry. `dose` orders bolus and extravascular dose rows, `infusion` orders
`infusion` and `extravascular_infusion` rows (issue #406), and `observation` every observation
row. `dose` never stands in for `infusion`: an infusion that starts where an observation is taken
is refused as ambiguous until the profile says which comes first.

The per-kind priorities of `mantra.data-binding/v1alpha1` (`bolus_dose`, `extravascular_dose`,
`infusion_start`, `infusion_stop`) are still read in that schema and are refused by name in
v1alpha2, naming the field that replaces them. They are part of the profile's hash where set.

The executable scope is one structural component with one or more continuous endpoints
(issue #46). A time-invariant covariate is supported (below), and ADDL/II is bound as explicit doses (above) and SS as a steady-state reset (below); nominal time derivations,
offset conversions, and other unsupported semantics are rejected rather than partially
interpreted.

## Declared covariates

A `mantra.events/v1alpha5` document may declare **covariates** (`covariates`, issue #60, Stage 1):
per-subject values that are declared once, never read as "whatever column happens to sit at an
event time" — the deliberate flip side of a series, which is for a value that genuinely changes.
A `covariate` model-grammar leaf may equally resolve against a numeric `series` declaration instead
(issue #60, Stages 2/3 — time-varying covariates), covered in "Declared series and dose-tag
columns" above and `docs/model-ir.md`'s covariate section; this section is the time-invariant case.
Each declaration carries an id, a `numeric` value type with its canonical unit and optional bounds
(or a `categorical` value type with its declared `levels`, issue #187 Stage 3 / issue #219 — read
by a `categorical_select`/`categorical_condition` expression, resolved by substitution rather than
as a runtime leaf), and an explicit missingness policy, exactly as a series or dose-tag declaration
does. A `marker` covariate declaration is rejected: a time-invariant marker is a contradiction —
only a *series* has occurrence semantics meaningful enough to read, via the model grammar's
`has_covariate_occurred` leaf (issue #187 Stage 3's marker item, `docs/model-ir.md`), the "declared
series" analogue of `categorical_select`'s own resolution against either a time-invariant covariate
or a series.

Every subject must resolve every declared covariate to exactly **one** `covariate_value` record —
never zero (absence is never read as missing) and never more than one (that would be a series, not
a covariate). A `Forbidden`-missingness declaration therefore always resolves to a value; a
declaration whose policy admits missing states may still resolve to an explicit declared missing
state instead, but a model cannot yet read such a covariate directly (see below).

A `v1alpha2` binding profile may bind source columns to declared covariates
(`covariate_columns`), mirroring `series_columns`'s shape (declaration, `missing_codes`, a
`unit_conversion` for a numeric declaration or `level_codes` for a categorical one — mutually
exclusive, matching the declared type) but with the opposite lowering policy: rather than emitting
a change event whenever the value differs, binding **collapses a subject's rows to its one
declared value**, and a value that genuinely differs across a subject's rows is a fatal binding
error — bind that column as a series instead if it varies. The same source column can be bound
either way; the binding declares which semantics apply.

In the model grammar, `{"op": "covariate", "id": "..."}` is a data leaf: never a function of the
parameters, and — because a covariate value carries no derivative regardless of whether it's
time-invariant or time-varying — legal everywhere `fixed` is legal (individual-parameter
definitions, `generic_ode` `derivatives`, likelihood expressions), not only inside likelihood
expressions the way `lag`/`summary` are. `compile()` cannot check a `covariate` id against anything
(model and data are separate artifacts, exactly like an `Endpoint` id); a model reading an
undeclared covariate, or one whose declaration admits missing states, is rejected once a population
is bound (`mantra_engine::covariates::validate_plan_against_declarations`), naming which case
applies. A series-backed (time-varying) `covariate` id is additionally restricted to reading from a
structural kernel parameter only — see `docs/model-ir.md`'s covariate section for the full
Stage 2/3 resolution rules. *How* to interpolate between a series' declared occurrences
(`step_forward`/`step_backward`/`smooth`) is declared by the **model**
(`ScientificModel.covariates`), never by this event document: the event side only ever declares
whether a covariate is time-varying at all and what its raw occurrences are.

`{"op": "categorical_select", "covariate": "...", "value": "...", ...}` (issue #187 Stage 3 / issue
#219) is a comparison, not a leaf: inside an individual-parameter expression it is resolved by
substitution at bind time; inside a `generic_ode` component's `derivatives` or a likelihood
expression, where substitution cannot apply, `compile()` instead desugars it into `select`
comparing a genuine numeric `categorical_covariate_equals` leaf against `1.0` (issue #187, Stage
3's remaining item) — legal in every context `select` already is.
Its `covariate`/`id` may resolve either way a plain numeric `covariate` leaf can: against a declared
time-invariant `categorical` covariate (above), or — issue #187 Stage 3's own follow-up — against a
declared **categorical event series**, exactly mirroring "Declared series and dose-tag columns"
above except the declared value type is `categorical` rather than `numeric`. A series-backed
categorical covariate only supports `step_forward`/`step_backward` imputation (declared the same
way as a numeric series-backed covariate's, `ScientificModel.covariates`): `smooth` has no meaning
for a label — there is nothing to interpolate between two declared occurrences — so it is rejected
at binding time by name, not silently treated as a step. Reached through an individual-parameter
`categorical_select`, a series-backed categorical covariate is legal only for a
`one_compartment_linear`/`mammillary_linear` kernel, tighter than a series-backed numeric
covariate's own three-kernel scope: `categorical_select` is eliminated by substitution, never
tape-lowered, and `generic_ode`'s tape is never re-substituted per solver segment the way the
closed-form kernels' own per-segment recompute is. Reached directly through
`categorical_covariate_equals` inside a `generic_ode` derivative, it is legal there too, matching
the numeric case — except inside a likelihood expression, resolved once per record rather than
once per solver segment, where it is rejected by name regardless of how it is reached. Binding-time
validation (`mantra_engine::covariates::validate_plan_categorical_covariates`) checks that its
`covariate`/`id` names a declared `categorical` covariate or series with `Forbidden` missingness, and
that every literal the model compares against is one of that declaration's own `levels`; the model
package itself never sees the declared levels, since model and data stay separate artifacts.

**Endpoints.** In a `mantra.events/v1alpha5` document an observation-class record (`observation`,
`censored_observation`, `missing_observation`, `excluded_observation`) may carry an `endpoint` id.
It is omitted only against a model that declares exactly one endpoint (every earlier document);
against several endpoints an omitted or undeclared id is an error at execution, never a guess, and
an `endpoint` on a dose, reset or series record is rejected when the document is validated. The CSV
binding maps a source `DVID`-style column through `columns.endpoint` and `endpoint_mappings`
(source code -> model endpoint id, mirroring `compartment` / `compartment_mappings`); once the
column is bound, every observation row must carry a mapped code and an empty or unmapped code fails
the whole binding. An unbound `DVID` column is still rejected as an unsupported semantic column.
Same-time observations of different endpoints are legal (observations never mutate state); two
records at one time that carry the same explicit `order` are still a duplicate-order error.
Per-subject values, including covariates, follow the invariants in `AGENTS.md` (issue #60):
time-invariant values declared once, time-varying values via a declared event series whose
interpolation between occurrences (`step_forward`/`step_backward`/`smooth`, all three shipped) the
*model* declares — never an implicit per-row column read, and never a data-declared property (see
`docs/model-ir.md`). The model package's retained inline `data_bindings` field is a
deprecated wire-compatibility placeholder; nonempty values are non-executable and direct the
caller to this standalone artifact.

A `reset` state action (issue #105; `docs/model-ir.md`) can be authored directly in a
`mantra.events/v1alpha5` document. CSV binding does not lower a `RESET` column, which stays an
unsupported semantic column and is rejected rather than interpreted.

### Resets (issue #495)

A reset row of another tool's dataset is bound under a declared code, as the decision record
`docs/reset-steady-state-conventions.md` rules (decisions 1 to 4):

```json
"event_codes": {"0": "observation", "1": "dose", "3": "reset", "4": "reset_then_dose"},
"resets": {"to": "zero"}
```

- `reset` (NONMEM's `EVID = 3`) binds to one canonical `reset` of every compartment. The row
  carries no `DV`, no censoring or exclusion and no `AMT`, `RATE` or `DUR`.
- `reset_then_dose` (`EVID = 4`) binds to two records of the one row: the reset at the row's
  order and the row's dose, read as a dose row's, at the next order. The order is the row's order
  cell or `event_priorities.reset`; with neither the row is refused, because reset-then-dose and
  dose-then-reset are different states. Both records are in the row's lineage.
- `resets.to` says what the source's reset meant and is required with either class: `zero` (every
  amount to zero, NONMEM) or `declared_initial` (every compartment to its declared initial amount,
  rxode2 and MANTRA's own reset). The bound document carries it as `resets`. The two agree where the
  model declares no initial state; where it declares one, a document bound with `zero` is refused
  when it meets the model, because the model has no such reset.
- What is still running is refused by name with its rows, never guessed: a reset while an infusion
  is in force (or after one whose rate and duration the model gives), before the last repeat of an
  earlier `ADDL`, or inside a lag the model gives a dose. A literal model lag is checked against the
  rows when the events meet the model; a lag that is a parameter refuses every reset that follows
  a dose.
- Time does not go back. A row after a reset whose time is earlier than the reset's is refused, and
  the refusal names the two ways out: a time column that increases, or a separate subject
  identifier per period where the periods share no random effect.

A profile that declares no reset class is read, hashed and bound as before, and
`mantra.data-binding/v1alpha1` refuses the classes by name.

### Steady-state doses (issue #495)

`columns.ss` (an `SS` column, otherwise refused as an unsupported semantic column) is read by declared
codes, with the interval in `columns.ii`:

```json
"steady_state": {
  "codes": {"0": "none", "1": "replace", "2": "add", "3": "replace_from_current"},
  "history": "held_at_record"
}
```

- A marked row binds to two records of the one row: a `reset` carrying the row's regimen as
  `steady_state`, then the row's own dose. The dose keeps its order, from the row's order cell or
  `event_priorities`, and the reset takes the one before it, or `event_priorities.reset` where the row
  has no order cell. A row with no order for its dose is refused.
  `docs/model-ir.md` says what the state is.
- `replace` sets every compartment and cancels what earlier doses left running or on its way, the
  repeats of an earlier `ADDL` included; the report notes each repeat it left out. `add` adds the
  steady state to the state in force and is defined for a linear system alone.
  `replace_from_current` is `replace`: NONMEM's `SS = 3` differs only in where its solver starts, and
  the report says so.
- A constant infusion (`AMT` blank or zero, `RATE` positive, `II` blank or zero) binds to the reset
  alone, because it ends at the row's time.
- `ADDL` on a marked row gives ordinary doses after it. On a `reset_then_dose` row the plain reset
  comes first, so the row gives three records.
- `history` declares that every value the implied doses would read (a covariate, a clock, an
  occasion effect) held at its value on the row. Without it, a model that reads one that varies refuses
  the events when they meet it.
- A code that is not mapped is refused, and so is a steady state on a row that is not a dose.

### Dosing codes and convention sets (issue #495)

Three more declarations read another tool's codes. Each is absent by default, and a profile without
them is read, hashed and bound as before.

- `rate_codes` maps a code of the `RATE` column to `model_rate` (NONMEM's `-1`) or `model_duration`
  (`-2`): the model gives that quantity of the row's infusion. The bound document lists such rows as
  `model_infusions`, and a model that does not give the quantity refuses them, because it would read
  the dose as a bolus.
- `missing_tokens` lists cell texts that mean blank, such as `.`. The report counts the cells read so.
- An event class `other` (`EVID = 2`) reads the row's covariates and series and makes no event of it. A
  row of that class with an amount, rate, duration or value is refused.

`conventions` names a published, versioned set that stands for such declarations. There is one,
`nonmem-codes/v1`: event codes 0 to 4, resets to zero, `.` as missing, and `RATE` of `-1` and `-2`. The
binder writes the set out as the declarations it stands for and reads only those; the report's
`conventions` shows them. A code the profile gives another meaning than the set is refused. A set
is never a default, and `SS` is in none, because what the history held is the analyst's to state.

A refusal that recognizes one of these codes, or a `-99`, prints the declaration that would accept it.
It never applies it.

### FREM covariates (issue #212)

A covariate a model's `frem` section names is scored, not read: the joint block gives it a
density, so its declaration may admit explicit missing states (a missing value is marginalized
out exactly) where a covariate an expression reads may not (issue #187). It must be a
time-invariant `covariates` declaration with one `covariate_value` record per subject:

- **Continuous.** Numeric. A log-transformed one must declare a positive lower bound. A value
  recorded in another unit of the same dimension is converted, and its density is per recorded unit.
- **Categorical (issue #302).** Categorical, with exactly the levels the model names, whether it is
  modelled under the general location model or, if ordinal, the threshold model. A missing category
  is the exact mixture over the levels the subject's other categories allow.

`docs/frem.md` has both.

## Covariates measured with error (issue #212, Stage 2)

A covariate whose value changes over time and is *measured with error*, such as a neonate's
weight, is neither a series nor a covariate value. A series is a known value change the model
reads as data. A covariate value is declared once. A measured covariate is an observation of a
process the model describes by a trajectory. The document declares it under `measured_covariates`
(numeric only, with a unit, bounds and a missingness policy, like the other declarations). Each
measurement is a `covariate_measurement` record:

```json
{"subject": "s1", "time": 7.0, "order": null, "source_row": 12,
 "kind": "covariate_measurement", "covariate": "WT", "value": 3.2}
{"subject": "s1", "time": 14.0, "order": null, "source_row": 13,
 "kind": "covariate_measurement", "covariate": "WT", "missing": "not_weighed"}
```

The rules:

- **Every record is an observation.** Equal values, at one time or at several, are separate
  records with their own source rows. Nothing is inferred from a change or from time, and a
  measurement at the time of a state action needs an explicit `order` like any other observation.
- **A missing scheduled measurement is a declared state, never a blank.** It is kept as a named
  missing record and adds no density.
- **The record names no endpoint.** The model's FREM `trajectories` map the covariate to the
  endpoint that observes its trajectory. Compiling the document lowers each record to an
  `observation`, or a `missing_observation`, of the endpoint named by the covariate's id, and the
  source row keeps its provenance. A response record that names a measured covariate as its
  endpoint is refused.
- **One id has one meaning.** A measured covariate's id cannot also be a series, a covariate or a
  summary statistic, and a model that reads it through a `covariate` leaf is refused.

CSV binding uses `measurement_columns`. Each entry has the column, the declaration, a
multiplicative `unit_conversion`, optional `missing_codes`, and an optional `scheduled` mapping
`{column, mapping}` that marks which rows carry a measurement. Every row that carries one emits
one record, with no change detection. Which rows carry one:

- **Without a schedule:** a non-blank cell is a measurement and a blank is the absence of one.
  Declaring the blank (`""`) a missing state is then refused.
- **With a schedule:** each scheduled row's cell must be a number or a declared missing code (a
  blank only if `""` is declared), and a value on an unscheduled row is an error.

A measurement takes its row's order and sorts before the row's own records, so a value read on a
dosing row was taken before the dose.

## Units are executable (issue #71)

`source_unit` and `canonical_unit` are UCUM codes. Each conversion must be commensurable and its
`factor` must equal the ratio the two units imply (`h` to `min` is `60`, not `1`); a contradicting
factor is rejected. The canonical rate unit must equal amount/time in dimension **and** scale, and
the canonical concentration must be amount per volume. See `docs/model-ir.md#units-issue-71` for
the model side and the model/data boundary check.

### Molar masses and potency equivalents (issue #240)

A unit code cannot carry a molar mass, so `mg` to `nmol` is refused unless the profile names a
`mantra.unit-definitions/v1alpha1` document (`docs/unit-definitions.md`) by digest:

```json
"unit_definitions": {"digest": "<sha256 of the document>"},
"units": {
  "amount": {"source_unit": "mg{morphine}", "canonical_unit": "nmol{morphine}", "factor": 3504.591},
  ...
}
```

and the document is supplied beside it: `mantra bind-data data.csv --binding molar.binding.json
--unit-definitions opioids.unit-definitions.json`. An annotation that names a declared substance is
part of the unit, on the mass or amount it follows (`umol{creatinine}/L`, never `umol/L{creatinine}`).
The factor is still the author's and is still checked: it must equal the conversion the declared
molar mass (and, between a substance and its reference, the declared potency equivalence) implies,
within `1e-9`, so a rounded clinical constant such as `88.4` for creatinine is refused in favour of
`1e4 / 113.12`. A conversion never adds or removes a substance (`mg` to `nmol{morphine}` is refused).

A profile that names definitions without them being supplied, definitions supplied to a profile that
names none, and a document whose digest differs are each refused by name. The bound events carry the
document (`unit_definitions`), so a model reading them later reads their units under the same
definitions, and the binding report records its digest and, for each conversion that crossed a molar
mass or an equivalence, the constants it used (`conversions[].declared`).
