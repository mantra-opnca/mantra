# CDISC ADPPK import (issue #428)

`mantra bind-data --adppk-request` reads a CSV laid out after the CDISC ADaM Population PK structure
(ADPPK, Implementation Guide v1.0) by a declared request (`docs/adppk-import.md`). This study asks
whether the import gives the events a careful person would write, and whether it refuses what it
cannot read. ADaM conformance is not evaluated, here or by the import.

The tables are synthetic. They follow the guide's variable definitions (§3.2, §3.3) and the coding of
its Appendix A example (a predose sample with `BLQFL = Y`, `MDV = 1` and no value; `AMT` repeated on
observation rows). No row of the guide or of any real dataset is copied.

- **single**: one oral study, three subjects. Predose samples before time zero, `DV` beside `AVAL`,
  nominal times, a creatinine clearance that changes, ng/mL converted to mg/L.
- **pooled**: two studies whose subject numbers collide, a parent in ng/mL and a metabolite in ug/mL,
  a bolus, an infusion, additional doses, two formulations and amounts repeated on observation rows.

`validation/scripts/adppk_binding_evidence.py` runs the release binary, writes `reports/` and fails if
any statement below stops holding. The tables here are rendered from `reports/adppk_binding.json` by
`validation/scripts/render_adppk_binding.py`, the figures by `validation/scripts/plot_adppk_binding.py`.

## The same events by three routes

Each import is compared with a document written by hand from the table
(`fixtures/*.expected-events.json`), and with an ordinary data binding of a table converted by hand
(`fixtures/*.equivalent.csv`, `*.equivalent.binding.json`). The replay binds the import's own
normalized table with its resolved profile.

<!-- agreement:start -->
| cohort | source rows | records | one fingerprint | equals the hand-written document | bytes equal the ordinary binding's | bytes equal the replay's | every row reconciled |
|---|---:|---:|---|---|---|---|---|
| single | 16 | 29 | yes | yes | yes | yes | yes |
| pooled | 25 | 41 | yes | yes | yes | yes | yes |
<!-- agreement:end -->

What each source row became:

<!-- rows:start -->
| cohort | dose | excluded observation | left censored observation | missing observation | observation | right censored observation |
|---|---:|---:|---:|---:|---:|---:|
| single | 3 | 1 | 3 | 1 | 7 | 1 |
| pooled | 5 | 1 | 4 | 1 | 13 | 1 |
<!-- rows:end -->

![Each of the 25 pooled source rows joined to its canonical records: its own record, further doses from ADDL, and covariate or series values](assets/row-reconciliation.png)

## The same numbers from a fit's point of view

`mantra simulate` and `mantra evaluate-point` (`LaplaceContinuous`, its exact gradient and observed
Hessian in natural values, each subject's conditional terms) at a fixed point, each compared with the
import at one thread:

<!-- numbers:start -->
| cohort | document | threads | largest difference, predictions | largest difference, value, gradient and Hessian |
|---|---|---:|---:|---:|
| single | import | 8 | 0 | 0 |
| single | hand-written | 1 | 0 | 0 |
| single | hand-written | 8 | 0 | 0 |
| single | ordinary binding | 1 | 0 | 0 |
| single | ordinary binding | 8 | 0 | 0 |
| pooled | import | 8 | 0 | 0 |
| pooled | hand-written | 1 | 0 | 0 |
| pooled | hand-written | 8 | 0 | 0 |
| pooled | ordinary binding | 1 | 0 | 0 |
| pooled | ordinary binding | 8 | 0 | 0 |
<!-- numbers:end -->

The models are a one-compartment oral model with clearance on creatinine clearance, and a
parent-metabolite model with an intravenous and an extravascular route and weight on clearance. Their
parameter values are arbitrary: this checks the data path, not a fit.

![Pooled concentrations after import, with below-limit, above-limit, excluded and missing records marked](assets/pooled-profiles.png)

## What the plausible mistakes would do

Each wrong reading is made in the imported events. Every one changes the fingerprint and the
objective, so the comparisons above would have caught it:

<!-- controls:start -->
| cohort | wrong reading | records changed | `LaplaceContinuous` | change |
|---|---|---:|---:|---:|
| single | none (the import) | 0 | 4.143076 |  |
| single | below-limit records read as missing | 3 | 2.603101 | -1.539975 |
| single | below-limit records read as zero | 3 | 0.531604 | -3.611472 |
| single | below-limit records read as half the limit | 3 | 0.554843 | -3.588233 |
| pooled | none (the import) | 0 | 15.044450 |  |
| pooled | below-limit records read as missing | 4 | 12.354935 | -2.689515 |
| pooled | below-limit records read as zero | 4 | 8.036828 | -7.007622 |
| pooled | below-limit records read as half the limit | 4 | 8.037047 | -7.007403 |
| pooled | repeated dose amounts given as doses | 20 | 45.231745 | +30.187294 |
<!-- controls:end -->

## The state table

The `adppk_state_table` example lists the importer's decision for every combination of event class,
value, missing flag, quantification flag, limit, exclusion and declared policy. The evidence script
states the rules a second time, as an ordered list of conditions that shares no code with the
importer.

<!-- states:start -->
27,648 combinations of facts and policy, 0 disagreements. 216 dose, 756 excluded observation, 24 left censored observation, 54 missing observation, 108 observation, 26,034 refused, 216 reset, 216 reset then dose, 24 right censored observation.
<!-- states:end -->

![The rule for each combination of value, missing flag and quantification flag, for rows that are not excluded and rows that are](assets/state-resolution.png)

## Refusals

Each case edits one thing in a fixture that otherwise imports. The import must exit nonzero, name the
rule and write no event document. Rows count from zero.

<!-- refusals:start -->
| edited table or request | cohort | cells changed | row refused | rule |
|---|---|---|---:|---|
| a below-limit row marked missing, with no rule for the pair | single | the request only | 0 | `missing_flag_beside_quantification_flag` |
| a below-limit flag with no censoring rule | single | the request only | 0 | `no_censoring_rule` |
| a below-limit flag with no limit | single | `ALLOQ = .` | 0 | `limit_absent` |
| a below-limit flag beside a number | single | `DV = 25`, `AVAL = 25` | 0 | `number_beside_quantification_flag` |
| both quantification flags raised | single | `ALQFL = Y`, `ALQFN = 1` | 0 | `both_quantification_flags` |
| a value under its limit, unflagged | single | `DV = 25`, `AVAL = 25` | 4 | `unflagged_outside_limits` |
| a flag and its numeric partner disagree | single | `BLQFN = 0` | 0 | `paired_flags_disagree` |
| DV and AVAL disagree | single | `AVAL = 1251` | 2 | `value_copy_disagrees` |
| a value beside a raised missing flag | single | `MDV = 1` | 2 | `missing_with_value` |
| no value and no missing flag | single | `MDV = 0` | 5 | `observed_without_value` |
| an excluded dose | single | `EXCLF = 1`, `EXCLFCOM = Vomited` | 1 | `excluded_dose` |
| an exclusion with no reason | single | `EXCLFCOM` blank | 10 | `exclusion_without_reason` |
| an active steady-state flag | single | `SS = 1` | 1 | `structural_column_active` |
| a reset event code the request does not map | single | `EVID = 3` | 1 | `event_code_unmapped` |
| an undeclared -99 | single | `AFRLT = -99` | 2 | `sentinel_undeclared` |
| an unmapped analyte | pooled | `DVID = IMPURITY` | 3 | `analyte_unmapped` |
| an unmapped observation unit | pooled | `AVALU = nmol/L` | 3 | `unit_unmapped` |
| an unmapped route | pooled | `ROUTE = TOPICAL` | 2 | `route_unmapped` |
| an annotated amount no dose row gave | pooled | `AMT = 75` | 3 | `dose_field_on_observation` |
| a subject identifier shared by two studies | pooled | the request only | 13 | `subject_collision` |
| a rate that contradicts the duration | pooled | `RATE = 30` | 8 | `infusion_fields_disagree` |
| a negative rate code | pooled | `RATE = -2` | 8 | `rate_code_unsupported` |
<!-- refusals:end -->

## Not shown here

- Whether a real sponsor's ADPPK dataset imports. Real tables will need choices this study does not
  exercise, and the import refuses what the request does not declare.
- XPT and Define-XML input, which are not read.
