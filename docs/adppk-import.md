# Importing a CDISC ADPPK table

`mantra bind-data SOURCE.csv --adppk-request REQUEST.json` reads one CSV laid out after the CDISC
ADaM Population PK structure (ADPPK, Implementation Guide v1.0, final, 2023-10-06) into the canonical
events (issue #428). The request (`mantra.adppk-import/v1alpha1`) declares every reading that is made
of the table. It expands once into an ordinary data-binding profile and a normalized copy of the
table, and the ordinary binding (`docs/data-binding.md`) does the rest. There is no second binder, and
no variable is read because of its name.

**What is claimed.** The import report states three things apart: whether the source and request are
within the supported profile, whether the resolved rows bound, and `adam_conformance:
not_evaluated`. An import is not a conformance check and says nothing about whether the table follows
the standard. `profile_revision` numbers MANTRA's own reading of the guide; `source_standard` names the
CDISC document. They change separately.

## A runnable example

Two studies with colliding subject numbers, a parent and a metabolite in different units, a bolus, an
infusion, additional doses, below- and above-limit records and an excluded one:

```sh
cd validation/adppk_binding/fixtures
mantra bind-data pooled.adppk.csv --adppk-request pooled.request.json \
  --output /tmp/events.json --report-output /tmp/binding-report.json \
  --provenance-output /tmp/import-report.json \
  --resolved-binding-output /tmp/resolved.binding.json --normalized-output /tmp/normalized.csv
mantra simulate pooled.model.json /tmp/events.json
```

The same import from R, from the same folder:

```r
events <- mantra::mantra_bind_data("pooled.adppk.csv",
  adppk_request = "pooled.request.json",
  report_output = "binding-report.json",
  provenance_output = "import-report.json")
```

| option | writes |
| --- | --- |
| `--output` | the canonical events |
| `--report-output` | the ordinary binding report, over the normalized table |
| `--provenance-output` | the import report (`mantra.adppk-import-report/v1alpha1`) |
| `--resolved-binding-output` | the expanded data-binding profile |
| `--normalized-output` | the normalized table: row `n` is source row `n`, columns named `MANTRA_*` |

The last two bind again with `mantra bind-data normalized.csv --binding resolved.binding.json` to the
same bytes, and are what `mantra project add-data` records. A refused import exits nonzero and writes
only the two reports. It collects every refusal of the row pass rather than the first alone, each with
its zero-based data row, the columns and cells read, the rule and the guide section.

## How a row's state is decided

A row's facts are its event class, its value (missing, a number, a number outside its own limits, a
declared placeholder), the missing flag, the quantification flags, the limit on the flagged side and
the exclusion flag with its reason. Every combination has one rule. The rules that give a record:

| row | record | declared by |
| --- | --- | --- |
| dose, missing flag raised or not | dose | `events.codes` |
| reset (`EVID = 3`), missing flag raised or not | a reset of every compartment | `events.codes`, `resets.to` |
| reset then dose (`EVID = 4`) | a reset, then the row's dose: two records | `events.codes`, `resets.to` |
| a number, no flag | observed | |
| no value, missing flag raised, no other flag | missing | `observations.missing_flag` |
| below-limit flag, valid lower limit | left-censored at the limit | `below_limit.on_flag: censor` |
| the same with the missing flag also raised | left-censored at the limit | `on_flag.missing_flag: accept` |
| above-limit flag, valid upper limit | right-censored at the limit | `above_limit.on_flag` |
| exclusion flag with a reason | excluded, value kept | `observations.exclusion` |
| excluded and also flagged | excluded | `exclusion.quantification_overlap: exclude` |

Everything else is refused. In particular:

- **A below-limit record is never a missing one.** The guide's Appendix A codes a predose sample with
  `BLQFL = Y`, `MDV = 1` and no `DV`. Without `missing_flag: accept` that pair is refused, by name; with
  it the record is censored and the lowered flag is counted.
- **A below-limit value is never replaced.** A number beside a raised flag is refused unless it is a
  declared placeholder (a token, or the limit itself), which is dropped and never scored.
- **A repeated amount is not a dose.** The guide's variable table populates `AMT` on dosing records,
  while its example repeats it on every record. `dosing.on_observation_rows: annotation` drops the
  repeats and counts them, and still refuses an amount that no dose row of the subject gives.
- **An excluded dose is refused.** Dropping it would change the exposure, and no disposition is defined.
  The same holds for a reset row, which also carries no value, no flag and no dose field
  (`dose_field_on_reset`: a reset that doses is `EVID = 4`).
- **A reset says what it meant** (issue #495, `docs/reset-steady-state-conventions.md`). A request
  that maps a code to `reset` or `reset_then_dose` declares `resets.to`: `zero` for NONMEM's reset,
  `declared_initial` for one that restores the model's initial amounts. The resolved profile and
  the bound document carry it, and the generic binding's refusals apply unchanged
  (`docs/data-binding.md`, "Resets"). In `event_order.sequence` both classes are the kind `reset`;
  a reset-then-dose row's dose takes the order right after its reset.
- **A steady-state dose is declared** (issue #495). `dosing.steady_state` names the code column, the
  interval column and what each code means, and is bound as the generic binding binds one
  (`docs/data-binding.md`, "Steady-state doses"). The row stays one dose row in the report, with two
  records. With `dosing.additional` as well, both name the same interval column.

`validation/adppk_binding/README.md` shows the table as a figure and holds all of it, under every
policy, to an independent statement of the rules.

## Supported, conditional and refused, by guide section

"Conditional" means read only as the request declares it.

| guide | variable or case | status | reading |
| --- | --- | --- | --- |
| §3.2 | `STUDYID`, `USUBJID` | conditional | `identity.key`: the subject alone, or study and subject joined by a separator. A collision or two spellings that differ in spaces are refused |
| §3.2 | `USUBJIDN` | conditional | held one to one with `USUBJID` as text, never read as a float |
| §3.2 | `RECSEQ` | conditional | provenance; orders ties only under `ties: record_sequence` |
| §3.2 | `AFRLT` | supported | event time from first exposure |
| §3.2 | `NFRLT` | conditional | nominal time, on all rows or observation rows |
| §3.2 | `APRLT`, `NPRLT` as event time | refused | a time since the previous dose is not cumulative; may be retained |
| §3.2 | `ADTM` as complete text | conditional | through the ordinary calendar binding (format, zone, fold rule, origin column) |
| §3.2, §5 | partial dates and times | refused | never completed; a retained date column may keep one as text |
| §3.2 | collection intervals (`AENDTM` after `ADTM`) | refused | an interval collection has no reading |
| §3.2 | `EVID` 0 and 1 | conditional | `events.codes` |
| §3.2 | `EVID` 3 and 4 | conditional | `events.codes` with `resets.to` (issue #495); refused inside an infusion, an unfinished `ADDL` or a model lag, and where time goes back |
| §3.2 | `EVID` 2 | refused | other events have no reading in this revision |
| §3.2 | `SS` with `II` | conditional | `dosing.steady_state`: declared codes, bound as a steady-state reset and then the row's dose (issue #495). Without it, every cell must hold a declared inactive code |
| §3.2 | `RESET` | conditional | accepted only where every cell holds a declared inactive code |
| §3.2 | `MDV`, `DV`, `AVAL` | supported | `DV` and `AVAL` together need a declared copy and tolerance |
| §3.2 | `BLQFL`, `BLQFN`, `ALLOQ` | conditional | the state table; paired flags must agree on every row |
| §3.2 | `ALQFL`, `ALQFN`, `AULOQ` | conditional | the same on the upper side |
| §3.2, §3.4 | `EXCLF`, `EXCLFCOM` | conditional | observations with a reason; an excluded dose is refused |
| §3.2 | `DVID`, `PARAMCD` | conditional | mapped to endpoints; several analytes with no mapping are refused |
| §3.2 | `AMT` | supported | on dose rows; `annotation` or `refuse` on observation rows |
| §3.2 | `DOSEA`, `DOSEP`, `DOSETDD` as the amount | refused | nominal or derived doses are not the amount received; may be retained |
| §3.2 | `RATE`, `DOSEDUR` | conditional | one is read, the other may be its check; a negative rate code is refused |
| §3.2 | `ADDL`, `II` | supported | explicit further doses, each traced to its row |
| §3.2 | `ROUTE`, `ROUTEN`, `CMT` | conditional | one code column mapped to routes, or one route for every dose |
| §3.2 | `FORM` and other dose attributes | conditional | declared dose tags |
| §3.2 | `AVALU`, `RLTU` | conditional | a conversion per code, or a unit stated by a named metadata document. An unmapped or undeclared unit is refused |
| §3.3 | baseline covariates | conditional | one declared value per subject; character and numeric partners held one to one |
| §3.3 | time-varying covariates, `OCC` | conditional | declared series |
| §4 | missing values, `-99` | conditional | only the declared `missing_tokens`; an undeclared `-99` in a time or numeric covariate is refused |
| §5 | imputation flags | conditional | listed row by row in the report; no value is imputed here |

What a reset or steady-state record has to declare, and why, is `docs/reset-steady-state-conventions.md`.

Not in scope: XPT files, Define-XML, building ADPPK from SDTM or ADSL, and writing ADPPK.

## Columns the request does not mention

A column of a name that decides what a record is (`EVID`, `MDV`, `DV`, `AVAL`, `BLQFL`, `AMT`, `RATE`,
`SS` and the like) must be given a role, and is refused otherwise. One that may bear on it (`DVID`,
`ALLOQ`, `ROUTE`, `FORM`, date columns) must have a role or be listed under `retained_columns`. Any
other column is reported as `unbound`. The report lists every column's disposition.

## The import report

- `assessment`: the three separate statements above.
- `digests`: source, request, resolved profile, normalization plan, normalized table, binding report,
  events and semantic fingerprint, so each artifact names the ones it came from.
- `rows`: each source row's subject, rule, state, source cells, normalizations and canonical records.
- `records`: each canonical record's source row and origin (its own row, an additional dose, a declared
  value such as a covariate).
- `reconciliation`: the counts, and `complete`: every source row gave exactly one record of its own, in
  the state its rule named.
- `observations`: departures from the guide that do not change a record, counted and never fatal (a dose
  row without `MDV = 1`, a repeated `AMT`, a subject with no dose).

## Order at one time

The guide orders records at one time by convention, and the importer assumes none. With `event_order:
{"from": "sequence"}` the request states it (`["observation", "dose", "infusion"]`), and analytes at one
time follow `analytes.sequence`. Records it does not separate are refused, or kept in `RECSEQ` order
under `ties: record_sequence`.
