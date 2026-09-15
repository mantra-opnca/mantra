# Inter-occasion variability (issue #52)

IOV in MANTRA is being landed as a **research capability**, in stages. Occasions come from
**event-triggered rules**, never from a running dataset occasion column. A rule's trigger can be a
dose (every dose, every *n*th dose, a route change, a declared dose-tag change) or a **declared event
series** (each occurrence, or each value change) — the same typed series substrate that will carry
time-varying covariates (issue #60). Each occasion-level block also declares whether occasions draw
independently or pool by key, and what happens to records before the first boundary. Grammar
reference: [`docs/model-ir.md`](../../docs/model-ir.md); series and dose-tag binding:
[`docs/data-binding.md`](../../docs/data-binding.md).

| Stage | Scope | Status |
|---|---|---|
| 1 | Typed substrate: events v1alpha5 (declared series, dose tags), data-binding v1alpha2 (OCC/series/tag columns lowered to events), model v1alpha5 occasion-level blocks, occasion schedule and `mantra inspect-occasions` | **This layer's current evidence** |
| 2 | Research: inner-problem dimensionality and identifiability (latent-treatment strategies, recovery, ω/π confounding, π → 0 boundary) → decision gate 1 | Pending |
| 3 | Research: shrinkage and EBE diagnostics under IOV (pooled vs per-index vs posterior-variance vs stratified vs geometry-first) → decision gate 2 | Pending |
| 4 | Production completion across kernels, information, fitting, simulation, diagnostics | Pending |

Occasion-level packages already load, validate, and hash, but compiling one for execution returns an
explicit unsupported error until Stage 2 lands.

---

## 1. Occasion schedules (Stage 1)

`mantra inspect-occasions MODEL EVENTS` resolves a model's occasion rule over the compiled records of
every subject and reports occasions, occasion groups (one effect vector per group), the group of every
record, and a **structural informativeness** class for each group, derived from the timeline alone:

- **directly observed** — the group contains an observed or censored record;
- **carry-over only** — it contains none, but later included observations exist, so its effects can
  reach the likelihood only through carried-over state or doses;
- **structurally non-informative** — no included observation is ordered at or after its first
  record, so its effects cannot reach any likelihood term. That is the exact precondition for
  marginalizing those effects instead of estimating them — one of the Stage 2 questions.

Missing and excluded observations are never counted as included. Series events never need an
occasion of their own. A trigger record, and every record ordered after it, belongs to the new
occasion: a predose trough explicitly ordered before a same-time dose stays in the earlier occasion.

### Gallery: two simple designs and one complex design

![Occasion timeline gallery](assets/occasion-timeline-gallery.png)

| Case | Design | Rule | Occasions | Groups | Directly observed | Carry-over only | Non-informative |
|---|---|---|---:|---:|---:|---:|---:|
| `washout/every_dose` | simple: 2 IV doses a week apart, rich sampling | every dose, independent, `reject` | 2 | 2 | 2 | 0 | 0 |
| `crossover/period_change_independent` | simple: period series A, B, A | series change, independent | 3 | 3 | 3 | 0 | 0 |
| `crossover/period_change_pooled` | simple: period series A, B, A | series change, pooled by period | 3 | **2** | 2 | 0 | 0 |
| `sparse/every_dose_own_baseline` | complex: baseline sample, 10 doses q12h, sparse samples | every dose, independent, `own_occasion` | 10 | 10 | 4 | 3 | 3 |
| `sparse/every_2nd_dose_join_first` | complex | every 2nd dose, independent, `join_first` | 5 | 5 | 2 | 1 | 2 |
| `sparse/formulation_pooled` | complex: tablet → solution → unrecorded → tablet | formulation change, pooled, `missing_value: as_level` | 5 | 4 | 3 | 0 | 1 |
| `sparse/administration_pooled` | complex: extravascular → IV → extravascular | route change, pooled by route, `join_first` | 3 | 2 | 2 | 0 | 0 |
| `sparse/every_dose_reject_baseline` | complex | every dose, `reject` | — | — | explicit rejection (baseline sample precedes the first dose) | | |

The complex design makes the Stage 2 identifiability question concrete. Re-rolling at every dose of a
sparsely sampled regimen yields 10 groups, and **6 of them have no sample of their own**: 3 can reach
the likelihood only through carry-over, and 3 cannot reach it at all. Coarsening the rule (every 2nd
dose) or pooling by a scientific key (formulation, route) changes the number of groups a subject
draws, and how many of them the data can inform, without touching the data.

### Independent oracle and mutation sensitivity

`validation/scripts/verify_iov_occasion_oracle.py` reimplements the documented semantics from the
compiled records alone and compares record-to-group assignment, group labels and occasion lists,
informativeness, and explicit rejections. It covers the 8 named cases above plus a seeded randomized
sweep of 60 subjects (3–15 records each, with timestamp ties, IV/extravascular doses, tablet/solution/
unrecorded formulations, observed/censored/missing samples, and period A/B/C/unrecorded series
events) under every trigger × sharing × pre-boundary policy.

| Trigger | Sharing | Cases (3 policies × 60 subjects) | Accepted | Explicit rejections | Oracle agreement |
|---|---|---:|---:|---:|---:|
| every dose | independent | 180 | 148 | 32 | 180/180 |
| every 2nd dose | independent | 180 | 148 | 32 | 180/180 |
| every 3rd dose | independent | 180 | 148 | 32 | 180/180 |
| administration change | independent | 180 | 148 | 32 | 180/180 |
| administration change | pooled | 180 | 148 | 32 | 180/180 |
| formulation change | independent | 180 | 148 | 32 | 180/180 |
| formulation change | pooled | 180 | 148 | 32 | 180/180 |
| period change | independent | 180 | 122 | 58 | 180/180 |
| period change | pooled | 180 | 122 | 58 | 180/180 |
| period occurrence | independent | 180 | 122 | 58 | 180/180 |
| period occurrence | pooled | 180 | 122 | 58 | 180/180 |
| **All, including the 8 named cases** | | **1988** | | | **1988/1988** |

Rejections are `reject` policies with pre-boundary samples and `join_first` subjects with no boundary
to join. Agreement alone would not show that the oracle can see a defect, so the script also runs six
plausible wrong implementations through the same comparison. Each must disagree with production on
some cases, or the check fails:

![Oracle mutation sensitivity](assets/occasion-oracle-sensitivity.png)

| Mutation (plausible wrong implementation) | Disagreeing cases |
|---|---:|
| pooled and independent sharing swapped | 796 |
| series change treated as series occurrence | 64 |
| `every_nth` counted off by one | 270 |
| `own_occasion` and `join_first` swapped | 792 |
| trigger record kept in the previous occasion | 1147 |
| missing observations counted as included | 76 |

### Unit and integration tests

- `mantra-engine` `occasions::tests`: A, B, A pooled (2 groups) vs independent (3); trough order
  before/after a simultaneous dose; `every_nth` counting from the first dose; route changes; all
  pre-boundary policies, including subjects with no boundary; series change vs occurrence; missing
  states under `reject`/`as_level`; declaration checks (undeclared series, marker change, numeric
  pooling, required `missing_value`).
- `mantra-cli` `inspect_occasions_cli`: binding
  [`fixtures/one_compartment_oral_iov.csv`](../../fixtures/one_compartment_oral_iov.csv) reproduces the
  checked-in event fixture exactly. The formulation-pooled model
  ([`fixtures/one_compartment_oral_iov_formulation.model.json`](../../fixtures/one_compartment_oral_iov_formulation.model.json))
  and an independent period-change variant resolve to their expected assignments, and an undeclared
  series is rejected. The pooled report is checked in at
  [`reports/formulation_occasion_schedule.json`](reports/formulation_occasion_schedule.json) and
  validated against `schemas/occasion-schedule-report.schema.json`.
- `mantra-model`: occasion-rule grammar rejections, likelihood reachability of occasion effects,
  v1alpha4 → v1alpha5 migration, and unchanged serialization of subject-level blocks for every
  fixture.
- `mantra-data`: series and dose-tag declarations and rejections, simultaneous series ordering,
  OCC-column lowering at value changes only, and row-order inheritance for lowered series events.

Regenerate with `just validation` (the gallery example, the oracle, and the figures run inline; the
whole layer takes about a second).
