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
| 1 | Typed substrate: events v1alpha5 (declared series, dose tags), data-binding v1alpha2 (OCC/series/tag columns lowered to events), model v1alpha5 occasion-level blocks, occasion schedule and `mantra inspect-occasions` | **Complete — evidence below** |
| 2 | Research: inner-problem dimensionality and identifiability (latent-treatment strategies, recovery, ω/π confounding, π → 0 boundary) → decision gate 1 | **In progress — `joint_laplace` and `structural_marginalization` wired for both Stage 2-supported kernels; evidence below.** `shrink_to_prior_mean`, `block_elimination`, `linearized_kappa`, and the full RQ1–RQ4 grid remain — see [`STRATEGIES.md`](STRATEGIES.md) for all five |
| 3 | Research: shrinkage and EBE diagnostics under IOV (pooled vs per-index vs posterior-variance vs stratified vs geometry-first) → decision gate 2 | Pending |
| 4 | Production completion across kernels, information, fitting, simulation, diagnostics | Pending |

Occasion-level packages already load, validate, and hash. Execution is implemented for exactly two
kernels — the analytical one-compartment kernel and `generic_ode` — under the `joint_laplace` and
`structural_marginalization` latent-treatment strategies; every other kernel still returns an
explicit, kernel-named unsupported error when an occasion-level block is present.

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

---

## 2. `joint_laplace` execution (Stage 2, in progress)

Stage 2 builds a full derivative contract (value, first, second order) for occasion-level random
effects on the two kernels the plan scopes for this stage — the analytical one-compartment kernel and
`generic_ode` — and wires them into `joint_laplace`, the strategy that runs an unreduced Newton search
over the subject's whole `[eta; kappa_group_0; ...; kappa_group_{K-1}]` latent vector (no
marginalization, no linearization). This execution layer is what every other Stage 2 latent-treatment
strategy builds on — see [`STRATEGIES.md`](STRATEGIES.md) for all five and how they relate;
`structural_marginalization` (§3 below) is the first to reuse it directly. The evidence below is generated by
`cargo run -p mantra-engine --example iov_joint_laplace_evidence` (report:
[`reports/joint_laplace_evidence.json`](reports/joint_laplace_evidence.json)) and rendered by
`validation/scripts/plot_iov_joint_laplace.py`.

### RQ1: accuracy against an independent oracle as sampling density thins

For a single occasion (K=1, so the joint posterior is exactly 2D), `joint_laplace`'s Laplace-
approximated marginal NLL is compared against `mantra_reference::marginal_likelihood::
reference_marginal_loglik_2d` — an independent nested Simpson quadrature over `(eta, kappa)`, built
from scratch and unrelated to the Laplace code under test — while observations-per-occasion is swept
from 1 to 11 over a fixed 9h window (span held fixed, density varied, the same axis issue #52 opened
with: does the Laplace approximation itself degrade as an occasion's own data thins, before even
asking whether kappa is estimable at all).

![joint_laplace accuracy vs sampling density](assets/joint-laplace-accuracy.png)

| Observations/occasion | Analytical: relative error | generic_ode: relative error |
|---:|---:|---:|
| 1 | 0.348 | 0.0059 |
| 2 | 0.020 | 0.0023 |
| 4 | 0.004 | 0.0007 |
| 11 | 0.001 | 0.0003 |

Both kernels converge and both improve monotonically as sampling density rises, confirming the
Laplace approximation's own accuracy — not just the optimizer's convergence — degrades under thin
occasion data, exactly as issue #52 anticipated. The observations=1 analytical figure divides by a
reference NLL near zero (`-0.050`), which inflates the *relative* number without a large *absolute*
one (`|-0.033 - (-0.050)| = 0.017`); this is a caveat on this specific cell, not a discrepancy between
kernels. The two kernels are not evaluated on identical NLL scales (`generic_ode` predicts the
compartment's raw amount; the analytical kernel predicts concentration), so their relative errors are
each against their own oracle, not against each other — see the cross-kernel check below for the
comparison that **is** apples-to-apples.

### Cross-kernel check: the recovered mode, not the absolute NLL

At every sampling density above, the same design is fit independently by both kernels (one on
concentration-scale data, one on the equivalent amount-scale data — see the report's
`cross_kernel_mode_agreement`). The recovered `[eta, kappa]` mode agrees to within `6e-6` at every
density — two independent numerical pathways (closed-form `propagate` vs. diffsol's BDF integration
through the forward-over-forward augmented second-order solve) landing on the same answer. The
absolute Laplace NLLs are *not* compared directly: `proportional_normal`'s `log(sigma_prop * pred)`
normalizing term picks up an additive `log(V)` shift under `generic_ode`'s amount-scale predictions
that the analytical kernel's concentration-scale predictions don't carry, so only the residual-driven
mode — not the raw NLL — is a like-for-like comparison across kernels.

### Multi-occasion kappa recovery (K=4)

Four independent occasions (24h apart, 7 samples each) simulated from known `eta=0.05` and
`kappa = [0.25, -0.25, 0.15, -0.15]`, refit by `joint_laplace` from a cold start at zero.

![joint_laplace K=4 occasion recovery](assets/joint-laplace-recovery.png)

| Occasion | True κ | Recovered κ | Shrinkage toward the prior mean |
|---:|---:|---:|---:|
| 1 | 0.25 | 0.201 | 20% |
| 2 | −0.25 | −0.172 | 31% |
| 3 | 0.15 | 0.120 | 20% |
| 4 | −0.15 | −0.106 | 29% |

The Newton search converges and recovers each occasion's own sign and rough magnitude without
confusing occasions with each other, alongside the expected MAP shrinkage toward the occasion-level
prior mean under only 7 observations per occasion — real statistical behavior of a MAP estimate under
sparse per-occasion data (documented in `occasion_execution.rs`'s
`joint_laplace_recovers_known_kappa_across_four_occasions` test), not a bug. Precise bias/coverage
characterization across designs is RQ2's later simulation-estimation sweep, not this sanity check.

---

## 3. `structural_marginalization` execution (Stage 2, in progress)

The second Stage 2 latent-treatment strategy: for a subject's trailing block of
`StructurallyNonInformative` occasion groups — those whose effects provably cannot reach any
likelihood term (§1's informativeness classification) — truncate the subject down to its
informative prefix and delegate, unmodified, to `joint_laplace` on the smaller problem
(`crate::structural_marginalization::evaluate_subject_occasion_aware_structural_marginalization`).
This is an exact reduction, not an approximation: see [`STRATEGIES.md`](STRATEGIES.md) for the
full derivation of why the marginalized groups' net contribution to `laplace_nll` is exactly zero.
The evidence below is generated by
`cargo run -p mantra-engine --example iov_structural_marginalization_evidence` (report:
[`reports/structural_marginalization_evidence.json`](reports/structural_marginalization_evidence.json))
and rendered by `validation/scripts/plot_iov_structural_marginalization.py`.

### RQ1 accuracy: agreement with the oracle, and with `joint_laplace` itself

Same single-informative-occasion sweep as §2's RQ1, with one further dosed-but-never-sampled
occasion appended (K=2, group 1 `StructurallyNonInformative`).

![structural_marginalization accuracy vs sampling density](assets/structural-marginalization-accuracy.png)

`structural_marginalization`'s accuracy against the independent 2D quadrature oracle exactly tracks
`joint_laplace`'s own numbers from §2 (0.348, 0.020, 0.004, 0.001) — expected, since it is solving
the identical reduced 2D problem. The load-bearing number is the second line: agreement with
`joint_laplace`'s own `laplace_nll` on the full, untruncated K=2 subject is `1e-14` to `1e-16`
relative — machine-precision confirmation of the exact-cancellation derivation, not a
coincidence of this particular design.

### RQ1 cost: dimensionality held flat as trailing groups accumulate

One informative occasion (7 observations) followed by `m` trailing dosed-but-never-sampled
occasions, `m ∈ {0, 1, 2, 4, 8}`.

![structural_marginalization dimensionality reduction](assets/structural-marginalization-cost.png)

`structural_marginalization`'s Newton search runs at a constant latent width of 2 (`q=1, K'=1,
r=1`) regardless of `m`, while `joint_laplace`'s width on the same subject grows linearly
(`q + (1+m)r`, reaching 10 at `m=8`) — the concrete cost evidence RQ1 asks for, and the reason this
strategy exists at all given §2 already shows `joint_laplace` computes the same answer for free.

### Multi-group recovery (K=4, two marginalized)

Two richly-sampled informative occasions (`eta=0.05`, `kappa=[0.25, -0.25]`) followed by two
dosed-but-never-sampled occasions (structurally non-informative, marginalized).

![structural_marginalization K=4 recovery, two marginalized](assets/structural-marginalization-recovery.png)

The informative occasions' kappa recovery (with the same expected MAP shrinkage as §2's K=4 case)
is unaffected by the two marginalized occasions, which are correctly identified
(`marginalized_groups = [2, 3]`) and excluded from the Newton search entirely (reduced dimension 3
of a full 5).

## 4. Unit and integration tests

- `mantra-engine` `occasion_execution::tests` (Stage 2): value/second-order occasion-aware
  simulation matches finite differences for both kernels; a switch changes clearance but state
  carries over across it; K=0 degenerates bit-for-bit to the plain (non-occasion) simulation for
  both kernels; cross-occasion derivative slots are exactly zero before a kappa's own group exists,
  and only *nearly* zero (real PK carry-over) after it, in the other direction; `joint_laplace`'s
  Newton search recovers K=4 known kappa with the expected MAP shrinkage; `generic_ode`'s
  occasion-aware value simulation matches an independent closed form and the analytical kernel to
  BDF tolerance.
- `mantra-engine` `structural_marginalization::tests`: matches an independent 2D quadrature oracle
  on a K=2 design with one marginalized group; agrees with `joint_laplace`'s own `laplace_nll` on
  the same full, untruncated problem to near machine precision, for one and for two marginalized
  trailing groups; survivors' predictions are bit-for-bit identical between the full and truncated
  views; degenerates to a bit-for-bit no-op when every group is directly observed, and to the plain
  eta-only prior when every group is marginalized (a subject with no included observations at all).
- `mantra-engine` `latent_prior::tests`: `LatentPrior`'s `K=0` case reproduces `eta_prior_nll`
  bit-for-bit; its `logdet` matches an independent dense block-diagonal Cholesky for `K∈{1,2,5}`;
  gradient/Hessian match finite differences.
- `mantra-engine` `occasions::tests`: A, B, A pooled (2 groups) vs independent (3); trough order
  before/after a simultaneous dose; `every_nth` counting from the first dose; route changes; all
  pre-boundary policies, including subjects with no boundary; series change vs occurrence; missing
  states under `reject`/`as_level`; declaration checks (undeclared series, marker change, numeric
  pooling, required `missing_value`); `find_marginalizable_boundary` identifies the trailing
  non-informative suffix and rejects a pooled group interleaved across the marginalization
  boundary rather than truncating it incorrectly; `truncate_for_marginalization` reproduces the
  original schedule bit-for-bit for every surviving group.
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

Regenerate with `just validation` (the schedule gallery, the oracle, the `joint_laplace` and
`structural_marginalization` evidence examples, and every figure run inline; the whole layer takes
a few seconds, mostly the `generic_ode` BDF solves in the Stage 2 evidence).
