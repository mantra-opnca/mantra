# Inter-occasion variability (issue #52)

This layer validates occasion-level random effects (IOV): a `kappa` vector per occasion group with
covariance `Π`, alongside the subject's `eta` with covariance `Ω`. Occasions come from
**event-triggered rules**, never from a running dataset occasion column: a rule's trigger is a dose
(every dose, every *n*th dose, a route change, a declared dose-tag change) or a **declared event
series** (each occurrence or each value change), the same typed series substrate that carries
time-varying covariates (issue #60); each occasion-level block also declares whether occasions draw
independently or pool by key, and what happens to records before the first boundary. Grammar:
[`docs/model-ir.md`](../../docs/model-ir.md); series and dose-tag binding:
[`docs/data-binding.md`](../../docs/data-binding.md). IOV widens each subject's latent vector to
`[eta; kappa_group_0; ...; kappa_group_{K-1}]`, so the questions are whether the occasion schedule is
resolved exactly, how the inner problem can be kept tractable as K grows without biasing the Laplace
objective, whether `ω` and `π` are recoverable and identifiable (including at `π → 0`), and how
shrinkage should be reported when some occasions carry no information of their own.

## Status and decisions

Issue #52 is closed (2026-09-17).

| Stage | Scope | Outcome |
|---|---|---|
| 1 | Typed substrate: events v1alpha5 (declared series, dose tags), data-binding v1alpha2 (OCC/series/tag columns lowered to events), model v1alpha5 occasion-level blocks, occasion schedule and `mantra inspect-occasions` | Complete (§1) |
| 2 | Inner-problem dimensionality and identifiability: five latent treatments and their composition, ω/π recovery, ω/π confounding, `π → 0` | **Decision Gate 1 decided** (§4–§7, [`STRATEGIES.md`](STRATEGIES.md)) |
| 3 | Shrinkage and EBE diagnostics under IOV (pooled, per-index, posterior-variance, stratified, geometry-first) | **Decision Gate 2 decided** (§9, [`SHRINKAGE.md`](SHRINKAGE.md)) |
| 4 | Production surfacing | Schema, CLI and run bundles (§10); fitting in [`validation/iov_fitting/`](../iov_fitting/README.md), uncertainty in [`validation/iov_uncertainty/`](../iov_uncertainty/README.md) |

**Decisions.**

- **Gate 1**: four guards — nats screening (`ScreeningRule::EstimatedNats`), a per-switch carry-over
  tolerance, a far-root mode guard at 3 prior standard deviations, and a population carry-over
  budget — and `ComposedLatentTreatmentPolicy::production()` as the chosen policy (§7). The guards'
  derivations and the choices are in [`STRATEGIES.md`](STRATEGIES.md).
- **Gate 2**: all five shrinkage candidates are reported together, since they answer different
  questions; `KappaShrinkageCandidate::default_candidates()` is
  `{PosteriorVariance, Pooled, PerIndex, Stratified}`, and `GeometryFirst` (orders of magnitude costlier
  than the others at K = 181) is opt-in (§9).
- **Runtime policy**: `RuntimePolicy.occasion_latent_treatment` defaults to `Production`; it is
  consulted only by forward evaluation (`mantra diagnostics`). The occasion fitter (`mantra fit` on
  an occasion-level plan) is fixed to `joint_laplace`, the treatment under which its closure is differentiable (§10).
- **Lighter alternatives are separate and do not compose with an occasion block.** Lumped etas
  (`iov_lumped`, issue #183, [`validation/iov_lumped_eta/`](../iov_lumped_eta/README.md)) and
  subject-level covariance replication (`same`, issue #186,
  [`validation/covariance_replication/README.md`](../covariance_replication/README.md); grammar in
  `docs/model-ir.md`'s "Covariance replication") put IOV in the ordinary eta machinery. `same` is
  rejected on an occasion-level block, and a subject-level `same` combined with an occasion-level
  block is rejected (`OccasionMetricField`). `fixtures/one_compartment_oral_iov_same.model.json`
  (three occasion etas summed into one individual parameter) identifies only their *sum* and is a
  syntax illustration only; `fixtures/one_compartment_oral_iov_lumped.model.json` is its
  identifiability-sound sibling.

**Scope.** This layer's evidence runs on the analytical one-compartment kernel and `generic_ode`
under all five latent treatments (`joint_laplace`, `structural_marginalization`,
`shrink_to_prior_mean`, `block_elimination`, `linearized_kappa`) and their composition
(`composed_latent_treatment`). Occasion-level execution on the other closed-form kernels is
[`validation/occasion_kernels/`](../occasion_kernels/README.md) (issue #100); occasion-aware
`mantra simulate` is [`validation/occasion_simulate/`](../occasion_simulate/README.md) (issue #184).

**Open.**

- A scalable log-determinant backend
  ([`validation/occasion_logdet_backend_spike/`](../occasion_logdet_backend_spike/README.md)).
- An expected-information Π block wired into `fit_rtr` proper, so `fit_fisher`/`fit_natural_gradient`
  can reach an IOV model (parameter uncertainty for `fit_trust_region_occasion` does not
  depend on it).
- `information`/`geometry` support for an occasion-block model beyond the kinds the generic commands
  dispatch for occasion-only plans (`validation/nested_random_effects/README.md`, axis 1).
- A K = 181 fit. (The fitter on the `generic_ode` integrator is held to the analytical kernel's
  optimum by `crates/mantra-fit/tests/occasion_generic_ode_recovery.rs`, issue #185.)
- A properly powered recovery-accuracy check of reported posterior variance (§9).
- Joint eta+kappa CWRES/leverage/NPDE for an occasion-block model (§10).
- `linearized_kappa`'s speed and adaptive lookahead (left open after Gate 1).

**Research questions.**

| RQ | Question | Answer |
|---|---|---|
| RQ1 | How should the inner problem's dimensionality be handled as K grows? | `block_elimination` keeps the search width at `q + r` and is the speed-up the every-dose scenario needs (tens of times faster than `joint_laplace` per subject at K = 181, §5), provided a calibrated nats check decides when to fall back (§4, §5); structural trimming is exact; linearization buys no speed as implemented. Gate 1 chose the composed policy (§7). |
| RQ2 | Are ω and π recoverable, and what does an IIV-only fit do with IOV? | π is recovered with a small downward bias that grows with K on the Ka designs; an IIV-only fit absorbs the occasion variance into ω only where κ shares η's parameter — a structural, not statistical, answer (§6). |
| RQ3 | Are ω and π confounded? | Mildly, and only where the placement predicts it (κ on the same parameter as η): a mild asymptotic correlation, against a negligible one with κ on Ka (§6). Individual subjects are much weaker than the pooled information (§6). |
| RQ4 | What happens as π → 0? | `joint_laplace` is continuous into the boundary; relative-information screening is not, and moves the K = 181 profile's minimum away from `joint_laplace`'s. Gate 1's nats screening restores it. With no IOV in the data the cohort's π̂ is small but positive, not 0 (§6, §7). |

---

## 1. Occasion schedules

`mantra inspect-occasions MODEL EVENTS` resolves a model's occasion rule over the compiled records of
every subject and reports occasions, occasion groups (one effect vector per group), the group of every
record, and a **structural informativeness** class for each group, derived from the timeline alone:

- **directly observed** — the group contains an observed or censored record;
- **carry-over only** — it contains none, but later included observations exist, so its effects can
  reach the likelihood only through carried-over state or doses;
- **structurally non-informative** — no included observation is ordered at or after its first
  record, so its effects cannot reach any likelihood term. That is the exact precondition for
  marginalizing those effects instead of estimating them (§3).

Missing and excluded observations are never counted as included. Series events never need an
occasion of their own. A trigger record, and every record ordered after it, belongs to the new
occasion: a predose trough explicitly ordered before a same-time dose stays in the earlier occasion.

### Gallery: two simple designs and one complex design

![Occasion timeline gallery](assets/occasion-timeline-gallery.png)

<!-- gallery:start -->
| Case | Design | Rule | Occasions | Groups | Directly observed | Carry-over only | Non-informative |
|---|---|---|---:|---:|---:|---:|---:|
| `washout/every_dose` | Two IV doses a week apart: one occasion per dose, all samples directly observed. | every dose, independent, `reject` | 2 | 2 | 2 | 0 | 0 |
| `crossover/period_change_independent` | Period A, B, A with independent draws: three groups. | series change, independent, `reject` | 3 | 3 | 3 | 0 | 0 |
| `crossover/period_change_pooled` | Period A, B, A pooled by period: the return to A reuses group A. | series change, pooled, `reject` | 3 | 2 | 2 | 0 | 0 |
| `sparse/every_dose_own_baseline` | Every dose re-rolls; the baseline sample forms its own occasion. Many groups have no sample of their own. | every dose, independent, `own_occasion` | 10 | 10 | 4 | 3 | 3 |
| `sparse/every_2nd_dose_join_first` | Every second dose re-rolls; the baseline sample joins the first occasion. | every 2nd dose, independent, `join_first` | 5 | 5 | 2 | 1 | 2 |
| `sparse/formulation_pooled` | Formulation changes re-roll and pool by formulation; the unrecorded formulation is its own declared key. | formulation change, pooled, `own_occasion` | 5 | 4 | 3 | 0 | 1 |
| `sparse/administration_pooled` | Route changes re-roll and pool by route: extravascular, IV, back to extravascular. | route change, pooled, `join_first` | 3 | 2 | 2 | 0 | 0 |
| `sparse/every_dose_reject_baseline` | The baseline sample precedes the first dose, so `reject` fails explicitly. | every dose, independent, `reject` | — | — | explicit rejection |  |  |
<!-- gallery:end -->

<!-- gallery-prose:start -->
The complex design makes the identifiability question concrete. Re-rolling at every dose of a sparsely sampled regimen yields 10 groups, and **6 of them have no sample of their own**: 3 can reach the likelihood only through carry-over, and 3 cannot reach it at all. Coarsening the rule (every 2nd dose) or pooling by a scientific key (formulation, route) changes the number of groups a subject draws, and how many of them the data can inform, without touching the data.
<!-- gallery-prose:end -->

### Independent oracle and mutation sensitivity

<!-- oracle-prose:start -->
`validation/scripts/verify_iov_occasion_oracle.py` reimplements the documented semantics from the compiled records alone and compares record-to-group assignment, group labels and occasion lists, informativeness, and explicit rejections. It covers the 8 named cases above plus a seeded randomized sweep of 60 subjects (3–15 records each, with timestamp ties, IV/extravascular doses, tablet/solution/unrecorded formulations, observed/censored/missing samples, and period A/B/C/unrecorded series events) under every trigger × sharing × pre-boundary policy (3 policies).
<!-- oracle-prose:end -->

<!-- oracle-table:start -->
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
| **All, including the 8 named cases** |  | **1988** |  |  | **1988/1988** |
<!-- oracle-table:end -->

Rejections are `reject` policies with pre-boundary samples and `join_first` subjects with no boundary
to join. Agreement alone would not show that the oracle can see a defect, so the script also runs six
plausible wrong implementations through the same comparison. Each must disagree with production on
some cases, or the check fails:

![Oracle mutation sensitivity](assets/occasion-oracle-sensitivity.png)

<!-- mutation-table:start -->
| Mutation (plausible wrong implementation) | Disagreeing cases |
|---|---:|
| pooled and independent sharing swapped | 796 |
| series change treated as series occurrence | 64 |
| `every_nth` counted off by one | 270 |
| `own_occasion` and `join_first` swapped | 792 |
| trigger record kept in the previous occasion | 1147 |
| missing observations counted as included | 76 |
<!-- mutation-table:end -->

---

## 2. `joint_laplace` execution

The derivative contract (value, first, second order) for occasion-level random effects on the
analytical one-compartment kernel and `generic_ode` feeds `joint_laplace`, the strategy that runs an
unreduced Newton search over the subject's whole `[eta; kappa_group_0; ...; kappa_group_{K-1}]`
latent vector (no marginalization, no linearization). Every other latent treatment builds on this
execution layer — see [`STRATEGIES.md`](STRATEGIES.md) for all five and how they relate;
`structural_marginalization` (§3) reuses it directly. The evidence below is generated by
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

<!-- jl-accuracy:start -->
| Observations/occasion | Analytical: relative error | generic_ode: relative error |
|---:|---:|---:|
| 1 | 0.348 | 0.0059 |
| 2 | 0.020 | 0.0023 |
| 4 | 0.004 | 0.0007 |
| 11 | 0.001 | 0.0003 |
<!-- jl-accuracy:end -->

Both kernels converge and both improve monotonically as sampling density rises, confirming that the
Laplace approximation's own accuracy — not just the optimizer's convergence — degrades under thin
occasion data, exactly as issue #52 anticipated.

<!-- jl-accuracy-note:start -->
The observations=1 analytical figure divides by a reference NLL near zero (`−0.050`), which inflates the *relative* number without a large *absolute* one (`|−0.032 - (−0.050)| = 0.017`); this is a caveat on this specific cell, not a discrepancy between kernels.
<!-- jl-accuracy-note:end -->

The two kernels are not evaluated on identical NLL scales (`generic_ode` predicts the
compartment's raw amount; the analytical kernel predicts concentration), so their relative errors are
each against their own oracle, not against each other — see the cross-kernel check below for the
comparison that **is** apples-to-apples.

### Cross-kernel check: the recovered mode, not the absolute NLL

At every sampling density above, the same design is fit independently by both kernels (one on
concentration-scale data, one on the equivalent amount-scale data — see the report's
`cross_kernel_mode_agreement`). <!-- jl-cross-kernel:start -->
The recovered `[eta, kappa]` mode agrees to within `1e-11` at every density — two independent numerical pathways (closed-form `propagate` vs. diffsol's BDF integration through the forward-over-forward augmented second-order solve) landing on the same answer.
<!-- jl-cross-kernel:end --> The
absolute Laplace NLLs are *not* compared directly: `proportional_normal`'s `log(sigma_prop * pred)`
normalizing term picks up an additive `log(V)` shift under `generic_ode`'s amount-scale predictions
that the analytical kernel's concentration-scale predictions don't carry, so only the residual-driven
mode — not the raw NLL — is a like-for-like comparison across kernels.

### Multi-occasion kappa recovery (K=4)

Four independent occasions (24h apart, 7 samples each) simulated from known `eta=0.05` and
`kappa = [0.25, -0.25, 0.15, -0.15]`, refit by `joint_laplace` from a cold start at zero.

![joint_laplace K=4 occasion recovery](assets/joint-laplace-recovery.png)

<!-- jl-recovery:start -->
| Occasion | True κ | Recovered κ | Shrinkage toward the prior mean |
|---:|---:|---:|---:|
| 1 | 0.25 | 0.201 | 20% |
| 2 | −0.25 | −0.177 | 29% |
| 3 | 0.15 | 0.132 | 12% |
| 4 | −0.15 | −0.113 | 25% |
<!-- jl-recovery:end -->

The Newton search converges and recovers each occasion's own sign and rough magnitude without
confusing occasions with each other, alongside the expected MAP shrinkage toward the occasion-level
prior mean under only 7 observations per occasion — real statistical behavior of a MAP estimate under
sparse per-occasion data (documented in `occasion_execution.rs`'s
`joint_laplace_recovers_known_kappa_across_four_occasions` test), not a bug. Precise bias/coverage
characterization across designs is §6's simulation-estimation sweep, not this sanity check.

---

## 3. `structural_marginalization` execution

For a subject's trailing block of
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

<!-- sm-accuracy:start -->
`structural_marginalization`'s accuracy against the independent 2D quadrature oracle exactly tracks `joint_laplace`'s own numbers from §2 (0.348, 0.020, 0.004, 0.001) — expected, since it is solving the identical reduced 2D problem. The load-bearing number is the second line: agreement with `joint_laplace`'s own `laplace_nll` on the full, untruncated K=2 subject is at most `1.4e-14` relative — machine-precision confirmation of the exact-cancellation derivation, not a coincidence of this particular design.
<!-- sm-accuracy:end -->

### RQ1 cost: dimensionality held flat as trailing groups accumulate

One informative occasion (7 observations) followed by `m` trailing dosed-but-never-sampled
occasions, `m ∈ {0, 1, 2, 4, 8}`.

![structural_marginalization dimensionality reduction](assets/structural-marginalization-cost.png)

<!-- sm-cost:start -->
`structural_marginalization`'s Newton search runs at a constant latent width of 2 (`q=1, K'=1, r=1`) regardless of `m`, while `joint_laplace`'s width on the same subject grows linearly (`q + (1+m)r`, reaching 10 at `m=8`) — the concrete cost evidence RQ1 asks for, and the reason this strategy exists at all given §2 already shows `joint_laplace` computes the same answer for free.
<!-- sm-cost:end -->

### Multi-group recovery (K=4, two marginalized)

Two richly-sampled informative occasions (`eta=0.05`, `kappa=[0.25, -0.25]`) followed by two
dosed-but-never-sampled occasions (structurally non-informative, marginalized).

![structural_marginalization K=4 recovery, two marginalized](assets/structural-marginalization-recovery.png)

<!-- sm-multigroup:start -->
The informative occasions' kappa recovery (0.210, −0.173 against 0.25, −0.25; the same expected MAP shrinkage as §2's K=4 case) is unaffected by the two marginalized occasions, which are correctly identified (`marginalized_groups = [2, 3]`) and excluded from the Newton search entirely (reduced dimension 3 of a full 5).
<!-- sm-multigroup:end -->

## 4. All five latent treatments on shared designs (RQ1)

Generated by `cargo run -p mantra-engine --example iov_latent_treatment_comparison` (report:
[`reports/latent_treatment_comparison.json`](reports/latent_treatment_comparison.json)) and rendered
by `validation/scripts/plot_iov_latent_treatments.py`. Model: one-compartment IV,
`CL_i = 4·exp(η + κ)`, `V = 20`, `ω = 0.2`, proportional error `σ = 0.1`, every-dose independent
occasions. Every strategy's non-convergence or error is kept in the report (marked † below), never
dropped. The `composed` column is §5's evaluator (structural trimming → screening at relative
information 0.01 → `block_elimination`, falling back to `joint_laplace` above a normalized dropped
sensitivity of 0.01). The math, approximations, and rejected alternatives for each strategy are in
[`STRATEGIES.md`](STRATEGIES.md).

Both kernels' occasion-aware passes integrate the interval ending at a switch under the outgoing
group's parameters and re-seed the entering group's only at the switch, so a never-sampled occasion's
kappa reaches later records through carried-over state; a closed-form carry-over regression test
covers both kernels (§8).

### Carry-over gap (K=2, group 0 `CarryOverOnly`) vs the 3D quadrature oracle

<!-- lt-carry-intro:start -->
An unsampled dose at 0, then a dose at `gap` followed by six samples. Group 0's kappa reaches the likelihood only through the amount it leaves behind; its data information (right panel) falls from 47.2 to 0.018 as the gap grows from 6 h to 36 h.
<!-- lt-carry-intro:end -->

![latent treatments vs carry-over gap](assets/latent-treatment-carry-over.png)

<!-- lt-carry-table:start -->
| gap (h) | joint | structural | shrink (thr 1) | block | FO | FOCE | composed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | +0.027 | +0.027 | +0.027 | −0.056 | −0.107 | −0.014 | +0.027 ‡ |
| 9 | +0.043 | +0.043 | +0.043 | −0.178 | −0.345 | −0.002 | +0.043 ‡ |
| 12 | +0.046 | +0.046 | +0.046 | −0.066 | −0.325 | +0.023 | +0.046 ‡ |
| 18 | +0.033 | +0.033 | +0.033 | +0.148 | −0.136 | +0.121 | +0.033 ‡ |
| 24 | −0.099 | −0.099 | −0.032 | +0.170 | −0.375 | +0.180† | −0.099 ‡ |
| 36 | +0.019 | +0.019 | +0.026 | +0.075 | −0.675 | +0.095 | +0.026 ‡ |
<!-- lt-carry-table:end -->

<!-- lt-carry-reading:start -->
`laplace_nll − oracle`, nats. `structural_marginalization` has nothing to marginalize here (no group is structurally non-informative), so it reproduces `joint_laplace`; `shrink_to_prior_mean` engages only once group 0's information drops below the threshold (gaps 24 and 36). The gap-24 row is worth noting: `joint_laplace` itself is 0.10 nats off there (the oracle was cross-checked against independent importance sampling, a hand check no report holds) because group 0's posterior is shaped by the nonlinear `exp(−k·T·e^κ)` carry-over path; shrinking that group happened to land *closer* to the truth. FOCE's single † is an iteration cap at the gap (24 h) where the carry-over information crosses the prior's scale. ‡ marks a composed evaluation that fell back to the full-width path: on this design every gap does (normalized dropped sensitivity 0.07–0.47), so `composed` reproduces `joint_laplace`, or `shrink_to_prior_mean` where full-width screening pins group 0 (gap 36).
<!-- lt-carry-reading:end -->

### Occasion spacing (K=3, every occasion sampled) vs `joint_laplace`

![latent treatments vs occasion spacing](assets/latent-treatment-spacing.png)

<!-- lt-spacing:start -->
`block_elimination`'s error tracks its reported dropped carry-over sensitivity (right panel): +0.26 nats at 12 h spacing (dropped ‖∂state/∂κ_prev‖ ≈ 28 mg), +0.01 at 36 h, and indistinguishable from `joint_laplace` from 72 h on (dropped sensitivity 1e-02 at 72 h, 4e-09 at 168 h). `composed` falls back through 36 h (normalized 0.56 → 0.14) and keeps the block result from 72 h on (0.002, +0.0001 nats). FO sits 0.8–1.1 nats low throughout: these occasions deviate from the typical profile by ±20–30%, well into where a first-order expansion in κ at 0 breaks down; FOCE stays within 0.03–0.08.
<!-- lt-spacing:end -->

### π sweep (K=2, occasions disagreeing with the typical profile) vs the 3D oracle

![latent treatments vs pi](assets/latent-treatment-pi.png)

<!-- lt-pi:start -->
With both occasions sampled and far from any carry-over, `joint_laplace`, `structural_marginalization`, `shrink_to_prior_mean`, and `block_elimination` coincide (0.013–0.022 nats from the oracle). FOCE is within 0.04 at every π and within 0.004 from π ≥ 0.3. FO's error is not monotone in π (−0.35 at π=0.05, +0.10 to +0.11 beyond): it depends on how far the fixed κ=0 expansion point sits from where the data put kappa relative to the prior's width.
<!-- lt-pi:end -->

### `shrink_to_prior_mean` threshold on a sparse 10-dose regimen

<!-- lt-shrink-intro:start -->
Ten IV doses q12h, two samples after doses 1, 4, 7 and 10 only. Groups alternate between directly observed (information ≈ 424), carry-over-only one dose before a sampled occasion (≈ 9.7), and carry-over-only two doses before (≈ 0.08); the prior precision `1/π²` is ≈ 11.
<!-- lt-shrink-intro:end -->

![shrink_to_prior_mean threshold sweep](assets/latent-treatment-shrink-threshold.png)

<!-- lt-shrink-table:start -->
| threshold | shrunk | laplace_nll − joint_laplace |
|---:|---|---:|
| 0, 0.01 | 0 | 0 |
| 0.1, 1 | 3 (occasions 2, 5, 8) | +0.0017 |
| 10, 100 | 6 (+ occasions 3, 6, 9) | +0.41 |
| 1000 | 10 (every occasion) | +6.8 |
<!-- lt-shrink-table:end -->

<!-- lt-shrink-reading:start -->
Shrinking groups whose information is two orders below the prior precision costs 0.002 nats; shrinking groups whose information is comparable to it costs 0.4. Information *relative to the prior precision*, not an absolute threshold, is the quantity that predicts the cost — an input to Decision Gate 1's eligibility rule (§7).
<!-- lt-shrink-reading:end -->

### Cost vs number of occasions

Occasions 24h apart, three samples each; wall time is the minimum of three runs (machine-dependent;
every other number in the report is deterministic).

![latent treatment cost vs K](assets/latent-treatment-cost.png)

<!-- lt-cost-table:start -->
| K | joint (ms) | structural | shrink | block | FO | FOCE | composed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.01 | 0.01 | 0.01 | 0.02 | 0.05 | 0.06 | 0.02 |
| 2 | 0.03 | 0.03 | 0.03 | 0.04 | 0.18 | 0.13 | 0.08 ‡ |
| 4 | 0.08 | 0.08 | 0.09 | 0.11 | 0.30 | 0.30 | 0.21 ‡ |
| 8 | 0.23 | 0.23 | 0.26 | 0.20 | 1.01 | 0.86 | 0.48 ‡ |
| 16 | 0.83 | 0.82 | 0.90 | 0.40 | 3.25 | 2.93 | 1.36 ‡ |
<!-- lt-cost-table:end -->

<!-- lt-cost-reading:start -->
`block_elimination` is the only strategy whose sensitivity width stays flat (`q + r = 2`) as `K` grows; it is no faster than `joint_laplace` below K = 8, and at K=16 it is 2.1× faster. Both `linearized_kappa` variants are *slower* than `joint_laplace` in this implementation: they still run the full-width second-order pass (for `∂J/∂η`) and add dense `N×N` marginal-covariance algebra, and FOCE adds an inner kappa solve per outer evaluation. That is a property of this research implementation, not of linearization in general — a first-order-only pass would change it — but as implemented, linearization buys no speed. At 24h spacing every `composed` evaluation with K ≥ 2 falls back (normalized dropped sensitivity 0.25–0.32), so it pays for the block attempt *and* `joint_laplace` — the cost side of the calibration problem §5 documents.
<!-- lt-cost-reading:end -->

## 5. Composed latent treatment

`crate::composed_latent_treatment::evaluate_subject_occasion_aware_composed` stacks the strategies
for the scenario IOV is meant to serve — every-dose IOV added to a large regimen without hand
tuning:

1. **structural trimming** of the trailing `StructurallyNonInformative` groups (exact);
2. **screening** of kappa coordinates whose data information *relative to their prior precision*
   `(Π⁻¹)_ll` falls below a threshold, computed from the same carrier the search uses — for
   `block_elimination`, the washout-truncated pass, which counts only each group's own occasion;
3. **`block_elimination`** at dual width `q + r`, **falling back** to screening at full width plus
   `joint_laplace` on the same trimmed subject when the block search does not converge or fails, or
   when a **carry-over check** rejects it. The block attempt is always reported. There are three
   checks:
   - the largest *normalized* dropped carry-over sensitivity (a state-scale quantity);
   - a **full-width** nats estimate of the block error at the block mode;
   - a **lookahead-1** nats estimate from a pass that keeps each kappa's carry-over into exactly one
     more occasion (dual width `q + 2r`).

The threshold and tolerances below are evidence settings; the production defaults are §7's. The
normalized diagnostic divides each compartment's dropped gradient *and* Hessian norms (both are
discarded) by that compartment's peak `|state|` over the subject. See [`STRATEGIES.md`](STRATEGIES.md)
for why neither the state at the switch nor the gradient alone is used. Both nats estimates are
`½ gᵀH⁻¹g + ½(logdet H₀ − logdet H)` at the block mode: the objective a Newton step would still gain
under the less-truncated carrier `(g, H)`, plus the `logdet` error of the dropped curvature.

Generated by `cargo run -p mantra-engine --example iov_composed_latent_treatment_evidence` (report:
[`reports/composed_latent_treatment_evidence.json`](reports/composed_latent_treatment_evidence.json))
and rendered by `validation/scripts/plot_iov_composed_latent_treatment.py`.

**Arrow damping.** When the conditional-mode curvature is indefinite, `block_elimination`'s arrow
solve damps the whole matrix uniformly with the dense Cholesky's own floor and backoff, so its step
and `logdet` equal the dense damped ones (§8). Damping each kappa block by its own Gershgorin floor
instead lets a 1×1 block sit at `1e-8`; the Newton step reaches a κ far outside the prior and the gradient-norm merit
accepts it, because the gradient vanishes where predictions underflow (on simulated IV data it
ran to the iteration cap with an astronomically large `laplace_nll`; a measurement of the rejected
implementation that no report holds).

### Every-dose oral Ka regimen

The large-scale design's model (`CL = 1`, `V = 10`, `Ka = 0.8`, IIV on all three so `q = 3`) with
once-daily doses and independent every-dose `KAPPA_KA` (`π = 0.3`, `r = 1`). *Rich* subjects have
dense first and middle days, weekly troughs, and a final-day sample. *Sparse* subjects have two
troughs and one opportunistic sample, then unsampled doses to the end. Data are simulated from known
latents.

![composed treatment on the every-dose oral Ka regimen](assets/composed-oral-ka.png)

<!-- ka-table:start -->
| design | K | joint (ms) | block | normalized check 0.01 | full-width check 0.01 nats | lookahead check 0.01 nats | no fallback |
|---|---:|---:|---:|---:|---:|---:|---:|
| rich | 15 | 1.60 | 0.60 | 1.91 ‡ (+0.0003) | 0.89 (+0.0046) | 0.71 (+0.0046) | 0.58 (+0.0046) |
| sparse | 15 | 0.82 | 0.33 | 0.73 ‡ (+0.0001) | 0.40 (+0.0011) | 0.33 (+0.0011) | 0.27 (+0.0011) |
| rich | 30 | 3.52 | 0.86 | 5.30 ‡ (+0.0003) | 2.11 (−0.0004) | 1.14 (−0.0004) | 0.93 (−0.0004) |
| sparse | 30 | 2.90 | 0.73 | 1.90 ‡ (+0.0002) | 0.96 (+0.0014) | 0.63 (+0.0014) | 0.52 (+0.0014) |
| rich | 60 | 22.2 | 1.90 | 23.9 ‡ (+0.0007) | 9.10 (+0.0031) | 2.51 (+0.0031) | 2.06 (+0.0031) |
| sparse | 60 | 14.5 | 1.70 | 7.06 ‡ (+0.0001) | 3.30 (+0.0013) | 1.38 (+0.0013) | 1.10 (+0.0013) |
<!-- ka-table:end -->

<!-- ka-caption:start -->
Wall time per subject (minimum of 3 run(s) at K = 15, 30; minimum of 1 run(s) at K = 60; machine-dependent) and, in parentheses, `laplace_nll − joint_laplace` in nats. ‡ fell back. Every composed column uses structural trimming and relative-information screening at 0.01; `structural_marginalization` alone matches `joint_laplace` on rich subjects and costs 0.53 / 1.30 / 6.05 ms on sparse ones.
<!-- ka-caption:end -->

<!-- ka-reading:start -->
- **`block_elimination` is the speed-up the target scenario needs,** and it is accurate here. At K = 60 it is 8–12× faster than `joint_laplace`, and within 0.005 nats on every subject. From K = 15 to 60 its cost grows 3.2–5.2×, while `joint_laplace`'s grows 14–18× (rich, sparse).
- **`structural_marginalization` pays off on sparse subjects** (2.4× at K = 60), where most doses follow the last sample.
- **Screening removes what the block carrier already ignores.** At thresholds ≤ 0.1 only groups with exactly zero own-occasion information are shrunk (unsampled doses). They shrink the searched width from 63 to 14 (rich) or 6 (sparse) without moving the value.
- **The normalized check defeats the purpose on this scenario.** Ka's effect persists through the central compartment across a 24 h interval. The carried curvature is 5.4–6.1% of the peak, so every subject exceeds the 0.01 tolerance and pays for block *and* joint, to buy ≤ 0.005 nats.
- **Both nats checks keep every Ka block result at 0.01 nats.** The lookahead check costs 2.51 ms against the block's 1.90 at rich K = 60, so composed is 9–11× faster than `joint_laplace` (22.2 ms). The full-width check costs about one `joint_laplace` iteration and grows like it (9.1 ms at rich K = 60), which leaves 2.4×.
<!-- ka-reading:end -->

### Relative-information threshold (K = 30)

![relative-information screening](assets/composed-threshold.png)

<!-- threshold-table:start -->
| threshold | rich: shrunk / Δ nats | sparse: shrunk / Δ nats |
|---:|---:|---:|
| 0 | 0 / −0.0004 | 0 / +0.0014 |
| 0.001 – 0.1 | 23 / −0.0004 | 18 / +0.0014 |
| 0.3 – 3 | 28 / +0.096 | 21 / +0.096 |
| 10 | 29 / +1.16 | 21 / +0.096 |
<!-- threshold-table:end -->

<!-- threshold-reading:start -->
A trough carries 0.155 of the prior precision and a 3h sample 0.27, against 7–12 for a rich day; shrinking the sparse samples costs ~0.1 nats per subject. The thresholds that are free here (≤ 0.1) are the same range [§4](#shrink_to_prior_mean-threshold-on-a-sparse-10-dose-regimen)'s IV evidence found cheap (0.002 nats at ratio ≈ 0.007, 0.4 at ≈ 0.9).
<!-- threshold-reading:end -->

### Which check is calibrated?

Each check is compared against the actual error it has to judge. That error is the composed block
attempt minus what the fallback would return: `joint_laplace` on the same trimmed, *screened*
subject, not unscreened `joint_laplace`. <!-- calibration-pin:start -->
The two differ only where screening pins a carry-over-only group (gap 36 h: 0.049 against 0.056).
<!-- calibration-pin:end --> The cases are the six Ka subjects and two IV clearance families:
occasion spacing, and an unsampled dose followed by off-profile data.

![check calibration](assets/composed-calibration.png)

![what each tolerance would do](assets/composed-check-sweep.png)

<!-- calibration-table:start -->
| check | tolerance | block results kept (of 20) | worst kept error | fell back although < 0.01 nats | kept although error above tolerance |
|---|---:|---:|---:|---:|---:|
| normalized | 0.0001 | 1 | 0.0000 | 12 | 0 |
| normalized | 0.001 – 0.01 | 3 | 0.0002 | 10 | 0 |
| normalized | 0.03 | 5 | 0.0086 | 8 | 0 |
| normalized | 0.1 | 13 | 0.0492 | 1 | 0 |
| normalized | 0.3 | 14 | 0.2474 | 1 | 0 |
| normalized | 1 | 20 | 0.2942 | 0 | 0 |
| full-width | 0.0001 | 2 | 0.0000 | 11 | 0 |
| full-width | 0.0003 | 4 | 0.0002 | 9 | 0 |
| full-width | 0.001 | 6 | 0.0010 | 7 | 0 |
| full-width | 0.003 | 10 | 0.0024 | 3 | 0 |
| full-width | 0.01 – 0.03 | 13 | 0.0093 | 0 | 0 |
| full-width | 0.1 | 16 | 0.0767 | 0 | 0 |
| lookahead-1 | 0.0001 | 2 | 0.0000 | 11 | 0 |
| lookahead-1 | 0.0003 | 4 | 0.0002 | 9 | 0 |
| lookahead-1 | 0.001 | 6 | 0.0010 | 7 | 0 |
| lookahead-1 | 0.003 | 10 | 0.0024 | 3 | 0 |
| lookahead-1 | 0.01 – 0.03 | 13 | 0.0093 | 0 | 0 |
| lookahead-1 | 0.1 | 16 | 0.0767 | 0 | 0 |
<!-- calibration-table:end -->

<!-- calibration-reading:start -->
- **The normalized check is not calibrated.** Ka subjects at a normalized value of 0.05–0.06 carry block errors of 0.0007–0.0043 nats; 24 h IV spacing at 0.31 carries 0.009; a 6h off-profile carry-over gap at 0.27 carries 0.25.
- **Both nats estimates are.** Below 0.1 nats they fall within about 24% of the actual error on every case with an error of at least 0.0005 nats, with the right sign, including the Ka subjects whose block value sits *below* joint (rich K=30). At every tolerance, neither check kept a result whose error exceeded that tolerance.
- **At large errors the estimates are conservative.** Where the block error is 0.1–0.5 nats (short off-profile gaps), the second-order estimate overshoots it by up to 3.2× (0.63 against 0.20 at 18h). It reads as further off, never nearer.
- **Lookahead-1 is as good as full-width here.** Every row of its sweep is identical. On Ka it misses carry-over two doses back, which is a 0.007 normalized tail sensitivity (reported by the pass itself). That moves its estimate by ≤ 0.0002 nats. On 12h IV spacing the tail is 0.085 and the estimate is 0.0755 against 0.0767.
<!-- calibration-reading:end -->

### Off-profile robustness

Three IV occasions 12 h apart (the spacing case above), with every observation scaled away from the
model's profile. The block search runs along either of two directions (below); both look for the
same zero of the truncated gradient `F`.

<!-- off-profile-table:start -->
| observations | `joint_laplace` | block, arrow direction | block, Jacobian direction | composed (lookahead check), arrow / Jacobian |
|---|---|---|---|---|
| × 0.2 | 8 it, 0.09 ms | **failed by name** (no Laplace term; LineSearchExhausted after 1 it) | converged, 15 it, +0.112 | fell back (block stopped), 0.29 ms / estimate 0.114, fell back, 0.43 ms |
| × 0.3 | 8 it, 0.12 ms | **failed by name** (no Laplace term; LineSearchExhausted after 1 it) | converged, 15 it, +0.192 | fell back (block stopped), 0.32 ms / estimate 0.194, fell back, 0.46 ms |
| × 0.5 | 7 it, 0.12 ms | converged, 14 it, +0.304 | converged, 8 it, +0.304 | estimate 0.304, fell back, 0.31 ms / estimate 0.304, fell back, 0.27 ms |
| × 0.7 | 6 it, 0.09 ms | converged, 13 it, +0.256 | converged, 8 it, +0.256 | estimate 0.255, fell back, 0.24 ms / estimate 0.255, fell back, 0.22 ms |
| × 1 | 6 it, 0.07 ms | converged, 11 it, +0.077 | converged, 7 it, +0.077 | estimate 0.0755, fell back, 0.22 ms / estimate 0.0755, fell back, 0.20 ms |
| × 1.5 | 8 it, 0.08 ms | **stopped** (2 it, +24.5) | converged, 9 it, +1.681 | fell back (block stopped), 0.29 ms / estimate 1.46, fell back, 0.21 ms |
| × 2 | 9 it, 0.09 ms | **stopped** (3 it, +41.3) | converged, 12 it, +7.082 | fell back (block stopped), 0.31 ms / estimate 5.68, fell back, 0.25 ms |
| × 3 | 10 it, 0.10 ms | **stopped** (3 it, +304.2) | converged, 18 it, +14.0 | fell back (block stopped), 0.31 ms / estimate 9.21, fell back, 0.34 ms |
| × 5 | 12 it, 0.12 ms | **stopped** (8 it, +40.5) | converged, 17 it, +7.609 | fell back (block stopped), 0.38 ms / estimate 5.69, fell back, 0.35 ms |
<!-- off-profile-table:end -->

<!-- off-profile-reading:start -->
Every composed run returns the `joint_laplace` value (difference 0 at every scale), and records why it fell back. The arrow direction fails by name at × 0.2, 0.3 (the block's conditional Hessian has no Cholesky factor where its search ended, so the block has no Laplace term, issue #276), converges at × 0.5, 0.7, 1 to the Jacobian direction's value, and stops short of a mode at × 1.5, 2, 3, 5. Its behaviour at these scales moved with the whitened mode searches (`4154b5ac`, issue #280) and the no-Laplace-term rule (`638ec9ef`, issue #276); the composed treatments, which fall back to `joint_laplace`, are unchanged, so this is a property of the arrow search direction alone, not a change in what the production policy returns (the Jacobian direction is the production one).
<!-- off-profile-reading:end -->

**What stalled, and why.** The arrow direction steps along `H_trunc⁻¹F`, where `H_trunc` is the truncated
Hessian. `H_trunc` is not `F`'s Jacobian, because each kappa also moves the *next* occasion's
records through carry-over in the prediction values. Off-profile the residual-weighted cross terms
dominate, and `H_trunc⁻¹F` stops being a descent direction for `‖F‖`. At × 0.2 the truncated Hessian
is indefinite at the start, and no step along it lowers `‖F‖` at all. Two mechanisms
handle this.

**Fail fast.**

<!-- failfast:start -->
A gradient-norm search stops with `LineSearchExhausted` once backtracking passes `2⁻²⁰`; it never force-accepts a step. The composed fallback then costs 0.29–0.38 ms, 3–4× `joint_laplace`.
<!-- failfast:end -->

**`BlockSearchDirection::LookaheadJacobian`.** The step is `J⁻¹F`, where `J` is `F`'s Jacobian from a
lookahead-1 pass (dual width `q + 2r`). It keeps `F` itself, and so the root, the mode and the
Laplace value, exactly. It converges on every scale above.

**Converging does not rescue these subjects.**

<!-- converge:start -->
`F` has a root at every scale (confirmed independently with finite-difference Levenberg–Marquardt, an ablation run no report holds). But off-profile that root sits 0.1–14 nats from `joint_laplace`, so the nats check rightly rejects it. The Jacobian direction's value is that the *calibrated* check decides, with an estimate of the error (within 2% below 0.3 nats), rather than a non-convergence. It costs about the same as failing fast.
<!-- converge:end -->

**Globalization the Jacobian direction needs.** Both mechanisms were checked by removing them, and
each is required at × 0.2:

- the step is damped (`J + λI`) until `Fᵀs > 0`, where `s` is the step;
- a step is accepted when it lowers either `‖F‖` or the NLL.

Without these, the Newton step from zero heads to a spurious minimum of `‖F‖` (an ablation run no report holds), the same one Levenberg–Marquardt finds from zero.

**A prior trust region bounds the first steps.** The estimating equation has more than one root on
sparse data at large `π`. An unbounded Jacobian step out of the prior mean could jump into a far
root's basin in a single iteration, converge there, and be *kept*: the nats checks estimate the error
local to whatever root was reached, so at a far root their estimate is small and wrong (§6 measures the
population offset built from such subjects). Each block step is therefore bounded by one
prior standard deviation per coordinate, doubling after every step the line search accepts in full —
so the off-profile modes above, tens of standard deviations out, are still reached in a few
iterations, by walking rather than jumping. The bound moves no accepted value elsewhere (checked by ablation; no
report holds it).

**Cost on the Ka regimen.** Both directions on the same designs:

<!-- ka-cost-table:start -->
| design | K | `joint_laplace` (ms) | block, arrow / Jacobian | composed (lookahead check), arrow / Jacobian |
|---|---:|---:|---:|---:|
| rich | 15 | 1.60 | 0.60 / 0.47 | 0.71 / 0.59 |
| sparse | 15 | 0.82 | 0.33 / 0.43 | 0.33 / 0.37 |
| rich | 30 | 3.52 | 0.86 / 1.02 | 1.14 / 1.27 |
| sparse | 30 | 2.90 | 0.73 / 0.85 | 0.63 / 0.63 |
| rich | 60 | 22.2 | 1.90 / 2.23 | 2.51 / 2.69 |
| sparse | 60 | 14.5 | 1.70 / 1.84 | 1.38 / 1.31 |
<!-- ka-cost-table:end -->

<!-- ka-cost-reading:start -->
Where both directions converge they reach the same Laplace value to within 6e-10 nats. The Jacobian direction's wider pass costs up to 1.3× per iteration, and it saves iterations on 3 of 6 cases. K = 60 timings: minimum of 1 run(s), machine-dependent. The Jacobian direction leaves composed 8–11× faster than `joint_laplace` at K = 60.
<!-- ka-cost-reading:end -->

### Every-dose Ka on the large-scale cohort (K = 181)

This is the acceptance scenario for "no fuss" IOV. An analyst adds an occasion-level `KAPPA_KA` block
that re-rolls at every dose (`π = 0.3`) to the #16 cohort's truth model
([`validation/large_scale`](../large_scale/README.md)): 300 subjects, 181 once-daily oral doses each.
That gives `K = 181` and a latent width of 184 per subject. Every treatment runs on every subject at
the truth fixed effects (population fitting under IOV is
[`validation/iov_fitting/`](../iov_fitting/README.md)). Two data variants:

- **as is:** the checked-in observations, simulated with no IOV (true `π = 0`);
- **resimulated:** the same subjects, doses and sample times, with every observation redrawn from
  the truth model plus every-dose `KAPPA_KA` at `π = 0.3` and deterministic combined noise.

<!-- ls-intro:start -->
Generated by `cargo run -p mantra-engine --example iov_large_scale_ka_evidence`. `just validation` runs the smoke slice (one rich Study 1 subject and one sparse Study 3 subject, single-threaded, [`reports/large_scale_ka_smoke.json`](reports/large_scale_ka_smoke.json)). `just iov-large-scale-ka-full` runs all 300 subjects in both variants across 14 threads ([`reports/large_scale_ka_full.json`](reports/large_scale_ka_full.json), 1 minutes). Settings are evidence values, not Gate 1 defaults: structural trimming, relative-information screening at 0.01, and a 0.01-nat check tolerance. Every error and non-convergence stays in the counts.
<!-- ls-intro:end -->

![smoke slice](assets/large-scale-ka-smoke.png)

<!-- ls-smoke-table:start -->
| subject | data | `joint_laplace` (ms) | block, arrow / Jacobian (ms) | composed (lookahead check), Jacobian (ms) | `structural_marginalization` (ms) |
|---|---|---:|---:|---:|---:|
| SUBJ-001 (Study 1, 19 samples) | as is | 266 | 9 / 7 (−0.014) | 324 ‡ (+0.003) | — |
| SUBJ-151 (Study 3, 2 samples) | as is | 176 | 7 / 7 (−0.004) | 6 (−0.004) | 97 (exact) |
| SUBJ-001 | resimulated | 250 | 7 / 7 (−0.001) | 9 (−0.001) | — |
| SUBJ-151 | resimulated | 260 | 7 / 7 (−0.006) | 6 (−0.006) | 143 (exact) |
<!-- ls-smoke-table:end -->

<!-- ls-smoke-reading:start -->
Single-threaded wall time per subject, `laplace_nll − joint_laplace` in nats in parentheses, ‡ fell back. On SUBJ-001 as is the block result is 0.0177 nats below the screened fallback, and the lookahead estimate says 0.0161, so it is rejected at 0.01 nats and composed pays for the full-width path.
<!-- ls-smoke-reading:end -->

**Full cohort, composed with the lookahead check.** Wall times were measured with the subjects running in parallel, which inflates every strategy against its single-threaded time. Compare them only within the run.

<!-- ls-cohort-table:start -->
| study | data | block kept, Jacobian direction | fell back (Jacobian) | block kept, arrow direction | fell back (arrow) | median ms, Jacobian (joint) |
|---|---|---:|---|---:|---|---:|
| 1 (rich, 50) | as is | 26 | 24 estimate | 22 | 22 estimate, 6 failed | 41 (609) |
| 2 (troughs, 100) | as is | 99 | 1 not converged | 96 | 4 failed | 13 (493) |
| 3 (sparse, 150) | as is | 148 | 2 estimate | 143 | 2 estimate, 5 failed | 8 (388) |
| 1 (rich, 50) | resimulated | 36 | 14 estimate | 36 | 14 estimate | 13 (571) |
| 2 (troughs, 100) | resimulated | 100 | none | 100 | none | 13 (486) |
| 3 (sparse, 150) | resimulated | 149 | 1 estimate | 149 | 1 estimate | 9 (362) |
<!-- ls-cohort-table:end -->

![cost by study](assets/large-scale-ka-cost.png)

Against the expectations stated before the measurement:

<!-- ls-cohort-reading:start -->
- **`joint_laplace` costs about a second per subject evaluation.** Not at this revision: the single-threaded smoke slice takes 176–266 ms per subject (the expectation was set when it took about a second). With every strategy in the same parallel run, the population takes 145 s (as is) or 140 s (resimulated) of summed per-subject time.
- **`block_elimination` would be 50–100× faster.** Not at this revision: 26–39× single-threaded (7–9 ms), because `joint_laplace` got faster while the block search did not. Its search width stays at `q + r = 4` (`q + 2r = 5` for the Jacobian). Summed over the population, composed with the Jacobian direction takes 20 s against 145 s (7×, as is) and 12 s against 140 s (11×, resimulated). The remaining time is almost all the fallbacks.
- **Nearly every occasion's Ka information sits far below `1/π²`.** Confirmed: 44,988 of 46,492 occasions on the trimmed subjects fall below relative information 0.01, and 99.7% below 1. Only Study 1's rich days and a few near-dose samples reach it (maximum 11.7). Screening at 0.01 changes the value by less than 0.02 nats on any subject, but those changes add up to +0.61 (as is) and +0.38 nats (resimulated) over the population.
- **`structural_marginalization` mainly helps Study 3.** Confirmed: 1.7–1.8× median on Study 3, 1.2× on Study 2, and exact everywhere.
- **The truncation suits Ka because absorption completes before the next dose.** Only partly. The kept block errors are small (median |error| 0.002–0.003 nats on Studies 2–3), but they accumulate over switches. On rich Study 1 subjects the median |error| is 0.0088 (as is) and 0.0064 (resimulated), with p90 0.023 and 0.015. It is usually negative.
<!-- ls-cohort-reading:end -->

<!-- ls-cohort-calibration:start -->
**Calibration holds at K = 181.** On converged block results with `0.002 < |error| < 0.1` nats, the lookahead estimate's median relative error is 5% and its p90 is 18–19%. It differs from the full-width estimate by 0.0002 nats at the median (at most 0.006), and its tail indicator (carry-over two doses back) has median 0.021 and maximum 0.15. The misclassifications all sit at the tolerance:

- **kept although above 0.01 nats:** 1 subject as is (actual 0.0108, estimated 0.0071) and 3 resimulated (0.0101–0.0125);
- **fell back although within tolerance:** 2 in all: SUBJ-020 as is (actual 0.0099, lookahead estimate 0.0104, full-width estimate 0.0107, Newton decrement 0.0000); SUBJ-154 resimulated (actual 0.0025, lookahead estimate 0.0109, full-width estimate 0.0109, Newton decrement 0.0134).

Far from tolerance the estimate still rejects, but it can undershoot badly. On SUBJ-038 (as is), the Jacobian search converged to a root 0 nats from the fallback, and the estimate read 0.01.
<!-- ls-cohort-calibration:end -->

![calibration](assets/large-scale-ka-calibration.png)

![Ka information](assets/large-scale-ka-information.png)

<!-- ls-cohort-sum:start -->
Summed over all subjects, composed with the Jacobian direction moves the population objective by +0.19 nats (as is, 1104.6 total) and −0.02 (resimulated, 918.5 total).
<!-- ls-cohort-sum:end -->

**Search safeguards this cohort requires.** None of them changes a number in §2–§5.

- **Roundoff slack in the screened full-width search** (the composed fallback, and
  `shrink_to_prior_mean`), the slack `linearized_kappa` uses. Without it, near convergence the exact
  Newton step is rejected because the recomputed NLL rises by roundoff, the step is halved many
  times per iteration, and every trial is a 184-wide pass: an order of magnitude slower than
  `joint_laplace` on SUBJ-001 (an ablation; no report holds it).
- **The screened block search uses the unscreened search's merit.** Under the gradient-norm merit,
  used whenever screening pinned a coordinate, the Jacobian direction stops at iteration 0 on tens of
  subjects, including on-profile ones (an ablation; no report holds it).
- **A revisit guard on the either-or merit.** Accepting a step that lowers either `‖F‖` or the NLL
  takes an exact three-step cycle on as-is SUBJ-052 until the
  iteration limit; a step that returns to an accepted (`‖F‖`, NLL) pair within 1e-6 relative is
  refused. Two stronger guards were rejected: a Fletcher–Leyffer filter, and requiring a record-low
  NLL. Both break convergence on the × 0.2 off-profile subjects, whose search must pass back above
  earlier values.

<!-- ls-safeguards:start -->
With these, composed with the Jacobian direction fails to converge on 0 subjects as is and on 0 resimulated (0 errors in both); without them it failed on tens of subjects (an ablation at `a468dc8d`; no report holds the without-safeguard counts).
<!-- ls-safeguards:end -->

## 6. Variance components: ω and π recovery, identifiability, and π → 0 (RQ2–RQ4)

Everything above evaluates the objective at fixed variance components. This section estimates them.

**The estimator is a research estimator, not production fitting.** θ and σ stay at truth, and only
`(log ω, log π)` is searched, by a bounded Nelder–Mead over the population sum of per-subject
occasion-aware Laplace NLLs (`mantra_engine::occasion_population::evaluate_population_occasion_aware`).
`π` is bounded below by `π_min = 1e-3`, because `Π` must be positive definite; an estimate there is
recorded as a boundary hit and stays in every denominator. Fitting with a `Π` block — outer
gradients, its own chart — is [`validation/iov_fitting/`](../iov_fitting/README.md). Treatments: `joint_laplace`, and composed (structural trimming,
relative-information screening at 0.01, `block_elimination` along the lookahead Jacobian with the
lookahead-1 nats check) at nats tolerances 0.01 and 0.1. Evidence settings, not Gate 1 defaults.

<!-- vc-intro:start -->
Generated by `cargo run -p mantra-engine --example iov_variance_component_evidence`; `just validation` runs the smoke slice inline (8 s, [`reports/variance_components_smoke.json`](reports/variance_components_smoke.json)), `just iov-variance-components-full` the full design grid (5 min; its recovery cells are the sparse designs at `π_true ∈ {0, 0.3}`, 20 replicates each), and `just iov-variance-components-cohort` the same profile on the #16 cohort at K = 181 (4 min). Checked by `validation/scripts/verify_iov_variance_components.py`.
<!-- vc-intro:end -->

### The exact control: a model linear in eta and kappa

`dA/dt = RATE + ETA + KAPPA` with additive error makes the marginal likelihood exactly Gaussian, so
Laplace is exact and any disagreement is a defect, not an approximation. The independent reference is
`mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik`, a dense
`N(m, diag(σ²) + Z G Zᵀ)` factored by Gaussian elimination with partial pivoting; `Z` is derived from
the event times alone and checked against the kernel itself (below).

<!-- vc-control:start -->
- `joint_laplace` equals the exact marginal at every `(ω, π)` tried, to **8e-11 nats**.
- Both searches return the same minimizer: `ω̂ = 0.090523`, `π̂ = 0.130283` (12 subjects, K = 4).
- The composed treatment differs by up to **0.58 nats**, entirely at `π = π_min`, where relative screening pins every kappa. That is screening cost, not Laplace error — see π → 0 below.
- The hand-built design matrix `Z` agrees with the kernel's own sensitivities to 3.7e-13 (max mismatch).
<!-- vc-control:end -->

![variance-component profiles](assets/variance-components-profiles-full.png)

### Laplace variance-component bias against the 3D oracle (K = 2)

<!-- vc-oracle-intro:start -->
8 subjects, κ on Ka, rich sampling, profiled in π at ω = truth against the independent 3D quadrature oracle.
<!-- vc-oracle-intro:end -->

<!-- vc-oracle-table:start -->
| π | oracle NLL | `joint_laplace` | Laplace − oracle |
|---|---:|---:|---:|
| 0.10 | 75.5004 | 75.5476 | +0.047 |
| 0.20 | 70.7913 | 70.9286 | +0.137 |
| 0.30 | 70.2329 | 70.5014 | +0.268 |
| 0.45 | 72.1012 | 72.5878 | +0.487 |
<!-- vc-oracle-table:end -->

<!-- vc-oracle-reading:start -->
Laplace sits **above** the exact marginal, and the gap grows with π — about 0.03 nats per subject at π = 0.3. It grows fast enough to matter for a *profile*, but it is monotone in π over this range, so both profiles put their minimum at the same grid point (π = 0.3). A bias that is monotone in π shifts `π̂` less than its size suggests; the full grid quantifies that with replicates.
<!-- vc-oracle-reading:end -->

### π → 0

<!-- vc-continuity-intro:start -->
The occasion-aware objective must approach the eta-only objective of the same model without its occasion block. It does, with a gap that shrinks like π² (16 doses, rich, 24 subjects, ω at truth; the eta-only value is 1662.8454):
<!-- vc-continuity-intro:end -->

<!-- vc-continuity-table:start -->
| π | `joint_laplace` − eta-only | composed (0.01 nats) − eta-only |
|---|---:|---:|
| 0.1 | −168.354 | −168.292 |
| 0.03 | −23.955 | −23.932 |
| 0.01 | −2.841 | **+0.742** |
| 0.003 | −0.258 | **+0.067** |
| 0.001 | −0.029 | **+0.007** |
<!-- vc-continuity-table:end -->

**`joint_laplace` is continuous into the boundary; the composed treatment is not, and the reason is
the screening rule.** Screening pins a kappa when `data_information / (Π⁻¹)_ll < threshold`, and
`(Π⁻¹)_ll = 1/π²`, so as π falls *every* kappa is screened. Below π ≈ 0.01 the composed objective
therefore turns positive: it is the eta-only objective plus the pinning cost, when the exact value is
below it. A relative screening threshold is scale-free in the data but not in π, which is exactly
where a fit searching towards a small π̂ would be misled: the same rule that makes screening free at
π = 0.3 breaks the π → 0 limit.

<!-- vc-gate1-note:start -->
**Gate 1 replaced this rule.** §2–§6 are measured under the relative rule; Gate 1 chose `ScreeningRule::EstimatedNats`, and §7 runs both over this π grid: the nats rule holds π = 0.01 to +0.003 nats of `joint_laplace` where the relative rule is +3.58, and agrees with it at π ≥ 0.03.
<!-- vc-gate1-note:end -->

### Identifiability: information in (log ω², log π²)

<!-- vc-information-intro:start -->
Central differences of the population `joint_laplace` NLL at truth (π = 0.3, 24 subjects, κ on Ka), with two step sizes reported for agreement.
<!-- vc-information-intro:end -->

<!-- vc-information-table:start -->
| design | eigenvalues | condition | ω–π correlation | individually ill-conditioned |
|---|---|---:|---:|---:|
| K = 4, rich | 9.87, 27.05 | 2.7 | +0.000 | 0 of 24 |
| K = 4, sparse | 10.20, 10.39 | 1.0 | +0.004 | 0 of 24 |
| K = 16, rich | 10.02, 112.28 | 11.2 | −0.001 | 1 of 24 |
| K = 16, sparse | 10.26, 42.93 | 4.2 | −0.001 | 0 of 24 |
<!-- vc-information-table:end -->

<!-- vc-information-reading:start -->
- **ω and π are essentially orthogonal in this parameterization**, on every design tried: |correlation| ≤ 0.004. The ω–π confounding RQ3 asks about does not appear where κ sits on a *different* parameter from η; the full grid also runs κ on the same parameter as η, which is where it should appear if it does.
- **π's information grows with K, ω's does not.** The smallest eigenvalue is ω's and stays ~10 (24 subjects); the largest is π's and scales with the number of occasions and with sampling density.
<!-- vc-information-reading:end -->
![(log ω², log π²) information](assets/variance-components-information-full.png)

- **Individual subjects are far weaker than the pooled information**, which is the point of RQ3: the
  per-subject 2×2 contributions are plotted alongside, and a subject can be ill-conditioned while the
  population is not.

### The composed objective is not smooth in π

<!-- vc-smooth-intro:start -->
9-point π profiles on one dataset (16 doses, sparse, 24 subjects), as offsets from `joint_laplace`:
<!-- vc-smooth-intro:end -->

<!-- vc-smooth-table:start -->
| nats tolerance | max abs offset | largest jump between neighbouring π |
|---|---:|---:|
| 0.01 | 0.76 | 0.71 |
| 0.1 | 70.88 | 70.90 |
<!-- vc-smooth-table:end -->

<!-- vc-smooth-reading:start -->
- At **small π** both tolerances carry the screening cost above (0.72–0.77 nats at π ≤ 0.07).
- At **large π** the 0.1 tolerance keeps block results that are 15–71 nats wrong. Those are *far roots* of the estimating equation: with the prior trust region (§5) the search reaches them only on a few subjects, and the lookahead-1 estimate at them is above the 0.01 tolerance at this scale and below 0.1. **The nats tolerance is part of the guard against far roots**, but only part: on 60 subjects the 0.01 tolerance keeps one too (+16.2 nats at π = 0.7, below). A per-subject tolerance cannot bound a population objective's error, and nothing here bounds *which root* the search reports.
- Either way the population objective moves discontinuously in π as subjects switch carrier, so an outer search over it cannot assume smoothness.
<!-- vc-smooth-reading:end -->

### Recovery (simulation–estimation)

![ω and π recovery](assets/variance-components-recovery-full.png)

<!-- vc-recovery-intro:start -->
The smoke slice runs 2 replicates of one design (K = 4, rich, κ on Ka, 24 subjects); the full grid runs 20 per cell across both κ placements and K ∈ {4, 16}, sparse sampling, at π_true ∈ {0, 0.3}. Each replicate also fits ω alone under the misspecified IIV-only model, and reports `LRT = 2 (NLL_IIV − NLL_IOV)`.
<!-- vc-recovery-intro:end -->

<!-- vc-recovery-smoke:start -->
- **π_true = 0.3:** `π̂ = 0.274 and 0.290`; `ω̂ = 0.235 and 0.309` against ω_true = 0.3. The IIV-only fit absorbs almost nothing into ω (`ω̂_IIV = 0.238, 0.302`), and the LRT is 144 and 207 — IOV of this size is not subtle.
- **π_true = 0:** `π̂` lands on the boundary in one replicate and at 0.057 in the other (the bound is 0.001), with LRT 0.00 and 0.81 — consistent with the 50:50 χ²₀:χ²₁ mixture the boundary implies, which the full grid tests properly.
- **Treatments agree with each other far better than either agrees with truth**: composed at 0.01 nats and `joint_laplace` return `π̂` within 0.0001 of each other at π_true = 0.3, at about the same cost here (0.25–0.50 s per estimate; the speed-up is a K = 181 property, §5). The exception is again small π: at π_true = 0 the screening cost keeps composed's `π̂` off the boundary (0.017 against 0.001 in the replicate where `joint_laplace` is on the boundary).
<!-- vc-recovery-smoke:end -->

### The full grid (`just iov-variance-components-full`)

<!-- vc-grid-intro:start -->
Every section above at 60 subjects, plus simulation–estimation over the sparse designs at `π_true ∈ {0, 0.3}`, 20 replicates each, for all three treatments. Reported as mean ± sd over replicates (`ω_true = 0.3`).
<!-- vc-grid-intro:end -->

<!-- vc-grid-table:start -->
| design | π_true | `joint_laplace` ω̂ | π̂ | at the π bound | composed 0.01 π̂ | IIV-only ω̂ |
|---|---:|---:|---:|---:|---:|---:|
| κ on CL, K = 4 | 0 | 0.302 ± 0.022 | 0.015 ± 0.017 | 10/20 | 0.018 ± 0.019 | 0.303 ± 0.022 |
| κ on CL, K = 4 | 0.3 | 0.315 ± 0.037 | 0.300 ± 0.028 | 0/20 | 0.300 ± 0.028 | **0.376 ± 0.026** |
| κ on CL, K = 16 | 0 | 0.306 ± 0.031 | 0.007 ± 0.006 | 8/20 | 0.003 ± 0.004 | 0.306 ± 0.031 |
| κ on CL, K = 16 | 0.3 | 0.296 ± 0.031 | 0.296 ± 0.008 | 0/20 | 0.296 ± 0.008 | 0.307 ± 0.031 |
| κ on Ka, K = 4 | 0 | 0.290 ± 0.040 | 0.033 ± 0.035 | 10/20 | 0.033 ± 0.035 | 0.290 ± 0.040 |
| κ on Ka, K = 4 | 0.3 | 0.290 ± 0.031 | 0.290 ± 0.022 | 0/20 | 0.290 ± 0.022 | 0.291 ± 0.031 |
| κ on Ka, K = 16 | 0 | 0.291 ± 0.025 | 0.017 ± 0.028 | 15/20 | 0.028 ± 0.031 | 0.291 ± 0.025 |
| κ on Ka, K = 16 | 0.3 | 0.299 ± 0.020 | 0.274 ± 0.013 | 0/20 | 0.275 ± 0.014 | 0.298 ± 0.020 |
<!-- vc-grid-table:end -->

<!-- vc-grid-reading:start -->
- **π is recovered, with a small downward bias that grows with K on the Ka designs** (0.274 ± 0.013 at K = 16 against a truth of 0.3; 0.290 at K = 4). On the CL designs it is unbiased to within the replicate sd. ω̂ is within one sd of truth everywhere.
- **IIV-only misspecification inflates ω only where κ shares η's parameter.** With κ on CL at π_true = 0.3, the IIV-only fit returns ω̂ = 0.376 against a truth of 0.3 — it absorbs the occasion variance. With κ on Ka it returns 0.291, i.e. nothing: the misspecified model cannot absorb variability the structure does not let it reach. That is the RQ2 answer, and it is structural, not statistical.
- **At π_true = 0 the estimate sits on or near the boundary**, with 8–15 of 20 replicates at the bound and a median LRT of 0.06 at most — the point mass the 50:50 χ²₀:χ²₁ mixture predicts. Where IOV is real the median LRT is 90 (Ka, K = 4) to 4522 (CL, K = 16).
- **The treatments agree with each other to the third decimal of π̂** at π_true = 0.3 (largest difference of means 0.0006); at π_true = 0 screening keeps composed off the boundary, most at Ka, K = 16 (0.028 against 0.017).
- **Failed evaluations stay in the tallies** (`tally.failed_evaluations`): κ on CL, K = 16 at π_true = 0.3: 10 estimates, 18 evaluations. A search that tried such a point still finished at a finite objective. What the failed subjects said: "numerical failure: the block's conditional Hessian is not positive definite where its mode search ended (IterationLimit after 100 iterations), so the block has no Laplace term".
<!-- vc-grid-reading:end -->

<!-- vc-confounding:start -->
**ω–π confounding appears exactly where the placement predicts it.** The asymptotic correlation is −0.08 (K = 4, rich) and −0.14 (K = 4, sparse) with κ on CL, against |correlation| ≤ 0.006 with κ on Ka, and it weakens as K grows (−0.017 at K = 16 sparse). The κ-on-CL designs are also the ones with individually indefinite subjects (1–3 of 60). So RQ3's confounding is real but mild, and it is a property of where the occasion effect sits, not of IOV as such.
<!-- vc-confounding:end -->

<!-- vc-farroot:start -->
**A far root survives the 0.01 tolerance at this scale.** On the 41-point profile (60 subjects, K = 16 sparse) the composed offset from `joint_laplace` reaches **+16.2 nats at π = 0.7** at the 0.01 tolerance and **+71.3 at π = 0.57** at 0.1, with 1.6–2.3 nats of screening cost at π ≤ 0.07. A per-subject nats tolerance bounds neither the population error nor which root the block search reports, and §5's trust region narrows the problem without removing it.
<!-- vc-farroot:end -->

<!-- vc-guard-resolved:start -->
**Gate 1 resolved this with the mode guard**, not with a population-level statement: §7 shows the far root sits 3.64 prior standard deviations from the prior mean, and that rejecting block modes beyond 3 brings this same +7.7 nats to +0.11. A population budget does *not* help here — the far root's own estimated error is small by construction (0.10 nats after the budget, offset still +7.7) — which is why the budget and the mode guard are both in the production policy and neither replaces the other.
<!-- vc-guard-resolved:end -->

<!-- vc-oracle-limit:start -->
**The oracle's own limit.** At 24 subjects and 64 quadrature intervals the K = 2 profile agrees with `joint_laplace` to +0.14…+1.45 nats over π ∈ [0.1, 0.5] (both minimized at π = 0.25), but at π = 0.05 the oracle sits 0.14 nats *above* Laplace, where the posterior is far narrower than the prior window the quadrature samples. Below π ≈ 0.1 the oracle, not Laplace, is the less trustworthy of the two.
<!-- vc-oracle-limit:end -->

### The K = 181 cohort (`just iov-variance-components-cohort`)

<!-- vc-cohort-intro:start -->
The same profile on the #16 cohort: 300 subjects, every-dose `KAPPA_KA`, at the truth θ and Ω, for the checked-in data (true `π = 0`) and for the same design resimulated with `π = 0.3`.
<!-- vc-cohort-intro:end -->

![K = 181 cohort profiles](assets/variance-components-cohort.png)

<!-- vc-cohort-table:start -->
| π | as is: joint | composed 0.01 | composed 0.1 | resimulated: joint | composed 0.01 | composed 0.1 |
|---|---:|---:|---:|---:|---:|---:|
| 0.001 | 1067.372 | +0.005 | +0.005 | 1491.183 | +0.019 | +0.019 |
| 0.01 | 1067.274 | +0.286 | +0.286 | 1489.619 | +1.011 | +1.011 |
| 0.03 | **1066.626** | +0.962 | +0.962 | 1477.568 | +1.535 | +1.535 |
| 0.1 | 1066.737 | **+0.078** | **+0.078** | 1394.706 | +0.144 | +0.132 |
| 0.2 | 1078.974 | +0.067 | −0.012 | failed | n/a | n/a |
| 0.3 | 1104.625 | +0.190 | +0.001 | **1302.665** | **+0.383** | **+0.306** |
| 0.45 | 1177.309 | +0.604 | +35.344 | 1339.808 | −0.506 | +45.990 |
<!-- vc-cohort-table:end -->

Bold marks each profile's own minimum over the grid. Composed columns are offsets from that variant's
`joint_laplace`.

<!-- vc-cohort-reading:start -->
- **The truth is recovered where there is IOV.** The resimulated profile's minimum is at π = 0.3 for every treatment, and `joint_laplace`'s π = 0.3 value, 1104.6 on the as-is data, reproduces the population total the K = 181 cohort evidence of §5 recorded independently (1104.6).
- **With no IOV in the data, `π̂` is not 0.** The as-is profile bottoms at π = 0.03 rather than at its 0.001 bound. The cohort has 46,492 occasions, nearly all of them nearly uninformative, and a small positive π̂ fits their noise — the RQ4 risk this scenario was flagged for.
- **The screening rule moves the minimum.** Composed's as-is profile bottoms at π = 0.1, not 0.03, because its screening bias peaks (+0.96 nats) exactly where `joint_laplace`'s minimum is: at π = 0.03 relative information straddles the 0.01 threshold, so a large share of the 181 occasions per subject are pinned. Below and above that the bias falls away (+0.005 at π = 0.001, +0.07 at π = 0.2). A rule that is free at π = 0.3 shifts `π̂` by a factor of three near zero. **Gate 1's nats screening rule puts the minimum back at π = 0.03** and cuts that peak bias to +0.096 — §7 runs the same profile.
- **Cost.** Each `joint_laplace` profile costs 1 min (14 threads); composed costs 7 s (as is) and 10 s (resimulated) at 0.01 nats and 4 s and 4 s at 0.1 — **7–19× faster** over the whole profile, with no point worse than 46.0 nats except where the reference itself failed (below).
- **`joint_laplace` is not an infallible reference.** π = 0.2 resimulated: 1 subject could not be evaluated at all (`failed_subjects` 1, `non_converged_subjects` 0 (`SUBJ-118`: "numerical failure: the block's conditional Hessian is not positive definite where its mode search ended (IterationLimit after 100 iterations), so the block has no Laplace term")), so the point has no objective and no offset, and composed's 1319.90 stands alone. Profile points record their reference's failure, and `verify_iov_variance_components.py` compares a composed value with its reference only where the reference has an objective, and tolerates a composed value below it only where the reference did not converge.
- **The eta-only baseline carries its own caveat:** on this cohort 0 (as is) and 0 (resimulated) of 300 eta-only searches do not converge under the default policy, so the `π = 0` comparison value (1067.373 as is) is looser than the occasion-aware profile points, which converge everywhere except the points noted above. (`PopulationEvaluation::failed_subjects` counts unconverged searches plus hard failures; the two counts are equal here, so there were no hard failures, and every subject is in the objective.)
<!-- vc-cohort-reading:end -->

## 7. Decision Gate 1: the guards, and the chosen policy

Everything above measures mechanisms. This section is the gate itself: what the three open choices
cost, and what `ComposedLatentTreatmentPolicy::production()` was set to as a result. The four guards
and their derivations are in [`STRATEGIES.md`](STRATEGIES.md#decision-gate-1s-four-guards); the
choices and the reasoning are in
[`STRATEGIES.md`](STRATEGIES.md#decision-gate-1--decided).

Generated by the same two examples as §5 and §6 — `iov_variance_component_evidence`'s `guards` and
`continuity` sections, and `iov_large_scale_ka_evidence`'s `composed_per_switch_tolerance` and
`composed_gate1_default` strategies — so every number here sits beside the evidence it replaces. <!-- g1-smoke-note:start -->
The smoke slices run inline in `just validation` (`guards` 0.28 s, `continuity` 0.24 s); the tables below are the on-demand `--mode full` runs.
<!-- g1-smoke-note:end -->

The π → 0 and guard claims below are checked, not just recorded:
`validation/scripts/verify_iov_variance_components.py` asserts that the nats screening rule is never
further from `joint_laplace` than the relative rule, that the tightest swept mode guard bounds the
population offset where an unguarded run is more than a nat out, and that the budget brings the
population estimate within itself whenever it re-runs anything.

### The screening rule, and the π → 0 limit

<!-- g1-screening-intro:start -->
Sixteen doses, rich, 60 subjects, ω at truth; the occasion-aware objective against the eta-only objective of the same model without its occasion block (4117.0009). The two screening columns differ in nothing but which coordinates screening pinned.
<!-- g1-screening-intro:end -->

<!-- g1-screening-table:start -->
| π | `joint_laplace` − eta-only | relative − eta-only | **nats** − eta-only | relative − joint | **nats** − joint |
|---|---:|---:|---:|---:|---:|
| 0.1 | −435.409 | −435.270 | −435.270 | +0.139 | +0.139 |
| 0.03 | −63.299 | −63.238 | −63.238 | +0.060 | +0.060 |
| 0.01 | −7.554 | +1.889 | −7.546 | +9.443 | +0.008 |
| 0.003 | −0.686 | +0.170 | −0.389 | +0.856 | +0.297 |
| 0.001 | −0.076 | +0.019 | +0.001 | +0.095 | +0.078 |
<!-- g1-screening-table:end -->

<!-- g1-screening-reading:start -->
- **The relative rule's error does not shrink with π.** At π = 0.01 it is 9.44 nats — larger than the whole IOV signal, which is 7.55 — and it puts the composed objective *above* the eta-only objective the exact value sits below. That is the defect §6 recorded, and it is what moved the cohort π̂ from 0.03 to 0.1.
- **The nats rule is free where the relative rule is right.** At π ≥ 0.03 the two pin the same coordinates and their columns agree exactly. It diverges only where the relative rule breaks, and there it is 3.1 orders of magnitude closer: +0.008 nats against +9.44.
- **Its error is bounded by construction**, at `nats_threshold` per pinned coordinate. Deep in the boundary it too pins everything — at π = 0.001 each coordinate's own gain really is below 0.001 — but by then the total it can lose has fallen with π, and the 0.078 observed sits far under the 0.96 that bound allows over 960 coordinates.
<!-- g1-screening-reading:end -->

### The far root, and what each guard does about it

<!-- g1-guard-intro:start -->
60 subjects, κ on Ka, K = 16 sparse — the design whose profile §6 recorded a +16.2 nat far root on. Every variant uses the lookahead-1 check at an absolute 0.01 nats, so only the guard changes. Offsets are from that variant's own `joint_laplace`.
<!-- g1-guard-intro:end -->

![Gate 1 guards](assets/variance-components-guards-full.png)

<!-- g1-guard-table:start -->
| variant | π = 0.3 | π = 0.57 | π = 0.8 |
|---|---:|---:|---:|
| relative screening (§5’s policy) | +0.120 | +0.138 | +7.678 |
| nats screening | +0.120 | +0.138 | +7.678 |
| + mode guard 6 | +0.120 | +0.138 | +7.678 |
| + mode guard 4 | +0.120 | +0.138 | +7.678 |
| + **mode guard 3** | +0.120 | +0.138 | +0.107 |
| + population budget 0.1 | +0.107 | +0.041 | +7.714 |
| + **mode guard 3 and budget** | +0.107 | +0.041 | +0.143 |
<!-- g1-guard-table:end -->

<!-- g1-guard-reading:start -->
- **The far root sits 3.64 prior standard deviations out.** A guard at 6 never sees it; at 4 it catches that root and exposes another at 3.64; at 3 the population offset falls to +0.11 nats. That is why the limit is 3 and not a rounder number.
- **The budget cannot catch a far root, and was never going to.** Both nats checks estimate the error local to whichever root was reached, so a far root's contribution to the population estimate is small — the whole cohort estimate at π = 0.8 is 0.124 nats against an actual +7.68. The budget moved it to +7.71.
- **The mode guard cannot bound accumulated error either.** At π ≤ 0.57 it fires on nothing, while the budget takes +0.138 nats to +0.041 for 7 re-runs (0.01 s).
- **The two guards are complementary, and neither substitutes for the other.** Together they are never worse than the budget alone and never more than the budget's own 0.1 nats worse than the mode guard alone (+0.107, +0.041, +0.143 against +0.120, +0.138, +0.107 for the guard alone, across π = 0.3, 0.57, 0.8), where the mode guard alone leaves +0.11 at π = 0.8 and the budget alone leaves +7.71. The furthest kept block mode falls from 3.64 prior standard deviations to 1.66 under the guard and 1.24 under both, and the fallback count at π = 0.8 goes 34 → 35.
- **The two screening rules agree here**, as the π → 0 table predicts: this design's π values are all well above where the relative rule breaks.
<!-- g1-guard-reading:end -->

### The cohort profile: does the chosen policy find the right π̂?

<!-- g1-cohort-intro:start -->
§6 recorded the sharpest consequence of the relative screening rule: on the #16 cohort with no IOV in the data, `joint_laplace`'s profile bottoms at π = 0.03, but the composed one bottoms at **0.1**, because the screening bias peaks (+0.96 nats) exactly where the true minimum sits. That is the test the chosen policy has to pass. Composed columns are offsets from that variant's own `joint_laplace`.
<!-- g1-cohort-intro:end -->

![K = 181 cohort profiles](assets/variance-components-cohort.png)

<!-- g1-cohort-table:start -->
| π | as is: `joint_laplace` | relative | **Gate 1** | resimulated: `joint_laplace` | relative | **Gate 1** |
|---|---:|---:|---:|---:|---:|---:|
| 0.001 | 1067.372 | +0.005 | **+0.004** | 1491.183 | +0.019 | **+0.013** |
| 0.01 | 1067.274 | +0.286 | **+0.092** | 1489.619 | +1.011 | **+0.146** |
| 0.03 | 1066.626 | +0.962 | **+0.096** | 1477.568 | +1.535 | **+0.118** |
| 0.1 | 1066.737 | +0.078 | **+0.019** | 1394.706 | +0.144 | **+0.036** |
| 0.2 | 1078.974 | +0.067 | **+0.084** | failed | n/a | **n/a** |
| 0.3 | 1104.625 | +0.190 | **+0.062** | 1302.665 | +0.383 | **+0.056** |
| 0.45 | 1177.309 | +0.604 | **+0.065** | 1339.808 | −0.506 | **+0.095** |
<!-- g1-cohort-table:end -->

<!-- g1-cohort-summary:start -->
|  | `joint_laplace` | relative | **Gate 1 default** |
|---|---|---|---|
| as is (true π = 0), minimum at | π = 0.03 | **π = 0.1** | **π = 0.03** |
| resimulated (true π = 0.3), minimum at | π = 0.3 | π = 0.3 | π = 0.3 |
| profile cost, as is / resimulated | 67 s / 72 s | 7 s / 10 s | 22 s / 27 s |
<!-- g1-cohort-summary:end -->

<!-- g1-cohort-reading:start -->
- **The chosen policy recovers the exact minimum.** At π = 0.03 its bias is +0.096 nats against the relative rule's +0.962 — a 10-fold reduction precisely where the old rule's bias peaked — and the as-is profile bottoms at π = 0.03 again, not 0.1.
- **It is closer at every π on both variants where the reference converged on every subject, except π = 0.2 as is (+0.084 against +0.067)**: at most 0.15 nats against the relative rule's 1.53. Left out of that comparison, because the reference itself failed there (recorded in §6): π = 0.2 resimulated.
- **It costs 3–3 times the biased rule and stays 3–3× faster than `joint_laplace`**, because nats screening pins fewer coordinates and the mode guard sends a few more subjects to the exact carrier. That is the trade Gate 1 accepted: the cheaper rule was cheap because it was skipping work that mattered.
<!-- g1-cohort-reading:end -->

### The tolerance form, at K = 181

<!-- g1-tolerance-intro:start -->
The #16 cohort: 300 subjects, 181 once-daily doses each, every-dose `KAPPA_KA`, evaluated at the truth fixed effects. The whole population, summed, on 14 threads.
<!-- g1-tolerance-intro:end -->

<!-- g1-tolerance-table:start -->
| treatment | as is: total | vs joint | block kept | worst error | resimulated: total | vs joint | block kept | worst error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `joint_laplace` | 145 s | 1× | — | — | 140 s | 1× | — | — |
| composed, **absolute** 0.01 nats | 20 s | 7× | 273/300 | 0.0181 | 12 s | 11× | 285/300 | 0.0180 |
| composed, **per-switch** 0.0001 | 9 s | 17× | 290/300 | 0.0297 | 4 s | 33× | 299/300 | 0.0205 |
| **Gate 1 default** (per-switch + nats screening + mode guard 3) | 10 s | 15× | 288/300 | 0.0199 | 3 s | 41× | 300/300 | 0.0172 |
<!-- g1-tolerance-table:end -->

<!-- g1-tolerance-reading:start -->
- **The per-switch tolerance is what makes the block carrier pay off at this `K`.** An absolute 0.01 nats rejects the subjects whose error accumulated over the most switches — exactly the richly sampled ones the full-width fallback costs most on, which then pay for the block attempt *and* the full pass. Moving to a per-switch allowance takes the population from 20 s to 9 s (as is) and 12 s to 4 s (resimulated), against `joint_laplace`'s 145 s and 140 s.
- **It buys that with 0.02–0.03 nats on the worst subject**, i.e. under 1.6e-04 nats per switch, against a population objective of order a thousand.
- **The mode guard's cost is visible and small.** The Gate 1 default is slower than the per-switch tolerance alone on the as-is data (10 s against 9 s) because it sends 2 more subjects to the exact carrier. That is the guard doing its job at a price worth paying.
- Median per-subject time is 0.5 s under `joint_laplace` and 11–12 ms under each composed variant in the table — a 40× median speed-up. The population totals differ from that ratio because they are dominated by whichever subjects fell back.
<!-- g1-tolerance-reading:end -->

## 8. Unit and integration tests

All `mantra-engine` unless named otherwise; all run in `just check`. Figures quoted below are the tests' own
tolerances and thresholds, not measurements (the tests print their measured values and write no report).

**Execution and carry-over** (`occasion_execution::tests`)
- Value and second-order occasion-aware simulation match finite differences for both kernels; a
  switch changes clearance but state carries over; K = 0 is bit for bit the plain simulation;
  cross-occasion derivative slots are exactly zero before a kappa's own group exists and only
  *nearly* zero (real PK carry-over) after it; `joint_laplace` recovers K = 4 known kappa with the
  expected MAP shrinkage; `generic_ode`'s value simulation matches an independent closed form and
  the analytical kernel to BDF tolerance.
- Carry-over regression: an unsampled occasion's kappa reaches later records through carried-over
  state, matching an independent closed form in value and in `∂/∂κ₀` for both kernels.
- Search robustness: a Newton step no backtracking can evaluate stops at the last evaluable point
  with `StepNotEvaluable`; the prior trust region's caps are the prior standard deviations of `[eta;
  kappa_0; ...]` and scale a step to the tightest of them.
- Line-search merits: on a stiff quadratic whose recomputed NLL rounds up by 2e-14 near the mode,
  the roundoff-slack merit converges in two evaluations while the plain objective merit backtracks
  more than 50 times and does not converge; on three points the Newton step visits in turn (values
  from as-is SUBJ-052), the either-or merit refuses the revisit and stops within the first cycle,
  and without the revisit guard runs to its iteration limit.

**Latent treatments**
- `structural_marginalization::tests`: matches an independent 2D quadrature oracle on K = 2 with one
  marginalized group; agrees with `joint_laplace` on the full problem to near machine precision for
  one and two marginalized trailing groups; survivors' predictions are bit for bit identical between
  the full and truncated views; a bit-for-bit no-op when every group is directly observed, and the
  plain eta-only prior when every group is marginalized.
- `shrink_to_prior_mean::tests`: threshold 0 reproduces `joint_laplace` bit for bit; structurally
  non-informative groups have exactly zero data information, are shrunk, and match `joint_laplace`
  and `structural_marginalization` to 1e-8; a `CarryOverOnly` group's error against the 3D oracle
  stays bounded and its gap to `joint_laplace` falls monotonically as carry-over washes out;
  shrinking an informative kappa is visibly worse; a partial-group shrink under a correlated 2×2 Π
  lifts to an independent hand solve of `Π_UA Π_AA⁻¹ κ_A`; the data-information diagonal matches
  finite-difference sensitivities; `generic_ode` agrees.
- `block_elimination::tests`: the Schur-complement step and `logdet` match a dense Cholesky of the
  same arrow matrix to 1e-12; a single-occasion truncated carrier equals the full one bit for bit;
  the truncated Hessian is exactly arrow-shaped where the full one is not; under a one-week washout
  it matches `joint_laplace` to 1e-10; its error and dropped carry-over sensitivity both grow
  strictly as occasions move closer; `generic_ode` agrees. Arrow damping: an indefinite arrow matrix
  gets the dense damped Cholesky's step and `logdet` to 1e-10 and a bounded step, where per-block
  damping gave an enormous one. Prior trust region: on a sparse six-occasion design at `π = 0.8` the unbounded
  Jacobian search converges to a root several prior standard deviations out and nats away from
  `joint_laplace`, while the bounded search stays on its own branch within the test's tolerance.
- `block_elimination::tests` (lookahead passes): shifting kappa blocks is the explicit block
  permutation and, for one block, exactly the washout drop; a lookahead covering every segment
  reproduces the full carrier to 1e-12 for both kernels with `r = 2`; a pooled group live in two
  segments accumulates both derivatives (lookahead 2 equals the full carrier, lookahead 1 visibly
  does not); lookahead 1 keeps adjacent kappa coupling, zeroes coupling two segments apart exactly,
  cuts the band error by more than 5× against lookahead 0, and equals the full carrier under
  washout.
- `linearized_kappa::tests`: FO and FOCE match an independent closed-form Gaussian marginal to 1e-6
  for a model exactly linear in kappa; both outer gradients (fixed reference, and FOCE's total
  derivative through `κ̂(η)`) match finite differences, and dropping the `κ̂(η)` path gives a
  visibly wrong gradient; FO's error grows with π while FOCE stays within 0.3 nats; log-normal
  residuals and censored records are rejected explicitly; `generic_ode` agrees.

**Composition and checks** (`composed_latent_treatment::tests`)
- Degenerate policies reproduce `joint_laplace`, `structural_marginalization`, `block_elimination`
  and `shrink_to_prior_mean` bit for bit; a `CarryOverOnly` group has exactly zero truncated
  information and stays at the prior mean under the block carrier; structural trimming then block
  matches `joint_laplace` to 1e-10 under washout at reduced width; a partial-group shrink under a
  correlated 2×2 Π keeps the projected Hessian arrow-shaped and the variable-block arrow solve exact
  to 1e-12; the normalized diagnostic is invariant to dose scale, matches its closed form `max(kT,
  √3·|kT(kT−1)|)·e^{−kT}/(1+e^{−kT})`, and falls with washout while the rejected at-switch ratio
  `kT` rises; the fallback engages at 12 h spacing (then equals the full-width path exactly) and not
  at 72 h; dropped curvature alone triggers it on an off-profile carry-over design where a
  gradient-only measure would not; a non-converged block search falls back and is recorded; invalid
  policy numbers are rejected; `generic_ode` agrees; an every-dose oral Ka design stays within 5e-3
  nats of `joint_laplace` while reporting its normalized carry-over.
- Nats checks: both estimates vanish under a one-week washout and fall within 10% of the actual
  block error from 0.002 to 0.16 nats as occasions close; neither term alone would do (at 24 h the decrement
  is a small share of the error, and at 12 h the `logdet` term alone misses a large share of it); with two
  segments the lookahead estimate equals the full-width one; on every-dose Ka both nats checks keep
  the block result the normalized check rejects and estimate its negative error to 3e-4; on the
  off-profile carry-over design both fall back, matching the gap to the *screened* fallback, not to
  unscreened joint; an estimate that needed damping is never trusted; negative or NaN tolerances are
  rejected; `generic_ode` estimates agree.
- Search directions (with `block_elimination::tests`):
  - **Jacobian carrier.** Keeps the truncated NLL and gradient (1e-12 analytical, 1e-8
    `generic_ode`); its Jacobian matches finite differences of `F` to 1e-6 when lookahead 1 covers
    every segment, and is non-symmetric there; with three occasions it is more than 5× closer to
    them than the arrow Hessian; under a one-week washout it equals the arrow Hessian.
  - **Linear algebra.** The structured bordered block-triangular solve equals a dense LU; a pooled
    group recurring after a newer one takes the dense solve and reaches the arrow direction's mode
    to 1e-8; the Jacobian has no `logdet`.
  - **Off-profile searches.** On × 0.2, × 2 and × 5 data the arrow search stops with
    `LineSearchExhausted` and the composed fallback follows within 5 iterations; the Jacobian
    direction converges in ≤ 25 iterations to an independently verified zero of `F`, 0.05+ nats from
    joint, and composed with it falls back on the nats estimate rather than on non-convergence; both
    return the joint value exactly.
  - **Where both converge.** On every-dose Ka and 24 h IV, including a screened composed search, the
    two directions agree to 1e-8 in the mode and 1e-9 in the Laplace value; `generic_ode` agrees.
  - **Screened Jacobian search.** Behind a leading unsampled dose that screening pins, the × 0.2, ×
    2 and × 5 off-profile searches converge through the screened path, and composed falls back on
    the check rather than on non-convergence.

**Population, simulation, priors and oracles**
- `occasion_population::tests`: the population objective equals a hand loop over subjects for both
  treatments and is bitwise identical across thread counts; a failing subject is reported and leaves
  the objective undefined rather than being dropped; a plan with no occasion block is rejected;
  `JointLaplace` and `Composed` both retain the per-subject kappa mode, posterior variance and
  provenance.
- `simulate::tests::occasion_aware`: drawn latents match `Ω ⊕ (I_K ⊗ Π)` in mean and covariance over
  4000 replicates, with groups uncorrelated with each other and with eta; records are the
  occasion-aware predictions at the drawn latent, with noise from the eta-only simulator's residual
  stream.
- `latent_prior::tests`: K = 0 reproduces `eta_prior_nll` bit for bit; `logdet` matches an
  independent dense block-diagonal Cholesky for `K ∈ {1, 2, 5}`; gradient and Hessian match finite
  differences.
- `mantra-reference` `marginal_likelihood::tests`: the dense Gaussian marginal reproduces the
  compound-symmetry closed form for a random intercept and a hand-expanded bivariate density for a
  correlated `G`; the 3D oracle matches 2D × 1D when an axis is independent, and a closed-form
  correlated linear-Gaussian marginal.
- Rejection tests (`mantra-engine`/`mantra-fit`/`mantra-information`/`mantra-geometry`): every
  eta-only entry point (simulation, conditional NLL and its derivatives, subject and population
  evaluation, stochastic simulation, every optimizer, every information kind, geometry) rejects a
  plan with an occasion-level block as `Unsupported`, naming issue #52, rather than failing later on
  an unresolved kappa.

**Schedules, binding and grammar**
- `occasions::tests`: A, B, A pooled (2 groups) vs independent (3); trough order before/after a
  simultaneous dose; `every_nth` counting from the first dose; route changes; all pre-boundary
  policies, including subjects with no boundary; series change vs occurrence; missing states under
  `reject`/`as_level`; declaration checks (undeclared series, marker change, numeric pooling,
  required `missing_value`); `find_marginalizable_boundary` identifies the trailing non-informative
  suffix and rejects a pooled group interleaved across the boundary rather than truncating it;
  `truncate_for_marginalization` reproduces the original schedule bit for bit for every surviving
  group.
- `mantra-cli` `inspect_occasions_cli`: binding
  [`fixtures/one_compartment_oral_iov.csv`](../../fixtures/one_compartment_oral_iov.csv) reproduces
  the checked-in event fixture exactly; the formulation-pooled model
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

**Shrinkage substrate and candidates**
- `posterior_variance::tests`: the dense Cholesky diagonal-of-inverse extraction matches an
  independent Jacobi-eigendecomposition oracle
  (`mantra_reference::diagnostics::reference_posterior_variance_diagonal_via_eigendecomposition`) to
  machine precision on a coupled fixture.
- `block_elimination::tests`: the closed-form arrow posterior variance `[H⁻¹]_{gg} = D_g⁻¹ + W_g S⁻¹
  W_gᵀ` matches a dense inversion of the full Hessian on a coupled (non-diagonal η–κ) design to 1e-8
  relative; a naive `D_g⁻¹`-only shortcut diverges on the same fixture.
- `occasion_diagnostics::tests`: posterior-variance shrinkage differs meaningfully between coupled
  and decoupled kappa placement; a marginalized group reports no posterior variance or information
  distance, never a fabricated value; a population/evaluation subject-count mismatch is rejected;
  Pooled's provenance-filtered shrinkage matches naive pooling exactly when nothing is pinned and is
  measurably lower once something is; Per-index's bucket membership matches a known heterogeneous-K
  design exactly, and every bucket below the low-n guard reports `None`; Stratified's stratum
  membership is threshold-invariant while the provenance split within it is not, and
  `(informativeness, provenance)` cells are reported distinctly; Geometry-first's `d_info²` is
  materially π-invariant across a 4× π sweep where the naive `κ̂ᵀΠ⁻¹κ̂` form
  scales with `1/π²`.

---

## 9. Shrinkage and EBE diagnostics under IOV (Stage 3)

All five candidates are implemented in
`crates/mantra-engine/src/occasion_diagnostics.rs` and compared by
`crates/mantra-engine/examples/iov_shrinkage_evidence.rs` over four hand-built designs plus the
K = 181 large-scale cohort (`--mode cohort`). The math, applicability, cost, and each candidate's
own falsifying test are in [`SHRINKAGE.md`](SHRINKAGE.md); this section is the evidence.

**Decision Gate 2 picks no winner** (an owner decision): the five candidates report different
diagnostic facts (empirical spread, per-subject curvature, an informativeness-stratified split, an
information-weighted distance), not competing estimates of one, and production reports all five
under `kappa_shrinkage` (§10). The cohort-scale evidence decides which four are computed by default
and that `GeometryFirst` is opt-in (`SHRINKAGE.md`, "Decision Gate 2 — decided").

### Substrate

`KappaCoordinateProvenance` (`Estimated`/`Pinned`/`Marginalized`) and a `posterior_variance` field
are threaded through every occasion-aware result type (`OccasionAwareLaplaceResult`,
`BlockEliminationResult`, `ShrinkToPriorMeanResult`, `ComposedLatentTreatmentResult`,
`OccasionSubjectEvaluation`), reusing the Hessian each search already computes, plus a closed-form
arrow extraction for the block-elimination carrier. An independent Jacobi-eigendecomposition oracle
in `mantra_reference::diagnostics` cross-checks it. All five candidates — `PosteriorVariance`,
`Pooled`, `PerIndex`, `Stratified`, `GeometryFirst` — are built on that substrate, each with its own
falsifying test (`SHRINKAGE.md`).

### Threshold sweep: provenance-filtered vs. naive pooled shrinkage

One subject, two richly-sampled IV occasions (0h, 24h) and two occasions with no observations of
their own (12h, 36h — the second unreachable by any later data at all), under
`ComposedLatentTreatmentPolicy` at increasing `RelativeInformation` thresholds:

<!-- sh-sweep-table:start -->
| threshold | estimated / pinned | Pooled (filtered) SD shrinkage | naive (unfiltered) SD shrinkage |
|---:|---|---:|---:|
| 1e-08 – 1 | 3 / 1 | 65.2% | 70.7% |
| 100 | 0 / 4 | 100.0% | 100.0% |
<!-- sh-sweep-table:end -->

<!-- sh-sweep-reading:start -->
Naive pooling — folding the pinned occasion's conditional-prior-mean value into the same pool as the three freely estimated ones — overstates shrinkage by 5.5 percentage points here, exactly the direction `SHRINKAGE.md`'s Pooled section predicts: a value pinned at its conditional mean adds no spread, so including it makes the pool look more concentrated than the estimated coordinates alone actually are. This design's information gap is wide enough that no threshold between `1e-08` and `1` changes which occasion gets pinned; a sweep with a graded information profile (more than one pinned coordinate crossing at different thresholds) is not built.
<!-- sh-sweep-reading:end -->

### Placement contrast (issue #52 Stage 2 RQ3), K = 4

`PosteriorVariance`'s `mean_individual_shrinkage_percent`, kappa on CL (shares eta's own parameter)
vs. kappa on V (a parameter eta never touches), both `joint_laplace` (no screening):

<!-- sh-placement-table:start -->
| placement | shrinkage |
|---|---:|
| kappa on CL (coupled) | 78.4% |
| kappa on V (decoupled) | 87.7% |
<!-- sh-placement-table:end -->

<!-- sh-placement-reading:start -->
Consistent with Stage 2's own RQ3 finding: a coupled kappa borrows posterior curvature from eta's own estimation and shrinks measurably less (9.3 points here) than a decoupled one, even though both sit under the same `Π`.
<!-- sh-placement-reading:end -->

### Per-index low-n guard at harness scale

<!-- sh-per-index:start -->
5 subjects at K = 6, 1 subject at K = 9, `joint_laplace` (isolates the guard from screening): indices 0–5 (6 contributing subjects each) all report a shrinkage percentage; indices 6–8 (the one K = 9 subject only, 1 contributor) all report `low_n: true` and `None`, never a spurious percentage from a one-point sample.
<!-- sh-per-index:end -->

### IOV-rich design: recovery vs. reported posterior variance

30 subjects, K = 8 IV occasions each, 6 samples/occasion, simulated from known kappa draws
(`π = 0.4`), decoupled placement so the whole posterior precision comes from data — the design
property Stage 2's mostly near-zero-information Ka designs did not have.

<!-- sh-recovery:start -->
**Negative result.** The Spearman rank correlation between `PosteriorVariance`'s reported value and the actual squared recovery error against the known draws is **−0.035** at n = 240 (−0.208 at the smoke scale, n = 64) — not the positive, meaningfully-sized correlation a well-calibrated uncertainty should show. Binning by posterior variance quartile shows a partial signal (mean squared error rises from 0.00048 to 0.00093 across the first three quartiles) that breaks in the fourth (0.00043) rather than continuing to rise. The design's per-occasion posterior variance only spans a narrow range here (0.0043–0.0173, about 4×), and each (subject, occasion) has exactly one simulated noise draw — posterior variance predicts the *expected* squared error over repeated draws, not any single realization's, so a single-draw check at this narrow an information range is dominated by Monte Carlo noise rather than by genuine miscalibration. This is a validation *methodology* finding, not a candidate finding: checking recovery-quality correlation properly needs either repeated draws averaged per occasion or a design with a much wider information range; neither is built. `verify_iov_shrinkage.py` reports this correlation but does not hard-fail on it for exactly this reason (it only guards against a sign flip large enough to suggest the formula itself is backwards).
<!-- sh-recovery:end -->

### Cohort-scale evidence, K = 181 (`just iov-shrinkage-cohort`)

<!-- sh-cohort-intro:start -->
The #16 cohort (300 subjects), resimulated with every-dose `KAPPA_KA` at `π = 0.3`, evaluated under `ComposedLatentTreatmentPolicy::production()` (Gate 1's default) plus the population carry-over budget — 10.4 s, no objective, 1 failed subjects (`SUBJ-117`: "numerical failure: the block's conditional Hessian is not positive definite where its mode search ended (IterationLimit after 100 iterations), so the block has no Laplace term"), 0 non-converged, 13 fallback-to-joint. Of 54,119 subject × occasion-group kappa coordinates: 2,502 `Estimated`, 43,822 `Pinned`, 7,795 `Marginalized`.
<!-- sh-cohort-intro:end -->

<!-- sh-cohort-table:start -->
| candidate | wall time | notes |
|---|---:|---|
| `posterior_variance` | 0.189 s | reads substrate fields already computed by the evaluation above |
| `pooled` | 0.185 s | same |
| `per_index` | 0.185 s | same; 94 of 181 index buckets (52%) are `low_n` (< 5 `Estimated` contributors) — expected given only 2,502 `Estimated` coordinates spread over up to 181 indices, and the guard correctly suppresses rather than fabricates a number for them, but it means raw occasion-ordinal indexing gives a mostly-suppressed profile at this scale; a coarser index key (e.g. by study or dose-count bucket) may serve this cohort's Gate 2 default better than the ordinal position `PerIndex` currently uses |
| `stratified` | 0.184 s | same |
| `geometry_first` | **8.6 s** | re-derives the data-only Fisher information per subject (its one documented departure from "read the substrate, never re-evaluate") — **≈0× the other four candidates**, and more than half the cost of the underlying population evaluation itself |
<!-- sh-cohort-table:end -->

<!-- sh-cohort-reading:start -->
No defects: `unexpected_nan_posterior_variance_entries` is `0` for every candidate (every `None` is an expected `Marginalized` coordinate, never a fabricated number). Each candidate's own in-memory report is large at this scale (~13 MB, one entry per subject × occasion-group), while the population-level rollups are far smaller, which is why the schema makes per-subject detail optional (§10).

**This decides Gate 2's opt-in-vs-default question**: `geometry_first` computed by default would add about 83% to a diagnostics call's wall time on a cohort this size, while the other four are effectively free (at most 0.189 s; they read fields the evaluation already computed), so `geometry_first` is opt-in, mirroring `DiagnosticsConfig::enable_shash`. `posterior_variance` is cheap here only *because* the composed policy's block-elimination carrier already computes the arrow posterior-variance extraction in its own search; a `joint_laplace`-only population pays a real, if smaller, dense-extraction cost per subject.
<!-- sh-cohort-reading:end -->

### Provenance-mixing guard: already vacuously satisfied

Stage 3's plan named a guard that errors when a caller has not declared how pinned coordinates are
treated. `occasion_diagnostics`'s one public function, `compute_occasion_population_diagnostics`,
takes no such flag: every candidate's provenance handling (exclude from pooling, report a separate
pinned/marginalized summary, never fabricate a number) is fixed in the implementation, so no caller
can mix provenances and no no-op check is added.

### Decision Gate 2 — the choices

| Choice | Decided | Why |
|---|---|---|
| Report a winner, or all five? | All five, together | The five candidates answer different questions; nothing to eliminate. |
| Default candidate set | `{PosteriorVariance, Pooled, PerIndex, Stratified}` | Negligible cost at K = 181 (the cohort table above) — cheap enough to always compute. |
| `GeometryFirst` | Opt-in only | Orders of magnitude costlier than the other four at K = 181 (the cohort table above). |
| Pinned-coordinate exclusion | Absolute, no configuration | A pinned value sits at its conditional prior mean; admitting it would overstate shrinkage for a reason unrelated to the data. |
| `PerIndex` pooling key | Raw occasion ordinal, kept | The high low-n rate at K = 181 (the cohort table above) is the guard doing its job on a genuinely heterogeneous cohort, not evidence the key is wrong. |
| `PerIndex` minimum-n threshold | 5, decided | Between the bare `n ≥ 2` an SD needs and `enable_shash`'s `n ≥ 10` (a higher moment). |

Full derivations in `SHRINKAGE.md`'s "Decision Gate 2 — decided" section.

### Open (does not block the gate)

A properly powered recovery-accuracy check (repeated draws, or a wider information range, per the
negative result above) is unresolved, but no candidate's inclusion depends on it. It was left open
when issue #52 closed, as were `linearized_kappa`'s speed and adaptive lookahead after Decision
Gate 1.

## 10. Production surfacing: schema, CLI, and run bundles (Stage 4)

The user-facing API wiring `SHRINKAGE.md` deferred to Stage 4: `kappa_shrinkage`'s schema section,
every CLI/schema wiring question it raised, and the opt-in-vs-default expression.

### `kappa_shrinkage` on `PopulationDiagnostics`

`crate::occasion_diagnostics`'s types (`KappaShrinkageCandidate`, `KappaShrinkage` and its five
payload variants, `OccasionPopulationDiagnostics`) derive `Serialize`/`Deserialize`/
`JsonSchema`, and `OccasionDiagnosticsRequest` (`mantra.occasion-diagnostics-request/v1alpha1`,
`schemas/occasion-diagnostics-request.schema.json`) mirrors `GeometryRequest`'s shape: a
`candidates` list (defaulting to `KappaShrinkageCandidate::default_candidates()`, per §9's decided
default) and an `include_subject_detail` flag (default `false` — the per-subject detail array is
very large at K = 181 cohort scale, orders of magnitude larger than the five rollups; §9).

`PopulationDiagnostics` carries two additive fields on the same `mantra.diagnostics-report/v1alpha1`
schema (no version bump, matching how `variability` was added): `kappa_shrinkage:
Option<OccasionPopulationDiagnostics>` and `eta_level_diagnostics_computed: bool`. `None` means the
model has no occasion-level block at all (structurally inapplicable, the field is omitted from
JSON, never serialized as `null`); `Some(report)` with an empty inner `kappa_shrinkage` list means
an occasion block exists but the request's candidate list was empty. `compute_population_diagnostics`
rejects an occasion-block model explicitly; its sibling
`compute_population_diagnostics_for_occasion_block` computes the occasion-block report and leaves
`eta_shrinkage`/`residuals`/`subjects`/`variability`/`epsilon_shrinkage` empty/placeholder
(`eta_level_diagnostics_computed: false` states this explicitly, never a fabricated zero) — building
the real joint eta+kappa CWRES/leverage/NPDE formulas is a new diagnostics algorithm, not schema/CLI
wiring, and is out of scope (the same judgment as for `fit_rtr`'s Π metric).

### `RuntimePolicy.occasion_latent_treatment`

A named preset (`OccasionLatentTreatmentMode::{Production, JointLaplace}`, mirroring
`UnidentifiableEtaPolicy`), not the raw `ComposedLatentTreatmentPolicy` struct — that struct
deliberately has no default. `Production` is `ComposedLatentTreatmentPolicy::production()` (§7's
decision), the default. **Consulted only by forward-evaluation paths** (`mantra diagnostics`'s
occasion-block branch): the occasion fitter's closure is mathematically defined only under the
exact `joint_laplace` treatment (§5's composed policy makes the population objective piecewise in
θ, non-differentiable at switch boundaries), so the fitter is fixed to `joint_laplace` regardless of
this setting and never exposes the choice.

### `mantra diagnostics` and `mantra fit` on an occasion-level plan

`mantra diagnostics` detects an occasion-level block and branches to
`evaluate_population_occasion_aware` + `compute_population_diagnostics_for_occasion_block`, with an
`--occasion-diagnostics-request <path>` flag, and `--bundle`/`--overwrite` capture
`diagnostics.json` always and, for an occasion-block model, `occasion-diagnostics-request.json` and
`occasion-population-evaluation.json` as their own artifacts (a genuinely different type from the
eta-only `PopulationEvaluation` a single-level `mantra fit` captures under `subject-results`).

`mantra fit` on an occasion-level plan runs `fit_trust_region_occasion`, the fitter
`rtr` names for that structure (issue #185; until then it was the separate subcommand
`mantra fit-occasion`). Its result is the fitter's own `OccasionFitResult`, never forced into the
`FitResult` shape, tagged `latent_structure: occasion`. It estimates uncertainty by default
(`OccasionMetricField`/`estimate_occasion_parameter_uncertainty`,
`validation/iov_uncertainty/README.md`). It defaults `--inner-treatment` to
`warm-start-with-predictor`, matching `validation/iov_fitting/README.md` §4's own decided
recommendation ("Gate B" there) rather than plain `warm-start`. `--occasion-metric` picks its
trust-region metric, `block-diagonal` or `dense` (`validation/occasion_metric_density/README.md`
decides the default). `OccasionFitResult` also carries the
fit's own final
`occasion_population_evaluation` and a `diagnostics: Option<PopulationDiagnostics>` (computed the
same way `fit_with_optimizer` auto-populates its own `diagnostics` field). Its bundle (command `fit`) captures `estimates.json`,
`configuration.json`, `occasion-population-evaluation.json`, and `diagnostics.json` (reusing the
`population_diagnostics` artifact kind unchanged, since the payload type is identical regardless of
which fitter produced it).

Covered by `crates/mantra-cli/tests/occasion_diagnostics_cli.rs` and
`crates/mantra-cli/tests/fit_occasion_cli.rs` — each test targets a specific plausible wrong
implementation (silently dropping `kappa_shrinkage` from a bundle, defaulting to the wrong candidate
set, `include_subject_detail` parsed but not consulted, `Option::None` serializing as `null`
instead of being omitted, `--no-uncertainty` accepted but not honored), not a bare round trip.

## Regenerating

`just validation` runs, inline: the fixture binding and `inspect-occasions` schedule report, the
schedule gallery (`iov_occasion_gallery`) and its oracle (`verify_iov_occasion_oracle.py`), the
`joint_laplace`, `structural_marginalization`, latent-treatment comparison and composed-treatment
examples, the large-scale Ka smoke slice, the variance-component smoke slice (`guards` and
`continuity` included) with `verify_iov_variance_components.py`, the shrinkage smoke slice with
`verify_iov_shrinkage.py`, the `mantra diagnostics` kappa-shrinkage smoke report with
`verify_iov_kappa_shrinkage_cli.py`, and every figure.

<!-- regen-timing:start -->
Recorded run times (each report's `wall_time_s`): the variance-component smoke slice 8 s and the large-scale Ka smoke slice 4 s inline; on demand, the K = 181 Ka cohort run 1 minutes on 14 threads, the full variance-component grid 5 minutes and the K = 181 profiles 4 minutes.
<!-- regen-timing:end -->

On demand:

| Recipe | Regenerates |
|---|---|
| `just iov-large-scale-ka-full` | §5's K = 181 cohort run, `reports/large_scale_ka_full.json` |
| `just iov-variance-components-full` | §6's and §7's full grid, `reports/variance_components_full.json` |
| `just iov-variance-components-cohort` | the K = 181 profiles, `reports/variance_components_cohort.json` |
| `just iov-shrinkage-full` | §9's full shrinkage comparison, `reports/shrinkage_full.json` |
| `just iov-shrinkage-cohort` | §9's K = 181 shrinkage cost, `reports/shrinkage_cohort.json` |
| `just iov-fit-occasion-spike` | `reports/fit_occasion_spike.json`, a reachability check of the occasion fitter (`mantra fit-occasion` then, `mantra fit` since issue #185) on the checked-in IOV fixture |

Tests (§8): `just check`. `python3 validation/scripts/render_iov.py .` renders every report-backed number of this page from the
reports above (`--check` fails when the page is out of date); a claim the page makes about the shape of a table is asserted there.

## History

- 2026-10 (issue #174): force-accepting a ~1e-8 step 100 times, tried by hand while the guard was built, cost about two orders of magnitude more than the composed fallback; no report holds it, and the search stops instead of force-accepting.

- 2026-09-14 (`139c3d4b`): Stage 1 occasion schedules and their oracle.
- 2026-09-15 (`421ff093`): fixed re-seeding the entering group before integrating to the switch; §2 and §3 regenerated (§2's K = 4 recovery moved slightly closer to truth).
- 2026-09-15 (`5c8987d1`, `7b4e455c`, `f0063c3b`): per-block Gershgorin arrow damping replaced by uniform damping (no §4 number moved); check calibration switched from unscreened `joint_laplace` to the screened fallback.
- 2026-09-15 (`bb6666d9`, `4c035397`): fail-fast replaced force-accepting ~1e-8 steps (~45 ms); the prior trust region stopped the arrow direction converging at × 0.5 and below.
- 2026-09-15 (`a468dc8d`): K = 181 Ka measure; its search safeguards cut non-converged subjects from 29 (as is) and 22 (resimulated).
- 2026-09-16 (`491f40a0`, `c4792108`): Decision Gate 1 decided after the relative screening rule's `π → 0` defect (`8c3e6dc6`, `1d37bdeb`, `c7961e45`).
- 2026-09-16 (`254ccd45`, `2f5d5341`, `a769c701`): Decision Gate 2 decided; `JointLaplace`'s population treatment stopped dropping the per-subject `mode`.
- 2026-09-16 (`1efe7d7f`, `8b42588e`): Stage 4 surfacing; `fit-occasion` then required `--acknowledge-no-uncertainty`, and missing `fit_rtr`/Π wiring had been mislabelled "Gate B".
- 2026-09-17 (`d6ba6f1b`): `fit-occasion` estimates uncertainty (`validation/iov_uncertainty/`); issue #52 closed.
- 2026-09-17 (`c545bde9`, `513ba304`): `same` (#186) and `iov_lumped` (#183) alternatives; evidence in their own layers.
- 2026-10-11 (`4154b5ac`, issue #280) and 2026-10-13 (`638ec9ef`, issue #276): the arrow direction's off-profile behaviour changed with the whitened mode searches and the no-Laplace-term rule (§5): it fails by name at × 0.2 and × 0.3, converges at × 0.5 and above to the Jacobian direction's value, and stops short of a mode from × 1.5; every composed run still returns the `joint_laplace` value, so the production policy is unchanged. This supersedes the 2026-09-15 line above about the arrow direction at × 0.5 and below.
- 2026-10-16 (issue #174): the §4 cost table, §5's Ka timings, off-profile table and K = 181 cohort table, §6 and §7 were hand-copied from older runs and are now rendered from the committed reports. The older hand-copied figures that no report supports any more: `joint_laplace` at about a second per subject and block at 120–150× faster at K = 181 (single-threaded; now a few hundred milliseconds and tens of times), composed at 13–27× and block at 18–25× at K = 60 (now about 9–11×), block cost doubling from K = 15 to 60 (now 3–5×), a 4× block speed-up at K = 16 in §4 (now 2.2×), 24 s for the variance-component smoke slice (now 4 s), and composed being cheaper than `joint_laplace` per estimate in the smoke recovery (now the same cost). See git history at `3640be2e`.
