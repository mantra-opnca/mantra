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
| 2 | Research: inner-problem dimensionality and identifiability (latent-treatment strategies, recovery, ω/π confounding, π → 0 boundary) → decision gate 1 | **Complete — Decision Gate 1 is decided (§7).** All five RQ1 latent treatments are implemented for both Stage 2-supported kernels and compared on shared designs (§4), composed into one evaluator whose fallback is gated by a nats-calibrated carry-over check (§5), and measured on the K = 181 acceptance scenario (§5). RQ2–RQ4 have an estimator and their full evidence (§6): ω/π recovery against an exact control and the 3D oracle, identifiability in (log ω², log π²), and π → 0. Gate 1 added four guards — nats screening, a per-switch carry-over tolerance, a far-root mode guard, and a population carry-over budget — and chose `ComposedLatentTreatmentPolicy::production()` from their evidence (§7, [`STRATEGIES.md`](STRATEGIES.md)) |
| 3 | Research: shrinkage and EBE diagnostics under IOV (pooled vs per-index vs posterior-variance vs stratified vs geometry-first) → decision gate 2 | **Complete — Decision Gate 2 is decided (§9, [`SHRINKAGE.md`](SHRINKAGE.md)).** All five candidates are implemented, compared on shared designs, and measured at K = 181 cohort scale. Unlike Gate 1, Gate 2 does not pick a winner: production reports all five together, with `GeometryFirst` opt-in (≈3,300× the other four's cost at cohort scale) and the other four (`KappaShrinkageCandidate::default_candidates()`) computed by default. A properly powered recovery-accuracy check stays open in issue #52 as a loose end, not a blocker. |
| 4 | Production completion across kernels, information, fitting, simulation, diagnostics | **In progress.** User-facing API surfacing is landed (§10): `kappa_shrinkage` on `PopulationDiagnostics`, `OccasionDiagnosticsRequest`, `RuntimePolicy.occasion_latent_treatment`, `mantra diagnostics --bundle`, and `mantra fit-occasion`. Still open: a scalable log-determinant backend, an expected-information Π block wired into `fit_rtr` proper, `information`/`geometry` support, and a K = 181 fit. |

**A lighter-weight alternative for small K (issue #183).** The kappa/Π machinery above is the
theoretically general path, but it is heavyweight by construction (a separate diagnostics type
hierarchy, `O((q+Kr)^3)` Newton cost, five latent-treatment strategies to choose among). Issue #183
proposes letting small-K models opt into the ordinary IIV/eta machinery instead: one eta per
IOV-carrying parameter per occasion group, with groups after the first tied to the first via
covariance replication ("same," issue #98) so they share one fitted variance rather than each
needing its own. The "same" primitive itself — subject-level Omega covariance replication, its
grammar (`RandomEffectBlock.same`), fitting coordinate reduction, and expected-information/
uncertainty reporting — is landed in issue #186; `fixtures/one_compartment_oral_iov_same.model.json`
shows the JSON shape a #183 toggle would eventually generate (three occasion etas summing into one
individual parameter), but that construction only identifies their *sum* from data, not the tie
itself, so it is a grammar/syntax illustration only. `validation/covariance_replication/README.md`
is the actual identifiability-sound, numerically evidenced worked example (two *different*
structural parameters' etas tied to one shared variance) and documents that `same` is fully usable
end to end: every `mantra fit` optimizer's exact `FullImplicitClosure`/`ImplicitAdjoint` Laplace
closure gradient now differentiates the reduced, free-only Omega chart and expands back to the full
shape, so a `same`-declared model can be declared, validated, simulated, diagnosed, fit, and
reported on around either a fitted or an externally-supplied parameter point. `same` is still
rejected outright on an occasion-level block itself, and combining a subject-level `same`
declaration with a separate occasion-level block is rejected too (`OccasionMetricField`) — the two
approaches are alternatives, not intended to compose.
See `docs/model-ir.md`'s "Covariance replication" section for the full grammar/reporting contract.
#183's own toggle/lumping logic — the `ScientificModel.iov_lumped` grammar, masked-eta segment
execution, and correctness evidence and open items across both rounds — is tracked separately in
[`validation/iov_lumped_eta/README.md`](../iov_lumped_eta/README.md); `fixtures/
one_compartment_oral_iov_lumped.model.json` is the corrected (identifiability-sound) sibling of
the illustration fixture named above. Round 2 landed masked-eta sensitivities through every order
the kappa/Pi path here supports and a population-level equivalence study (`mantra fit
--optimizer joint-simultaneous` vs. `mantra fit-occasion` on one shared simulated truth); it
remains a research spike, not a production toggle.

Occasion-level packages already load, validate, and hash. Execution is implemented for exactly two
kernels — the analytical one-compartment kernel and `generic_ode` — under all five Stage 2
latent-treatment strategies (`joint_laplace`, `structural_marginalization`,
`shrink_to_prior_mean`, `block_elimination`, `linearized_kappa`) and their composition
(`composed_latent_treatment`); every other kernel still returns
an explicit, kernel-named unsupported error when an occasion-level block is present.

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

## 2. `joint_laplace` execution (Stage 2)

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
| 2 | −0.25 | −0.177 | 29% |
| 3 | 0.15 | 0.132 | 12% |
| 4 | −0.15 | −0.113 | 25% |

The Newton search converges and recovers each occasion's own sign and rough magnitude without
confusing occasions with each other, alongside the expected MAP shrinkage toward the occasion-level
prior mean under only 7 observations per occasion — real statistical behavior of a MAP estimate under
sparse per-occasion data (documented in `occasion_execution.rs`'s
`joint_laplace_recovers_known_kappa_across_four_occasions` test), not a bug. Precise bias/coverage
characterization across designs is RQ2's later simulation-estimation sweep, not this sanity check.

---

## 3. `structural_marginalization` execution (Stage 2)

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

## 4. All five latent treatments on shared designs (Stage 2, RQ1)

Generated by `cargo run -p mantra-engine --example iov_latent_treatment_comparison` (report:
[`reports/latent_treatment_comparison.json`](reports/latent_treatment_comparison.json)) and rendered
by `validation/scripts/plot_iov_latent_treatments.py`. Model: one-compartment IV,
`CL_i = 4·exp(η + κ)`, `V = 20`, `ω = 0.2`, proportional error `σ = 0.1`, every-dose independent
occasions. Every strategy's non-convergence or error is kept in the report (marked † below), never
dropped. The `composed` column is §5's evaluator (structural trimming → screening at relative
information 0.01 → `block_elimination`, falling back to `joint_laplace` above a normalized dropped
sensitivity of 0.01). The math, approximations, and rejected alternatives for each strategy are in
[`STRATEGIES.md`](STRATEGIES.md).

> **Correction landed with this work.** Before commit `421ff09`, both kernels' occasion-aware
> passes re-seeded the entering group's parameters *before* integrating up to the switch, so the
> interval ending at a switch ran under the wrong group's clearance and a never-sampled occasion's
> kappa could not reach later records at all. §2 and §3's checked-in numbers were regenerated
> after the fix (the K=4 recovery table in §2 moved slightly, closer to truth); a closed-form
> carry-over regression test now covers both kernels.

### Carry-over gap (K=2, group 0 `CarryOverOnly`) vs the 3D quadrature oracle

An unsampled dose at 0, then a dose at `gap` followed by six samples. Group 0's kappa reaches the
likelihood only through the amount it leaves behind; its data information (right panel) falls from
~45 to ~0.02 as the gap grows.

![latent treatments vs carry-over gap](assets/latent-treatment-carry-over.png)

| gap (h) | joint | structural | shrink (thr 1) | block | FO | FOCE | composed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | +0.027 | +0.027 | +0.027 | −0.056 | −0.107 | −0.014 | +0.027 ‡ |
| 9 | +0.043 | +0.043 | +0.043 | −0.178 | −0.345 | −0.002 | +0.043 ‡ |
| 12 | +0.046 | +0.046 | +0.046 | −0.066 | −0.325 | +0.023 | +0.046 ‡ |
| 18 | +0.034 | +0.034 | +0.034 | +0.148 | −0.136 | +0.121 | +0.034 ‡ |
| 24 | −0.099 | −0.099 | −0.032 | +0.170 | −0.375 | +0.180† | −0.099 ‡ |
| 36 | +0.019 | +0.019 | +0.026 | +0.075 | −0.675 | +0.095 | +0.026 ‡ |

`laplace_nll − oracle`, nats. `structural_marginalization` has nothing to marginalize here (no group
is structurally non-informative), so it reproduces `joint_laplace`; `shrink_to_prior_mean` engages
only once group 0's information drops below the threshold (gaps 24 and 36). The gap-24 row is
worth noting: `joint_laplace` itself is 0.10 nats off there — the oracle was cross-checked against
independent importance sampling (−0.149 vs −0.138) — because group 0's posterior is shaped by the
nonlinear `exp(−k·T·e^κ)` carry-over path; shrinking that group happened to land *closer* to the
truth. FOCE's single † is an iteration cap at the gap where the carry-over information crosses
the prior's scale. ‡ marks a composed evaluation that fell back to the full-width path: on this
design every gap does (normalized dropped sensitivity 0.07–0.47), so `composed` reproduces
`joint_laplace`, or `shrink_to_prior_mean` where full-width screening pins group 0 (gap 36).

### Occasion spacing (K=3, every occasion sampled) vs `joint_laplace`

![latent treatments vs occasion spacing](assets/latent-treatment-spacing.png)

`block_elimination`'s error tracks its reported dropped carry-over sensitivity (right panel): +0.26
nats at 12h spacing (dropped ‖∂state/∂κ_prev‖ ≈ 28 mg), +0.01 at 36h, and indistinguishable from
`joint_laplace` from 72h on (dropped sensitivity 1e-2 → 4e-9). `composed` falls back through 36h
(normalized 0.56 → 0.14) and keeps the block result from 72h on (0.002, +0.0001 nats). FO sits 0.8–1.1 nats low throughout:
these occasions deviate from the typical profile by ±20–30%, well into where a first-order expansion
in κ at 0 breaks down; FOCE stays within 0.03–0.08.

### π sweep (K=2, occasions disagreeing with the typical profile) vs the 3D oracle

![latent treatments vs pi](assets/latent-treatment-pi.png)

With both occasions sampled and far from any carry-over, `joint_laplace`, `structural_marginalization`,
`shrink_to_prior_mean`, and `block_elimination` coincide (0.013–0.022 nats from the oracle). FOCE is
within 0.05 at every π and within 0.004 from π ≥ 0.3. FO's error is not monotone in π (−0.35 at
π=0.05, +0.10–0.11 beyond): it depends on how far the fixed κ=0 expansion point sits from where the
data put kappa relative to the prior's width.

### `shrink_to_prior_mean` threshold on a sparse 10-dose regimen

Ten IV doses q12h, two samples after doses 1, 4, 7 and 10 only. Groups alternate between directly
observed (information ≈ 424), carry-over-only one dose before a sampled occasion (≈ 9.7), and
carry-over-only two doses before (≈ 0.08); the prior precision `1/π²` is ≈ 11.

![shrink_to_prior_mean threshold sweep](assets/latent-treatment-shrink-threshold.png)

| threshold | shrunk | laplace_nll − joint_laplace |
|---:|---:|---:|
| 0, 0.01 | 0 | 0 |
| 0.1, 1 | 3 (occasions 2, 5, 8) | +0.0017 |
| 10, 100 | 6 (+ occasions 3, 6, 9) | +0.41 |
| 1000 | 10 (every occasion) | +6.8 |

Shrinking groups whose information is two orders below the prior precision costs 0.002 nats;
shrinking groups whose information is comparable to it costs 0.4. Information *relative to the
prior precision*, not an absolute threshold, is the quantity that predicts the cost — an input to
Decision Gate 1's eligibility rule, not yet a default.

### Cost vs number of occasions

Occasions 24h apart, three samples each; wall time is the minimum of three runs (machine-dependent;
every other number in the report is deterministic).

![latent treatment cost vs K](assets/latent-treatment-cost.png)

| K | joint | structural | shrink | block | FO | FOCE | composed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.02 ms | 0.02 | 0.02 | 0.02 | 0.08 | 0.08 | 0.03 |
| 4 | 0.20 | 0.20 | 0.23 | 0.18 | 0.67 | 0.70 | 0.42 ‡ |
| 16 | 2.99 | 2.91 | 3.25 | 0.72 | 8.0 | 9.4 | 4.2 ‡ |

`block_elimination` is the only strategy whose sensitivity width stays flat (`q + r = 2`) as `K`
grows, and at K=16 it is already 4× faster than `joint_laplace`. Both `linearized_kappa` variants
are *slower* than `joint_laplace` in this implementation: they still run the full-width
second-order pass (for `∂J/∂η`) and add dense `N×N` marginal-covariance algebra, and FOCE adds an
inner kappa solve per outer evaluation. That is a property of this research implementation, not
of linearization in general — a first-order-only pass would change it — but as landed, linearization
buys no speed. At 24h spacing every `composed` evaluation with K ≥ 2 falls back (normalized dropped
sensitivity ≈ 0.05), so it pays for the block attempt *and* `joint_laplace` — the cost side of the
calibration problem §5 documents.

## 5. Composed latent treatment (Stage 2)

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

Neither the threshold nor any tolerance has a default; the values below are evidence settings. The
normalized diagnostic divides each compartment's dropped gradient *and* Hessian norms (both are
discarded) by that compartment's peak `|state|` over the subject. See [`STRATEGIES.md`](STRATEGIES.md)
for why neither the state at the switch nor the gradient alone is used. Both nats estimates are
`½ gᵀH⁻¹g + ½(logdet H₀ − logdet H)` at the block mode: the objective a Newton step would still gain
under the less-truncated carrier `(g, H)`, plus the `logdet` error of the dropped curvature.

Generated by `cargo run -p mantra-engine --example iov_composed_latent_treatment_evidence` (report:
[`reports/composed_latent_treatment_evidence.json`](reports/composed_latent_treatment_evidence.json))
and rendered by `validation/scripts/plot_iov_composed_latent_treatment.py`.

> **Fix landed with this work.** `block_elimination`'s arrow solve damped each kappa block by its
> own Gershgorin floor when the conditional-mode curvature was indefinite. A 1×1 block then sat at
> `1e-8`, the Newton step reached κ ≈ 90, and the gradient-norm merit accepted it because the
> gradient vanishes where predictions underflow. On simulated IV data it converged nowhere (capped at
> 100 iterations, `laplace_nll` ≈ 5e24). The arrow solve now damps the whole matrix uniformly with
> the dense Cholesky's own floor and backoff, so its step and `logdet` equal the dense damped ones
> (new test on an indefinite arrow matrix). No checked-in §4 number changed: damping never triggered
> on those designs.

### Every-dose oral Ka regimen

The large-scale design's model (`CL = 1`, `V = 10`, `Ka = 0.8`, IIV on all three so `q = 3`) with
once-daily doses and independent every-dose `KAPPA_KA` (`π = 0.3`, `r = 1`). *Rich* subjects have
dense first and middle days, weekly troughs, and a final-day sample. *Sparse* subjects have two
troughs and one opportunistic sample, then unsampled doses to the end. Data are simulated from known
latents.

![composed treatment on the every-dose oral Ka regimen](assets/composed-oral-ka.png)

| design | K | joint | block | normalized check 0.01 | full-width check 0.01 nats | lookahead check 0.01 nats | no fallback |
|---|---:|---:|---:|---:|---:|---:|---:|
| rich | 15 | 5.8 ms | 1.7 | 8.0 ‡ (+0.0003) | 2.3 (+0.0046) | 2.0 (+0.0046) | 1.8 (+0.0046) |
| sparse | 15 | 4.3 | 1.2 | 3.4 ‡ (+0.0001) | 1.2 (+0.0011) | 1.1 (+0.0011) | 1.0 (+0.0011) |
| rich | 30 | 16.7 | 2.3 | 21.1 ‡ (+0.0003) | 4.5 (−0.0004) | 2.9 (−0.0004) | 2.6 (−0.0004) |
| sparse | 30 | 14.3 | 2.1 | 8.7 ‡ (+0.0002) | 2.4 (+0.0014) | 2.0 (+0.0014) | 1.8 (+0.0014) |
| rich | 60 | 92.0 | 3.8 | 117.0 ‡ (+0.0007) | 16.3 (+0.0031) | 5.3 (+0.0031) | 4.8 (+0.0031) |
| sparse | 60 | 79.6 | 4.4 | 41.6 ‡ (+0.0001) | 6.9 (+0.0013) | 4.0 (+0.0013) | 3.5 (+0.0013) |

Wall time per subject (minimum of repeats, machine-dependent) and, in parentheses,
`laplace_nll − joint_laplace` in nats. ‡ fell back. Every composed column uses structural trimming
and relative-information screening at 0.01; `structural_marginalization` alone matches `joint_laplace`
on rich subjects and costs 2.8 / 5.8 / 29.0 ms on sparse ones.

- **`block_elimination` is the speed-up the target scenario needs,** and it is accurate here. At
  K = 60 it is 18–25× faster than `joint_laplace`, and within 0.005 nats on every subject. From
  K = 15 to 60 its cost roughly doubles, while `joint_laplace`'s grows about as K² (17–18×).
- **`structural_marginalization` pays off on sparse subjects** (2.7× at K = 60), where most doses
  follow the last sample.
- **Screening removes what the block carrier already ignores.** At thresholds ≤ 0.1 only groups with
  exactly zero own-occasion information are shrunk (unsampled doses). They shrink the searched width
  from 63 to 14 (rich) or 6 (sparse) without moving the value.
- **The normalized check defeats the purpose on this scenario.** Ka's effect persists through the
  central compartment across a 24 h interval. The carried curvature is ~5.5% of the peak, so every
  subject exceeds the 0.01 tolerance and pays for block *and* joint, to buy ≤ 0.005 nats.
- **Both nats checks keep every Ka block result at 0.01 nats.** The lookahead check adds 10–25% to the
  block cost (5.3 ms against 4.8 at rich K = 60), so composed stays 17–20× faster than `joint_laplace`.
  The full-width check costs about one `joint_laplace` iteration and grows like it (16.3 ms at rich
  K = 60), which leaves 5.6×.

### Relative-information threshold (K = 30)

![relative-information screening](assets/composed-threshold.png)

| threshold | rich: shrunk / Δ nats | sparse: shrunk / Δ nats |
|---:|---:|---:|
| 0 | 0 / −0.0004 | 0 / +0.0014 |
| 0.001 – 0.1 | 23 / −0.0004 | 18 / +0.0014 |
| 0.3 – 3 | 28 / +0.096 | 21 / +0.096 |
| 10 | 29 / +1.16 | 21 / +0.096 |

A trough carries 0.155 of the prior precision and a 3h sample 0.27, against 7–12 for a rich day;
shrinking the sparse samples costs ~0.1 nats per subject. The
thresholds that are free here (≤ 0.1) are the same range §4's IV evidence found cheap (0.002 nats at
ratio ≈ 0.007, 0.4 at ≈ 0.9).

### Which check is calibrated?

Each check is compared against the actual error it has to judge. That error is the composed block
attempt minus what the fallback would return: `joint_laplace` on the same trimmed, *screened*
subject. This is not raw `block_elimination` against unscreened `joint_laplace`, as the previous
version of this section used. The two differ only where screening pins a carry-over-only group
(gap 36 h: 0.049 against 0.056). The cases are the six Ka subjects and two IV clearance families:
occasion spacing, and an unsampled dose followed by off-profile data.

![check calibration](assets/composed-calibration.png)

![what each tolerance would do](assets/composed-check-sweep.png)

| check | tolerance | block results kept (of 20) | worst kept error | fell back although < 0.01 nats |
|---|---:|---:|---:|---:|
| normalized | 1e-3 – 1e-2 | 3 | 0.0002 | 10 |
| normalized | 0.1 | 13 | 0.049 | 1 |
| full-width | 1e-3 | 6 | 0.0010 | 7 |
| full-width | 3e-3 | 10 | 0.0024 | 3 |
| full-width | 0.01 | 13 | 0.0093 | 0 |
| lookahead-1 | 1e-3 | 6 | 0.0010 | 7 |
| lookahead-1 | 3e-3 | 10 | 0.0024 | 3 |
| lookahead-1 | 0.01 | 13 | 0.0093 | 0 |

- **The normalized check is not calibrated.** The same value (~0.05–0.3) corresponds to 0.001 nats
  for Ka, 0.009 for 24 h IV spacing, and 0.25 for an off-profile carry-over gap.
- **Both nats estimates are.** Below 0.1 nats they fall within about 10% of the actual error on every
  case, with the right sign, including the Ka subjects whose block value sits *below* joint. At every
  tolerance, neither check kept a result whose error exceeded that tolerance.
- **At large errors the estimates are conservative.** Where the block error is 0.2–0.3 nats (short
  off-profile gaps), the second-order estimate overshoots it by up to 3× (0.63 against 0.20 at 18 h).
  It reads as further off, never nearer.
- **Lookahead-1 is as good as full-width here.** Every row of its sweep is identical. On Ka it misses
  carry-over two doses back, which is a 0.006 normalized tail sensitivity (reported by the pass itself).
  That moves its estimate by ≤ 0.0002 nats. On 12 h IV spacing the tail is 0.085 and the estimate
  is 0.0755 against 0.0767.

### Off-profile robustness

Three IV occasions 12 h apart (the spacing case above), with every observation scaled away from the
model's profile. The block search runs along either of two directions (below); both look for the
same zero of the truncated gradient `F`.

| observations | `joint_laplace` | block, arrow direction | block, Jacobian direction | composed (lookahead check), arrow / Jacobian |
|---|---|---|---|---|
| × 0.2 | 8 it, 0.30 ms | **stopped** (line search, 1 it) | converged, 22 it, +0.112 nats | fell back (stopped) 0.71 ms / estimate 0.114 → fell back 1.11 ms |
| × 0.3 | 8, 0.26 | **stopped** (1 it) | 12 it, +0.192 | 0.68 / estimate 0.194, 0.75 |
| × 0.5 | 8, 0.25 | **stopped** (1 it) | 9 it, +0.304 | 0.66 / estimate 0.304, 0.60 |
| × 0.7 | 7, 0.27 | 13 it, +0.256 | 10 it, +0.256 | estimate 0.255, 0.58 / 0.56 |
| × 1 | 6, 0.16 | 11 it, +0.077 | 8 it, +0.077 | estimate 0.075, 0.43 / 0.40 |
| × 1.5 | 8, 0.18 | 18 it, +1.68 | 9 it, +1.68 | estimate 1.46, 0.64 / 0.44 |
| × 2 | 9, 0.20 | **stopped** (3 it) | 12 it, +7.08 | 0.66 / estimate 5.68, 0.55 |
| × 3 | 10, 0.23 | **stopped** (3 it) | 17 it, +14.0 | 0.68 / estimate 9.21, 0.71 |
| × 5 | 12, 0.27 | **stopped** (3 it) | 20 it, +7.61 | 0.74 / estimate 5.69, 0.83 |

Every composed run returns the `joint_laplace` value, and records why it fell back. The arrow
direction stops at × 0.5 and below since the prior trust region landed (§ below): bounding its first
steps removes the excursion it used to converge from, and the value it used to return there was
rejected by the check anyway.

**What stalled, and why.** The arrow direction steps along `H_trunc⁻¹F`, where `H_trunc` is the truncated
Hessian. `H_trunc` is not `F`'s Jacobian, because each kappa also moves the *next* occasion's
records through carry-over in the prediction values. Off-profile the residual-weighted cross terms
dominate, and `H_trunc⁻¹F` stops being a descent direction for `‖F‖`. At × 0.2 the truncated Hessian
is indefinite at the start (damping 770), and no step along it lowers `‖F‖` at all. Before this
change, the line search then force-accepted a ~1e-8 step and repeated that 100 times (~45 ms). Two
fixes landed:

- **Fail fast.** A gradient-norm search now stops with `LineSearchExhausted` once backtracking passes
  `2⁻²⁰`. It no longer force-accepts. The composed fallback is then 0.6–0.7 ms against ~45 ms,
  2–3× `joint_laplace` instead of ~150×.
- **`BlockSearchDirection::LookaheadJacobian`.** The step is `J⁻¹F`, where `J` is `F`'s Jacobian from a
  lookahead-1 pass (dual width `q + 2r`). It keeps `F` itself, and so the root, the mode and the
  Laplace value, exactly. It converges on every scale above.

**Converging does not rescue these subjects.** `F` has a root at every scale (confirmed independently
with finite-difference Levenberg–Marquardt). But off-profile that root sits 0.1–14 nats from
`joint_laplace`, so the nats check rightly rejects it. The Jacobian direction's value is that the
*calibrated* check decides, with an estimate of the error (within 2% below 0.3 nats). A
non-convergence no longer decides. It costs about the same as failing fast.

**Globalization the Jacobian direction needs.** Both mechanisms were checked by removing them, and
each is required at × 0.2:

- the step is damped (`J + λI`) until `Fᵀs > 0`, where `s` is the step;
- a step is accepted when it lowers either `‖F‖` or the NLL.

Without these, the Newton step from zero heads to a spurious minimum of `‖F‖` (η ≈ −1.1, `‖F‖` ≈ 50),
the same one Levenberg–Marquardt finds from zero.

**A prior trust region bounds the first steps.** The estimating equation has more than one root on
sparse data at large `π`. An unbounded Jacobian step out of the prior mean could jump into a far
root's basin in a single iteration, converge there, and be *kept*: the nats checks estimate the error
local to whatever root was reached, so at a far root their estimate is small and wrong (§6 measures a
17-nat population offset built from three such subjects). Each block step is therefore bounded by one
prior standard deviation per coordinate, doubling after every step the line search accepts in full —
so the off-profile modes above, tens of standard deviations out, are still reached in a few
iterations, by walking rather than jumping. No accepted value elsewhere moved: every §2–§5 result
regenerates within 3e-9.

**Cost on the Ka regimen.** Where both directions converge they reach the same mode to 1e-8. The
Jacobian direction's wider pass costs up to 1.5× per iteration, and it sometimes saves iterations.

| design | K | `joint_laplace` | block, arrow / Jacobian | composed (lookahead check), arrow / Jacobian |
|---|---:|---:|---:|---:|
| rich | 15 | 6.1 ms | 2.1 / 2.2 | 1.9 / 2.2 |
| sparse | 15 | 4.3 | 1.2 / 0.7 | 1.0 / 0.6 |
| rich | 30 | 16.2 | 2.3 / 2.6 | 2.8 / 3.1 |
| sparse | 30 | 14.1 | 2.2 / 1.8 | 1.9 / 1.5 |
| rich | 60 | 90.5 | 3.8 / 5.7 | 5.2 / 7.0 |
| sparse | 60 | 78.0 | 4.4 / 3.5 | 3.9 / 2.9 |

K = 60 timings are single runs. The Jacobian direction leaves composed 13–27× faster than `joint_laplace`
at K = 60.

### Every-dose Ka on the large-scale cohort (K = 181)

This is the acceptance scenario for "no fuss" IOV. An analyst adds an occasion-level `KAPPA_KA` block
that re-rolls at every dose (`π = 0.3`) to the #16 cohort's truth model
([`validation/large_scale`](../large_scale/README.md)): 300 subjects, 181 once-daily oral doses each.
That gives `K = 181` and a latent width of 184 per subject. Every treatment runs on every subject at
the truth fixed effects; population fitting under IOV is Stage 4. Two data variants:

- **as is:** the checked-in observations, simulated with no IOV (true `π = 0`);
- **resimulated:** the same subjects, doses and sample times, with every observation redrawn from
  the truth model plus every-dose `KAPPA_KA` at `π = 0.3` and deterministic combined noise.

Generated by `cargo run -p mantra-engine --example iov_large_scale_ka_evidence`. `just validation`
runs the smoke slice (one rich Study 1 subject and one sparse Study 3 subject, single-threaded,
[`reports/large_scale_ka_smoke.json`](reports/large_scale_ka_smoke.json)). `just
iov-large-scale-ka-full` runs all 300 subjects in both variants across 14 threads
([`reports/large_scale_ka_full.json`](reports/large_scale_ka_full.json), about 14 minutes). Settings
are evidence values, not Gate 1 defaults: structural trimming, relative-information screening at
0.01, and a 0.01-nat check tolerance. Every error and non-convergence stays in the counts.

![smoke slice](assets/large-scale-ka-smoke.png)

| subject | data | `joint_laplace` | block, arrow / Jacobian | composed (lookahead check), Jacobian | `structural_marginalization` |
|---|---|---:|---:|---:|---:|
| SUBJ-001 (Study 1, 19 samples) | as is | 1219 ms | 9 / 10 (−0.014) | 1548 ‡ (+0.003) | — |
| SUBJ-151 (Study 3, 2 samples) | as is | 946 | 7 / 9 (−0.004) | 10 (−0.004) | 518 (exact) |
| SUBJ-001 | resimulated | 1208 | 8 / 10 (−0.001) | 16 (−0.001) | — |
| SUBJ-151 | resimulated | 1417 | 10 / 12 (−0.006) | 14 (−0.006) | 772 (exact) |

Single-threaded wall time per subject, `laplace_nll − joint_laplace` in nats in parentheses, ‡ fell
back. On SUBJ-001 as is the block result is 0.0177 nats below the screened fallback, and the lookahead
estimate says 0.0161, so it is rejected at 0.01 nats and composed pays for the full-width path.

**Full cohort, composed with the lookahead check.** Wall times were measured with 14 subjects running
at once, which inflates every strategy (median `joint_laplace` 5.0–5.3 s against 0.9–1.4 s alone).
Compare them only within the run.

| study | data | block kept, Jacobian direction | fell back (Jacobian) | block kept, arrow direction | fell back (arrow) | median ms, Jacobian (joint) |
|---|---|---:|---|---:|---|---:|
| 1 (rich, 50) | as is | 25 | 25 estimate > tolerance | 22 | 22 estimate, 6 not converged | 4648 (6087) |
| 2 (troughs, 100) | as is | 98 | 2 not converged | 78 | 22 not converged | 22 (5727) |
| 3 (sparse, 150) | as is | 148 | 2 estimate | 142 | 1 estimate, 7 not converged | 14 (4340) |
| 1 | resimulated | 36 | 14 estimate | 34 | 13 estimate, 3 not converged | 31 (6255) |
| 2 | resimulated | 98 | 1 not converged, 1 failed | 69 | 31 not converged | 22 (5711) |
| 3 | resimulated | 149 | 1 estimate | 134 | 1 estimate, 15 not converged | 14 (4426) |

![cost by study](assets/large-scale-ka-cost.png)

Against the expectations written down before the measure existed:

- **`joint_laplace` costs about a second per subject evaluation.** Confirmed: 0.9–1.4 s single-threaded.
  With every strategy in the same parallel run, the population takes 1623 s (as is) or 2202 s
  (resimulated) of summed per-subject time.
- **`block_elimination` would be 50–100× faster.** Understated: 120–150× single-threaded (7–12 ms), and
  its search width stays at `q + r = 4` (`q + 2r = 5` for the Jacobian). Summed over the population,
  composed with the Jacobian direction takes 196 s against 1623 s (8×, as is) and 132 s against 2202 s
  (17×, resimulated). The remaining time is almost all the fallbacks.
- **Nearly every occasion's Ka information sits far below `1/π²`.** Confirmed: 45,000 of 46,492
  occasions on the trimmed subjects fall below relative information 0.01, and 99.7% below 1. Only
  Study 1's rich days and a few near-dose samples reach it (maximum 11.7). Screening at 0.01 changes
  the value by less than 0.02 nats on any subject, but those changes add up to +0.61 (as is) and +0.38
  nats (resimulated) over the population.
- **`structural_marginalization` mainly helps Study 3.** Confirmed: 2.6–2.7× median on Study 3, 1.2×
  on Study 2, and exact everywhere.
- **The truncation suits Ka because absorption completes before the next dose.** Only partly.
  The kept block errors are small (median |error| 0.002–0.003 nats on Studies 2–3), but they
  accumulate over switches. On rich Study 1 subjects the median |error| is 0.0099 (as is) and 0.0067
  (resimulated), with p90 0.023 and 0.015. It is mostly the `logdet` of the dropped curvature, and it
  is usually negative.

**Calibration holds at K = 181.** On converged block results with `0.002 < |error| < 0.1` nats, the
lookahead estimate's median relative error is 5% and its p90 is 18–19%. It differs from the
full-width estimate by 0.0002 nats at the median (at most 0.006), and its tail indicator (carry-over
two doses back) has median 0.021 and maximum 0.15. The misclassifications all sit at the tolerance:

- **kept although above 0.01 nats:** 1 subject as is (actual 0.0108, estimated 0.0071) and 3
  resimulated (0.0101–0.0125);
- **fell back although within tolerance:** 1 subject per variant. On resimulated SUBJ-154 the
  full-width estimate is wrong the same way, so it is not a lookahead effect: the Newton decrement
  (0.013) overstates what the screened fallback gains (actual −0.0025).

Far from tolerance the estimate still rejects, but it can undershoot badly. On as-is SUBJ-040, the
Jacobian search converged to a root 64 nats from the fallback, and the estimate read 0.60.

![calibration](assets/large-scale-ka-calibration.png)

![Ka information](assets/large-scale-ka-information.png)

Summed over kept results, the population objective moves by +0.19 nats (as is, 1104.6 total) and
−0.02 (resimulated).

> **Fixes landed with this measure.** Each was found here, and none changes a checked-in number in
> §2–§5 above.
>
> - **The screened fallback backtracked on rounding noise.** Near convergence, a screened
>   full-width search (the composed fallback, and `shrink_to_prior_mean`) rejected its exact Newton
>   step because the recomputed NLL rose by ~2e-14. It then halved the step about 20 times per
>   iteration, and every trial was a 184-wide pass: 11 s against 1.2 s for `joint_laplace` on
>   SUBJ-001. Both searches now take the roundoff slack `linearized_kappa` already used (1.5 s).
> - **The screened block search dropped the Jacobian direction's globalization.** It used the
>   gradient-norm merit whenever screening pinned a coordinate, so the Jacobian direction stopped at
>   iteration 0 on 22–29 subjects, including on-profile ones. It now uses the merit the unscreened
>   search uses.
> - **That either-or merit could cycle.** Accepting a step that lowers either `‖F‖` or the NLL took
>   an exact three-step cycle on as-is SUBJ-052 (NLL 99 → 2710 → 3832 → 99, κ ≈ 10) until the
>   iteration limit. A step that returns to an accepted (`‖F‖`, NLL) pair within 1e-6 relative is now
>   refused. Two stronger guards were tried and rejected: a Fletcher–Leyffer filter, and requiring a
>   record-low NLL. Both broke convergence on the × 0.2 off-profile subjects, whose search must pass
>   back above earlier values. After these fixes, composed with the Jacobian direction fails to
>   converge on 2 subjects as is (was 29) and on 1 resimulated (was 22), plus one resimulated
>   subject where the damped Jacobian gives no descent direction (`BlockFailed`).

## 6. Variance components: ω and π recovery, identifiability, and π → 0 (Stage 2, RQ2–RQ4)

Everything above evaluates the objective at fixed variance components. This section estimates them.

**The estimator is a research estimator, not production fitting.** θ and σ stay at truth, and only
`(log ω, log π)` is searched, by a bounded Nelder–Mead over the population sum of per-subject
occasion-aware Laplace NLLs (`mantra_engine::occasion_population::evaluate_population_occasion_aware`).
`π` is bounded below by `π_min = 1e-3`, because `Π` must be positive definite; an estimate there is
recorded as a boundary hit and stays in every denominator. Fitting with a `Π` block — outer gradients,
its own chart — is Stage 4. Treatments: `joint_laplace`, and composed (structural trimming,
relative-information screening at 0.01, `block_elimination` along the lookahead Jacobian with the
lookahead-1 nats check) at nats tolerances 0.01 and 0.1. Evidence settings, not Gate 1 defaults.

Generated by `cargo run -p mantra-engine --example iov_variance_component_evidence`; `just validation`
runs the smoke slice inline (24 s, [`reports/variance_components_smoke.json`](reports/variance_components_smoke.json)),
`just iov-variance-components-full` the full design grid (its recovery cells are the sparse designs at
`π_true ∈ {0, 0.3}`, 20 replicates each), and
`just iov-variance-components-cohort` the same profile on the #16 cohort at K = 181. Checked by
`validation/scripts/verify_iov_variance_components.py`.

### The exact control: a model linear in eta and kappa

`dA/dt = RATE + ETA + KAPPA` with additive error makes the marginal likelihood exactly Gaussian, so
Laplace is exact and any disagreement is a defect, not an approximation. The independent reference is
`mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik`, a dense
`N(m, diag(σ²) + Z G Zᵀ)` factored by Gaussian elimination with partial pivoting; `Z` is derived from
the event times alone and checked against the kernel itself (max mismatch 3.7e-13).

- `joint_laplace` equals the exact marginal at every `(ω, π)` tried, to **8e-11 nats** (bitwise on the
  smoke slice's own points).
- Both searches return the same minimizer: `ω̂ = 0.090523`, `π̂ = 0.130283` (12 subjects, K = 4).
- The composed treatment differs by up to **0.58 nats**, entirely at `π = π_min`, where relative
  screening pins every kappa. That is screening cost, not Laplace error — see π → 0 below.

![variance-component profiles](assets/variance-components-profiles-full.png)

### Laplace variance-component bias against the 3D oracle (K = 2)

Eight subjects, κ on Ka, rich sampling, profiled in π at ω = truth against the independent 3D
quadrature oracle.

| π | oracle NLL | `joint_laplace` | Laplace − oracle |
|---|---:|---:|---:|
| 0.10 | 75.5005 | 75.5476 | +0.047 |
| 0.20 | 70.7913 | 70.9286 | +0.137 |
| 0.30 | 70.2329 | 70.5014 | +0.268 |
| 0.45 | 72.1012 | 72.5878 | +0.487 |

Laplace sits **above** the exact marginal, and the gap grows with π — about 0.03 nats per subject at
π = 0.3. It grows fast enough to matter for a *profile*, but it is monotone in π over this range, so
both profiles put their minimum at the same grid point (π = 0.3). A bias that is monotone in π shifts
`π̂` less than its size suggests; the full grid quantifies that with replicates.

### π → 0

The occasion-aware objective must approach the eta-only objective of the same model without its
occasion block. It does, with a gap that shrinks like π² (16 doses, rich, 24 subjects, ω at truth;
the eta-only value is 1662.8454):

| π | `joint_laplace` − eta-only | composed (0.01 nats) − eta-only |
|---|---:|---:|
| 0.1 | −168.354 | −168.292 |
| 0.03 | −23.955 | −23.932 |
| 0.01 | −2.841 | **+0.742** |
| 0.003 | −0.258 | **+0.067** |
| 0.001 | −0.029 | **+0.007** |

**`joint_laplace` is continuous into the boundary; the composed treatment is not, and the reason is
the screening rule.** Screening pins a kappa when `data_information / (Π⁻¹)_ll < threshold`, and
`(Π⁻¹)_ll = 1/π²`, so as π falls *every* kappa is screened. Below π ≈ 0.01 the composed objective
therefore turns positive: it is the eta-only objective plus the pinning cost, when the exact value is
below it. A relative screening threshold is scale-free in the data but not in π, which is exactly
where a fit searching towards a small π̂ would be misled: the same rule that makes screening free at
π = 0.3 breaks the π → 0 limit.

**This is what Gate 1 replaced.** The `composed` column above is the relative rule, kept because
every number in §2–§6 was measured under it. Decision Gate 1 chose `ScreeningRule::EstimatedNats`
instead, and §7 runs both rules over this same π grid: the nats rule holds the π = 0.01 row to
+0.003 nats of `joint_laplace` where the relative rule is +3.58, and agrees with it exactly at
π ≥ 0.03.

### Identifiability: information in (log ω², log π²)

Central differences of the population `joint_laplace` NLL at truth (π = 0.3, 24 subjects, κ on Ka),
with two step sizes reported for agreement.

| design | eigenvalues | condition | ω–π correlation | individually ill-conditioned |
|---|---|---:|---:|---:|
| K = 4, rich | 9.87, 27.05 | 2.7 | +0.000 | 0 of 24 |
| K = 4, sparse | 10.20, 10.39 | 1.0 | +0.004 | 0 |
| K = 16, rich | 10.02, 112.28 | 11.2 | −0.001 | 1 |
| K = 16, sparse | 10.26, 42.93 | 4.2 | −0.001 | 0 |

- **ω and π are essentially orthogonal in this parameterization**, on every design tried: |correlation|
  ≤ 0.004. The ω–π confounding RQ3 asks about does not appear where κ sits on a *different* parameter
  from η; the full grid also runs κ on the same parameter as η, which is where it should appear if it
  does.
- **π's information grows with K, ω's does not.** The smallest eigenvalue is ω's and stays ~10 (24
  subjects); the largest is π's and scales with the number of occasions and with sampling density.
![(log ω², log π²) information](assets/variance-components-information-full.png)

- **Individual subjects are far weaker than the pooled information**, which is the point of RQ3: the
  per-subject 2×2 contributions are plotted alongside, and a subject can be ill-conditioned while the
  population is not.

### The composed objective is not smooth in π

Nine-point π profiles on one dataset (16 doses, sparse, 24 subjects), as offsets from `joint_laplace`:

| nats tolerance | max abs offset | largest jump between neighbouring π |
|---|---:|---:|
| 0.01 | 0.76 | 0.71 |
| 0.1 | 70.88 | 70.90 |

- At **small π** both tolerances carry the screening cost above (0.72–0.77 nats at π ≤ 0.07).
- At **large π** the 0.1 tolerance keeps block results that are 7–71 nats wrong. Those are *far roots*
  of the estimating equation: with the prior trust region (§5) the search reaches them only on a few
  subjects, and the lookahead-1 estimate at them is 0.04–1.7 nats — above the 0.01 tolerance at this
  scale, and below 0.1. **The nats tolerance is part of the guard against far roots**, but only part:
  on 60 subjects the 0.01 tolerance keeps one too (+27.6 nats at π = 0.8, below). A per-subject
  tolerance cannot bound a population objective's error, and nothing here bounds *which root* the
  search reports.
- Either way the population objective moves discontinuously in π as subjects switch carrier, so an
  outer search over it cannot assume smoothness.

### Recovery (simulation–estimation)

![ω and π recovery](assets/variance-components-recovery-full.png)

The smoke slice runs two replicates of one design (K = 4, rich, κ on Ka, 24 subjects); the full grid
runs 20 per cell across both κ placements and K ∈ {4, 16}, sparse sampling, at π_true ∈ {0, 0.3}.
Each replicate also fits ω alone under the misspecified IIV-only model, and reports
`LRT = 2 (NLL_IIV − NLL_IOV)`.

- **π_true = 0.3:** `π̂ = 0.274` and `0.290`; `ω̂ = 0.235` and `0.309` against ω_true = 0.3. The
  IIV-only fit absorbs almost nothing into ω (`ω̂_IIV = 0.238`, `0.302`), and the LRT is 144 and 207 —
  IOV of this size is not subtle.
- **π_true = 0:** `π̂` lands on the boundary (1e-3) in one replicate and at 0.057 in the other, with
  LRT 0.0 and 0.81 — consistent with the 50:50 χ²₀:χ²₁ mixture the boundary implies, which the full
  grid tests properly.
- **Treatments agree with each other far better than either agrees with truth**: composed at 0.01 nats
  and `joint_laplace` return `π̂` within 0.0002 of each other at π_true = 0.3, at a fraction of the
  cost (0.1 s against 1.8–2.2 s per estimate here). The exception is again small π: at π_true = 0 the
  screening cost keeps composed's `π̂` off the boundary (0.017 against 0.001).

### The full grid (`just iov-variance-components-full`, 17 min)

Every section above at 60 subjects, plus simulation–estimation over the sparse designs at
`π_true ∈ {0, 0.3}`, 20 replicates each, for all three treatments. Reported as mean ± sd over
replicates (`ω_true = 0.3`).

| design | π_true | `joint_laplace` ω̂ | π̂ | at the π bound | composed 0.01 π̂ | IIV-only ω̂ |
|---|---:|---:|---:|---:|---:|---:|
| κ on CL, K = 4 | 0 | 0.302 ± 0.023 | 0.015 ± 0.017 | 10/20 | 0.018 ± 0.019 | 0.303 ± 0.022 |
| κ on CL, K = 4 | 0.3 | 0.315 ± 0.037 | 0.300 ± 0.028 | 0/20 | 0.301 ± 0.028 | **0.377 ± 0.026** |
| κ on CL, K = 16 | 0 | 0.306 ± 0.031 | 0.007 ± 0.007 | 8/20 | 0.004 ± 0.004 | 0.306 ± 0.031 |
| κ on CL, K = 16 | 0.3 | 0.296 ± 0.031 | 0.296 ± 0.008 | 0/20 | 0.296 ± 0.008 | 0.307 ± 0.031 |
| κ on Ka, K = 4 | 0 | 0.290 ± 0.040 | 0.033 ± 0.036 | 10/20 | 0.034 ± 0.035 | 0.290 ± 0.040 |
| κ on Ka, K = 4 | 0.3 | 0.290 ± 0.031 | 0.290 ± 0.022 | 0/20 | 0.290 ± 0.022 | 0.291 ± 0.031 |
| κ on Ka, K = 16 | 0 | 0.291 ± 0.025 | 0.017 ± 0.028 | 15/20 | 0.028 ± 0.031 | 0.291 ± 0.025 |
| κ on Ka, K = 16 | 0.3 | 0.299 ± 0.020 | 0.275 ± 0.013 | 0/20 | 0.275 ± 0.014 | 0.298 ± 0.020 |

- **π is recovered, with a small downward bias that grows with K on the Ka designs** (0.275 ± 0.013 at
  K = 16 against a truth of 0.3; 0.290 at K = 4). On the CL designs it is unbiased to within the
  replicate sd. ω̂ is within one sd of truth everywhere.
- **IIV-only misspecification inflates ω only where κ shares η's parameter.** With κ on CL at
  π_true = 0.3, the IIV-only fit returns ω̂ = 0.377 against a truth of 0.3 — it absorbs the occasion
  variance. With κ on Ka it returns 0.291, i.e. nothing: the misspecified model cannot absorb
  variability the structure does not let it reach. That is the RQ2 answer, and it is structural, not
  statistical.
- **At π_true = 0 the estimate sits on or near the boundary**, with 8–15 of 20 replicates at the bound
  and a median LRT of 0.00 — the point mass the 50:50 χ²₀:χ²₁ mixture predicts. Where IOV is real the
  LRT is 90 (Ka, K = 4) to 4522 (CL, K = 16).
- **The treatments agree with each other to the third decimal of π̂** on every cell except π_true = 0
  at K = 16 Ka, where screening keeps composed off the boundary (0.028 against 0.017).

**ω–π confounding appears exactly where the placement predicts it.** The asymptotic correlation is
−0.08 (K = 4, rich) and −0.14 (K = 4, sparse) with κ on CL, against |correlation| ≤ 0.006 with κ on Ka,
and it weakens as K grows (−0.018 at K = 16 sparse). The κ-on-CL designs are also the ones with
individually indefinite subjects (1–3 of 60). So RQ3's confounding is real but mild, and it is a
property of where the occasion effect sits, not of IOV as such.

**A far root survives the 0.01 tolerance at this scale.** On the 41-point profile (60 subjects, K = 16
sparse) the composed offset from `joint_laplace` reaches **+27.6 nats at π = 0.8** at the 0.01
tolerance and **+71.3 at π = 0.57** at 0.1, with 2.1–2.3 nats of screening cost at π ≤ 0.07. A
per-subject nats tolerance bounds neither the population error nor which root the block search
reports, and §5's trust region narrows the problem without removing it.

**Gate 1 resolved this with the mode guard**, not with a population-level statement: §7 shows the
far root sits 4.17 prior standard deviations from the prior mean, and that rejecting block modes
beyond 3 brings this same +27.6 nats to +0.20. A population budget does *not* help here — the far
root's own estimated error is small by construction — which is why the budget and the mode guard are
both in the production policy and neither replaces the other.

**The oracle's own limit.** At 24 subjects and 64 quadrature intervals the K = 2 profile agrees with
`joint_laplace` to +0.14…+1.45 nats over π ∈ [0.1, 0.5] (both minimized at π = 0.25), but at π = 0.05
the oracle sits 1.84 nats *above* Laplace, where the posterior is far narrower than the prior window
the quadrature samples. Below π ≈ 0.1 the oracle, not Laplace, is the less trustworthy of the two.

### The K = 181 cohort (`just iov-variance-components-cohort`, 50 min)

The same profile on the #16 cohort: 300 subjects, every-dose `KAPPA_KA`, at the truth θ and Ω, for
the checked-in data (true `π = 0`) and for the same design resimulated with `π = 0.3`.

![K = 181 cohort profiles](assets/variance-components-cohort.png)

| π | as is: joint | composed 0.01 | composed 0.1 | resimulated: joint | composed 0.01 | composed 0.1 |
|---|---:|---:|---:|---:|---:|---:|
| 0.001 | 1067.372 | +0.005 | +0.005 | 1491.183 | +0.019 | +0.019 |
| 0.01 | 1067.274 | +0.286 | +0.286 | 1489.619 | +1.011 | +1.011 |
| 0.03 | **1066.626** | +0.962 | +0.962 | 1477.568 | +1.535 | +1.535 |
| 0.1 | 1066.737 | **+0.078** | **+0.078** | 1394.706 | +0.144 | +0.132 |
| 0.2 | 1078.974 | +0.068 | −0.011 | 1319.730 | +0.174 | +0.134 |
| 0.3 | 1104.625 | +0.185 | −0.004 | **1302.665** | **+0.382** | **+0.305** |
| 0.45 | 1177.309 | +0.582 | +0.084 | 1845.367 | −506.062 | −465.417 |

Bold marks each profile's own minimum over the grid. Composed columns are offsets from that variant's
`joint_laplace`.

- **The truth is recovered where there is IOV.** The resimulated profile's minimum is at π = 0.3 for
  every treatment, and `joint_laplace`'s π = 0.3 value, 1104.6 on the as-is data, reproduces the
  population total the earlier K = 181 measure recorded independently.
- **With no IOV in the data, `π̂` is not 0.** The as-is profile bottoms at π = 0.03 rather than at its
  1e-3 bound. The cohort has 46,492 occasions, nearly all of them nearly uninformative, and a small
  positive π̂ fits their noise — the RQ4 risk this scenario was flagged for.
- **The screening rule moves the minimum.** Composed's as-is profile bottoms at π = 0.1, not 0.03,
  because its screening bias peaks (+0.96 nats) exactly where `joint_laplace`'s minimum is: at π = 0.03
  relative information straddles the 0.01 threshold, so a large share of the 181 occasions per subject
  are pinned. Below and above that the bias falls away (+0.005 at π = 0.001, +0.07 at π = 0.2). A rule
  that is free at π = 0.3 shifts `π̂` by a factor of three near zero. **Gate 1's nats screening rule
  puts the minimum back at π = 0.03** and cuts that peak bias to +0.096 — §7 runs the same profile.
- **Cost.** Each `joint_laplace` profile costs ~23 min (14 threads); composed costs 54 s at 0.01 nats
  and 17 s at 0.1 — **25–80× faster** over the whole profile, with no point worse than 1.6 nats except
  where the reference itself failed (below).
- **`joint_laplace` is not an infallible reference at large π.** At π = 0.45 resimulated, one subject
  (SUBJ-092) hits the 100-iteration cap in the full-width search and contributes 512.9 nats where
  composed's block carrier reaches 7.3 — the whole −506 nat "offset" is that one subject, and the
  composed value is the better one. The same subject is why the π = 0.2 points take 580 s against
  ~130 s elsewhere. Profile points record their reference's non-convergence, and
  `verify_iov_variance_components.py` only tolerates a composed value below the reference where the
  reference did not converge.
- **The eta-only baseline carries its own caveat:** on this cohort 107 (as is) and 100 (resimulated)
  of 300 eta-only searches do not converge under the default policy, so the `π = 0` comparison value
  (1072.897 as is) is looser than the occasion-aware profile points, which converge everywhere except
  the points noted above. (`PopulationEvaluation::failed_subjects` counts unconverged searches plus
  hard failures; there were no hard failures, and every subject is in the objective.)

## 7. Decision Gate 1: the guards, and the chosen policy

Everything above measures mechanisms. This section is the gate itself: what the three open choices
cost, and what `ComposedLatentTreatmentPolicy::production()` was set to as a result. The four guards
and their derivations are in [`STRATEGIES.md`](STRATEGIES.md#decision-gate-1s-four-guards); the
choices and the reasoning are in
[`STRATEGIES.md`](STRATEGIES.md#decision-gate-1--decided).

Generated by the same two examples as §5 and §6 — `iov_variance_component_evidence`'s `guards` and
`continuity` sections, and `iov_large_scale_ka_evidence`'s `composed_per_switch_tolerance` and
`composed_gate1_default` strategies — so every number here sits beside the evidence it replaces. The
smoke slices run inline in `just validation` (`guards` 1.3 s, `continuity` 8.1 s; the warm run is now
4.6 min); the tables below are the on-demand `--mode full` runs.

The π → 0 and guard claims below are checked, not just recorded:
`validation/scripts/verify_iov_variance_components.py` asserts that the nats screening rule is never
further from `joint_laplace` than the relative rule, that the tightest swept mode guard bounds the
population offset where an unguarded run is more than a nat out, and that the budget brings the
population estimate within itself whenever it re-runs anything.

### The screening rule, and the π → 0 limit

Sixteen doses, rich, 60 subjects, ω at truth; the occasion-aware objective against the
eta-only objective of the same model without its occasion block (4117.0009). The two
screening columns differ in nothing but which coordinates screening pinned.

| π | `joint_laplace` − eta-only | relative − eta-only | **nats** − eta-only | relative − joint | **nats** − joint |
|---|---:|---:|---:|---:|---:|
| 0.1 | -435.409 | -435.270 | -435.270 | +0.139 | +0.139 |
| 0.03 | -63.299 | -63.238 | -63.238 | +0.060 | +0.060 |
| 0.01 | -7.554 | +1.889 | -7.546 | +9.443 | +0.008 |
| 0.003 | -0.686 | +0.170 | -0.389 | +0.856 | +0.297 |
| 0.001 | -0.076 | +0.019 | +0.001 | +0.095 | +0.078 |

- **The relative rule's error does not shrink with π.** At π = 0.01 it is 9.44 nats — larger than the
  whole IOV signal, which is 7.55 — and it puts the composed objective *above* the eta-only objective
  the exact value sits below. That is the defect §6 recorded, and it is what moved the cohort π̂ from
  0.03 to 0.1.
- **The nats rule is free where the old rule was right.** At π ≥ 0.03 the two pin the same
  coordinates and their columns agree exactly. It diverges only where the relative rule breaks, and
  there it is three orders of magnitude closer: +0.008 nats against +9.44.
- **Its error is bounded by construction**, at `nats_threshold` per pinned coordinate. Deep in the
  boundary it too pins everything — at π = 0.001 each coordinate's own gain really is below 1e-3 —
  but by then the total it can lose has fallen with π, and the 0.078 observed sits far under the 0.96
  that bound allows over 960 coordinates.

### The far root, and what each guard does about it

Sixty subjects, κ on Ka, K = 16 sparse — the design whose profile §6 recorded a +27.6 nat far root
on. Every variant uses the lookahead-1 check at an absolute 0.01 nats, so only the guard changes.
Offsets are from that variant's own `joint_laplace`.

![Gate 1 guards](assets/variance-components-guards-full.png)

| variant | π = 0.3 | π = 0.57 | π = 0.8 |
|---|---:|---:|---:|
| relative screening (§5’s policy) | +0.120 | +0.138 | +27.582 |
| nats screening | +0.120 | +0.138 | +27.582 |
| + mode guard 6 | +0.120 | +0.138 | +27.582 |
| + mode guard 4 | +0.120 | +0.138 | +7.772 |
| + **mode guard 3** | +0.120 | +0.138 | +0.201 |
| + population budget 0.1 | +0.107 | +0.041 | +27.530 |
| + **mode guard 3 and budget** | +0.107 | +0.041 | +0.131 |

- **The far root sits 4.17 prior standard deviations out.** A guard at 6 never sees it; at 4 it
  catches that root and exposes another at 3.64; at 3 the population offset falls to +0.20 nats. That
  is why the limit is 3 and not a rounder number.
- **The budget cannot catch a far root, and was never going to.** Both nats checks estimate the error
  local to whichever root was reached, so a far root's contribution to the population estimate is
  small — the whole cohort estimate at π = 0.8 is 0.133 nats against an actual +27.58. The budget
  moved it to +27.53.
- **The mode guard cannot bound accumulated error either.** At π ≤ 0.57 it fires on nothing, while
  the budget takes +0.138 nats to +0.041 for 7 re-runs (0.06 s).
- **The two guards are complementary, and neither substitutes for the other.** Together they are
  better than either alone at every π measured: +0.107, +0.041 and +0.131, where the mode guard alone
  leaves +0.201 at π = 0.8 and the budget alone leaves +27.53. The furthest kept block mode falls
  from 4.17 prior standard deviations to 1.66 under the guard and 1.24 under both, and the fallback
  count at π = 0.8 goes 32 → 34.
- **The two screening rules agree here**, as the π → 0 table predicts: this design's π values are all
  well above where the relative rule breaks.

### The cohort profile: does the chosen policy find the right π̂?

§6 recorded the sharpest consequence of the relative screening rule: on the #16 cohort with no IOV
in the data, `joint_laplace`'s profile bottoms at π = 0.03, but the composed one bottoms at **0.1**,
because the screening bias peaks (+0.96 nats) exactly where the true minimum sits. That is the test
the chosen policy has to pass. Composed columns are offsets from that variant's own `joint_laplace`.

![K = 181 cohort profiles](assets/variance-components-cohort.png)

| π | as is: `joint_laplace` | relative | **Gate 1** | resimulated: `joint_laplace` | relative | **Gate 1** |
|---|---:|---:|---:|---:|---:|---:|
| 0.001 | 1067.372 | +0.005 | **+0.004** | 1491.183 | +0.019 | **+0.013** |
| 0.01 | 1067.274 | +0.286 | **+0.092** | 1489.619 | +1.011 | **+0.146** |
| 0.03 | 1066.626 | +0.962 | **+0.096** | 1477.568 | +1.535 | **+0.118** |
| 0.1 | 1066.737 | +0.078 | **+0.019** | 1394.706 | +0.144 | **+0.036** |
| 0.2 | 1078.974 | +0.068 | **+0.084** | 1319.730 | +0.174 | **+0.088** |
| 0.3 | 1104.625 | +0.185 | **+0.061** | 1302.665 | +0.382 | **+0.056** |
| 0.45 | 1177.309 | +0.582 | **+0.063** | 1845.367 | -506.062 | **-35.939** |

| | `joint_laplace` | relative | **Gate 1 default** |
|---|---|---|---|
| as is (true π = 0), minimum at | π = 0.03 | **π = 0.1** | **π = 0.03** |
| resimulated (true π = 0.3), minimum at | π = 0.3 | π = 0.3 | π = 0.3 |
| profile cost, as is / resimulated | 1316 s / 1326 s | 46 s / 83 s | 190 s / 261 s |

- **The chosen policy recovers the exact minimum.** At π = 0.03 its bias is +0.096 nats against the
  relative rule's +0.962 — a tenfold reduction precisely where the old rule's bias peaked — and the
  as-is profile bottoms at π = 0.03 again, not 0.1.
- **It is uniformly closer at every π**, on both variants: at most +0.15 nats against the relative
  rule's +1.54, and at π = 0.45 resimulated it sits −35.9 from the reference where the relative rule
  sits −506 (that point is the subject whose *reference* hits its iteration cap, recorded in §6).
- **It costs about four times the biased rule and stays 5–7× faster than `joint_laplace`**, because
  nats screening pins fewer coordinates and the mode guard sends a few more subjects to the exact
  carrier. That is the trade Gate 1 accepted: the cheaper rule was cheap because it was skipping
  work that mattered.

### The tolerance form, at K = 181

The #16 cohort: 300 subjects, 181 once-daily doses each, every-dose `KAPPA_KA`, evaluated at the
truth fixed effects. The whole population, summed, on 14 threads.

| treatment | as is: total | vs joint | block kept | resimulated: total | vs joint | block kept | worst kept error |
|---|---:|---:|---:|---:|---:|---:|---:|
| `joint_laplace` | 1861 s | 1× | — | 2401 s | 1× | — | — |
| composed, **absolute** 0.01 nats | 164 s | 11× | 273/300 | 110 s | 22× | 285/300 | 0.0180 |
| composed, **per-switch** 1e-4 | 57 s | 33× | 290/300 | 13 s | 188× | 299/300 | 0.0205 |
| **Gate 1 default** (per-switch + nats screening + mode guard 3) | 72 s | 26× | 288/300 | 5 s | 469× | 300/300 | 0.0172 |

- **The per-switch tolerance is what makes the block carrier pay off at this `K`.** An absolute 0.01
  nats rejects the subjects whose error accumulated over the most switches — exactly the richly
  sampled ones the full-width fallback costs most on, which then pay for the block attempt *and* the
  full pass. Moving to a per-switch allowance takes the population from 164 s to 57 s (as is) and
  110 s to 13 s (resimulated), against `joint_laplace`'s 1862 s and 2401 s.
- **It buys that with 0.02–0.03 nats on the worst subject**, i.e. under 2e-4 nats per switch, against
  a population objective of order a thousand.
- **The mode guard's cost is visible and small.** The Gate 1 default is slower than the per-switch
  tolerance alone on the as-is data (72 s against 57 s) because it sends two more subjects to the
  exact carrier. That is the guard doing its job at a price worth paying.
- Median per-subject time is 5.6 s under `joint_laplace` and 17 ms under every composed variant — a
  332× median speed-up. The population totals differ from that ratio because they are dominated by
  whichever subjects fell back.

## 8. Unit and integration tests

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
- `mantra-engine` `occasion_execution::tests` (carry-over regression): an unsampled occasion's
  kappa reaches later records through carried-over state, matching an independent closed form in
  value and in `∂/∂κ₀` for both kernels.
- `mantra-engine` `shrink_to_prior_mean::tests`: threshold 0 reproduces `joint_laplace`
  bit-for-bit; structurally non-informative groups have exactly zero data information, are shrunk,
  and match both `joint_laplace` and `structural_marginalization` to 1e-8; a `CarryOverOnly` group's
  error against the 3D oracle stays bounded and its gap to `joint_laplace` falls monotonically as
  carry-over washes out; shrinking an informative kappa is visibly worse; a partial-group shrink
  under a correlated 2×2 Π lifts to an independent hand solve of `Π_UA Π_AA⁻¹ κ_A`; the data
  information diagonal matches finite-difference sensitivities; `generic_ode` agrees with the
  analytical kernel.
- `mantra-engine` `block_elimination::tests`: the Schur-complement step and `logdet` match a dense
  Cholesky of the same arrow matrix to 1e-12; a single-occasion truncated carrier equals the full
  carrier bit-for-bit; the truncated Hessian is exactly arrow-shaped where the full one is not;
  under a one-week washout it matches `joint_laplace` to 1e-10; its error and its dropped
  carry-over sensitivity both grow strictly as occasions move closer; `generic_ode` agrees.
- `mantra-engine` `occasion_execution::tests` (search robustness, Stage 2): a Newton step that no
  backtracking can evaluate stops the search at its last evaluable point with `StepNotEvaluable`
  instead of propagating the error; the prior trust region's caps are the prior standard deviations
  of `[eta; kappa_0; ...]` and scale a step to the tightest of them.
- `mantra-engine` `block_elimination::tests` (prior trust region): on a sparse six-occasion design at
  `π = 0.8` the same Jacobian search run unbounded converges to a root 2.9 prior standard deviations
  out and 8.9 nats from `joint_laplace`, while the bounded search stays on its own branch and within
  0.006 nats.
- `mantra-engine` `occasion_population::tests`: the population objective equals a hand loop over
  subjects for both treatments and is bitwise identical across thread counts; a failing subject is
  reported and leaves the objective undefined rather than being dropped; a plan with no occasion
  block is rejected.
- `mantra-engine` `simulate::tests::occasion_aware`: drawn latents match `Ω ⊕ (I_K ⊗ Π)` in mean and
  covariance over 4000 replicates, with groups uncorrelated with each other and with eta; records are
  the occasion-aware predictions at the drawn latent, with noise from the same residual stream the
  eta-only simulator uses.
- `mantra-engine`/`mantra-fit`/`mantra-information`/`mantra-geometry` rejection tests: every eta-only
  entry point (simulation, conditional NLL and its derivatives, subject and population evaluation,
  stochastic simulation, every optimizer, every information kind, geometry) rejects a plan with an
  occasion-level block as `Unsupported`, naming issue #52, rather than failing later on an unresolved
  kappa.
- `mantra-reference` `marginal_likelihood::tests`: the dense Gaussian marginal reproduces the
  compound-symmetry closed form for a random intercept, and a hand-expanded bivariate density for a
  two-latent design with a correlated `G`.
- `mantra-engine` `block_elimination::tests` (arrow damping): an indefinite arrow matrix gets the
  dense damped Cholesky's step and `logdet` to 1e-10, and a bounded step, where per-block damping
  gave ~1e10.
- `mantra-engine` `composed_latent_treatment::tests`: degenerate policies reproduce `joint_laplace`,
  `structural_marginalization`, `block_elimination`, and `shrink_to_prior_mean` bit-for-bit; a
  `CarryOverOnly` group has exactly zero truncated information and stays exactly at the prior mean
  under the block carrier (screening it changes nothing); structural trimming then block matches
  `joint_laplace` to 1e-10 under washout at reduced width; a partial-group shrink under a correlated
  2×2 Π keeps the projected Hessian arrow-shaped and the variable-block arrow solve exact to 1e-12;
  the normalized diagnostic is invariant to dose scale, matches its closed form
  `max(kT, √3·|kT(kT−1)|)·e^{−kT}/(1+e^{−kT})`, and falls with washout while the rejected at-switch
  ratio `kT` rises; the fallback engages at 12h spacing (and then equals the full-width path
  exactly) and not at 72h; dropped curvature alone triggers it on an off-profile carry-over design
  where the gradient-only measure would not; a non-converged block search falls back and is
  recorded; invalid policy numbers are rejected; `generic_ode` agrees with the analytical kernel;
  and an every-dose oral Ka design stays within 5e-3 nats of `joint_laplace` while reporting a
  2–10% normalized carry-over.
- `mantra-engine` `composed_latent_treatment::tests` (nats checks): both estimates vanish under a
  one-week washout and fall within 10% of the actual block error from 0.002 to 0.16 nats as
  occasions close; neither term alone would do (the decrement is ~0.5% of the error at 24 h, and the
  `logdet` term alone misses ~30% of it at 12 h); with two segments the lookahead estimate equals the
  full-width one; on the every-dose Ka design both nats checks keep the block result that the
  normalized check rejects, and estimate its negative error to 3e-4; on the off-profile carry-over
  design both fall back, and their estimate matches the gap to the *screened* fallback, not to
  unscreened joint; an estimate that needed damping is never trusted, whatever the tolerance; negative
  or NaN nats tolerances are rejected; `generic_ode` estimates agree with the analytical kernel's.
- `mantra-engine` `block_elimination::tests` (lookahead passes): shifting kappa blocks is the explicit
  block permutation and, for one block, exactly the original washout drop; a lookahead covering every
  segment reproduces the full carrier to 1e-12 for both kernels with `r = 2`; a pooled group live in
  two segments accumulates both derivatives (lookahead 2 equals the full carrier, lookahead 1 visibly
  does not); lookahead 1 keeps adjacent kappa coupling, zeroes coupling two segments apart exactly,
  cuts the band error by more than 5× against lookahead 0, and equals the full carrier under washout.
- `mantra-engine` `block_elimination::tests` and `composed_latent_treatment::tests` (search
  directions):
  - **Jacobian carrier.** It keeps the truncated NLL and gradient, to 1e-12 on the analytical kernel
    and 1e-8 on `generic_ode`. Its Jacobian matches finite differences of `F` to 1e-6 when lookahead 1
    covers every segment, and is non-symmetric there. With three occasions it is more than 5×
    closer to them than the arrow Hessian. Under a one-week washout it equals the arrow Hessian.
  - **Linear algebra.** The structured bordered block-triangular solve equals a dense LU. A pooled
    group recurring after a newer one takes the dense solve and reaches the arrow direction's mode
    to 1e-8. The Jacobian has no `logdet`.
  - **Off-profile searches.** On × 0.2, × 2 and × 5 data, the arrow search stops with
    `LineSearchExhausted`, and the composed fallback follows within 5 iterations (it used to spend
    all 100). The Jacobian direction converges in ≤ 25 iterations to an independently verified zero
    of `F`, 0.05+ nats from joint. Composed with it then falls back on the nats estimate rather than
    on non-convergence. Both return the joint value exactly.
  - **Where both converge.** On every-dose Ka and 24 h IV, including a screened composed search, the
    two directions agree to 1e-8 in the mode and 1e-9 in the Laplace value.
  - **Kernels.** `generic_ode` agrees with the analytical kernel.
  - **Screened Jacobian search.** Behind a leading unsampled dose that screening pins, the × 0.2,
    × 2 and × 5 off-profile searches still converge through the screened path, and composed falls
    back on the check rather than on non-convergence (it stopped at iteration 0 under the gradient-norm
    merit).
- `mantra-engine` `occasion_execution::tests` (line-search merits):
  - **Rounding noise.** On a stiff quadratic whose recomputed NLL rounds up by 2e-14 near the mode,
    the roundoff-slack merit converges in two evaluations. The plain objective merit backtracks more
    than 50 times and does not converge.
  - **Cycles.** On three points the Newton step visits in turn, each lowering `‖F‖` or the NLL
    against the one it leaves (values from as-is SUBJ-052), the either-or merit refuses the revisit and
    stops within the first cycle. Without the revisit guard the search runs to its iteration limit.
- `mantra-engine` `linearized_kappa::tests`: FO and FOCE both match an independent closed-form
  Gaussian marginal to 1e-6 for a model exactly linear in kappa; both outer gradients (fixed
  reference, and FOCE's total derivative through `κ̂(η)`) match finite differences, and dropping
  the `κ̂(η)` path gives a visibly wrong gradient; FO's error grows with π while FOCE stays within
  0.3 nats; log-normal residuals and censored records are rejected explicitly; `generic_ode`
  agrees for both variants.
- `mantra-reference` `marginal_likelihood::tests`: the 3D oracle matches 2D × 1D when an axis is
  independent, and a closed-form correlated linear-Gaussian marginal.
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
- `mantra-engine` `posterior_variance::tests` (Stage 3 substrate): the dense Cholesky-based
  diagonal-of-inverse extraction matches an independent Jacobi-eigendecomposition oracle
  (`mantra_reference::diagnostics::reference_posterior_variance_diagonal_via_eigendecomposition`)
  to machine precision on a coupled fixture.
- `mantra-engine` `block_elimination::tests` (Stage 3 substrate): the closed-form arrow posterior
  variance `[H⁻¹]_{gg} = D_g⁻¹ + W_g S⁻¹ W_gᵀ` matches a dense inversion of the same full Hessian on
  a coupled (non-diagonal η–κ) design to 1e-8 relative; a naive `D_g⁻¹`-only shortcut is shown to
  diverge on the same fixture.
- `mantra-engine` `occasion_diagnostics::tests` (Stage 3, all five candidates): posterior-variance
  shrinkage differs meaningfully between coupled and decoupled kappa placement; a marginalized
  group reports no posterior variance or information distance, never a fabricated value; a
  population/evaluation subject-count mismatch is rejected; Pooled's provenance-filtered shrinkage
  matches naive pooling exactly when nothing is pinned, and is measurably lower than naive pooling
  once something is; Per-index's bucket membership matches a known-in-advance heterogeneous-K
  design exactly, and every bucket below the low-n guard reports `None`; Stratified's stratum
  membership is threshold-invariant while the provenance split within it is not, and
  `(informativeness, provenance)` cells are reported distinctly rather than merged; Geometry-first's
  `d_info²` is materially π-invariant across a 4× π sweep (measured ratio 1.91×) where the naive
  `κ̂ᵀΠ⁻¹κ̂` form visibly scales with `1/π²` (measured ratio 0.12×).
- `mantra-engine` `occasion_population::tests`: `JointLaplace` and `Composed` both retain the
  per-subject kappa mode, posterior variance, and provenance (Stage 3 substrate; `JointLaplace`
  previously dropped `mode` entirely for this population treatment).

Regenerate with `just validation` (the schedule gallery, the oracle, the `joint_laplace`,
`structural_marginalization`, cross-strategy comparison, composed-treatment, large-scale Ka smoke,
and shrinkage-evidence smoke examples, and every figure run inline; the comparison's 3D quadrature
oracles take about fifteen seconds in release, the large-scale smoke slice about sixteen, the
composed evidence about two, and the shrinkage smoke slice under a second). The full large-scale Ka
measure runs on demand with `just iov-large-scale-ka-full`; the full shrinkage comparison with
`just iov-shrinkage-full`.

---

## 9. Shrinkage and EBE diagnostics under IOV (Stage 3)

All five candidates named in the Stage 3 status row above are implemented in
`crates/mantra-engine/src/occasion_diagnostics.rs` and compared by
`crates/mantra-engine/examples/iov_shrinkage_evidence.rs` over four hand-built designs plus the
K = 181 large-scale cohort (`--mode cohort`). The math, applicability, cost, and each candidate's
own falsifying test are in [`SHRINKAGE.md`](SHRINKAGE.md); this section is the running evidence
record.

**Decision Gate 2 is decided.** Unlike Decision Gate 1, which picked one composed latent-treatment
policy, Gate 2 does not pick a winner among the five candidates below — a user decision, not one
the comparative evidence alone produced — since they report genuinely different diagnostic facts
(empirical spread, per-subject curvature, an informativeness-stratified split, an
information-weighted distance), not competing estimates of the same one. Production will report
all five together under a `kappa_shrinkage` schema section whenever a model declares an
occasion-level block (Stage 4's job). What the cohort-scale evidence below *did* decide is which
four are cheap enough to compute by default (`KappaShrinkageCandidate::default_candidates()`) and
which one (`GeometryFirst`) is opt-in only. See `SHRINKAGE.md`'s "Decision Gate 2 — decided"
section for the full choices table.

### What landed

Issue #52 Stage 3's substrate: `KappaCoordinateProvenance` (`Estimated`/`Pinned`/`Marginalized`)
and a `posterior_variance` field threaded through every occasion-aware result type
(`OccasionAwareLaplaceResult`, `BlockEliminationResult`, `ShrinkToPriorMeanResult`,
`ComposedLatentTreatmentResult`, `OccasionSubjectEvaluation`), reusing a Hessian each search
already computes and previously discarded, plus a closed-form arrow extraction for the
block-elimination carrier. An independent Jacobi-eigendecomposition oracle in
`mantra_reference::diagnostics` cross-checks it. All five candidates —
`PosteriorVariance`, `Pooled`, `PerIndex`, `Stratified`, `GeometryFirst` — then landed on that
substrate, one at a time, each with its own falsifying test (`SHRINKAGE.md`).

### Threshold sweep: provenance-filtered vs. naive pooled shrinkage

One subject, two richly-sampled IV occasions (0h, 24h) and two occasions with no observations of
their own (12h, 36h — the second unreachable by any later data at all), under
`ComposedLatentTreatmentPolicy` at increasing `RelativeInformation` thresholds:

| threshold | estimated / pinned | Pooled (filtered) SD shrinkage | naive (unfiltered) SD shrinkage |
|---:|---|---:|---:|
| 1e-8 – 1.0 | 3 / 1 | 65.2% | 70.7% |
| 100.0 | 0 / 4 | 100.0% | 100.0% |

Naive pooling — folding the pinned occasion's conditional-prior-mean value into the same pool as
the three freely estimated ones — overstates shrinkage by 5.5 percentage points here, exactly the
direction `SHRINKAGE.md`'s Pooled section predicts: a value pinned at its conditional mean adds no
spread, so including it makes the pool look more concentrated than the estimated coordinates alone
actually are. This design's information gap is wide enough that no threshold between `1e-8` and
`1.0` changes which occasion gets pinned; a threshold sweep with a genuinely graded information
profile (more than one pinned coordinate crossing at different thresholds) is a natural addition
for the full on-demand design.

### Placement contrast (issue #52 Stage 2 RQ3), K = 4

`PosteriorVariance`'s `mean_individual_shrinkage_percent`, kappa on CL (shares eta's own parameter)
vs. kappa on V (a parameter eta never touches), both `joint_laplace` (no screening):

| placement | shrinkage |
|---|---:|
| kappa on CL (coupled) | 78.4% |
| kappa on V (decoupled) | 87.7% |

Consistent with Stage 2's own RQ3 finding: a coupled kappa borrows posterior curvature from eta's
own estimation and shrinks measurably less (9.3 points here) than a decoupled one, even though both
sit under the same `Π`.

### Per-index low-n guard at harness scale

5 subjects at K = 6, 1 subject at K = 9, `joint_laplace` (isolates the guard from screening):
indices 0–5 (6 contributing subjects each) all report a shrinkage percentage; indices 6–8 (the one
K = 9 subject only) all report `low_n: true` and `None`, never a spurious percentage from a
one-point sample.

### IOV-rich design: recovery vs. reported posterior variance

30 subjects, K = 8 IV occasions each, 6 samples/occasion, simulated from known kappa draws
(`π = 0.4`), decoupled placement so the whole posterior precision comes from data — the design
property Stage 2's mostly near-zero-information Ka designs did not have.

**Negative result.** The Spearman rank correlation between `PosteriorVariance`'s reported value and
the actual squared recovery error against the known draws is **−0.035** at n = 240 (−0.208 at the
smoke scale, n = 64) — not the positive, meaningfully-sized correlation a well-calibrated
uncertainty should show. Binning by posterior variance quartile shows a partial signal (mean
squared error rises from 0.00048 to 0.00093 across the first three quartiles) that breaks in the
fourth (0.00043) rather than continuing to rise. The design's per-occasion posterior variance only
spans a narrow range here (0.0043–0.0173, about 4×), and each (subject, occasion) has exactly one
simulated noise draw — posterior variance predicts the *expected* squared error over repeated
draws, not any single realization's, so a single-draw check at this narrow an information range is
dominated by Monte Carlo noise rather than by genuine miscalibration. This is a validation
*methodology* finding, not a candidate finding: checking recovery-quality correlation properly
needs either repeated draws averaged per occasion or a design with a much wider information range,
neither built yet. `verify_iov_shrinkage.py` reports this correlation but does not hard-fail on it
for exactly this reason (it only guards against a sign flip large enough to suggest the formula
itself is backwards).

### Cohort-scale evidence, K = 181 (`just iov-shrinkage-cohort`)

The #16 cohort (300 subjects), resimulated with every-dose `KAPPA_KA` at `π = 0.3`, evaluated under
`ComposedLatentTreatmentPolicy::production()` (Gate 1's default) plus the population carry-over
budget — 87.1 s, objective 1651.73, 0 failed subjects, 1 non-converged, 12 fallback-to-joint. Of
54,300 subject × occasion-group kappa coordinates: 2,519 `Estimated`, 43,973 `Pinned`, 7,808
`Marginalized`.

| candidate | wall time | notes |
|---|---:|---|
| `posterior_variance` | 0.016 s | reads substrate fields already computed by the evaluation above |
| `pooled` | 0.015 s | same |
| `per_index` | 0.015 s | same; 94 of 181 index buckets (52%) are `low_n` (< 5 `Estimated` contributors) — expected given only 2,519 `Estimated` coordinates spread over up to 181 indices, and the guard correctly suppresses rather than fabricates a number for them, but it means raw occasion-ordinal indexing gives a mostly-suppressed profile at this scale; a coarser index key (e.g. by study or dose-count bucket) may serve this cohort's Gate 2 default better than the ordinal position `PerIndex` currently uses |
| `stratified` | 0.015 s | same |
| `geometry_first` | **49.4 s** | re-derives the data-only Fisher information per subject (its one documented departure from "read the substrate, never re-evaluate") — **≈3,300× the other four candidates**, and more than half the cost of the underlying population evaluation itself |

No defects: `unexpected_nan_posterior_variance_entries` is `0` for every candidate (every `None` is
an expected `Marginalized` coordinate, never a fabricated number). Each candidate's own in-memory
report is large at this scale (~13 MB, one entry per subject × occasion-group) — worth noting for
Stage 4's schema design, since a `kappa_shrinkage` section with full per-subject/per-occasion detail
for all five candidates would be substantial; the population-level rollup numbers are far smaller
than the per-subject detail arrays and may want to be the schema's non-optional part.

**This is decisive, measured evidence for Gate 2's opt-in-vs-default question**: `geometry_first`
computed eagerly by default would roughly double a diagnostics call's total wall time on a cohort
this size, while the other four are effectively free (they read fields the evaluation already
computed). Strengthens the case for `geometry_first` (and, more weakly, `posterior_variance`, which
is only cheap here *because* the composed policy's block-elimination carrier already computes the
arrow posterior-variance extraction as part of its own search — a `joint_laplace`-only population
would pay a real, if smaller, dense-extraction cost per subject) being opt-in, mirroring
`DiagnosticsConfig::enable_shash`'s existing precedent — a Stage 4 decision, not made here.

### Provenance-mixing guard: already vacuously satisfied

The plan named "a provenance-mixing interface guard... erroring rather than silently computing a
number when a caller hasn't declared how pinned coordinates are treated" as a guard to build
regardless of evidence. `occasion_diagnostics` has exactly one public function,
`compute_occasion_population_diagnostics`, and it takes no caller-supplied flag for how pinned or
marginalized coordinates are treated at all — every candidate's provenance handling (exclude from
pooling; report a separate pinned/marginalized summary; never fabricate a number) is fixed in the
implementation, not caller-configurable. There is no interface surface through which a caller could
mix provenances incorrectly, so this guard is satisfied by the API's own shape rather than needing
new code. Recorded here rather than adding a no-op check.

### Decision Gate 2 — the choices

| Choice | Decided | Why |
|---|---|---|
| Report a winner, or all five? | All five, together | The five candidates answer different questions; nothing to eliminate. |
| Default candidate set | `{PosteriorVariance, Pooled, PerIndex, Stratified}` | ~0.015s each at K = 181 — cheap enough to always compute. |
| `GeometryFirst` | Opt-in only | 49.4s at K = 181, ≈3,300× the other four. |
| Pinned-coordinate exclusion | Absolute, no configuration | A pinned value sits at its conditional prior mean; admitting it would overstate shrinkage for a reason unrelated to the data. |
| `PerIndex` pooling key | Raw occasion ordinal, kept | The 52% low-n rate at K = 181 is the guard doing its job on a genuinely heterogeneous cohort, not evidence the key is wrong. |
| `PerIndex` minimum-n threshold | 5, decided | Between the bare `n ≥ 2` an SD needs and `enable_shash`'s `n ≥ 10` (a higher moment). |

Full derivations in `SHRINKAGE.md`'s "Decision Gate 2 — decided" section.

### What stays open in issue #52 (does not block the gate)

A properly powered recovery-accuracy check (repeated draws, or a wider information range, per the
negative result above) is real, unresolved work — but no candidate's inclusion depends on it, so it
does not block closing the gate. It stays tracked in #52 as a loose end, the same way
`linearized_kappa`'s speed and adaptive lookahead stayed open after Decision Gate 1 closed.

## 10. Production surfacing: schema, CLI, and run bundles (Stage 4)

The user-facing API wiring `SHRINKAGE.md` deferred to Stage 4 (`kappa_shrinkage`'s schema section,
every CLI/schema wiring question it raised, and the opt-in-vs-default expression) is landed.

### `kappa_shrinkage` on `PopulationDiagnostics`

`crate::occasion_diagnostics`'s types (`KappaShrinkageCandidate`, `KappaShrinkage` and its five
payload variants, `OccasionPopulationDiagnostics`) now derive `Serialize`/`Deserialize`/
`JsonSchema`, and a new `OccasionDiagnosticsRequest` (`mantra.occasion-diagnostics-request/v1alpha1`,
`schemas/occasion-diagnostics-request.schema.json`) mirrors `GeometryRequest`'s shape: a
`candidates` list (defaulting to `KappaShrinkageCandidate::default_candidates()`, per §9's decided
default) and an `include_subject_detail` flag (default `false` — the per-subject detail array is
~13MB at K = 181 cohort scale, three orders of magnitude larger than the five rollups; §9's own
"worth flagging for Stage 4's schema design" note).

`PopulationDiagnostics` gains two additive fields on the same `mantra.diagnostics-report/v1alpha1`
schema (no version bump, matching how `variability` was added): `kappa_shrinkage:
Option<OccasionPopulationDiagnostics>` and `eta_level_diagnostics_computed: bool`. `None` means the
model has no occasion-level block at all (structurally inapplicable, the field is omitted from
JSON, never serialized as `null`); `Some(report)` with an empty inner `kappa_shrinkage` list means
an occasion block exists but the request's candidate list was empty. `compute_population_diagnostics`
now rejects an occasion-block model explicitly; a new sibling,
`compute_population_diagnostics_for_occasion_block`, computes the occasion-block report and leaves
`eta_shrinkage`/`residuals`/`subjects`/`variability`/`epsilon_shrinkage` empty/placeholder
(`eta_level_diagnostics_computed: false` states this explicitly, never a fabricated zero) — building
the real joint eta+kappa CWRES/leverage/NPDE formulas is a new diagnostics algorithm, not schema/CLI
wiring, and stays out of scope here (the same judgment already applied to `fit_rtr`'s Π-metric).

### `RuntimePolicy.occasion_latent_treatment`

A named preset (`OccasionLatentTreatmentMode::{Production, JointLaplace}`, mirroring
`UnidentifiableEtaPolicy`), not the raw `ComposedLatentTreatmentPolicy` struct — that struct
deliberately has no default. `Production` is `ComposedLatentTreatmentPolicy::production()` (§7's
decision), the default. **Consulted only by forward-evaluation paths** (`mantra diagnostics`'s
occasion-block branch): `mantra fit-occasion`'s closure is mathematically defined only under the
exact `joint_laplace` treatment (§5's composed policy makes the population objective piecewise in
θ, non-differentiable at switch boundaries), so the fitter is fixed to `joint_laplace` regardless of
this setting and never exposes the choice.

### `mantra diagnostics` and `mantra fit-occasion`

`mantra diagnostics` now detects an occasion-level block and branches to
`evaluate_population_occasion_aware` + `compute_population_diagnostics_for_occasion_block`, with a
new `--occasion-diagnostics-request <path>` flag. It also gains `--bundle`/`--overwrite` (it had
neither before — a diagnostics-only run had no atomic-capture route at all), capturing
`diagnostics.json` always and, for an occasion-block model, `occasion-diagnostics-request.json` and
`occasion-population-evaluation.json` as their own artifacts (a genuinely different type from the
eta-only `PopulationEvaluation` `mantra fit` already captures under `subject-results`).

`mantra fit-occasion` is a new, separate subcommand wrapping
`fit_trust_region_occasion_experimental` — not a new `mantra fit --optimizer` value, because
`OccasionFitResult` is not `FitResult`-shaped and forcing it into that shape would need an invasive
breaking change. `OccasionFitResult` did not originally carry an `uncertainty` field and the
subcommand required `--acknowledge-no-uncertainty`; a later Stage 4 round added
`OccasionMetricField`/`estimate_occasion_parameter_uncertainty`
(`validation/iov_uncertainty/README.md`) and dropped that requirement — `mantra fit-occasion` now
estimates uncertainty by default, the same as `mantra fit`. It defaults `--inner-treatment` to
`warm-start-with-predictor`, matching `validation/iov_fitting/README.md` §4's own decided
recommendation ("Gate B" there) rather than plain `warm-start`. `OccasionFitResult` also carries the
fit's own final
`occasion_population_evaluation` and a `diagnostics: Option<PopulationDiagnostics>` (computed the
same way `fit_with_optimizer` auto-populates its own `diagnostics` field) — both were computed
internally already and previously discarded. Its bundle captures `estimates.json`,
`configuration.json`, `occasion-population-evaluation.json`, and `diagnostics.json` (reusing the
`population_diagnostics` artifact kind unchanged, since the payload type is identical regardless of
which fitter produced it).

Covered by `crates/mantra-cli/tests/occasion_diagnostics_cli.rs` and
`crates/mantra-cli/tests/fit_occasion_cli.rs` — each test targets a specific plausible wrong
implementation (silently dropping `kappa_shrinkage` from a bundle, defaulting to the wrong candidate
set, `include_subject_detail` parsed but not consulted, `Option::None` serializing as `null`
instead of being omitted, `--no-uncertainty` accepted but not honored), not a bare round trip.

### Still open

A scalable log-determinant backend, an expected-information Π block wired into `fit_rtr` proper (so
`fit_fisher`/`fit_natural_gradient` can reach an IOV model — parameter uncertainty for
`fit_trust_region_occasion_experimental` itself no longer depends on this, see
`validation/iov_uncertainty/README.md`), `information`/`geometry` support for an occasion-block
model, a K = 181 fit, and a `generic_ode` fit (the closure and carrier are tested on it; the fitter
is not yet exercised there).
