# Lumped-eta IOV toggle, rounds 1-3 — issue #183

This is a research spike, not a scientific-invariant gate: it is not wired into `just
validation`, and it does not close #183 — it lands the substrate and the correctness evidence a
production decision needs, per this project's usual staged pattern (substrate → research
questions + evidence → decision gate → production), matching how the original kappa/Pi IOV work
(`validation/iov/README.md`) and the "same" covariance-replication primitive (issue #186) were
staged before it. Round 2's own sections start at "Round 2: guard completion, full sensitivity
parity, and RQ-a" below; round 3's own section starts at "Round 3: the `rtr` gap, RQ-b, and RQ-d
(light approach)" below; everything above each round's own section is that round's unmodified
historical record.

## Motivation

Issue #183 proposes a lighter-weight alternative to MANTRA's occasion-level (kappa/Pi) IOV
machinery for small, known occasion counts: one eta per IOV-carrying parameter per occasion
group, with groups after the first tied to the first via covariance replication ("same", issue
#186, landed the same day this spike began) so they share one fitted variance. In exchange, the
model compiles to an ordinary Omega/eta `ExecutableModelPlan` (`occasion_block: None`), so it
should reach every production optimizer, `geometry`, and `information` entry point without the
kappa/Pi path's separate fitter, separate metric type, and separate diagnostics hierarchy.

`fixtures/one_compartment_oral_iov_same.model.json` already showed the naive way to try this —
sum all three occasion etas into one individual-parameter expression — and `validation/iov/
README.md` already flagged it as identifiability-unsound: summing only identifies the etas'
*sum*, not each occasion's own value. A real implementation needs the compiled model to pick the
*correct* occasion group's eta for each record, and #183's own comment confirms its toggle/
lumping logic was, coming into this spike, unimplemented and unplanned.

## Round 1 design correction: indicator covariates don't fit the architecture

The first proposed splice mechanism — auto-generating time-varying occasion-indicator covariates
consumed via ordinary expression arithmetic (`eta_1*indicator_1 + eta_2*indicator_2 + ...`) — was
checked directly against the code and rejected before any was written:

- `Expression` (`crates/mantra-model/src/lib.rs`) has exactly four leaf kinds an
  individual-parameter definition may reference (`Fixed`, `RandomEffect`, `Individual`, and,
  inside `generic_ode` only, `State`) — no time-varying/covariate leaf exists.
  `docs/data-binding.md` confirms covariates are unimplemented (issue #60).
- `simulate_subject_forward` and its six sensitivity/higher-order siblings
  (`crates/mantra-engine/src/lib.rs`) compute `cl`/`v`/`ka` once per subject, before the record
  loop, and hold them fixed for the whole ODE propagation — there is no per-record re-evaluation
  hook to attach an indicator covariate to even if one existed.

Building genuine time-varying covariate support is a separate, much larger G2/G3-scale feature
(issue #60), not spike-sized. The corrected mechanism — confirmed before any engine code was
written — is **masked-eta segment re-evaluation**: reuse the existing occasion-boundary-detection
machinery (`RandomEffectLevel::Occasion(OccasionRule)`'s grammar and
`crates/mantra-engine/src/occasions.rs`'s `build_subject_schedule`/`lower_for_execution`) purely
to determine which occasion segment a record falls in, then re-evaluate the individual-parameter
expression once per segment with every other occasion group's eta masked to zero, carrying ODE
state across segment boundaries. This needed no new `Expression` variant and no new derivative
contract — but it is genuine new `mantra-engine` execution-path code, not merely grammar and
diagnostics wiring, which changes the honest "for free" framing #183's title suggests (see
Results below).

## What round 1 built

**Grammar (`crates/mantra-model/src/lib.rs`).** `ScientificModel.iov_lumped:
Vec<IovLumpedDeclaration>` (empty by default, zero-cost when unused, same precedent as `same`).
Each declaration names the driven parameter, reuses `OccasionRule` for boundary detection, and
declares a fixed **maximum** occasion-group count `max_groups` with one eta per group
(`group_etas`). `compile()` validates: the parameter resolves; every group eta belongs to the
single subject-level block (never an occasion-level block); no eta plays two IOV roles; and, when
paired with `same`, either *all* of a declaration's group etas beyond the first are tied to the
first or *none* are (catching a half-declared tie at authoring time). Declarations sharing a model
must share one identical `rule` — round 1's own simplifying restriction (reconciling
independently-boundaried schedules is unsupported, not silently mishandled). Resolves to
`ExecutableModelPlan.iov_lumped: Vec<CompiledIovLumped>`, with each group's eta pre-resolved to an
index into the block's own `eta_ids`/`omega` coordinate space.

**Engine execution (`crates/mantra-engine/src/iov_lumped.rs`, new module).**
`resolve_iov_lumped_schedule` reuses `build_subject_schedule` and hard-errors — never truncates or
pools — when a subject's realized occasion count exceeds the model's declared `max_groups`.
`masked_eta_for_segment` zeroes every occasion group's eta except the active one. `simulate_
subject_with_iov_lumped` reuses `lower_for_execution` (the same dose-lowering-plus-group-
annotation primitive the kappa/Pi path's `occasion_execution::simulate_subject_occasion_aware`
already uses) and walks the lowered record stream once, re-seeding `cl`/`v`/`ka` from the masked
eta at each occasion-group switch and propagating ODE state continuously across the switch —
mirroring `simulate_subject_occasion_aware`'s own switch handling, but against ordinary masked eta
instead of a kappa slice. Scope, deliberately: plain forward simulation only (no
sensitivities/second-order/higher-order — those need real derivative-contract work this spike
didn't attempt), the one-compartment analytical kernel only (not `generic_ode`), and not wired
into any production CLI/optimizer surface.

**Guard against silent misuse.** A model with `iov_lumped` declarations compiles with
`occasion_block: None`, so it would otherwise slip past every existing `occasion_block`-based
guard straight into ordinary per-subject evaluation — reproducing the exact "sum every occasion
group's eta" unsound pattern this spike exists to fix, just silently. `reject_iov_lumped`
(`crates/mantra-engine/src/lib.rs`, mirroring `reject_occasion_level_random_effects`) closes this
for the two entry points a user would most obviously reach first: plain `simulate_subject` and
`compute_population_diagnostics`. It is **not yet wired into every other entry point** (fit,
information, geometry, the other six simulate variants) — see Open items below.

**Fixture.** `fixtures/one_compartment_oral_iov_lumped.model.json`: the same shape as the
existing (unsound-illustration) `..._iov_same.model.json` sibling, now with an `iov_lumped`
declaration tying `ETA_CL_OCC1/2/3` to `CL_i`. The individual-parameter expression still literally
sums all three etas in JSON — correctness comes entirely from the engine's per-segment masking,
not the expression text, which is exactly the trap the original illustration fell into. Compiles
cleanly (`cargo run -p mantra-cli -- inspect-model fixtures/one_compartment_oral_iov_lumped.model.json`)
and validates against the regenerated schema (`just schemas-check`).

## Correctness evidence

Seventeen new unit tests (`crates/mantra-model/src/lib.rs`: 11 grammar/compile-time validation
cases; `crates/mantra-engine/src/iov_lumped.rs`: 6 execution cases), all passing under `just
check` (fmt + clippy -D warnings + full workspace test suite, unmodified). The execution tests
include two independent correctness checks, not just "doesn't panic":

- **Causal invariance.** Changing only occasion group 2's eta must not move a prediction recorded
  strictly before occasion group 2's own dose (a record can only be affected by an occasion group
  active at or before its own time) — and must move a prediction recorded inside occasion group
  2's own window. This is the direct regression guard against the known-unsound "sum everything"
  pattern: naive summing would make an earlier prediction move too.
- **Closed-form oracle.** A hand-derived, independent piecewise-constant-elimination-rate
  one-compartment IV-bolus superposition formula (three doses, three distinct occasion-specific
  clearances, state carried continuously across switches) matches `simulate_subject_with_iov_
  lumped`'s output to `1e-9` at every observation. This pins the masking + state-carry logic
  against real arithmetic, not just a differential property.

## Round 1 open items (superseded below where round 2 closed them)

None of the following were attempted in round 1 — flagged explicitly rather than assumed "mostly
done": RQ-a (statistical/identifiability equivalence, no population-level simulate-and-fit
comparison existed yet); RQ-b (fixed-max-K design assumption, exercised only in isolation); RQ-c
(usability — whether `fit`/`information`/`geometry` reach a lumped-eta model once sensitivities
are wired, and `reject_iov_lumped` not yet wired into most entry points); RQ-d (diagnostics
kappa-shaped reroute, blocked on RQ-c). Round 2 below closes RQ-c and RQ-a; RQ-b remains open;
RQ-d remains explicitly deferred (not attempted this round either — see below).

## Round 2: guard completion, full sensitivity parity, and RQ-a

Round 2 closed the live correctness gap RQ-c's own framing flagged (an `iov_lumped` model handed
to `mantra fit`/`information`/`geometry` did not error — it silently reached the Newton
conditional-mode search's `simulate_subject_with_second_order_sensitivities` call with the raw,
unmasked eta vector, reproducing the exact "sum every occasion group's eta" pattern this feature
exists to prevent), then built masked-eta sensitivities through every derivative order the
kappa/Pi occasion path itself supports, then ran the population-level equivalence study (RQ-a)
round 1 flagged as the single largest remaining piece of evidence.

### Guard completion

`reject_iov_lumped` is now called at every entry point `reject_occasion_level_random_effects`
already guards (`crates/mantra-engine/src/lib.rs`, `crates/mantra-engine/src/simulate.rs`), mirrored
by a new test (`eta_only_entry_points_reject_iov_lumped`) analogous to the existing
`eta_only_entry_points_reject_occasion_level_random_effects`. As masked-eta sensitivities landed,
entries that now succeed moved to a sibling test,
`eta_only_entry_points_reach_iov_lumped_via_masked_eta_sensitivities`. The final state: everything
built on second-order, joint second-order, or joint higher/third-order sensitivities now reaches an
`iov_lumped` model (`simulate_subject`, `conditional_nll`, `conditional_nll_gradient_hessian`,
`conditional_nll_joint_gradient_hessian`, `conditional_nll_joint_higher_order_derivatives`,
`conditional_nll_joint_third_order_derivatives`, `conditional_nll_joint_hessian_vector_jet`,
`evaluate_subject`, `evaluate_population`, `simulate_subject_stochastic`,
`simulate_population_stochastic`); only the raw first-order `simulate_subject_with_sensitivities`
stays guarded. Round 2 also guarded `conditional_nll_gradient` and
`subject_data_fisher_information`; issue #192 (2026-09-19) lifted those two by dispatching them to
`simulate_subject_with_iov_lumped_sensitivities` (round 3's masked first-order repack), which is
what `EtaOptimizerMode::FisherScoring` calls. Evidence:
`fisher_scoring_reaches_iov_lumped_via_masked_first_order_sensitivities` (finite-difference
gradient oracle at distinct nonzero per-group etas, agreement with the masked second-order gradient,
an independently rebuilt Gauss-Newton data information, exact zero derivative for not-yet-active
groups, and `FisherScoring`/`DampedNewton` agreeing on the mode). At the end of round 2,
`reject_iov_lumped` still guarded `compute_population_diagnostics` (RQ-d not yet attempted); round 3
removed that guard (see "RQ-d (light approach)" below).

### The masked-eta derivative contract

An inactive occasion group's eta must contribute **zero derivative**, not merely evaluate at zero
— a summed expression like `CL*exp(eta1+eta2+eta3)` has nonzero partial derivative at `eta2=0`.
The fix, applied identically at every order: seed a masked eta's dual as a pure **constant**
(`SecondOrderDual::constant(0.0, dim)` / `HigherOrderDual::constant_through_order_graded(0.0,
...)` without the coordinate-tangent mutation) instead of a genuine coordinate. A constant
contributes zero derivative through every product/composition rule automatically, at every order,
with no per-order special-casing — this needed no packed-tensor index surgery in
`HigherOrderDual`'s `Tensor3`/`Tensor4`. Landed as masked-seeding sibling functions in
`mantra-model` (`second_order_individual_values_masked`,
`joint_second_order_individual_values_masked`, `joint_higher_order_seeds_masked` +
`joint_higher_order_individual_values_seeded_masked`), mirroring the existing `_with_kappa`
sibling convention exactly (same evaluator, alternate seed).

A genuinely useful correctness distinction round 2 discovered while testing (not obvious from the
design alone): a group that is currently masked but was **previously active** legitimately keeps a
nonzero derivative at a later record, through carried-over ODE state — masking only zeroes a
group's *own local* segment contribution, not its causal history. Only a group that has **never
yet been active** (strictly future, relative to the record's own occasion) can be asserted exactly
zero. The test suite's `..._zero_future_group_gradient_and_hessian` tests (not
`..._zero_masked_...`) encode this precisely, after an initial wrong first draft asserted the
broader (incorrect) "every currently-masked index is zero" claim and failed against real carried
derivatives.

### Engine implementation

`crates/mantra-engine/src/iov_lumped.rs`'s `simulate_subject_with_iov_lumped` was refactored into
a generic `iov_lumped_forward<T: DualNumber>` core (mirroring `crate::simulate_subject_forward`'s
own "generic core, typed wrapper" split), parameterized by a per-segment `seed(active_group)`
closure — this refactor is bit-identical, re-verified against round 1's own closed-form-oracle and
causal-invariance tests unchanged. Three new masked-eta sensitivity functions share this core:
`simulate_subject_with_iov_lumped_second_order_sensitivities`,
`..._joint_second_order_sensitivities`, and
`..._joint_derivatives_through_order` (higher/third-order + the Hessian-vector-product direction
column, since `fixed_direction` passes through masking unchanged). Three dispatch branches in
`crates/mantra-engine/src/lib.rs` — one per shared entry point
(`simulate_subject_with_second_order_sensitivities`,
`simulate_subject_with_joint_second_order_sensitivities`,
`simulate_subject_with_joint_derivatives_through_order_directed`) — route every downstream caller
(`mantra-fit`, `mantra-information`, `mantra-geometry`) to the masked-eta path with **zero changes
in those crates**, because `iov_lumped`'s group etas are ordinary members of the existing global
eta vector rather than a separate widened latent block the way kappa/Pi occasion random effects
are (no `embed`/`kappa_slot_map`/`CarryOverTracker` needed anywhere in this work, unlike
`occasion_execution.rs`'s ~3800-line kappa/Pi sensitivity machinery).

**A briefing correction found only by testing, not static analysis**: `simulate_subject` itself
(order 0) also needed a masked-eta dispatch branch, not just the second-order function — the
Newton conditional-mode search's own line-search objective calls plain `conditional_nll` directly
(which calls `simulate_subject`), so leaving `simulate_subject` permanently guarded would have
silently defeated Phase 1's whole point. Fixed by routing `simulate_subject` to
`iov_lumped::simulate_subject_with_iov_lumped` too — which, as a side effect, also let stochastic
simulation (`simulate_subject_stochastic`/`simulate_population_stochastic`) reach `iov_lumped`
models for free, since both already called plain `simulate_subject` internally.

### Correctness evidence

22 new tests in `crates/mantra-engine/src/iov_lumped.rs` plus 2 in `crates/mantra-engine/src/lib.rs`,
all passing under `just check`. Per order (second-order, joint second-order, joint
higher/third-order + HVP), the same five-part pattern: (1) value consistency against round 1's
already-oracle-validated plain output; (2) the never-yet-active-group zero check described above;
(3) a closed-form oracle — round 1's hand-derived piecewise-constant-rate superposition formula,
differentiated fully by hand for the tractable first-occasion case (`pred1 = 2*exp(-5*k0 - eta_v)`,
`k0 = 0.1*exp(eta_1-eta_v)`), matched to `1e-9`; (4) an independent central-finite-difference
cross-check covering the algebraically-tedious later occasions, explicitly framed as necessary but
not sufficient; (5) causal invariance carried to the derivative level (round 1's own value-level
test, extended). Plus cross-order identities unique to each phase: the joint second-order Hessian's
eta-eta block exactly equals the plain second-order Hessian; the joint higher-order dual's
`d1`/`d2` slices at the same offset exactly equal the joint second-order result; `max_order=3`'s
output exactly equals `max_order=4`'s own `.truncate_to_third_order()`; and the HVP direction
column's every mixed partial equals the contraction of the dense jet's same mixed partial against
the fixed-effect direction (mirroring the existing plain-path precedent tests these all name
directly in their own doc comments).

### RQ-a: population equivalence study

`validation/iov_lumped_eta/fixtures/` + `validation/iov_lumped_eta/generate_fixture.py` (this
feature's own locally-scoped fixtures, matching `covariance_replication`'s convention rather than
round 1's top-level `fixtures/` placement, which was purely illustrative and consumed by no test
or schema sweep). Design: one-compartment IV bolus, K = 3 occasion groups ("every dose" trigger,
independent sharing), 50 subjects, 5 samples/occasion. `truth.model.json` is the **`iov_lumped`
representation** (one eta per occasion group, "same"-tied to one shared variance) at known
CL=5.0, V=50.0, SIGMA_ADD=0.3, Omega_V=0.04, shared occasion-group variance=0.05 — **not** the
occasion-level (kappa/Pi) representation, because `mantra simulate --with-variability`'s
stochastic path cannot reach an occasion-level model at all (`simulate_population_stochastic`
rejects `occasion_block.is_some()` outright — a pre-existing limitation, not something round 2
introduced), whereas an `iov_lumped` truth model reaches it transitively via `simulate_subject`'s
own masked-eta dispatch, landed above. Two initial models are then fit against the one shared
simulated population: `initial_occasion.model.json` (the occasion-level representation of the
identical generative structure) via `mantra fit-occasion`, and `initial_iov_lumped.model.json`
(the `iov_lumped` representation) via `mantra fit`.

**A second briefing correction found only by running the real CLI, not static analysis, and a real
shortfall against this feature's own goal, not an incidental limit**: `mantra fit`'s *default*
optimizer, `rtr`, does **not** reach an `iov_lumped` model, even after all of the above.
`OptimizerKind::Rtr`'s trust-region metric assembly (`crates/mantra-fit/src/rbfgs.rs`'s
`assemble_metric`) calls `mantra_information::expected_fim_eta_zero`, which calls
`simulate_subject_with_sensitivities` — the first-order-only function round 2 left unmasked. Issue
#183's whole premise is that `iov_lumped` lets the *ordinary* `mantra fit` machinery cover IOV
instead of needing a separate fitter the way the occasion-level path does; `rtr` is that ordinary,
standard, default path, so its failure to reach `iov_lumped` models is a gap against the feature's
actual point, not something excused by the occasion path also being unable to use it — the
occasion path's separation from `rtr` is a deliberate architectural choice (its own fitter, its own
metric, its own diagnostics), while this gap is simply unfinished work. `OptimizerKind::JointSimultaneous`
(opt-in; issue #21) has no such dependency and **does** reach an `iov_lumped` model successfully —
RQ-a's lumped arm uses it (`mantra fit --optimizer joint-simultaneous`) as the only currently-working
option, not as the intended long-term answer. Extending `assemble_metric` with a masked-eta
first-order primitive so `rtr` itself reaches `iov_lumped` models is the highest-priority concrete
round-3 item — until it lands, this feature does not yet deliver its own core "ordinary fit covers
IOV" premise for the optimizer users actually get by default.

**Results** (`validation/iov_lumped_eta/reports/fit_occasion.json`,
`fit_iov_lumped.json`, `uncertainty_iov_lumped.json`; truth in parens):

| Parameter | Occasion arm (`fit-occasion`) | `iov_lumped` arm (`fit --optimizer joint-simultaneous`) |
|---|---|---|
| CL (5.0) | 4.9633 (SE 0.0730) | 4.9611 (SE 0.1279) |
| V (50.0) | 49.550 (SE 0.680) | 49.568 (SE 1.416) |
| SIGMA_ADD (0.3) | 0.2790 (SE 0.00836) | 0.2787 (SE 0.00850) |
| Omega_V (0.04) | 0.02971 (SE 0.00779) | 0.03077 (SE 0.00830) |
| Shared occasion variance (0.05) | Pi = 0.06226 (SE 0.01246) | tied Omega = 0.06369 (SE 0.01334) |

Both representations converge and recover essentially the same population structure from the
identical simulated data — every point estimate from one arm falls well within the other arm's own
standard error. The `iov_lumped` arm's `mantra uncertainty --request full_observed_laplace_hessian`
report (the metric operator built on the joint higher-order/HVP path round 2 landed; the
first-order-only `expected_block_product_information` metric operator does **not** reach
`iov_lumped` models, for the identical `expected_fim_eta_zero` reason as `rtr` above) correctly
reports `omega_variance[ETA_CL_OCC2]` and `[ETA_CL_OCC3]` as bit-identical
`derivation: tied_to(omega_variance[ETA_CL_OCC1])` entries, exactly mirroring
`validation/covariance_replication/README.md`'s own reporting precedent for "same"-tied parameters
— genuine end-to-end evidence that `mantra-information`/`mantra-geometry`'s exact joint
higher-order machinery, not just `mantra fit`'s inner loop, reaches an `iov_lumped` model. The
occasion arm's own uncertainty (`fit-occasion`'s built-in occasion-aware expected-information
metric) is a genuinely different report shape from the lumped arm's generic Laplace-Hessian
metric — the noticeably larger `iov_lumped`-arm standard errors for CL/V likely reflect this
methodological difference rather than a representational deficiency, and are not adjusted for or
explained away here; a closer apples-to-apples uncertainty comparison (e.g. building a masked-eta
`ExpectedBlockProductInformation` or matching `fit-occasion`'s own metric family) is left open.

Reproduction (no `just` recipe — continuing round 1's own manual-commands convention, since this
feature hasn't earned CLI-subcommand status yet):

```sh
python3 validation/iov_lumped_eta/generate_fixture.py .
cargo run -q --release -p mantra-cli -- fit-occasion validation/iov_lumped_eta/fixtures/initial_occasion.model.json validation/iov_lumped_eta/fixtures/population.events.json --max-iterations 60 --output validation/iov_lumped_eta/reports/fit_occasion.json
cargo run -q --release -p mantra-cli -- fit validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json validation/iov_lumped_eta/fixtures/population.events.json --optimizer joint-simultaneous --max-iterations 100 --no-uncertainty --output validation/iov_lumped_eta/reports/fit_iov_lumped.json
cargo run -q --release -p mantra-cli -- uncertainty validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json validation/iov_lumped_eta/fixtures/population.events.json --fit-result validation/iov_lumped_eta/reports/fit_iov_lumped.json --request validation/iov_lumped_eta/fixtures/full_observed_laplace_hessian.uncertainty-request.json --output validation/iov_lumped_eta/reports/uncertainty_iov_lumped.json
```

### Open items after round 2

- **RQ-b** (fixed-max-K design against a heterogeneous-occasion-count population, and a direct
  test that `iov_lumped` and `occasion_block` are mutually exclusive on a compiled plan) remains
  unattempted, unchanged from round 1.
- **`rtr` gap** (new this round, highest priority): `mantra fit`'s default optimizer and the
  `expected_block_product_information` uncertainty metric don't reach `iov_lumped` models, both for
  the same `expected_fim_eta_zero`/`simulate_subject_with_sensitivities` reason. This is not an
  incidental limit to accept — reaching the ordinary `mantra fit` path, not just an opt-in
  optimizer, is this feature's own reason for existing. Concrete and small in principle (one more
  masked-seeding sibling, mirroring this round's own pattern); should lead round 3.
- **RQ-d** (diagnostics kappa-shaped reroute) remains explicitly deferred. `reject_iov_lumped`
  stays at `compute_population_diagnostics` until it lands.

## Round 3: the `rtr` gap, RQ-b, and RQ-d (light approach)

Round 3 closed all three of round 2's own open items: the `rtr` gap (round 2's stated top
priority), RQ-b's heterogeneous-occasion-count and mutual-exclusivity exercise, and a
deliberately-scoped-down RQ-d.

### The `rtr` gap

Round 2 traced the gap to `simulate_subject_with_sensitivities` — the one permanently-guarded,
first-order-only entry point — but round 3's own investigation found it is called from **two**
places in `mantra-information`, not one: `weighted_jacobian_decomposition` (feeding
`expected_fim_eta_zero`, and therefore both `rtr`'s trust-region metric and
`ExpectedBlockProductInformation`'s fixed-effect block) and `subject_linearization` (feeding
`expected_information_omega_log_cholesky`/`expected_information_residual_log_positive`, and
therefore `ExpectedBlockProductInformation`'s Omega and residual-error blocks too). Both needed
the same fix.

No new derivative-contract code was needed: `iov_lumped.rs` already has
`simulate_subject_with_iov_lumped_joint_second_order_sensitivities` (round 2), whose gradient is
already `[fixed_log; eta]`-ordered — identical layout to `PredictionSensitivity`'s
`fixed_log_derivatives`/`eta_derivatives` split. `simulate_subject_with_iov_lumped_sensitivities`
(new, `crates/mantra-engine/src/iov_lumped.rs`) is a pure repack of that gradient (split at `p`,
Hessian discarded) — its own correctness reduces to a repack-identity test
(`iov_lumped_sensitivities_matches_joint_second_order_gradient_split_at_p`), since the actual
masking logic is already oracle-tested. `mantra-information` gained one shared dispatch helper,
`subject_sensitivities` (mirrored verbatim in `mantra-engine/src/diagnostics.rs` for RQ-d below),
used at both call sites; `simulate_subject_with_sensitivities` itself stays permanently guarded,
preserving kappa/Pi parity — the fix routes around it, never unmasks it.

Verified three ways: (1) `expected_fim_eta_zero_reaches_an_iov_lumped_model_and_matches_finite_
differences` (`mantra-information`) — symmetric/SPD sanity check plus an independent
central-finite-difference cross-check of each record's *prediction* (not the NLL, to avoid
depending on the residual-likelihood formula) with respect to each fixed-effect log-coordinate,
which `fixed_log_derivatives` must match exactly; (2)
`expected_information_omega_and_residual_blocks_reach_an_iov_lumped_model` — smoke-tests the
second call site; (3) end-to-end CLI reproduction with `mantra fit`'s **default** optimizer (no
`--optimizer` flag) against `initial_iov_lumped.model.json`, which now converges to
CL=4.9612, V=49.555, SIGMA_ADD=0.2789, tied Omega=0.06270 — matching round 2's own
`joint-simultaneous` arm (CL=4.9611, V=49.568, SIGMA_ADD=0.2787, tied Omega=0.06369) to well
within either arm's reported standard error — and `mantra uncertainty --request
expected_block_product.uncertainty-request.json` against that `rtr` fit now also succeeds, closing
the `ExpectedBlockProductInformation` half of the gap end to end.

### RQ-b: heterogeneous occasion counts and mutual exclusivity

**Overflow behavior**, already correct since round 1, is now exercised across a population, not
just one hand-built subject: `heterogeneous_occasion_counts_across_a_population_each_resolve_
independently` (`crates/mantra-engine/src/iov_lumped.rs`) builds four subjects — one, two, exactly
`max_groups` (3), and over `max_groups` (4) realized occasions — and confirms each resolves (or
fails) independently, through both `resolve_iov_lumped_schedule` directly and the full
`simulate_subject_with_iov_lumped` entry point, with no cross-subject interference.

**Mutual exclusivity** was a real, previously-unenforced gap: `ScientificModel::compile()`
resolved `occasion_block()` and `resolve_iov_lumped()` independently, with no check that rejected
a model declaring both. A model with both would have compiled successfully with `occasion_block:
Some(...)` and `iov_lumped` both populated — eta-only entry points happened to be accidentally
safe (they check `reject_occasion_level_random_effects` before ever reaching `iov_lumped`-aware
code), but `occasion_execution.rs` has zero `iov_lumped` awareness and would have silently treated
group etas as ordinary subject-level IIV contributing across every occasion, reproducing this
feature's own "sum everything" unsoundness through a different door. `compile()` now rejects this
combination explicitly (`crates/mantra-model/src/lib.rs`,
`iov_lumped_and_an_occasion_level_block_are_mutually_exclusive` test).

### RQ-d (light approach)

Round 2 assumed RQ-d would need a kappa/Pi-style three-way Estimated/Pinned/Marginalized
provenance model. Round 3's own investigation found that assumption doesn't hold: `iov_lumped`
group etas are **ordinary members of the standard eta vector**, not a separate kappa/Pi-style
latent block, so a never-realized group's eta simply has zero likelihood-curvature contribution
for that subject — its conditional-mode search collapses exactly to the prior mean (0), and its
posterior variance stays at the prior variance. No new provenance or marginalization concept is
needed for that to be reported correctly; it falls out of the *existing* eta-shrinkage math once
the entry points it depends on reach the model at all.

The only remaining unmasked call inside `compute_population_diagnostics` was, again,
`simulate_subject_with_sensitivities` (used for `ipred_sens`/CWRES) — `conditional_nll_gradient_
hessian` already dispatched correctly via round 2's masked second-order fix. The `reject_iov_
lumped` guard is now removed from `compute_population_diagnostics`, and `ipred_sens` routes
through the same `subject_sensitivities` dispatch idiom the `rtr` fix introduced (mirrored locally
in `diagnostics.rs` rather than shared cross-crate, since `mantra-information`'s version isn't
public).

A purely presentational `iov_lumped_groups: Vec<IovLumpedGroupDiagnostic>` field was added to
`PopulationDiagnostics` (empty for a model with no `iov_lumped` declarations): one entry per
declaration, naming its ordered group eta names plus its `OccasionRule`/`max_groups`, so a caller
can present "occasion group 1/2/3 of CL_i" instead of reading three unrelated named etas — a
cross-reference into the existing `eta_shrinkage`/per-subject entries, adding no new statistics.
Schema regenerated (`schemas/diagnostics-report.schema.json`); `just schemas-check` clean.

**Correctness evidence**, not just "doesn't error":
`compute_population_diagnostics_reaches_an_iov_lumped_model_with_grouped_reporting`
(`crates/mantra-engine/src/diagnostics.rs`) builds a ten-subject population where every subject
has exactly two dose-triggered occasions — so `ETA_CL_OCC3` (the third declared group) is *never*
realized by anyone — and confirms: `ETA_CL_OCC3`'s population-level `var_shrinkage_percent` is
>90% and its `empirical_mean` is exactly 0 (every subject's conditional mode collapses to the
prior mean, since there is no data-dependent curvature to move it), and it shrinks at least 20
percentage points more than `ETA_CL_OCC1` (which real, per-subject-varying observations do
inform). This is the interesting, non-obvious finding this light approach predicted and confirms:
*population*-level EBE shrinkage is high for a structurally-uninformed occasion group, even though
the *individual* (Bayesian posterior-variance) shrinkage for that same eta stays near 0% (no
information was gained relative to the prior for any specific subject) — the same well-known
shrinkage-metric divergence the literature documents for sparse designs, here produced by design
structure (an occasion group nobody realizes) rather than sparse sampling.

### Reproduction (round 3 additions)

```sh
cargo run -q --release -p mantra-cli -- fit validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json validation/iov_lumped_eta/fixtures/population.events.json --max-iterations 100 --no-uncertainty --output validation/iov_lumped_eta/reports/fit_iov_lumped_rtr.json
cargo run -q --release -p mantra-cli -- uncertainty validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json validation/iov_lumped_eta/fixtures/population.events.json --fit-result validation/iov_lumped_eta/reports/fit_iov_lumped_rtr.json --request validation/iov_lumped_eta/fixtures/expected_block_product.uncertainty-request.json --output validation/iov_lumped_eta/reports/uncertainty_iov_lumped_expected_block_product.json
```

### Open items after round 3

- **A closer apples-to-apples uncertainty comparison** between the occasion-arm's own
  occasion-aware metric and the `iov_lumped` arm's generic Laplace-Hessian/expected-block-product
  metrics (flagged, not attempted, since round 2) remains open.
- **RQ-d's presentational grouping** covers point estimates and standard shrinkage; it does not
  attempt a kappa-shaped *plot*/report-template surface (CLI/schema wiring) — that's production
  surfacing work, out of scope for a research spike.
- No CLI flags, no schema-surfaced production toggle, still not attempted — #183 stays open.

## Recommendation

Round 3 closed every item round 2 flagged: the `rtr` gap (this feature's own core "ordinary
`mantra fit` covers IOV" premise now holds for the optimizer users actually get by default), RQ-b
(heterogeneous occasion counts resolve independently; `iov_lumped` and occasion-level blocks are
now mutually exclusive at compile time, closing a real silent-unsoundness gap), and RQ-d (in a
lighter form than originally assumed — no kappa/Pi-style provenance model was needed, since
`iov_lumped` etas are ordinary members of the eta vector and standard shrinkage math already
handles the never-realized case correctly once the right entry points reach the model).

With all four research questions closed, the remaining path to production is CLI/schema surfacing
(a user-facing toggle, documentation, and a decision on the still-open apples-to-apples
uncertainty comparison) rather than further research — a decision-gate question for the user, not
something this spike should decide unilaterally.

## Round 4: the decision gate closes — uncertainty comparison, CLI/schema surfacing, optimizer coverage

The user made round 3's decision-gate call explicitly: finish #183. This round answers the
apples-to-apples uncertainty comparison with real Monte Carlo evidence, adds the CLI/schema
production surfacing round 3 deferred, and empirically verifies every `mantra fit` optimizer
against an `iov_lumped` model (not just `rtr`/`joint-simultaneous`) — finding and fixing one more
latent instance of the exact bug class round 3's `rtr`-gap fix addressed.

### The apples-to-apples uncertainty comparison

A structurally unified metric between the occasion arm's own dense, cross-term-bearing expected-
information metric and the `iov_lumped` arm's generic metrics was already shown out of scope: the
occasion Laplace closure deliberately excludes the log-determinant's curvature (Research Question
A of the separate `validation/occasion_logdet_backend_spike/` work, which measured a dense
treatment at 4.2x the cost of finite differences at K=181 and stayed open/negative), so there is
no dense observed-Hessian analog to build on that side, and the two representations' natural
charts differ structurally (the occasion chart carries a Pi block with dense Omega×Pi/Pi×residual
cross-terms; the ordinary `PopulationMetricField` has no Pi concept at all). Instead this round
answers the question empirically: a three-arm Monte Carlo coverage study,
`crates/mantra-fit/examples/iov_lumped_uncertainty_comparison.rs` (structural sibling of
`calibration_ladder.rs`, reusing its seeded keyed-ChaCha8 replicate-generation and empirical-
quantile coverage-draw conventions), simulating replicate populations from the same
`truth.model.json` design (K=3, 50 subjects) RQ-a used, and fitting/estimating uncertainty on three
arms per replicate: the occasion arm (`fit_trust_region_occasion_experimental` +
`estimate_occasion_parameter_uncertainty`), and two `iov_lumped` arms sharing the same `rtr` fit —
`expected_block_product_information` (the true apples-to-apples pairing, since both it and the
occasion arm's metric are expected-information-family) and `full_observed_laplace_hessian` (the
metric round 2/3's own reproduction commands happened to use).
`validation/scripts/verify_iov_lumped_uncertainty_comparison.py` checks, per arm/parameter, a
Wilson 95% CI on empirical 95% coverage (boundary-respecting, unlike a naive Wald check — the same
convention `verify_calibration_ladder.py` established) and the ratio of empirical (across-
replicate) SD of point estimates to mean reported SE.

Both `--mode smoke` (N=20) and `--mode full` (N=150; Wilson half-width ≈ ±3.5% at p=0.95) runs
completed successfully (`just iov-lumped-uncertainty-comparison-smoke` /
`just iov-lumped-uncertainty-comparison`; on demand only, same convention as every other Monte
Carlo study in this repo). Full-scale mean reported SE, occasion arm vs. both lumped-arm metrics:

| Parameter | occasion SE | lumped `expected_block_product` SE (ratio) | lumped `full_observed_laplace_hessian` SE (ratio) |
|---|---|---|---|
| CL | 0.0790 | 0.0790 (1.00x) | 0.1211 (1.53x) |
| V | 0.7369 | 0.7362 (1.00x) | 1.5592 (2.12x) |
| omega_variance[ETA_V] | 0.00963 | 0.00975 (1.01x) | 0.00996 (1.03x) |
| shared occasion variance | 0.01152 | 0.01123 (0.98x) | 0.01183 (1.03x) |
| SIGMA_ADD | 0.00895 | 0.00865 (0.97x) | 0.00902 (1.01x) |

**Answer:** round 2/3's finding that the `iov_lumped` arm's reported SE for CL/V was noticeably
larger than the occasion arm's was a **metric-choice artifact, not a real property of the
`iov_lumped` representation.** `expected_block_product_information` tracks the occasion arm's SE
almost exactly for every parameter (0.97-1.01x); `full_observed_laplace_hessian` — the metric round
2/3 happened to use — is the outlier, 1.5-2.1x larger specifically for the two fixed effects,
while agreeing closely (within ~3%) on every variance-type parameter. Recommendation:
**`expected_block_product_information` is the metric to use when comparing against, or replacing,
an occasion-level fit with an `iov_lumped` one; `full_observed_laplace_hessian` should be treated
as reporting inflated fixed-effect SEs for `iov_lumped` models specifically, not as
"conservative"** — both arms' own coverage numbers for CL/V already run below nominal at either
metric (CL ≈ 85.3%, V ≈ 56-58%, a real finite-sample property of this K=3/50-subject design's two
coupled fixed effects — identical between the occasion and `expected_block_product` arms, so a
design property, not a representational one — left reported, not gated, matching this repo's own
`calibration_ladder` precedent for boundary/design-driven under-coverage, issues #132/#134), so
`full_observed_laplace_hessian`'s larger CL/V SE is masking that under-coverage with variance
inflation, not correcting it. Verification: smoke 37/37 checks passed; full 36/37, with the one
miss (`expected_block_product`'s `SIGMA_ADD` coverage at 90.0% vs. nominal 95%, Wilson CI
`[0.842, 0.938]`) left gated and failing rather than tuned away, consistent with the same
boundary-constrained-parameter coverage pattern this repo's own calibration-ladder work already
documents rather than a new defect.

### CLI/schema production surfacing

`iov_lumped`'s own design premise is the opposite of `occasion_block`'s: it deliberately reuses
ordinary `mantra fit`/`uncertainty`/`diagnostics` (`OccasionFitResult` needed a dedicated
`fit-occasion` subcommand because it isn't `FitResult`-shaped; `iov_lumped`'s group etas are
ordinary members of the existing eta vector, so no such mismatch exists). A direct read of
`crates/mantra-cli/src/main.rs` confirmed every relevant command already reached `iov_lumped`
models with zero gating — what was actually missing was test coverage (all prior evidence was
manual `cargo run` commands, never a CLI integration test) and documentation, not new CLI surface.
This round adds: a real fixture pair, `fixtures/one_compartment_oral_iov_lumped.{model,events}.json`
(the model file existed since round 1 but had never been consumed by any test; the events file is
new — self-consistent noiseless observations generated via `mantra simulate` against the model
itself, six subjects, three doses each, exactly hitting `max_groups: 3`); a fifth fixture,
`fixtures/one_compartment_oral_iov_lumped_and_occasion_block.model.json`, declaring both
`iov_lumped` and an occasion-level block for regression coverage of round 3's mutual-exclusivity
check; and `crates/mantra-cli/tests/iov_lumped_cli.rs` (six tests): the default `rtr` optimizer
and every one of the 8 `--optimizer` values reach an `iov_lumped` model, both `mantra uncertainty`
metric operators succeed, `mantra diagnostics` populates `iov_lumped_groups` with the correct
declaration/parameter/`max_groups`/group-eta-name fields, and the mutual-exclusivity fixture is
rejected with the expected message. `docs/model-ir.md`'s "Lumped-eta IOV" paragraph (stale since
round 1, still describing sensitivities and every production entry point as unimplemented) is
rewritten to state current reality and gained an "Execution status" paragraph in the
`occasion_block` section's own style, naming which CLI subcommands reach it. `just schemas-check`
stays clean — the grammar and diagnostics fields already flow through `schemars` automatically, no
manual schema authoring was ever needed.

### Optimizer coverage and the `matrix_free.rs` gap

A full code trace (before running anything) found that round 3's `rtr`-gap fix, applied at
`mantra-information`'s two shared dispatch call sites (`weighted_jacobian_decomposition`,
`subject_linearization`), transitively covers every `OptimizerKind` variant: `Rtr`/`Rbfgs` share
`assemble_metric` (the exact function fixed); `NaturalGradient`/`Fisher` use `expected_fim_eta_zero`
(fixed) plus either the always-safe dense-Hessian AD closure or `subject_linearization`-fed
expected-information (fixed); `Euclidean`/`Bfgs`/`Lbfgs` need no information metric at all. Only
`Rtr` and `JointSimultaneous` had actually been run against an `iov_lumped` model before this
round. Two empirical checks now confirm every variant, not just trace the code: a new
`mantra-fit` unit test, `fit_with_optimizer_dispatches_all_variants_for_an_iov_lumped_model`
(direct sibling of the existing `fit_with_optimizer_dispatches_all_variants`, built against the
new fixture pair), and `iov_lumped_cli.rs`'s `fit_every_optimizer_reaches_an_iov_lumped_model_via_cli`
(the same 8 values through the actual CLI string parsing). **All 8 optimizers, including
`NaturalGradient`, reach an `iov_lumped` model correctly — no optimizer needs a fix.**

The same trace surfaced one real gap outside the optimizer surface:
`crates/mantra-information/src/matrix_free.rs`'s `collect_weighted_jacobian_records` called the
permanently-guarded `simulate_subject_with_sensitivities` directly instead of the crate-root
`subject_sensitivities` dispatch helper round 3 introduced — the same bug class round 3 fixed at
its two other call sites, just missed at this third one. Reachable via `mantra info
--matrix-free-check`'s `matrix_free_expected_fim_eta_zero`/`matrix_free_conditional_gauss_newton`,
not on any optimizer's fit path, so it never affected `mantra fit`/`mantra uncertainty` — but it
did mean this diagnostic self-check tool silently couldn't check an `iov_lumped` model. Fixed by
routing through `crate::subject_sensitivities` instead (one call-site swap, matching the existing
pattern exactly), with two new regression tests
(`matrix_free_expected_fim_eta_zero_reaches_an_iov_lumped_model`,
`matrix_free_conditional_gauss_newton_reaches_an_iov_lumped_model`) asserting the matrix-free
result matches the dense operator it reformulates, not just that it doesn't error.

### Status

#183 is closed by this round: all four original research questions closed (rounds 1-3), the
`rtr` gap closed (round 3), the apples-to-apples uncertainty question answered with Monte Carlo
evidence (round 4, above — a metric-choice artifact, not a representational deficiency), CLI/schema
production surfacing landed (round 4), and every optimizer empirically confirmed, with the one
remaining latent gap (`matrix_free.rs`) found and fixed in the same pass.
