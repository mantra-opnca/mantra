# Lumped-eta IOV toggle, round 1 — issue #183

This is a research spike, not a scientific-invariant gate: it is not wired into `just
validation`, and it does not close #183 — it lands the substrate and the correctness evidence a
production decision needs, per this project's usual staged pattern (substrate → research
questions + evidence → decision gate → production), matching how the original kappa/Pi IOV work
(`validation/iov/README.md`) and the "same" covariance-replication primitive (issue #186) were
staged before it.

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

## Open items for the decision gate

None of the following were attempted this round — flagged explicitly rather than assumed "mostly
done":

- **RQ-a (statistical/identifiability equivalence).** No population-level simulate-and-fit
  comparison between the lumped-eta representation and the kappa/Pi representation on a shared
  truth design exists yet (the kind of worked example `validation/covariance_replication/`
  delivered for "same" itself). This needs a `generate_fixture.py`-style pipeline and is the
  single largest remaining piece of evidence before recommending production promotion.
- **RQ-b (fixed-max-K design assumption).** The hard-overflow-rejection mechanism is unit-tested
  in isolation (`resolve_iov_lumped_schedule_rejects_more_occasions_than_declared_max_groups`),
  but not yet exercised against a realistic multi-subject population with heterogeneous occasion
  counts (some subjects realizing fewer than `max_groups`, which leaves an eta with no data behind
  it — expected to fall back to its IIV prior, not checked end to end).
  Also open: masking `iov_lumped` is entirely orthogonal to `RandomEffectLevel::Occasion`'s
  kappa/Pi path by construction (a compiled plan never has both a nonempty `iov_lumped` and a
  `Some(occasion_block)` at once, since `iov_lumped` group etas must resolve against the
  subject-level block only) — this was designed in, not separately re-verified with a test.
- **RQ-c (usability — the "for free" claim).** Round 1's own architecture finding (indicator
  covariates don't fit) already shows this needs real new engine code, not zero engineering cost.
  What's still unmeasured: whether `mantra fit`'s optimizers, `geometry`, and `information`
  actually reach a lumped-eta model once sensitivities are wired (they are not, in round 1 — only
  plain forward values), and how much additional engine work that takes.
  `reject_iov_lumped` is also not yet wired into those entry points, `fit`, or the other six
  `simulate_subject*` variants — until it is, an `iov_lumped` model reaching them today would
  silently misbehave rather than error.
- **RQ-d (diagnostics-tagging shape).** `CompiledIovLumped` already carries the `(parameter,
  occasion_group_ordinal, eta_id)` tag the diagnostics rerouting decision needs, and `reject_
  iov_lumped` now stops `compute_population_diagnostics` from silently misreporting a lumped
  model as plain IIV — but the actual kappa-shaped reroute was **not** built. It depends on
  having real per-subject fitted eta estimates for a masked-eta model, which in turn depends on
  RQ-c's sensitivities work. Building it now would mean fabricating numbers without a real fit
  behind them, which this project's testing philosophy treats as a real defect (test coverage
  must fail under the plausible wrong implementation it targets, and a hand-waved shrinkage
  number has no such target to fail against).

## Recommendation

Round 1 delivered exactly what a substrate phase should: a working, independently-verified
masking primitive, and — just as valuable — a corrected understanding of what this feature
actually costs (real new `mantra-engine` execution code, not a grammar-only convenience). It is
not yet evidence that the lumped-eta representation is statistically equivalent to the kappa/Pi
one at population scale, nor that it reaches `fit`/`geometry`/`information` in practice. Before
committing to a CLI/schema-surfaced production toggle, the next round should prioritize RQ-a (the
population-level equivalence study) and RQ-c's sensitivity wiring together, since RQ-c's answer
determines whether RQ-a can even be run through `mantra fit` or needs a bespoke NLL-only
comparison.
