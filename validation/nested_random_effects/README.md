# Nested etas and residuals (issue #81): Stage 1 — substrate and research framing

Issue #81 asks for NONMEM-`$LEVEL`-style nested random effects, motivated by meta-analysis models,
with the issue's own text acknowledging that MANTRA's events-based (not column-value) dataset means
it "can't implement exactly the way NONMEM has it." This directory holds the evidence for that
capability, landed in stages — the same substrate → research questions → decision gate → production
pattern used for issue #52 (IOV) and issue #206 (MBMA).

| Stage | Scope | Status |
|---|---|---|
| 1 | Substrate and framing: decompose "nested" into its distinct mechanisms, seed research questions, produce the first decision-relevant evidence (RQ2) | **Complete** — this document |
| 2+ | Real grammar/engine/information/fit support for whichever axis(es) the Stage 1 decision gate selects | Not started — pending the decision gate |

## Why "nested etas and residuals" is not one thing

Reading #81 literally produces three structurally distinct mechanisms, none of which has any
substrate today beyond the existing two-level IOV precedent (`docs/model-ir.md`'s "Occasion-level
random effects" section, issue #52):

- **Axis 1 — a random effect shared *above* subject** (e.g. one draw per study/site in a
  meta-analysis). The shape a reader would assume from "meta-analysis" and NONMEM `$LEVEL`.
  MANTRA's whole population objective, IFT population closure, and matrix-free Fisher information
  are a strict **sum over independent subjects**
  (`crates/mantra-information/src/matrix_free.rs`'s `MatrixFreeObservedHessian` streams per-subject
  Hessian blocks; `crates/mantra-engine/src/occasion_population.rs`'s own doc comment calls the
  objective "the sum over subjects of each..."). A subject is the leaf conditional-independence
  unit everywhere in production code today, and nothing above it exists: `mantra-data`'s
  `SubjectId` (`crates/mantra-types/src/lib.rs`) is an opaque string; `SubjectEvents`/
  `SegmentedPopulation` (`crates/mantra-data/src/lib.rs`) never reference a study/cohort/group.
- **Axis 2 — deeper nesting *within* a subject, below the existing single occasion level** (e.g.
  period-within-occasion, or generalizing IOV from exactly one occasion block to a chain of
  within-subject levels). Subjects stay independent leaves here — the existing sum-over-subjects
  structure is unaffected — but `RandomEffectLevel` is a **closed two-variant enum** (`Subject`,
  `Occasion(OccasionRule)`, `crates/mantra-model/src/lib.rs`), enforced at three independent
  points: the enum itself, `ScientificModel::occasion_block()`'s "at most one occasion-level block"
  check and `occasion_validation_model()`'s "exactly one subject-level block" check, and
  `occasion_execution.rs`'s `split_latent()`, which hard-codes the latent vector as exactly
  `[eta; kappa_group_0; ...; kappa_group_{K-1}]`. Nowhere in `mantra-engine`/`mantra-information`/
  `mantra-fit` is there a generalized N-tier latent-vector abstraction.
- **Axis 3 — residual-error nesting or sharing** (e.g. between-study residual variance
  heterogeneity in a meta-analysis). This has **no substrate at all today, nested or flat**: every
  `ResidualError` variant (`Additive`, `Proportional`, `Combined`, `Power`, `CombinedSd`,
  `LogNormal`, `crates/mantra-model/src/lib.rs`) carries a plain `f64` sigma scalar — never an
  expression, never touched by a random effect. "Nesting" residuals presupposes a prerequisite
  capability (a residual parameter that can vary by anything at all) that does not exist yet, and
  is a different mechanism than `RandomEffectBlock`/`RandomEffectLevel` entirely — it touches
  `Endpoint`/`ResidualError`, not the random-effect grammar.

Two existing precedents most directly bear on where axis 1's substrate and fitting path could come
from:

- **Grouping key substrate.** MANTRA shipped declared categorical covariates (issues #219/#220,
  closed 2026-09-24) as subject-constant, data-bound values (`CovariateDeclaration` with a
  `categorical` value, `Expression::Covariate`/`categorical_select`). This is the natural,
  already-built mechanism for "which group is this subject in" — reusing it, rather than inventing
  a new declaration kind, matches the model/data-binding separation invariant (`AGENTS.md`) and the
  "declared, never inferred" idiom issues #60/#206 established. `OccasionSharing::PooledByKey`
  (occasions sharing a draw *within* a subject when a key matches) is the structural precedent for
  "same key ⇒ same draw," just needing to operate *across* subjects instead of within one.
- **Fitting-path substrate.** The production `OptimizerKind::JointSimultaneous`
  (`crates/mantra-fit/src/joint_simultaneous.rs`) already carries per-subject `eta` *and* at least
  one population-wide shared "hub" block (the `population_mixture` weight simplex, issue #175) as
  joint state in one simultaneous step, **without pre-converging per-subject conditional modes** —
  unlike the default nested/profiled `Rtr` path, whose Hessian is the Schur complement of a
  per-subject arrow structure with no natural place for a cross-subject block. A group-level random
  effect is structurally the same shape as the mixture-weight hub (one shared latent block several
  subjects couple to), just with several group hubs instead of one global one.
- **Information precedent.** `crates/mantra-information/src/occasion_information.rs`'s module doc
  states the occasion case's info structure exactly: `Sigma_latent = blockdiag(Omega, Pi, Pi, ...,
  Pi)`, and the generic `InformationKind::*`/`information_decomposition` path explicitly rejects
  any occasion-level block by name (`information_rejects_occasion_level_random_effects`) until
  dedicated machinery exists. A group-level block should get the same treatment: its own dedicated
  module, and an explicit named rejection everywhere else — `AGENTS.md`'s "never call a quantity
  simply 'the FIM' when its ... random-effect treatment ... is not declared."
- **Roadmap-tier signal.** `AGENTS.md` lists "broader hierarchical geometry" under **G3**, distinct
  from IOV (G1). Axis 2 is a natural extension of the already-G1 IOV pattern; axis 1 plausibly reads
  as the G3-tier item instead. This document does not relabel #81 — that is an explicit, discussed
  decision for the Stage 1 decision gate, not a silent reclassification.

## Non-goals

- Not NONMEM `$LEVEL` syntax parity.
- Not committing to arbitrary-depth nesting up front. NONMEM allows unbounded depth; MANTRA should
  scope to what is demonstrated as needed, matching the issue's own "we wouldn't implement it
  exactly like NONMEM anyway."
- Stage 1 makes **no changes** to `mantra.model-package`, `RandomEffectLevel`, `ResidualError`,
  `docs/model-ir.md`, JSON schemas, `occasion_execution.rs`, `occasion_information.rs`, or any
  production fit/information path. Nothing here is reachable from `compile()`, the CLI, or
  `OptimizerKind`.
- No issue relabeling and no new GitHub issues filed this stage. RQ4's "should this be its own
  issue" question is raised for the decision gate, not acted on unilaterally.

## RQ2 evidence: does a joint (non-profiled) simultaneous fit extend to a group hub?

`crates/mantra-fit/tests/nested_group_hub_spike.rs` is a standalone feasibility spike — it does not
touch the model grammar, `compile()`, or any production fit path; `joint_simultaneous.rs` is read
for precedent, not called from it. The structural model, data generator, both estimators, and the
oracle are hand-written for this spike alone.

**Toy scenario.** 4 groups of 3 subjects each receive a single IV bolus dose into a one-compartment
model with fixed, known volume; each subject is sampled at four fixed times. Individual clearance is
`CL_i = CL_pop * exp(kappa_g(i) + eta_i)`, `kappa_g ~ N(0, omega_g^2)` (one shared draw per group),
`eta_i ~ N(0, omega_s^2)` (one draw per subject). Residual error is proportional-normal with a
known, fixed sigma — only `(CL_pop, omega_g, omega_s)` are estimated. Data is generated with a plain
xorshift/Box-Muller RNG (the same convention as `crates/mantra-engine/tests/mbma_order_statistic_summary.rs`),
independent of MANTRA's own simulator.

**Two estimators.**

- **Nested Gauss-Hermite oracle** — the exact marginal likelihood (up to quadrature order 21),
  reusing the same validated `mantra_model::gauss_hermite::nodes_and_weights` Golub-Welsch nodes
  production code already relies on for `gauss_hermite_cohort` (issue #175). Groups are independent
  given `(CL_pop, omega_g, omega_s)`, so the population NLL factors group-by-group; each group's own
  marginal further factors into an outer integral over `kappa_g` of the product of each member
  subject's own inner integral over `eta_i` — no exponential blowup. This is the ground truth the
  joint estimator is checked against, not a proposed production algorithm (it would not scale past a
  handful of random-effect dimensions per group).
- **Joint penalized-MAP** — one Levenberg-Marquardt-damped Newton solve over the whole stacked
  latent vector `[log CL_pop, log omega_g, log omega_s; kappa_1..kappa_4; eta_1..eta_12]` at once,
  mirroring `joint_simultaneous.rs`'s `SimultaneousMerit::JointPenalized` (`J = sum_i Q_i(eta_i;
  theta)`, no log-determinant correction), generalized from that module's per-subject-only hub to a
  per-group hub. Dense finite-difference gradient/Hessian, not the arrow-structured sparse
  elimination the real module uses — correctness at this toy's tiny dimension (19 unknowns) is what
  the spike checks; whether the sparse arrow+hub elimination generalizes to a group hub at
  production scale is a Stage 2 question.

**Results** (one fixed seed; see the spike for the exact scenario):

| Quantity | True | Oracle (marginal MLE) | Joint penalized-MAP |
|---|---|---|---|
| `CL_pop` | 5.0000 | 4.7927 | 3.8736 |
| `omega_g` | 0.3000 | 0.4603 | 0.2542 |
| `omega_s` | 0.2000 | 0.2232 | 0.1653 |

**Findings.**

1. The oracle recovers the generating point reasonably given only 4 groups — a small sample for a
   variance component: `CL_pop` within 4%, `omega_g`/`omega_s` within the wide but expected spread
   a 4-group sample produces. This is the sanity check that the quadrature and its optimizer are
   themselves correct before trusting the oracle as a yardstick.
2. The joint-hub *structure* is sound in the sense that matters for Stage 1: it converges (the
   Levenberg-Marquardt loop reduces the objective and reaches a stationary point) and lands in the
   same regime as the oracle, not diverging or producing a degenerate/extreme point. A group-level
   random effect is representable as one more hub block in a joint-simultaneous-style objective.
3. The joint-MAP's `omega_g` and `omega_s` are both biased low relative to the oracle (0.254 vs.
   0.460; 0.165 vs. 0.223) — exactly the bias direction issue #21 Q1 already documented for
   `SimultaneousMerit::JointPenalized`'s subject-only case ("the joint MAP, whose variance
   components are the textbook-biased ones," no log-determinant correction). This is the first time
   that finding is shown to generalize to a *group*-level variance component, not just a
   subject-level one.
4. The joint-MAP's fixed effect (`CL_pop = 3.87`) diverges from the oracle's (`4.79`) by about 19%
   — more than the fixed effect alone would suggest is "just" MAP shrinkage. This is plausibly the
   omega bias in finding 3 propagating into the fixed effect through the lognormal link between
   `CL_pop` and the random effects (a smaller fitted `omega` changes how much of the population
   spread the fixed effect itself has to absorb) rather than a sign the group-hub structure is
   broken — but this spike does not isolate the mechanism, and a tighter bound is not asserted; it
   is recorded as an open quantity for Stage 2, not explained away.

**Conclusion for the decision gate.** A group-level ("above subject") random effect is
representable and numerically tractable as a joint-hub block at this toy's scale, using exactly the
kind of structure `JointSimultaneous` already has for the mixture-weight hub. It inherits — and this
spike is the first evidence it inherits, not merely might — the same log-determinant-correction
requirement issue #21 Q1 found for the subject-only case; a Stage 2 production path built on the
bare joint-penalized merit would ship a known, already-characterized variance-component bias, not a
new failure mode.

## Research questions

| RQ | Question | Status |
|---|---|---|
| RQ1 | Grouping substrate: can a categorical covariate id double as a random-effect group key — e.g. a new `RandomEffectLevel::Group { covariate: SemanticId }` meaning "one draw per distinct resolved covariate label, shared by every subject resolving to it" — reusing #219/#220's declared categorical covariates rather than a new declaration kind? | Open |
| RQ2 | Fitting path: does `JointSimultaneous`'s existing joint-hub structure extend to a group-hub block at tractable cost/correctness, vs. what a group-aware nested Laplace under the default `Rtr` path would require? | **Answered by the Stage 1 spike above** — tractable and structurally sound; inherits issue #21 Q1's known joint-MAP variance bias, which a production path would need the log-determinant correction to resolve |
| RQ3 | Information: does a group-level block need its own dedicated module (mirroring `occasion_information.rs`), and should the generic `InformationKind::*` path reject it by name until extended, exactly like the occasion-block precedent? | Open |
| RQ4 | Residual prerequisite: what's the minimal grammar change to make a `ResidualError` scalar (e.g. `sigma_prop`) expression/random-effect-valued at all, independent of nesting — and is that better scoped as its own prerequisite issue rather than folded into #81, since it's orthogonal machinery (touches `Endpoint`/`ResidualError`, not `RandomEffectBlock`)? | Open |
| RQ5 | Roadmap tier: which axis(es) are G1 extensions of the existing IOV pattern vs. G2/G3 novel architecture, resolved explicitly at the decision gate (issue comment/label change with a stated reason), not assumed from #81's current `gen:G1` label? | Open |

## Known limitations

- This document and its spike establish framing and one piece of feasibility evidence; they do not
  themselves constitute a production capability, a grammar change, or a scheduling commitment for
  axes 1–3.
- The RQ2 spike is a single fixed-seed toy at a specific (small) group/subject count; it is evidence
  the group-hub structure is *representable and tractable at this scale*, not a claim about cost or
  bias magnitude at production population sizes.
- The joint-MAP estimator here uses dense finite-difference derivatives, not the sparse
  arrow-structured elimination `joint_simultaneous.rs` uses in production; a real Stage 2 path would
  need that sparse structure for tractable cost at realistic population sizes.
- No log-determinant-corrected merit (`SimultaneousMerit::LaplaceAtCurrentEta` or its group-hub
  analogue) was attempted here — RQ2's finding that the bias direction matches issue #21 Q1 is
  evidence the correction is *needed*, not evidence of how well it would work for a group hub.
- Axis 3 (residual nesting) has no evidence in this document at all; RQ4 is entirely unopened
  beyond naming the prerequisite gap.
