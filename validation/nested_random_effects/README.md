# Nested random effects and residuals (issue #81)

This layer validates nested random effects and nested residual variability in the sense of NONMEM's
`$LEVEL`, motivated by meta-analysis models, built for MANTRA's events-based (not column-value) data
model and not as `$LEVEL` syntax parity. "Nested" is three structurally distinct mechanisms, and each
is validated separately: **axis 2**, deeper nesting *within* a subject (a `Period` level nested inside
the existing `Occasion` level); **axis 1**, a random effect shared *above* subject (one draw per study,
site or any declared categorical grouping, in a chain of any depth); and **axis 3**, a residual scale
that varies with a random effect at any level. Axes 1 and 2 break assumptions the rest of the engine
relies on (a subject as the leaf conditional-independence unit; a latent vector of exactly
`[eta; kappa_0; ...; kappa_{K-1}]`), and axis 3 needs the residual normalization term differentiated
with respect to a latent coordinate, which nothing else in the codebase does. The evidence therefore
has to show exact agreement with independent oracles where the marginal is known, parameter recovery
against a naive control that omits the tier, and a named rejection everywhere a tier is not supported.

## Status and decisions

Issue #81 is closed (2026-09-28). All three axes are shipped; Stage 1's decision gate selected all
three and sequenced them axis 2, then axis 1, then axis 3.

| Axis | Grammar | Shipped |
|---|---|---|
| 2: period within occasion | `RandomEffectLevel::Period(OccasionRule)`, at most three tiers (subject, occasion, period) | Kernel execution (analytical and `generic_ode`, value, second order, Gate B), the `Ω ⊕ (I_K ⊗ Π) ⊕ (I_M ⊗ Ρ)` latent prior, expected information, the occasion Laplace closure and `mantra fit` on an occasion-level plan, `DerivativeScope::Truncated` and the default block-elimination fast path, the composed treatment behind `mantra diagnostics`, held-Rho, the period carry-over lookahead, deterministic and stochastic `mantra simulate` |
| 1: group above subject | `RandomEffectLevel::Group { covariate, parent }`, membership from a declared categorical covariate (issues #219/#220), a single tree of any depth | Stochastic and deterministic simulation; cross-subject group-hub mode search; population closures, `mantra fit` on group-level plans (single tier and chain) and on group- and occasion-level ones; expected information, parameter uncertainty and run bundles; Monte Carlo score information (item A) and a conditional-mode fixed-effect fallback (item B); `ConnectionAware` draws; the generic `mantra information` command; `mantra geometry` (fixed-effect kinds); `mantra diagnostics`; the group+occasion(+period) combination, with group tiers nested to any depth (issue #512) |
| 3: residual-effect bindings | `ScientificModel.residual_effects: Vec<ResidualEffectBinding>`, binding a closed-form endpoint's residual scale to a declared effect at any level: `scale_i = scale * exp(effect)` | `Subject`/`Occasion`/`Period`/`Group`-level bindings, alone or in the `Group`+`Occasion` combination, through conditional-NLL derivatives to fourth order, every `OptimizerKind`, the occasion, group, group-chain and group+occasion fitters and their uncertainty, `mantra-information` and `mantra-geometry`; stochastic simulation for `Subject`/`Group`-level bindings |

**Decisions.**

- **Roadmap tier (RQ5)**: axis 1 stays `gen:G1`, the same tier as axis 2 and IOV (#52). `AGENTS.md`'s G3
  bullet ("broader hierarchical geometry") enumerates BLQ/IOV-information-audit-flavoured examples,
  not the random-effect grammar, so there is no textual basis to relabel. Recorded on #81.
- **Residual prerequisite (RQ4)**: stays inside #81 (owner decision), not its own issue.
- **Multi-tier production support**: built despite the unfavourable RQ6 extension (the middle tier's
  bias does not shrink with more studies), shipping with that caveat documented rather than holding at
  one group tier (owner decision, 2026-09-27).
- **Group information is a dedicated module (RQ3)**: `mantra_information::group_information`, not a
  generalization of `occasion_information.rs`. The linearization unit is one *group* (hub `kappa_g`
  plus its members' `eta_i`, at the group's joint conditional mode), not one subject, so a shared
  abstraction would force a common shape onto two different couplings.
- **Group diagnostics have full parity with the occasion tier** (five shrinkage candidates; owner
  decision). The `PerGroup` candidate is opt-in and left out of `default_candidates()` for report-shape
  stability.
- **Group fitters use an identity trust-region metric.** Acceptance always uses the exact closure
  objective, so the preconditioner changes the convergence path, never the fitted point.

**Limits and open items.**

- The middle tier of a multi-tier chain carries a consistent extra variance bias that does not shrink
  with more studies over `N_STUDIES ∈ {3, 6, 12, 24}` (RQ6), and the individual site-vs-study split of
  a 2-tier chain does not reliably recover (the combined site+study variance does). With one group
  tier, single-digit study counts still carry a substantial group-variance bias (RQ3).
- A **forest** of unrelated root tiers (a crossed, not nested, design) is rejected everywhere
  (`require_connected_group_tree`), beside an occasion block too.
- `mantra evaluate-population` takes one group tier: the document it writes holds a group's modes with its
  members' and has no place for the groups inside a group. `mantra diagnostics` reports the modes of
  nested groups, tier by tier, and `mantra fit` the objective.
- `mantra geometry` does not support `VarianceComponentExpectedInformationLogCholesky` on a
  group/occasion plan: its per-branch diagnostic reports a prediction change at `latent = 0`, which a
  variance-component perturbation leaves exactly unchanged (only the objective moves). A separate
  design problem, not attempted.
- The occasion-tier `GeometryFirst` shrinkage candidate on a group+occasion request uses an
  **observed** (data-only) Hessian at the reported mode, not the Gauss-Newton expected information
  occasion-only `GeometryFirst` uses; both modules document that they are not equivalent.
- A `hidden_markov_likelihood` endpoint combined with a group block is rejected (its chain-rule
  contribution is not group-aware).
- `fit_with_optimizer` (the single-level fit every catalog optimizer runs) rejects every
  occasion-level model, period or not; `mantra fit` fits period models through the occasion fitter
  (issue #185; `mantra fit-occasion` before it). Occasion-aware parameter uncertainty covers a
  period block since issue #330 (Rho is one more covariance tier of the report); the fixture runs
  keep `--no-uncertainty`. Execution-time dose resolution
  together with a period block is rejected.
- `LogdetGradientCandidate::OccasionBlockDirectionalContraction` (non-default, not a validated
  production replacement) rejects a period block and residual-effect bindings by name.
- Stochastic simulation supports `Subject`- and `Group`-level residual-effect bindings only;
  `Occasion`/`Period`-level bindings are rejected there by name. Deterministic `mantra simulate`
  rejects any binding by design (a binding is meaningless without noise).
- An independent-effect binding's free 2x2 covariance weakly identifies its truly zero cross term, so
  the marginal `OMEGA_SIGMA` recovers biased (Variant B below); the executable subset has no declared
  diagonal-only constraint.
- A `Group`-level binding on the multi-tier and group+occasion fitters reaches only an
  order-of-magnitude gradient-norm reduction within budget on the test cohorts (the identity-metric
  fitters' documented cost), and its uncertainty report is `Warning`-qualified.
- Diagnostics for an occasion- or group-block model compute no per-record IWRES/CWRES (a scope
  boundary of those diagnostics, unrelated to bindings).
- Stochastic simulation's `sample_eta`/`cholesky` path cannot draw from a held-zero-variance block (a
  pre-existing, group-unrelated gap).
<!-- metric-profile-cost:start -->
- `GroupMetricField::laplace_nll_at` costs 0.1 s per call on the real MBMA trial-nested fixture (mean of 3 calls, 0.1 s–0.2 s), so 200 `dOFV` draws cost about 28.2 s; `GroupChainMetricField::laplace_nll_at` costs 0.0 s per call on the 2-tier chain fixture (4 studies x 3 sites x 4 subjects), 76x less (`reports/group_metric_profile.json`, `just group-metric-profile`).
<!-- metric-profile-cost:end -->
- The evaluator behind those calls sums each group's `laplace_nll` off its converged joint mode search
  (the log-determinant value is in the converged Hessian's Cholesky factor), which is faster than the
  full closure, whose logdet-gradient re-solve the draws never need.
- The single-tier group uncertainty calibration ([`../group_uncertainty`](../group_uncertainty/README.md))
  had `CL` at an empirical/analytic SD ratio well above 1 while the report's fixed block was
  `J^T R^-1 J` at `latent = 0`, conditional on the random effects; since issue #330 every tier's
  report reads the linearized marginal law's fixed-effect information at the units' joint modes
  instead. No Monte Carlo calibration has been run for the multi-tier chain; its fixed block is
  held by a bound that reads no MANTRA code (`group_chain_information`'s
  `the_linearized_marginal_fixed_block_is_bounded_by_the_top_tier_variance`).
- `bindings/r` and `adapters/pharmpy` reference no post-Subject level (occasion, period or group).

## Research questions

| RQ | Question | Answer |
|---|---|---|
| RQ1 | Grouping substrate: can a declared categorical covariate double as a random-effect group key ("one draw per distinct resolved label, shared by every subject resolving to it")? | **Yes.** `RandomEffectLevel::Group { covariate, parent }` reuses the declared-categorical-covariate substrate unchanged (the model/data-binding separation of `AGENTS.md`, the "declared, never inferred" idiom of #60/#206); `mantra_engine::group_membership::resolve_group_membership` resolves membership against the population. `OccasionSharing::PooledByKey` is the within-subject precedent for "same key, same draw". |
| RQ2 | Fitting path: does `JointSimultaneous`'s joint-hub structure (per-subject `eta` plus a shared hub such as the `population_mixture` weight simplex, #175) extend to a group hub, vs. a group-aware nested Laplace? | **Tractable and structurally sound**, but the bare joint-penalized merit inherits issue #21 Q1's variance-component bias at the group tier too (Study A). |
| RQ3 | Information: does a group-level block need its own module, and should the generic path reject it by name until extended? | **Dedicated module** (see Decisions). The profiled estimator's group-tier bias shrinks with more groups, entering the ~10-15% band at tens of groups (the `N_GROUPS` sweep below), so per-tier Laplace is trustworthy at tens of groups with a caveat at single digits. The generic path rejects a group-bearing plan by name except for three kinds, which dispatch occasion-only, single-tier group, multi-tier chain and group+occasion plans for three kinds (see axis 1). |
| RQ4 | Residual prerequisite: the minimal grammar change that makes a residual scalar random-effect-valued at all. | A top-level `ScientificModel.residual_effects` list, not new fields on `ResidualError`/`ObservationLikelihood` (whose six closed-form variants are built by struct literal at about 100 sites in 34 files). It follows the cross-cutting-list idiom of `iov_lumped` (#183), `random_effect_transforms` (#110) and `population_mixture` (#175). Stays in #81. |
| RQ5 | Roadmap tier. | `gen:G1` (see Decisions). |
| RQ6 | Multi-tier depth: does a third level (two group tiers above subject) behave like the two-level case? | **Tier-specific.** Over six seeds, the middle (site) tier shows a consistent extra downward bias relative to the oracle (every seed); the outermost (study) tier leans the same way less consistently, with the profiled estimate *less* biased than the oracle relative to truth; the innermost (subject) tier shows no consistent extra bias. The middle-tier bias does not shrink with more studies (RQ6 extension). |

## Axis 2: period within occasion

**Design.** One independent period sub-schedule per occasion *instance* (not pooled occasion group),
built by `build_subject_period_schedule` on top of `build_subject_schedule` unchanged. The period block
is appended after the whole kappa block in the latent vector (`subject_period_latent_width`,
`period_slot_map`). The reseed rule is occasion-OR-period. `LatentPrior` is
`Ω ⊕ (I_K ⊗ Π) ⊕ (I_M ⊗ Ρ)`, and `occasion_information.rs` carries the Rho sandwich alongside its
Omega x Pi structure. The period-aware `_with_period`/`_and_period` siblings leave every period-blind
caller unchanged.

- **Fast path.** `ArrowSchur::nested_with_period` gives one occasion group's leaf its own kappa plus
  every period group nested in it as one dense block (explicit `block_indices` per leaf), so the data
  Hessian's kappa-rho coupling survives although the prior never couples the two tiers.
  `BlockSearchDirection::TruncatedHessian` (the default fast path) uses it.
  `EstimatingEquationJacobian` falls back to its dense LU whenever a period block is present (its fast
  path assumes contiguous earlier columns, which period slots are not): a cost trade, not a correctness
  one.
- **`DerivativeScope::Truncated`.** The kappa window is unaffected by a period-only switch; the period
  tail has its own sliding window (`period_lookahead`) over the current occasion's period groups,
  resetting on an occasion switch (a period group never spans two occasions). `CarryOverTracker`'s
  `drop_period_at_switch`/`merge_period_reset` fold into the same
  `dropped_carry_over_sensitivity`/`normalized_dropped_carry_over_sensitivity` vectors every consumer
  already reads. The `CarryOverCheck` recheck widens `period_lookahead` to its kappa `lookahead` (1 for
  `LookaheadOneStep`; every period group of the subject's largest occasion for `FullWidthOneStep`,
  `covering_period_lookahead`). Every other `Truncated` construction site keeps `period_lookahead: 0`,
  so production block elimination is bit for bit unchanged.
- **Composed treatment** (`mantra diagnostics`' default occasion-aware path): screening's
  `subject_budget` is one pool across both tiers (two budgets would double it in effect), and
  structural marginalization rebuilds the period schedule from the trimmed subject (global period-group
  numbering shifts when trailing groups are cut).
- **Held-Rho** mirrors held-Pi (#199) in substrate (`mantra-model::held`) and chart (`rho_chart_point`);
  `has_any_held_parameters` consults `rho_held`.
- **Stochastic simulation** draws `period ~ N(0, Ρ)` per global period group on its own keyed stream
  (`"period_random_effects:{global_index}:{label}"`).
- **Identifiability finding.** If the occasion and period blocks share one trigger, their boundaries
  coincide and `KAPPA_CL`/`KAPPA_PERIOD` are the same linear combination as far as the data can tell;
  the fit never converges. Recovery designs nest period within occasion (`every_nth: 2` occasion
  boundaries, every-dose period boundaries), which converges more slowly than occasion-only (one more
  variance block) and needs a larger iteration budget.

**Tests** (`mantra-engine`, `mantra-fit`; `just check`): finite-difference checks of the full latent
gradient for value/second-order/Gate-B on both kernels, including carry-over across a mid-occasion
period switch and a reset, plus a Gate-B latent-block regression and a period-blind bit-for-bit
regression; `block_elimination::tests::a_period_only_switch_reports_its_own_nonzero_dropped_carry_over_sensitivity`
(a fast-redosing subject, 1 h dosing inside the ~3.5 h half-life, reports one nonzero entry per switch,
3 for 4 doses, occasion or period-only) and
`composed_latent_treatment::tests::lookahead_recheck_widens_the_period_window_too` (`LookaheadOneStep`
reports `period_lookahead: 1` and a nonzero `estimated_nats_error` through
`evaluate_subject_occasion_aware_composed`); the `period_aware` module of
`crates/mantra-engine/src/simulate.rs` (same-seed determinism, empirical period variance matching Rho
and independence from eta/kappa over 4000 draws, the group-aware entry point reproducing the non-group
one bit for bit with an empty `group`).

## Axis 3: residual-effect bindings

**Grammar and resolution.** Each binding's `scale` identifies both the owning endpoint and the residual
field (endpoints own disjoint residual parameters, #46); it must resolve to a declared
`role: residual` parameter of one of the six closed-form kinds (`custom` is out of scope, having its
own expression generality), each `effect` to a declared random effect, and each `scale`/`effect` may be
claimed by at most one binding. An empty list is omitted from serialization, so existing fixtures'
canonical forms and hashes are unchanged. `resolve_residual_effect_bindings` searches `eta_ids`, then
the occasion/period `kappa_ids`, then each `group_chain` tier, giving each
`CompiledResidualEffectBinding` an `endpoint`/`scale_index` and a
`ResidualEffectLevel::{Subject,Occasion,Period,Group(tier)}`/`effect_index`.
`ExecutableModelPlan::resolved_endpoint_residual` (Subject/Group) and
`resolved_endpoint_residual_occasion_aware` (per-record occasion/period group) apply
`scale_new = scale_base * exp(effect_value)`. A binding never reaches kernel or individual-parameter
evaluation, so the `generic_ode` and analytical-kernel self-checks are unchanged
(`residual_effect_binding_compiles_on_a_generic_ode_kernel`).

**Derivatives.** At second order, `likelihood_derivatives.rs` already computes every partial at the
`[pred, sigma_1..sigma_r]` joint block, and restricting it to a coordinate subset is exact, so one
reduction helper (`reduce_joint_derivatives_to_effects`) chain-rules through the `exp()` composition;
`conditional_nll_joint_gradient_hessian` also needs a residual-coordinate/eta-effect cross term (a
heteroscedastic kernel's residual curvature propagates into the bound effect). At third and fourth
order the per-record NLL is already a forward-mode `HigherOrderDual` (#129), so seeding the bound effect
as its own dual and multiplying it into the bound scale's dual through `exp()` is the whole change. The
population closures need no changes for a `Subject`-level binding (the bound coordinate is already in
each subject's eta block), and the occasion, group, group-chain and group+occasion closures route
entirely through their extended carriers.

**Findings.**

- **One recurring class of gap: reading the declared base scale.** Every expected-information or
  linearization consumer has to resolve the binding at each subject's or group's own conditional mode;
  `subject_linearization`/`weighted_jacobian_decomposition`, `occasion_expected_information_blocks_cached`,
  `group_information.rs`/`group_chain_information.rs` (the chain also needs per-member leaf group
  vectors, `member_group`) and `group_occasion_information.rs` (`resolved_group_occasion_residual`) all
  read the declared scale and were fixed; each fix is verified discriminating by reverting it and
  watching its test fail.
- **Self-consistency is not enough when the bound effect is also structural.** An analytic gradient
  checked against finite differences of the *same* function does not catch a missing residual-scale
  chain-rule term; the group+occasion carrier is checked against an independent value-only NLL built
  from primitives the carrier never touches (`simulate_subject_occasion_aware_with_period_and_group`,
  `resolved_endpoint_residual_occasion_aware`, `observation_nll`/`LatentPrior`).
- **An internal baseline is not a simulation.** Geometry's `latent = 0` baseline uses
  `simulate_subject_predictions` (the mean-prediction core), not the public `simulate_subject` whose
  binding rejection is deliberate.
- **Stochastic simulation** is verified by a subject-level z-score check (standardizing each record's
  noise by the scale resolved from that record's reported `eta` gives an empirical variance of 1 within the
  test's tolerance over thousands of replicates, where standardizing by the unbound base scale would not at
  a large `Var(ETA_CL)`), a two-tier group-chain test of the flat cross-tier offset, and a group-level
  regression (the pooled residual variance of a large-`sigma_group` run is many times that of a near-zero
  one on the same 60-subject/20-label population;
  `crates/mantra-engine/tests/residual_effect_binding_stochastic_simulation.rs`). The test prints the
  figures and writes no report, so they are not stated here.
- **The degenerate Omega metric block.** A residual-only effect (`ETA_SIGMA`) has zero mean
  sensitivity, so its Omega expected-information block is exactly zero (the account is in the evidence
  block below). Since issue #272 the repair is one rule for the Omega and residual blocks: the empirical
  block replaces the expected one only where it informs a coordinate the expected one does not
  (`validation/population_mixture/README.md`).

<!-- residual-effect-binding-evidence:start -->
### Phase 4b/11 parameter-recovery evidence

Ground truth: one-compartment IV bolus, `CL = 4.0`, `V = 20.0`, `SIGMA_PROP = 0.15`, `OMEGA_CL = 0.25` (**Variant A**, `sigma_prop_i = SIGMA_PROP * exp(ETA_CL)`, `ETA_CL` structural *and* bound) or `OMEGA_SIGMA = 0.2` (**Variant B**, phase 11, `sigma_prop_i = SIGMA_PROP * exp(ETA_SIGMA)`, a separate, uncorrelated, purely residual-facing `ETA_SIGMA`). 20 independently-seeded replicates per variant (200 subjects for A, 300 for B -- Variant B's free, possibly-correlated 2x2 `ETA_CL`/`ETA_SIGMA` covariance needs more subjects to identify the uncorrelated truth's cross term cleanly; see the note below), fit via default `Rtr` from a perturbed start (`CL`x1.3, `V`x0.8, `SIGMA_PROP`x1.5, `OMEGA`x1.5). `crates/mantra-fit/examples/residual_effect_binding_recovery_evidence.rs` produces both variants' numbers in one report; `crates/mantra-fit/tests/residual_effect_binding_recovery.rs` asserts the same bias-tolerance claims every commit at reduced scale.

**Variant A -- binding-aware fit** (20/20 replicates converged, 200 subjects each):

| Parameter | True | Mean estimate | Bias | RMSE |
|---|--:|--:|--:|--:|
| `CL` | 4.0000 | 3.9915 | -0.21% | 0.1349 |
| `V` | 20.0000 | 19.9932 | -0.03% | 0.1202 |
| `SIGMA_PROP` | 0.1500 | 0.1482 | -1.21% | 0.0070 |
| `OMEGA_CL` | 0.2500 | 0.2434 | -2.64% | 0.0227 |

**Variant A -- naive control** (20/20 replicates converged, 200 subjects each):

| Parameter | True | Mean estimate | Bias | RMSE |
|---|--:|--:|--:|--:|
| `SIGMA_PROP` | 0.1500 | 0.1852 | **+23.48%** | 0.0363 |
| `OMEGA_CL` | 0.2500 | 0.2212 | **-11.52%** | 0.0338 |

**Variant B -- binding-aware fit** (19/20 replicates converged, 300 subjects each):

| Parameter | True | Mean estimate | Bias | RMSE |
|---|--:|--:|--:|--:|
| `CL` | 4.0000 | 4.0143 | +0.36% | 0.1377 |
| `V` | 20.0000 | 20.0082 | +0.04% | 0.1267 |
| `SIGMA_PROP` | 0.1500 | 0.1532 | +2.14% | 0.0067 |
| `OMEGA_SIGMA` | 0.2000 | 0.1337 | -33.14% | 0.0700 |

**Variant B -- naive control** (17/20 replicates converged, 300 subjects each):

| Parameter | True | Mean estimate | Bias | RMSE |
|---|--:|--:|--:|--:|
| `SIGMA_PROP` | 0.1500 | 0.1833 | **+22.19%** | 0.0344 |
| `OMEGA_CL` | 0.2500 | 0.2498 | **-0.06%** | 0.0217 |

Both variants' binding-aware fits recover `CL`/`V`/`SIGMA_PROP` within a few percent mean bias; each naive fit -- what an analyst unaware of the heterogeneity would run on the same data -- is systematically and substantially biased in `SIGMA_PROP`, mirroring this project's own precedent for what "primary evidence" looks like (issue #206's "+181%", axis 3 phase 3's own "13.8x" simulation-side finding). **Variant B's own falsifiable prediction holds**: because `ETA_CL` and `ETA_SIGMA` are genuinely independent, its naive control's `OMEGA_CL` bias (-0.06%) stays negligible -- unlike Variant A's naive control, which shares one latent coordinate between the structural and residual roles and so biases `OMEGA_CL` by -11.52%.

![Binding-aware vs. naive SIGMA_PROP bias and the independence check](assets/residual-effect-binding-recovery.png)

**A real `Rtr` bug found and fixed while building Variant B.** The binding-aware fit initially froze: `CL`/`V`/`SIGMA_PROP`/`OMEGA_CL` stayed locked at their exact starting values while only the `OMEGA_SIGMA`/correlation entries moved. `Lbfgs` on the identical model/gradient recovered all four normally, ruling out the shared gradient code. Root cause: `ETA_SIGMA` has zero mean sensitivity by design, so `omega_expected_information_metric`'s mean-sensitivity sandwich (`J * dOmega * J^T`) was exactly zero for the `OMEGA_SIGMA`/correlation coordinates -- the identical degenerate-block pathology `residual_expected_information_metric` already detects and routes around for a shape-independent residual family (issue #200), just never extended to the Omega block, because no prior scenario had a Subject-level effect with zero mean sensitivity. The metric ridge then turned that exact zero into a near-zero divisor, and the resulting enormous `grad_riemann` component swallowed the entire trust-region step budget. Fixed with the same degenerate-block detection and empirical-score-outer-product fallback the residual block already had (`expected_information_metric_is_degenerate`/`empirical_score_omega_metric`, `crates/mantra-fit/src/lib.rs`) -- this also fixes `NaturalGradient`/`Fisher`'s identical shared metric, not just `Rtr`. A separate, milder and genuinely expected effect remains after that fix: the executable subset has no "declared diagonal-only" structural constraint, so Variant B's free 2x2 covariance still weakly identifies its own (truly zero) cross term, mildly contaminating the marginal `OMEGA_SIGMA` recovery (-33.14% above) even at 300 subjects -- a real, expected identifiability property of fitting a free covariance where the truth has none, not a residual-effect-binding defect.
<!-- residual-effect-binding-evidence:end -->

## Axis 1: group tiers above subject

**Design.** A group draw is subject-constant, so none of the occasion switching apparatus is needed.

- **Simulation**: `simulate_population_stochastic` mints one `KeyedRng` per distinct label on a
  `"group_random_effects"` stream and draws each label's value once through the same
  Cholesky/`sample_eta` machinery as `eta`; every `KernelDispatch` impl has a value-only
  `simulate_subject_with_group`.
- **Mode search** (`mantra_engine::group_execution`): a group's joint Hessian over
  `[kappa_g; eta_1..eta_m]` is the cross-subject mirror of an occasion arrow (root = shared `kappa_g`,
  one leaf per member), reused unchanged through `ArrowSchur::uniform`, with a plain Newton search. The
  group+occasion search gives each member a leaf of varying width `q + r·K_i + s·M_i`
  (`ArrowSchur::contiguous`). A chain needs no recursive Schur elimination:
  `seed_joint_second_order` flattens the whole `group_chain` into one seeded block per subject, so each
  leaf couples to one wider hub (`mantra_engine::group_chain_execution`).
- **Population closures** sum over *groups*, not subjects, with
  `theta = [fixed_log; residual_log; omega_log_cholesky; sigma_group_log_cholesky]` (one SPD block per
  declared tier for a chain), adding `Sigma_group`'s prior once per group and `Omega`/`Pi`/`Rho`'s once
  per member (`add_spd_prior_block`); the log-determinant gradient is the central-finite-difference
  candidate.
- **Warm starts**: `GroupModeCache` records only on accepted trust-region steps. The logdet gradient's
  per-group re-solves use `LineSearchMerit::ObjectiveValueWithRoundoffSlack`; the plain
  `ObjectiveValue` merit cannot represent an exact decrease from a point already at the optimum and
  burns the full iteration budget. On the real MBMA trial-nested fixture the group fit then
  finishes in minutes with the gradient norm falling by orders of magnitude (a hand run, not recorded in a
  report; see History for the run without warm starts). `GroupLaplaceClosure` diagnostics carry `posterior_variance`, `termination` and the inner search's
  `gradient_norm`.
- **Information**: `V = J_group Sigma_latent J_group^T + R` with
  `Sigma_latent = blockdiag(Sigma_group, Omega, ..., Omega)`; cross-member coupling in `V` comes only
  from `Sigma_group`. The Omega x Sigma_group cross term (printed by the `group_information` relative-magnitude
  test; no report) is larger relative to `sqrt(omega·sigma_group)` than the occasion module's Omega x Pi,
  since `Sigma_group`'s sandwich spans the whole group at once. The chain generalizes to one `Sigma_tier` block per declared tier, returned as
  one dense matrix; group+occasion extends the sandwich to five components and ten cross terms.
- **Generic `mantra information`**: `FixedEffectExpectedFimAtLatentZero`,
  `FixedEffectConditionalGaussNewtonLatentModes` and `VarianceComponentExpectedInformationLogCholesky`
  dispatch on the plan's occasion/group shape. The fixed-effect Gauss-Newton block is a per-record sum
  even when its point came from a cross-subject mode search, so it carries subject/record attribution;
  the variance-component sandwich is not subject-additive once a hub couples subjects, so its
  attribution is empty with a stated reason (and empty for occasion-only, which does not expose it).
- **Geometry** supports the two fixed-effect kinds through family-aware baseline and objective
  evaluators (`family_aware_eta_zero_predictions`, `family_aware_population_objective`); the probe and
  spectrum machinery is unchanged, and a `GeometryModeCache` warm-starts each probe branch.
- **Diagnostics** (`group_diagnostics.rs`, `group_occasion_population.rs`): every group coordinate is
  `Estimated` (no screening or marginalization at the hub). `PerIndex` has no group-tier analogue (a
  subject belongs to one group per tier) and is rejected by name; `Stratified` uses a two-state
  `GroupInformativeness`; `GeometryFirst` at the group tier reads the `[kappa_g, kappa_g]` block of the
  data-only joint Hessian at the reported mode. `PerGroup` reports each group's own EBE shrinkage.
- **Uncertainty**: `GroupMetricField`, `GroupChainMetricField` and `GroupOccasionMetricField`, with
  `mantra fit`'s `--uncertainty-request`/`--bundle` on a group-level plan (bundles accepted by
  `mantra verify-bundle`).

**Tests** (`just check` unless marked): group-hub assembly against finite differences including the
`[fixed; residual]` rows, with distinct members' `eta` blocks uncoupled
(`crates/mantra-engine/tests/group_execution.rs`, which also checks a warm start converges to the cold
start's mode in no more iterations); `group_chain_execution.rs` (bit for bit equal to the single-tier
search at depth 1, finite differences on a 2-tier chain); the population closures' gradients and
Hessians against finite differences, and bitwise identical across thread counts;
`crates/mantra-fit/tests/group_fit.rs` and `group_occasion_fit.rs` (recovery closer to truth than a
perturbed start); a 2-tier chain recovery (4 studies x 3 sites x 4 subjects) against a naive SITE-only
control, which is more biased in its site variance; the information modules' independent-oracle,
monotonicity and cross-term tests; `fixed_information_decomposition_totals_match_the_existing_functions_bitwise`
(one per family); `fixed_effect_kinds_dispatch_correctly_by_model_shape`; the CLI tests
`fixed_effect_and_variance_component_information_cli.rs`, `fixed_effect_geometry_cli.rs` and
`diagnostics_group_occasion_cli.rs`; `crates/mantra-engine/tests/group_level_stochastic_simulation.rs`
and `group_occasion_stochastic_simulation.rs` (below).

### Study A: joint penalized-MAP on a group hub (RQ2)

`crates/mantra-fit/tests/nested_group_hub_spike.rs` is a standalone toy, independent of the grammar and
production fit paths. Four groups of 3 subjects receive one IV bolus into a one-compartment model of
known volume, each sampled at four times; `CL_i = CL_pop * exp(kappa_g(i) + eta_i)`,
`kappa_g ~ N(0, omega_g^2)`, `eta_i ~ N(0, omega_s^2)`; proportional residual error with known sigma;
only `(CL_pop, omega_g, omega_s)` are estimated. Data come from a plain xorshift/Box-Muller generator,
independent of MANTRA's simulator.

- **Oracle**: the exact marginal by nested Gauss-Hermite quadrature (order 21,
  `mantra_model::gauss_hermite::nodes_and_weights`), factored group by group and, within a group, as an
  outer integral over `kappa_g` of the members' inner integrals over `eta_i`. A yardstick, not a
  production algorithm.
- **Joint penalized-MAP**: one Levenberg-Marquardt-damped Newton solve over
  `[log CL_pop, log omega_g, log omega_s; kappa_1..kappa_4; eta_1..eta_12]`, mirroring
  `SimultaneousMerit::JointPenalized` (`J = sum_i Q_i(eta_i; theta)`, no log-determinant correction)
  with a per-group hub, using dense finite-difference derivatives (19 unknowns).

Oracle row from `reports/group_hub_scaling_evidence_full.json` (seed 0 of the `N_GROUPS=4` point, the
seed this spike uses):

<!-- study-a-table:start -->
| Quantity | True | Oracle (marginal MLE) |
|---|---|---|
| `CL_pop` | 5.0000 | 4.7927 |
| `omega_g` | 0.3000 | 0.4603 |
| `omega_s` | 0.2000 | 0.2232 |

The oracle's `CL_pop` is 4.1% from the truth.
<!-- study-a-table:end -->

<!-- study-a-joint-map:start -->
The joint penalized-MAP estimate on the same data (`reports/group_hub_joint_map_spike.json`, written by the test) is `CL_pop` 3.8736, `omega_g` 0.2542 and `omega_s` 0.1653, i.e. `omega_g` 44.8% below and `omega_s` 25.9% below the oracle's.
<!-- study-a-joint-map:end -->

1. The oracle recovers the generating point reasonably for 4 groups (`CL_pop` within a few percent; the
   variances within the wide spread a 4-group sample gives), so it can serve as the yardstick.
2. The joint hub converges to a stationary point in the oracle's regime: a group-level effect is
   representable as one more hub block.
3. Both joint-MAP variances are biased low against the oracle, the direction issue #21 Q1 documents for
   `JointPenalized` without a log-determinant correction, here at a *group*-level variance.
4. The joint-MAP `CL_pop` is well below the oracle's, plausibly the variance bias propagating through
   the lognormal link; the spike does not isolate the mechanism.

 dense derivatives, not the sparse arrow elimination of
`joint_simultaneous.rs`; no log-determinant-corrected merit (`LaplaceAtCurrentEta` or a group-hub
analogue) attempted, so the finding shows the correction is needed, not how well it would work.

### Study B: profiled two-level Laplace (the default `Rtr` style)

`crates/mantra-fit/tests/nested_group_hub_profiled_spike.rs`: subject `eta` profiled out first, then
group `kappa_g`, with a log-determinant correction at each level. Same scenario, likelihood, oracle and
seed as Study A (`crates/mantra-fit/tests/support/nested_group_hub.rs`).

<!-- study-b-table:start -->
| model | $CL_{pop}$ (truth 5.0) | $\omega_g$ (truth 0.30) | rel. err vs. oracle | $\omega_s$ (truth 0.20) | rel. err vs. oracle |
|---|--:|--:|--:|--:|--:|
| oracle (exact marginal) | 4.7927 | 0.4603 | — | 0.2232 | — |
| **profiled two-level Laplace** | 3.8238 | 0.2701 | -41.3% | 0.2167 | **-2.9%** |
<!-- study-b-table:end -->

The joint penalized-MAP row is Study A's (figures above).

**Finding: asymmetric.** The subject tier's bias almost disappears against the joint-MAP's, as the
log-determinant correction should achieve; the group tier's barely moves. The gap did not change under
a 10x change of the outer curvature's finite-difference step (checked once, not recorded), so it is not a
differentiation artefact; `CL_pop` is essentially unchanged from the joint-MAP's. Hypothesis
(not verified by this spike): a Laplace approximation improves with the data informing its curvature,
and the group tier has 4 groups of 3 members' already-approximated curvature, a compounded small-sample
approximation. The `N_GROUPS` sweep below (the "Phase 4a-ii" section) tests whether it shrinks with more groups.

<!-- evidence:group-hub-scaling:start -->
## Phase 4a-ii evidence: does the group-tier bias shrink with more groups?

Phase 4a checked exactly one `(N_GROUPS, seed)` combination and found the profiled two-level Laplace estimator's group-tier bias (`omega_g`, -41.3% at `N_GROUPS=4`) barely moved relative to the joint-MAP estimator's own -44.8%, unlike the subject tier's bias, which resolved almost entirely. This generalizes that spike one degree: the same generator, exact nested Gauss-Hermite oracle and profiled-Laplace estimator (`crates/mantra-fit/tests/support/nested_group_hub.rs`), swept over `N_GROUPS ∈ {4, 8, 16, 32, 64}` at `subjects_per_group=3` (unchanged, so every point stays directly comparable to the phase 4a row), with 10 independently-seeded repeats per `N_GROUPS` value — a single seed cannot distinguish a real trend from where one seed happened to land. Deliberately excludes the RQ2 joint-MAP estimator: its cost grows roughly cubically in `N_GROUPS` (a dense finite-difference Newton solve over a `3 + N_GROUPS + N_SUBJECTS`-dimensional stacked vector), and RQ2's own finding is already answered and committed.

| N_GROUPS | omega_g rel. bias (mean) | min–max | omega_s rel. bias (mean) | min–max |
|--:|--:|--:|--:|--:|
| 4 | +28.9% | +0.0% – +73.6% | +18.7% | +1.6% – +34.3% |
| 8 | +21.5% | +3.2% – +46.9% | +6.4% | +0.1% – +21.5% |
| 16 | +19.2% | +4.6% – +35.7% | +11.4% | +1.8% – +37.9% |
| 32 | +10.5% | +0.7% – +28.4% | +8.2% | +1.0% – +27.0% |
| 64 | +8.1% | +0.5% – +20.8% | +11.4% | +1.8% – +19.7% |

![Group-tier bias vs. N_GROUPS](assets/group-hub-scaling.png)

**The bias shrinks meaningfully with more groups.** At `N_GROUPS=4` the profiled estimator's `omega_g` mean relative bias is +28.9%; by `N_GROUPS=64` it has dropped to +8.1%, within the ~10-15% band this document treats as acceptable for a production path. This supports building phase 4b-ii+'s production population-objective/`Sigma_latent`/Schur/information path on plain per-tier Laplace, with a documented caveat that small study counts (single digits) still carry a substantial group-level variance bias.

<!-- evidence:group-hub-scaling:end -->

## Axis 2 evidence: recovery, the exact control and the 3D oracle

<!-- evidence:start -->
### Phase 6: recovery, independent oracle, naive 2-tier-collapsed control

A genuine 3-tier model (`CL_i = CL * exp(ETA_CL + KAPPA_CL + KAPPA_PERIOD)`, `every_nth: 2` occasion boundaries nesting an every-dose period block, matching `occasion_fit.rs`'s own `period_iov_plan`/`PERIOD_TRUTH` fixture) is simulated through the real production kernel and fitted through `fit_trust_region_occasion` — the sole production entry point for occasion/period-level fitting — from a start off on every parameter. The naive control is the same likelihood a modeller reaches for having only ever declared `Omega`/`Pi`: the `KAPPA_PERIOD` random effect and its `period`-level block removed entirely, fitted to the *same* data.

| model | $CL$ (truth 4) | rel. err | $\sigma$ (truth 0.2) | rel. err | converged | max ‖grad‖ |
|---|--:|--:|--:|--:|:-:|--:|
| `truth_plan (3-tier)` | 3.881 | -3.0% | 0.2198 | +9.9% | 8/8 | 8.8e-02 |
| **naive_plan (2-tier-collapsed control)** | 3.883 | -2.9% | 0.2875 | +43.8% | 8/8 | 9.9e-02 |

The naive 2-tier-collapsed model has nowhere for the period tier's variance to go but the shared residual `SIGMA_ADD`, and it is measurably more biased there than the true model on *exactly the same simulated cohort* — the operational point of a naive control, not merely that the true model runs.

![Recovery and 3D oracle gap](assets/period-recovery.png)

### The exact control: a model linear in eta, kappa and rho

`dA/dt = RATE + ETA_RATE + KAPPA_RATE + KAPPA_PERIOD` (a `generic_ode` ramp, additive error, the direct sibling of issue #52's own `linear_ramp_plan`/`linear_control`, one tier deeper) makes the marginal likelihood exactly Gaussian regardless of dimension, so `joint_laplace` must equal the independent dense Gaussian marginal (`mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik`, factored by Gaussian elimination with partial pivoting, algorithmically independent of the production Cholesky-based Laplace path). Over 3 `(omega, pi, rho)` points the production value matches to 1.5e-12 nats, and the hand-built design matrix used to build the oracle's `Z`/`G` inputs matches the kernel's own sensitivities to 3.7e-13.

### The 3D quadrature oracle: one eta, K=1 occasion, M=1 nested period group

The smallest genuinely-3-scalar nonlinear case (a single subject, one dose, so `every_nth: 2` never opens a second occasion and the period's own every-dose trigger produces exactly one period group coinciding with it) is the direct analogue of issue #52's own K=2 "smallest oracle that covers one eta plus two kappa" section (`reference_marginal_loglik_3d`), one tier deeper: this is a value-agreement check on whether the production period-aware Laplace kernel marginalizes the third tier correctly, not an identifiability check (the richer, non-coincident recovery design above is what tests that). Over 4 `(omega, pi, rho)` points, `joint_laplace` sits above the exact marginal by up to 1.2e-03 nats — the same direction and rough scale as issue #52's own documented Laplace variance-component bias, one tier deeper, not a defect.

<!-- evidence:end -->

**Checked-in fixtures.** `fixtures/one_compartment_period_recovery.model.json` (the true 3-tier model)
and its `.naive.model.json` sibling (the 2-tier-collapsed control) at the same perturbed `START` point
as the Rust regression fixtures, with `.events.json` (the first `--mode smoke` recovery cohort, seed 1,
8 subjects x 2 occasions, reproducible from `cargo run -p mantra-fit --example
nested_period_recovery_fixtures`) and `.truth.json` (generator, seed, truth and start provenance).
`just validation` runs `inspect-model`, `simulate`, `inspect-occasions`, `diagnostics` and
`fit` (both models, `--no-uncertainty`; the occasion fitter) on them, writing `reports/period_recovery_*.json`.

## Axis 1 evidence: group-hub fits

**Stochastic simulation with a per-group draw** (`crates/mantra-engine/tests/group_level_stochastic_simulation.rs`).
A synthetic model `CL_i = CL * exp(ETA_CL + KAPPA_SITE)` with `ETA_CL`'s variance four orders of
magnitude below `KAPPA_SITE`'s isolates the group draw (a held zero-variance block would be cleaner,
but stochastic simulation cannot draw from one). Two subjects with the same `SITE` label agree to within
0.1% relative; two with different labels differ far beyond it. That distinguishes "shared by label"
from "silently zeroed" (both pairs would coincide) and from "drawn per subject" (same-label predictions
would differ by about `KAPPA_SITE`'s standard deviation). The same file runs the MBMA trial-nested
fixture (20 arms, 4 trials) end to end with bit-identical reproduction at the same seed/run id, and
checks that `simulate_population_stochastic` refuses an occasion block by name; the occasion-aware
simulator runs such a plan.

<!-- group-hub-evidence:start -->
### Phase 4b-ii-G evidence: individual-level recovery, the exact control, and the real MBMA aggregate case

**Primary evidence.** `RandomEffectLevel::Group` is designed for a `<covariate> > individual` nesting on individual data -- study, site, patient-type, or any other declared categorical covariate -- not only the aggregate-data MBMA scenario below. On 6 independently-seeded `study > individual` cohorts (16 groups x 4 subjects, closed-form one-compartment kernel), `fit_trust_region_group` is fit against a naive control with no group block at all, on the *same* data.

| | subject variance (truth 0.04) | rel. err | group variance (truth 0.09) | rel. err | converged |
|---|--:|--:|--:|--:|:-:|
| **fit-group** | 0.0458 | +14.5% | 0.1355 | +50.6% | 6/6 |
| naive control | 0.1764 | +341.0% | n/a (no group block) | | 6/6 |

The naive control has nowhere for the group-level variance to go but the subject-level one, and it is measurably more biased there than `fit-group` on *exactly the same simulated cohorts* -- the operational point of a naive control, not merely that the group-hub fitter runs.

![Individual-level recovery and the real MBMA aggregate case](assets/group-hub-mbma-recovery.png)

### The exact control: a model linear in eta and kappa_group

`dA/dt = RATE + ETA_RATE + KAPPA_GROUP` (a `generic_ode` ramp, additive error, the group-hub sibling of issue #52/axis 2's own `linear_control`/`linear_ramp_period_plan`) makes the marginal likelihood exactly Gaussian regardless of dimension, so the production group-hub population value (`population_group_laplace_nll_closure`) must equal the independent dense Gaussian marginal (`mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik`, factored by Gaussian elimination with partial pivoting, algorithmically independent of the production Cholesky-based Laplace path). Over 3 `(omega, sigma_group)` points the production value matches to 1.9e-12 nats, and the hand-built design matrix used to build the oracle's `Z`/`G` inputs matches the kernel's own sensitivities to 0.

### Secondary evidence: the real MBMA trial-nested aggregate-data case (not run to convergence)

The real MBMA trial-nested worked example (`biomarker_meta_analysis.trial_nested.*`, 4 trials x 5 arms, nonlinear `generic_ode` + `aggregate_likelihood` on *aggregate* arm-level summaries -- reported means and quartiles, not individual observations) is a genuinely harder identifiability case than the individual-level scenario above: separating subject-level IIV from trial-level variance from arm-level summaries carries far less information than individual observations do. Bounded at 10 trust-region iterations (not run to the default gradient tolerance), reported honestly rather than forced to convergence:

| model | $R_0$ (truth 100) | rel. err | $\sigma_{add}$ (truth 12) | rel. err | $\omega_{trial}$ | converged | final ‖grad‖ |
|---|--:|--:|--:|--:|--:|:-:|--:|
| `fit-group (trial-nested, bounded at 10 iterations)` | 98.78 | -1.2% | 12.088 | +0.7% | 0.085 | no | 0.001 |
| `naive collapsed-trial control` | 96.00 | -4.0% | 13.412 | +11.8% | n/a (no group block) | no | 3.560 |

<!-- group-hub-evidence:end -->

The MBMA trial-nested fixture (`biomarker_meta_analysis.trial_nested.*`, 4 groups of 5 arms) is a
separate dataset from issue #206's `.model.json`/`.naive.model.json`: generating the extra trial-level
variance from their RNG stream invalidates their committed recovery evidence (see History).

## Axis 1 evidence: the group+occasion combination

<!-- group-occasion-evidence:start -->
### Phase C-xii evidence: group+occasion recovery, the naive control, and the exact control

On 6 independently-seeded cohorts (16 groups x 6 subjects, 2 occasions per subject, closed-form one-compartment kernel), `fit_trust_region_group_occasion` is fit against the naive occasion-only control (`fit_trust_region_occasion`, no group block at all) on the *same* data.

| | CL (truth 5) | subject var. (truth 0.04) | occasion var. (truth 0.03) | group var. (truth 0.09) | residual SD (truth 0.3) | converged |
|---|--:|--:|--:|--:|--:|:-:|
| **fit-group-occasion** | 4.768 (-4.6%) | 0.0299 (-25.2%) | 0.0407 (+35.6%) | 0.0612 (-32.0%) | 0.2933 (-2.2%) | 6/6 |
| naive occasion-only control | 4.769 (-4.6%) | 0.0843 (+110.8%) | 0.0407 (+35.5%) | n/a (no group block) | 0.2933 (-2.2%) | 6/6 |

The naive control has nowhere for the group-level variance to go but the subject-level one, and it is measurably more biased there than `fit-group-occasion` on *exactly the same simulated cohorts* — the operational point of a naive control, not merely that the group+occasion fitter runs.

![Group+occasion recovery vs. the naive control](assets/group-occasion-recovery.png)

### The exact control: a model linear in eta, kappa_occasion, and kappa_group

`dA/dt = RATE + ETA_RATE + KAPPA_OCC + KAPPA_GROUP` (a `generic_ode` ramp, additive error, the group+occasion sibling of `support/group_hub_recovery.rs`'s own `group_linear_ramp_plan`, one random-effect tier deeper) makes the marginal likelihood exactly Gaussian regardless of dimension, so the production group+occasion population value (`population_group_occasion_laplace_nll_closure`) must equal the independent dense Gaussian marginal (`mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik`, factored by Gaussian elimination with partial pivoting, algorithmically independent of the production Cholesky-based Laplace path). Over 3 `(omega, pi, sigma_group)` points the production value matches to 6.3e-13 nats, and the hand-built `eta`/`kappa_group` design-matrix columns match the kernel's own sensitivities to 3.7e-13.

### Phase C-xiv evidence: the group+occasion+period *triple* exact control

`dA/dt = RATE + ETA_RATE + KAPPA_OCC + KAPPA_PERIOD + KAPPA_GROUP` (a `generic_ode` ramp, additive error, a `Period` block nested inside the `Occasion` block, `nested_period_recovery.rs`'s own convention) extends the exact control one random-effect tier deeper still, resolving the gap `group_occasion_information.rs`'s own module doc used to name (the `Rho`/period-tier sandwich previously exercised by dimension only, never a real three-tier scenario). Over 3 `(omega, pi, rho, sigma_group)` points the production value matches to 1.3e-12 nats, and the hand-built design-matrix columns (including the new period ones) match the kernel's own sensitivities to 3.7e-13.

### Phase C-xvi evidence: the group+occasion+period triple's own recovery, beyond the exact control

Phase C-xiv's own triple exact control above checks value agreement only, on a model genuinely linear in every random effect; it is not a recovery check. On 4 independently-seeded cohorts (12 groups x 6 subjects, 2 occasions of 2 periods each per subject, closed-form one-compartment kernel), `fit_trust_region_group_occasion` (now fit to a period-bearing model) is compared against two naive controls on the *same* data: naive #1 drops the group block (fit via `fit_trust_region_occasion`, already period-capable per axis-2 phase 4); naive #2 drops the period block (fit via the same group+occasion fitter, just given a period-less start model).

| | subject var. (truth 0.04) | occasion var. (truth 0.03) | period var. (truth 0.02) | group var. (truth 0.09) | converged |
|---|--:|--:|--:|--:|:-:|
| **truth fit (group+occasion+period)** | 0.0406 (+1.6%) | 0.0193 (-35.6%) | 0.0194 (-2.8%) | 0.0828 (-7.9%) | 4/4 |
| naive #1 (occasion+period only, no group) | 0.1233 (+208.2%) | n/a | n/a | n/a (no group block) | 4/4 |
| naive #2 (group+occasion only, no period) | n/a | 0.0325 (+8.2%) | n/a (no period block) | n/a | 4/4 |

Each naive control's missing tier has nowhere else to go: naive #1's subject variance and naive #2's occasion variance are both measurably more biased than the truth fit's own, on *exactly the same simulated cohorts* — the same operational point phase C-xii's pair evidence makes, one random-effect tier deeper.

![Group+occasion+period recovery vs. two naive controls](assets/group-occasion-period-recovery.png)

<!-- group-occasion-evidence:end -->

### Nested group tiers beside an occasion block (issue #512)

A model may put sites in studies, subjects in sites, and occasions in subjects. What is integrated
together is then a top-level group (a study): its hub holds every effect of every group inside it once,
and each member's own effects and occasions hang from that hub. One tier is the same code with a hub of
one group, and its outputs are unchanged byte for byte.

`crates/mantra-fit/tests/nested_groups_beside_occasions.rs` is the evidence, run by `cargo test`. Its
main case is a linear Gaussian hierarchy: one study effect, two correlated site effects, one subject
effect and one occasion effect, over unequal groups and unequal numbers of doses. Its marginal law is
exact, and the test writes the design from the model's equations.

| Quantity | Checked against | Held to |
|:---|:---|:---|
| objective | the exact Gaussian density (`mantra-reference`) | 1e-8 relative |
| gradient, nine coordinates | differences of that density | 1e-5 |
| expected information and its cross blocks | the exact Fisher information | 1e-6 in standard-error units |
| fitted point (8 studies, 20 sites, 60 subjects) | the exact density's own gradient there | 1e-3 of a standard error |
| uncertainty report's metric | the exact Fisher information at the estimate | 1e-5 in standard-error units |
| effects by tier, their variances, and the whitened residuals | the exact conditional law | 1e-7, and 1e-6 |
| covariance of simulated records, 20,000 replicates | the exact covariance of each of 45 pairs | 4.5 Monte Carlo standard errors |

Two nonlinear checks go with it. With an occasion effect that nothing reads, the objective and gradient
are the group chain's own. With one that is read, they are those of the single-level form of each study,
which scores every member on its own. The closure, information, fit and simulation are the same bytes at 1, 2 and 8
threads.


The group+occasion stochastic simulation is checked for shared-draw correctness and determinism,
including on `fixtures/one_compartment_iv_bolus_group_iov.*` and through
`mantra simulate --with-variability` (`crates/mantra-engine/tests/group_occasion_stochastic_simulation.rs`);
`monte_carlo_group_occasion_score_information` is symmetric, correctly dimensioned and correctly scoped
(`monte_carlo::tests::monte_carlo_group_occasion_score_information_*`).

## Axis 1 evidence: multi-tier depth (RQ6)

The two-level profiled estimator (Study B and the `N_GROUPS` sweep) is extended one level: subject `eta` → site
`kappa_site` → study `kappa_study`, against an exact triple-nested Gauss-Hermite oracle
(`crates/mantra-fit/tests/support/nested_group_hub.rs`'s
`SubjectData3`/`marginal_nll_3tier_sized`/`profiled_laplace_estimate_3tier_sized`;
`crates/mantra-fit/tests/nested_group_hub_multi_tier_spike.rs`). Test-only:
`RandomEffectLevel::Group`'s `parent` chain compiles at any depth.

**Six seeds, compared with the truth as well as the oracle.** With `N_STUDIES=3` the oracle is the exact
MLE of one finite sample and carries its own substantial sampling noise, so a single seed cannot
separate estimator bias from where the oracle's draw landed. At `N_STUDIES=3`,
`N_SITES_PER_STUDY=4`, `N_SUBJECTS_PER_SITE=4`:

The table is computed from the per-seed estimates `nested_group_hub_multi_tier_spike.rs` writes to
`reports/group_hub_multi_tier_spike.json` (seeds `0x81_0081_0081_00D1` to `00D6`; the scaling-evidence
report below has six seeds of its own and shares only the first):

<!-- rq6-spike-table:start -->
| tier | mean abs. error vs. truth (oracle) | signed (oracle) | mean abs. error vs. truth (profiled) | signed (profiled) | same direction vs. oracle |
|---|--:|--:|--:|--:|--:|
| `CL_pop` | 14.9% | +4.0% | 30.1% | +20.8% | 4/6 |
| `omega_study` (outermost) | 30.4% | +28.2% | 32.7% | +13.4% | 5/6 |
| `omega_site` (middle) | 19.0% | -15.3% | 28.3% | -28.3% | 6/6 |
| `omega_subject` (innermost) | 13.7% | -9.4% | 16.6% | -15.6% | 2/6 |
<!-- rq6-spike-table:end -->

("same direction vs. oracle" counts the seeds whose `profiled - oracle` has the sign of the first seed's;
a systematic bias points the same way almost every time, noise does not.)

**Finding: tier-specific.** The middle tier has a consistent extra bias (profiled below oracle in every
seed, and further from the truth than the oracle). The outermost tier leans the same way in most seeds,
but the profiled estimate is the *less* biased of the two against truth. The innermost tier shows no
consistent extra bias (the direction agrees in a minority of seeds, indistinguishable from noise).
`CL_pop`'s signal is weak and not read either way.

### RQ6 extension: does the middle-tier bias shrink with more studies?

The same generator, oracle and estimator at `N_STUDIES ∈ {3, 6, 12, 24}` (`N_STUDIES=3`'s first repeat
reuses RQ6's first seed as a cross-check):

<!-- rq6-extension-table:start -->
6 seeded repeats per point, `N_SITES_PER_STUDY = 4`, `N_SUBJECTS_PER_SITE = 4`; relative error of the profiled estimate against the oracle (`reports/group_hub_multi_tier_scaling_evidence_full.json`, which also holds the comparison against truth):

| `N_STUDIES` | `omega_study` vs-oracle (mean, min-max) | `omega_site` vs-oracle (mean, min-max) | `omega_subject` vs-oracle (mean, min-max) | `cl_pop` vs-oracle (mean, min-max) |
|---|--:|--:|--:|--:|
| 3 | 69.9% (20.4-186.7%) | 14.2% (0.9-30.1%) | 10.6% (4.6-27.2%) | 22.7% (7.1-79.9%) |
| 6 | 24.5% (0.8-48.7%) | 18.2% (2.0-40.7%) | 11.0% (0.2-19.5%) | 26.3% (0.7-44.5%) |
| 12 | 19.3% (1.3-43.5%) | 22.4% (3.9-39.1%) | 13.5% (3.1-46.0%) | 14.6% (0.4-34.6%) |
| 24 | 25.0% (3.7-75.6%) | 19.4% (1.4-45.5%) | 10.7% (0.2-22.2%) | 29.1% (8.2-75.8%) |
<!-- rq6-extension-table:end -->

**Finding: unlike the single-tier case, the middle tier's bias does not shrink.**

<!-- rq6-extension-reading:start -->
`omega_site` is 14.2% at `N_STUDIES=3` and 19.4% at `N_STUDIES=24`, flat to slightly increasing over a 8-fold increase, with no monotonic trend. `omega_subject` stays low (10.6-13.5%).
<!-- rq6-extension-reading:end -->

`omega_study` and `cl_pop` are large and noisy at every point (at `N_STUDIES=3` the oracle
estimates a variance from 3 draws), and six repeats cannot separate an outermost-tier bias from noise.

**Open.** Whether the middle-tier bias is a scale-invariant property of compounding two nested Laplace
approximations (plausible, since the log-determinant correction is per level), shrinks at a much larger
`N_STUDIES`, or behaves differently under `N_SITES_PER_STUDY` scaling; more seeds for the weaker (4/6,
5/6) signals; and whether an adaptive-quadrature estimator at the outer tiers avoids the middle-tier
bias.

## Regenerating

Every-commit (`just check`): `crates/mantra-fit/tests/nested_group_hub_spike.rs` and
`nested_group_hub_profiled_spike.rs` (Studies A and B), `nested_period_recovery.rs` (axis 2 recovery,
exact control and 3D oracle at reduced scale; one test is heavy), `residual_effect_binding_recovery.rs`
(both variants at reduced scale), `group_occasion_recovery.rs` (two tests are heavy), `group_fit.rs`,
`group_occasion_fit.rs`, and the engine, information, geometry and CLI tests named above. Heavy tests:
`just check-heavy`.

`just validation` runs the smoke slices of `nested_group_hub_scaling_evidence`,
`group_hub_mbma_recovery_evidence` and `group_occasion_recovery_evidence` (with their plot scripts) and
the period-recovery fixture CLI runs.

On demand (`python3 validation/scripts/render_nested_random_effects.py .` renders the Study A and B
tables, Study A's joint-MAP estimate, the RQ6 six-seed table, the RQ6 extension table and reading, and the
metric fields' cost from the reports):

| Recipe | Regenerates |
|---|---|
| `just nested-group-hub-scaling-full` | the group-tier scaling sweep, `N_GROUPS ∈ {4,8,16,32,64}` x 10 repeats  |
| `just nested-period-recovery-full` / `just nested-period-recovery-smoke` | the axis 2 evidence block and `assets/period-recovery.*` |
| `just residual-effect-binding-recovery-full` | the axis 3 evidence block  |
| `just group-hub-mbma-recovery-full` | the group-hub evidence block (the MBMA run is the long one) |
| `just group-occasion-recovery-full` | the group+occasion and triple recovery block  |
| `just nested-group-hub-multi-tier-spike` | the RQ6 six-seed table (`reports/group_hub_multi_tier_spike.json`) |
| `just nested-group-hub-joint-map-spike` | Study A's joint penalized-MAP estimate (`reports/group_hub_joint_map_spike.json`) |
| `just nested-group-hub-multi-tier-scaling-full` | the RQ6 extension ; `cargo run --release -p mantra-fit --example nested_group_hub_multi_tier_scaling_evidence -- --mode smoke` for a short 2-repeat check |
| `just group-metric-profile` | the `laplace_nll_at` cost measurements (`reports/group_metric_profile.json`) |
| `just group-uncertainty-full` | `validation/group_uncertainty/` |

## History

- 2026-09-25 (`70fb27ed`): Stage 1 framing; no axis yet had substrate beyond two-level IOV, and the gate selected all three axes.
- 2026-09-25 (`644b18a` to `9f6b9fc0`): axis 2 phases 1-7; fixed the `generic_ode` self-check's missing period seed (`5307881`) and the composed treatment's period-unaware resize (`pad_by_tier`).
- 2026-09-25 (`9f6b9fc0`): before the period lookahead, a period's washout truncation had no carry-over diagnostic and `CarryOverCheck` reported a clean check regardless.
- 2026-09-25: a framing that "the default `Rtr` does not support period models" was corrected; `fit_with_optimizer` rejects every occasion-level model.
- 2026-09-25 (`528340b4`): RQ5 decided, `gen:G1`.
- 2026-09-25 (`4ea2c9d`): the MBMA trial-nested fixture split into its own dataset after a shared RNG stream moved `OMEGA_R0` +55%.
- 2026-09-25 (`e9add860`, `afcac315`): Study B and the `N_GROUPS` sweep answered RQ3's bias question.
- 2026-09-26 (`9b1db6ee`, `3d3019e0`): `mantra fit-group` without warm starts did not finish 15 iterations in 15+ minutes on the MBMA fixture; fixed by `GroupModeCache`.
- 2026-09-26 (`2b30289e`): a single-seed RQ6 draft read a uniform new bias (on that seed the profiled estimate was closer to truth than the oracle on 3 of 4 parameters); superseded by the six-seed table.
- 2026-09-26 (`ef284161`): first group+occasion naive-control check (8 x 4 x 2: +53.1% vs. +121.6% subject variance), superseded by the 16 x 6 run in the group+occasion block.
- 2026-09-26 (`8b98897`): `occasion_validation_model` had dropped group blocks, so no occasion+group model compiled.
- 2026-09-27 (`9e89df79`, `94e6b440`, `cac284cc`): group+occasion simulation, information, geometry and diagnostics replaced the named rejections of phase C-xiii.
- 2026-09-27 (`320031e6`): RQ6 extension unfavourable; owner chose multi-tier production support with the caveat.
- 2026-09-27 (`8b1c5b56`, issue #224): the ~80 s period-recovery smoke run left `just validation`.
- 2026-09-27 (`3ee4956b`): stochastic simulation had silently dropped a group-bound residual binding on a group-bearing model.
- 2026-09-28 (`ec520a3e` to `721ab3c0`): the occasion and group fitters had passed any residual binding through unapplied until phase 5's guards.
- 2026-09-28 (`dc3717c2`): the hand-typed axis 3 recovery table replaced by the generated block; issue #81 closed.
- 2026-10-05 (`1773f843`, issue #231): group evidence regenerated after the optimizer consolidation.
- 2026-10-10 (`2c58ef53`, issue #272): the Omega block's empirical-score fallback became one rule for both metric blocks.
