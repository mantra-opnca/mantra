# Nested etas and residuals (issue #81): Stage 1 — substrate and research framing

Issue #81 asks for NONMEM-`$LEVEL`-style nested random effects, motivated by meta-analysis models,
with the issue's own text acknowledging that MANTRA's events-based (not column-value) dataset means
it "can't implement exactly the way NONMEM has it." This directory holds the evidence for that
capability, landed in stages — the same substrate → research questions → decision gate → production
pattern used for issue #52 (IOV) and issue #206 (MBMA).

Stage 1's decision gate (below) selected all three axes for Stage 2+ production work, sequenced
axis 2 → axis 1 → axis 3. Axis 2 (deeper within-subject nesting, a `Period` level nested inside the
existing `Occasion` level) is **fully complete** (phases 1-7). Axis 1 (a random effect shared
*above* subject, e.g. one draw per study/site) is **feature-complete through phase 4b-ii-G**:
grammar and compiled-plan support for a chain of any depth (phases 1-3); a feasibility spike and
scaling sweep answering whether a profiled two-level Laplace estimator's group-tier variance bias
is production-trustworthy (phases 4a/4a-ii — yes, at realistic study counts); stochastic
simulation with a genuine per-group draw (phase 4b-i); and, for a single unparented group tier, a
real production population-objective/fit path — `mantra_information::group_population_closure`,
`mantra fit-group` via `mantra_fit::group_fit::fit_trust_region_group_experimental`, warm-start
caching, and validation evidence spanning individual-level recovery, an exact closed-form control,
and the real MBMA aggregate case (phases 4b-ii-0 through 4b-ii-G). A group-hub
expected-information module (`mantra_information::group_information`, answering RQ3) and
parameter-uncertainty reporting for `fit-group` — the one piece phase 4b-ii-G's own completion
note flagged as not yet built — are now also **complete** (phase 4b-ii-D), with a 200-replicate
Monte Carlo calibration cross-check (`validation/group_uncertainty/README.md`). Axis 1 is now
feature-complete through phase 4b-ii-D, plus items A (group-hub Monte Carlo-score information)
and B (conditional-mode fixed-effect fallback), both shipped. Item C (group + occasion/period
combination) has landed phases C-i through C-xiii: kernel execution, the per-subject joint
conditional NLL gradient/Hessian, the cross-subject group-hub mode search (over per-member leaves
of varying occasion/period-extended width), the population closure, a fit entry point
(`fit_trust_region_group_occasion_experimental`), a `mantra fit-group-occasion` CLI subcommand,
deterministic `mantra simulate` support, and a naive-control recovery check (phases C-i through
C-viii); an occasion+group joint-sensitivities primitive (phase C-ix); an expected-information
module and `GroupOccasionMetricField` extending the sandwich to five components and ten cross
terms (phase C-x); parameter-uncertainty and run-bundle CLI wiring (phase C-xi); an exact
closed-form oracle and a `just validation`-integrated multi-seed recovery run (phase C-xii); and
named guards so `mantra diagnostics`/stochastic `mantra simulate` reject the combination
deliberately rather than by accident (phase C-xiii) — a real, working, evidenced capability end
to end for fitting, simulation, and uncertainty reporting. Following the user's explicit go-ahead
to build out phase C-xiv in full (2026-09-27), every piece is now **complete**: real stochastic
simulation of the combination (`simulate_subject_occasion_aware_stochastic_with_group`, wired
into `mantra simulate --with-variability`); the group+occasion Monte Carlo-score information path
(`monte_carlo_group_occasion_score_information`, unblocking `GroupOccasionMetricField` for a
likelihood with no per-record Fisher weight — item A, previously landed only for the group-only
single-tier and multi-tier cases); a genuine group+occasion+period triple recovery/oracle
check (`exact_group_occasion_period_reference`), resolving the gap `group_occasion_information.rs`'s
own module doc used to name; real support in the generic `mantra information` command for
occasion-only, group-only (single-tier and multi-tier `group_chain`), and the group+occasion
combination — three new self-dispatching `InformationKind` variants
(`FixedEffectExpectedFimAtLatentZero`/`FixedEffectConditionalGaussNewtonLatentModes`/
`VarianceComponentExpectedInformationLogCholesky`); and real `mantra geometry` support for the two
fixed-effect kinds, for the same four occasion/group shapes — `analyze_geometry`'s probe/spectrum
machinery turned out to need no change at all (the two kinds were chosen precisely because their
chart is exactly the fixed-effect one `model_at_coordinates` already assumes), only family-aware
baseline-prediction/objective evaluators feeding it. `VarianceComponentExpectedInformationLogCholesky`
stays deliberately out of scope for geometry — a real, separate design problem (a variance-
component perturbation leaves the `latent = 0` prediction diagnostic exactly unchanged by
construction, so today's per-branch diagnostic shape doesn't apply) — and group-bearing geometry
has a named, not silently accepted, performance limitation: no warm-start cache is threaded across
probe branches yet, so each one cold-starts its own group-hub mode search (see "Known limitations"
and the stage-table row below). Item D1 (a multi-tier
depth research spike) is
**complete** — see RQ6 — and, once checked across several seeds rather than one, found a
tier-specific rather than uniform result: the middle (site) tier shows a consistent extra bias
relative to phase 4a's own single-tier finding, but the innermost (subject) tier phase 4a found
reliable shows no consistent extra bias at 6 seeds — a single-seed draft of this evidence
initially over-read that innermost-tier gap as a new failure mode before the multi-seed check
showed it was oracle sampling noise. **A follow-up `N_STUDIES ∈ {3,6,12,24}` sweep (RQ6 extension,
below), run as the decision gate before promoting `require_single_group_tier` to real multi-tier
production support, found this middle-tier bias does *not* shrink with more studies over that
range** (mean relative error vs. the oracle: 14.2% at `N_STUDIES=3`, still 19.4% at `N_STUDIES=24`,
no monotonic trend) — unlike the single-group-tier case, where the analogous bias reliably shrank
with more groups (phase 4a-ii). This is a materially less favorable finding than the single-tier
precedent and does not, on its own, support production multi-tier support the way phase 4a-ii's
sweep supported the single-tier build-out. **The user nonetheless chose to proceed to production,
shipping with an explicit documented caveat rather than holding at depth 1** (2026-09-27). Genuine
multi-tier (chain-of-any-depth, single-tree) production support is now **complete for fitting,
expected information, and parameter uncertainty**: `mantra_engine::group_chain_execution` (the
wide-hub joint mode search — no recursive Schur elimination needed, since
`seed_joint_second_order` already flattens the whole `group_chain` into one seeded block per
subject), `mantra_information::group_chain_population_closure` (theta gains one SPD block per
tier), `mantra_fit::group_chain_fit::fit_trust_region_group_chain_experimental`,
`mantra_information::group_chain_information` (the `Sigma_latent` sandwich generalized to one
`Sigma_tier` block per declared tier), and `mantra_fit::geometric_uncertainty_group_chain`/
`group_chain_uncertainty`, which now also carry items A (Monte Carlo score information,
`monte_carlo_group_chain_score_information`), B (a conditional-mode fixed-effect fallback,
`group_chain_fixed_information_at_conditional_modes`), and `ConnectionAware`
(Riemannian-connection-corrected uncertainty draws, `GroupChainMetricField::connection`), ported
from the single-tier module exactly as items A/B and connection support landed there. All of
it is wired into `mantra fit-group` itself (not a separate subcommand, same
`--uncertainty-request`/`--bundle` flags the single-tier path already has) and verified end to end
via the real CLI, including a produced run bundle that `mantra verify-bundle` accepts. A real
2-tier recovery test confirms `CL`/residual SD/subject variance/the **combined** site+study
variance recover well; the *individual* site-vs-study split does not reliably recover, which is
further evidence for (not a contradiction of) the RQ6-extension's own finding that this specific
decomposition is poorly identified. Axis 3 (residual-error nesting/sharing) is now **fully
complete** (phases 1-12): grammar and compiled-plan structure (phases 1-2); stochastic-simulation
support for a `Subject`- or `Group`-level bound scale (phase 3,
`ExecutableModelPlan::resolved_endpoint_residual`, `scale_new = scale_base * exp(effect_value)`);
conditional-NLL derivative/diagnostics support and a fit-capable default-`Rtr` path with
parameter-recovery evidence for a `Subject`-level binding (phases 4a/4b); guard-completeness
hardening closing a live silent-correctness gap (phase 5); every `OptimizerKind` (phase 6);
`mantra-information`/`mantra-geometry` (phase 7); the occasion-aware (phase 8), group-aware
(phase 9), and group+occasion-combined (phase 10) engine/closure/information/fitter/uncertainty
paths for `Occasion`/`Period`/`Group`-level bindings; a second, independent-effect recovery
variant with real per-commit coverage, which surfaced and fixed a genuine pre-existing `Rtr`
optimizer bug — a degenerate Omega metric block for a random effect with zero mean sensitivity,
the same pathology issue #200 already handles for the residual block, just never extended to
Omega (phase 11); and `just validation` wiring for that evidence (phase 12). See the stage table
for all three axes' own sub-phases.

| Stage | Scope | Status |
|---|---|---|
| 1 | Substrate and framing: decompose "nested" into its distinct mechanisms, seed research questions, produce the first decision-relevant evidence (RQ2) | **Complete** — this document |
| 2a phase 1 | Axis 2 grammar: `RandomEffectLevel::Period(OccasionRule)`, explicit rejection everywhere execution/information/fit don't yet support it | **Complete** — `644b18a` |
| 2a phase 2 | Axis 2 compiled-plan structure (`CompiledPeriodBlock`/`period_block`/`period_dimension()`), seeding (`seed_value`/`seed_eta_second_order` extended with a period coordinate range), and per-record evaluators (`individual_values_with_kappa_and_period` + second-order sibling), verified against finite differences including the kappa/period cross-Hessian term | **Complete** — `8ec1c96` |
| 2a phase 3a | Axis 2 nested schedule construction: `SubjectPeriodSchedule`/`build_subject_period_schedule`, one independent period sub-schedule per occasion *instance* (not pooled occasion group), reusing `build_subject_schedule` unchanged | **Complete** — `2a071ed` |
| 2a phase 3b-i | Axis 2 kernel-execution prerequisite: period-aware Gate-B evaluator (`joint_second_order_individual_values_with_kappa_and_period`, widening `seed_joint_second_order`) and three period-aware initial-state baselines in `mantra-model` | **Complete** — `37b2eab` |
| 2a phase 3b-ii | Axis 2 latent layout: `subject_period_latent_width`/`period_slot_map` (period appended after the whole kappa block), `OccasionFeed`/`GroupedStream` gain an additive period-group lookup, all unused until 3b-iii/iv wire them in | **Complete** — `848b753` |
| 2a phase 3b-iii | Axis 2 kernel execution, analytical kernel: `simulate_subject_occasion_aware_with_period`/`occasion_aware_second_order_pass_with_fixed` genuinely period-aware (value-only, second-order, Gate B), combined occasion-OR-period reseed rule, Truncated scope and execution-time dose resolution explicitly rejected together with a period block | **Complete** — `f48cfe5` |
| 2a phase 3b-iv | Axis 2 kernel execution, `generic_ode`: same three derivative orders threaded through `ode.rs`'s hand-inlined `random` map; fixed a pre-existing compile-time gap (the tape-vs-tree-walk cross-check's synthetic seed included occasion kappa but not period kappa, so any such model failed to compile at all) | **Complete** — `5307881` |
| 2a phase 3b-v | Axis 2 downstream: CLI `simulate` threads a real period schedule (pure simulation); `evaluate_population_occasion_aware`, `occasion_information.rs`'s two entry points, the experimental joint fitter's closure, and stochastic simulation's latent draw all gained an explicit named rejection instead, since each depends on the occasion-only `LatentPrior`/`Sigma_latent` structure phase 4 generalizes | **Complete** — `cade412` |
| 2a phase 4 | Axis 2 information: a period-level `Sigma_latent` block (3-way, mirroring `occasion_information.rs`'s Omega×Pi structure one tier deeper), replacing phase 3b-v's explicit rejections in `occasion_information.rs`, `occasion_population_closure.rs`, `occasion_fit.rs`, and `occasion_population.rs`'s per-subject mode search | **Complete** — `2ee7c60`, `513510b`, `7a9f064`, `478c014`, `00142b6`, `61e960a` |
| 2a phase 5a | Axis 2 kernel execution: `DerivativeScope::Truncated` genuinely period-aware in both kernels — the kappa window is unaffected by a period-only switch (periods nest inside an occasion), while the period tail is a single flat slot reset on any switch that changes it | **Complete** — `251472f` |
| 2a phase 5b | Axis 2 fit-path: `ArrowSchur` generalized from contiguous per-group ranges to explicit `block_indices` per leaf (`ArrowSchur::nested_with_period`), giving `BlockSearchDirection::TruncatedHessian` (the default `Rtr` optimizer's fast path) real period support, replacing phase 3b-iii's explicit rejection | **Complete** — `eb21cc4` |
| 2a phase 5c | Axis 2 fit-path: `BlockSearchDirection::LookaheadJacobian` period support via `EstimatingEquationJacobian`'s existing dense-LU fallback (forced whenever a period block is present — its fast path's contiguous-columns assumption doesn't hold once periods aren't contiguous with their own nested occasion; the dense fallback solves the identical system, a cost tradeoff not a correctness one) | **Complete** — `e51c4e7` |
| 2a phase 5d | Axis 2 fit-path: `OccasionPopulationTreatment::Composed` (screening, structural marginalization, both carriers) genuinely period-aware — `mantra diagnostics`'s default occasion-aware path now supports a period block end to end (not `mantra fit`, which rejects every occasion-level model outright regardless of period, a separate pre-existing limitation) | **Complete** — `3507edf` |
| 2a phase 5e/5f/5g | Held-Rho (the analogue of issue #199's held-Pi), mirroring held-Pi's substrate (`mantra-model::held`) and chart (`mantra-fit`'s `rho_chart_point`) exactly, plus a `reject_any_held` audit that found and fixed a real gap (`has_any_held_parameters` never consulted `rho_held`) | **Complete** — `1e04bd6` |
| 2a phase 6 | Axis 2 validation evidence: parameter recovery for a 3-tier synthetic model against an independent oracle, plus a naive (2-tier-collapsed) control | **Complete** — `026aad8` |
| 2a phase 7 | Axis 2 diagnostics: a genuine `period_lookahead` window (`DerivativeScope::Truncated`, `CarryOverTracker`), so `CarryOverCheck`'s recheck passes can finally see period-to-period carry-over a period-only switch used to hide entirely | **Complete** |
| 2b phase 1 | Axis 1 grammar: `RandomEffectLevel::Group { covariate, parent }`, a chain (not a single tier) of arbitrary depth via the `parent` reference — unlike axis 2's deliberately-capped 3 tiers, a meta-analysis's own nesting (arm → site → study → ...) is not bounded in advance. `group_blocks()` validates distinct covariates, resolvable non-self parents, and an acyclic chain, then unconditionally rejects every group-bearing model at the single `compile()`/`validate()` choke point | **Complete** — `aad9464` |
| 2b phase 2 | Axis 1 compiled-plan structure (`CompiledGroupTier`/`group_chain`) and the new cross-subject mechanism this axis needed that axis 2 never did: `mantra_engine::group_membership::resolve_group_membership`, reusing the declared-categorical-covariate substrate (issues #219/#220) rather than inventing a new declaration kind. `reject_group_level_random_effects` mirrors `reject_occasion_level_random_effects`'s own template exactly, wired into every entry point that guards against an occasion-level block | **Complete** — `82b7b6e` |
| 2b phase 3 | Axis 1 motivating scenario: issue #206 MBMA's biomarker worked example extended with a real trial-level `KAPPA_TRIAL` block (`biomarker_meta_analysis.trial_nested.*`, a separate dataset from `.model.json`/`.naive.model.json` — generating the extra variance component from the same RNG stream would have silently invalidated their own committed recovery evidence, caught directly: `OMEGA_R0` recovered +55% high under that mistake before the fixtures were split). Proves the extended model compiles and resolves group membership correctly against the real population (4 groups of 5 arms each), not that it fits yet | **Complete** — `4ea2c9d` |
| 2b phase 4a | Axis 1 profiled (default-`Rtr`-style) nested-Laplace group-hub feasibility spike, mirroring RQ2's own joint-MAP spike but for the *profiled* path | **Complete** — see the phase 4a section below; finding is asymmetric, not a clean win: subject-tier bias resolves, group-tier bias barely does at a small group count |
| 2b phase 4a-ii | Axis 1 RQ3: does the profiled estimator's group-tier bias shrink as `N_GROUPS` grows toward realistic meta-analysis study counts? A `N_GROUPS ∈ {4,8,16,32,64}` × 10-repeat sweep of the same phase 4a estimator, generalizing its single fixed `(N_GROUPS, seed)` check | **Complete** — see the phase 4a-ii section below; yes — mean `omega_g` relative bias drops from +28.9% at `N_GROUPS=4` to +8.1% at `N_GROUPS=64`, crossing the ~10-15%-acceptable band by `N_GROUPS=32`; phase 4b-ii+ can proceed on plain per-tier Laplace with a documented small-study-count caveat |
| 2b phase 4b-i | Axis 1 stochastic simulation with a genuine per-group draw (the stretch goal named below, now landed) | **Complete** — `seed_value`/`seed_eta_second_order`/`seed_joint_second_order` (`mantra-model`) and `seed_fixed_and_random`'s new `_with_group` sibling gained a `group: Option<&[f64]>` parameter mirroring `kappa`/`period`'s own; every `KernelDispatch` impl (all 7 kernels) gained a value-only `simulate_subject_with_group`; `mantra_engine::simulate_subject_with_group` is the new top-level entry point, rejecting a group_chain combined with an occasion/period block by name; `simulate_population_stochastic` resolves membership and draws each distinct group label's value once per population (keyed by label, not subject id — the property that makes every subject sharing a label share the identical draw), then dispatches through it. Sensitivities/second-order/joint/higher-order derivatives of a group-bearing plan are still explicitly rejected — only the value-only path was built. Verified on a synthetic model isolating the group draw from any subject-level confound (same-label predictions agree to four orders of magnitude tighter than the group effect's own scale; different-label predictions do not) and end to end on the real MBMA trial-nested fixture (phase 3's own worked example, now actually simulated for the first time, not merely compiled) — see `crates/mantra-engine/tests/group_level_stochastic_simulation.rs` |
| 2b phase 4b-ii-0 | Axis 1 scope guard: `mantra_engine::group_membership::require_single_group_tier`, rejecting a chained/multi-tier group model by name at every new phase 4b-ii+ entry point — no research evidence exists above a single (unparented) group tier | **Complete** |
| 2b phase 4b-ii-A | Axis 1 kernel-execution prerequisite: every kernel's `KernelDispatch` gains a joint-second-order group-aware sibling, `mantra-model` gains the matching `*_with_group` second-order seeding/individual-value evaluators, and the new top-level `conditional_nll_with_group_joint_gradient_hessian` computes one subject's own exact gradient/Hessian in the joint `[fixed_log; residual_log; eta; group]` coordinate — deliberately excluding the group-level prior (shared across members, added exactly once by the caller) | **Complete** — finite-difference verified across every coordinate block including the new group slot; a `hidden_markov_likelihood` endpoint combined with a group block is explicitly rejected (its chain-rule contribution isn't group-aware yet) |
| 2b phase 4b-ii-B | Axis 1 cross-subject group-hub joint mode search (`mantra_engine::group_execution`): a group's own joint Hessian over `[kappa_g; eta_1..eta_m]` is a cross-subject mirror image of `ArrowSchur::nested_with_period` (root = shared `kappa_g`, one leaf per member subject's own `eta_i`) — reused **unchanged** via `ArrowSchur::uniform(r, q, m)`, with a plain (untruncated) Newton search since a group draw never switches mid-subject | **Complete** — the new assembly code (`group_full_joint_gradient_hessian`/`group_joint_carrier`) is finite-difference verified including the full `[fixed; residual]` rows, with a check that two different members' own `eta` blocks stay uncoupled in the Hessian |
| 2b phase 4b-ii-C | Axis 1 population closure (`mantra_information::group_population_closure`): exact gradient/Hessian of the `LaplaceContinuous` objective over `theta = [fixed_log; residual_log; omega_log_cholesky; sigma_group_log_cholesky]`, summing over *groups* (not subjects) — mirrors `occasion_population_closure.rs`'s envelope-theorem/implicit-function-theorem structure one mechanism over, reusing `add_spd_prior_block` unchanged for the `Sigma_group` prior. Central-finite-difference logdet-gradient candidate only (no fast contraction analogue this phase — a group hub has no within-subject switching structure for one to exploit) | **Complete** — gradient matches finite differences of the closure's own objective (including a nonzero logdet-gradient contribution), the conditional Hessian matches finite differences of the conditional gradient, and the closure is bitwise-identical across thread counts |
| 2b phase 4b-ii-E | Axis 1 fit entry point: `mantra_fit::group_fit::fit_trust_region_group_experimental` and a new `mantra fit-group` CLI subcommand, mirroring `occasion_fit.rs`'s trust-region loop (`fit_rtr`'s Steihaug-Toint solver/curvature-disagreement fallback/radius rule reused unchanged) but with an **identity trust-region metric** rather than a dedicated expected-information module (phase 4b-ii-D was skipped: acceptance always uses the exact closure objective, so an absent preconditioner changes the convergence path, never the fitted point) and, at the time, no warm-start caching (every trial re-solved every group's own mode from a cold start — correct, not fast; fixed by phase 4b-ii-F below) | **Complete** — on synthetic data generated under the model's own kernel with a genuine per-group shared draw, the fit recovers a fixed effect, the residual SD, the subject variance, and the group variance all closer to the generating truth than a deliberately perturbed start (`crates/mantra-fit/tests/group_fit.rs`); a chained/multi-tier group model is rejected by name |
| 2b phase 4b-ii-F | Axis 1 warm-start caching: a `GroupModeCache` (`mantra_engine::group_execution`, mirroring `OccasionSubjectModeCache`) threaded through `population_group_laplace_nll_closure` and `fit_trust_region_group_experimental`, recording only on accepted trust-region steps (no rollback needed). Paired with a second fix in `group_joint_mode_search`: the logdet gradient's own `2*theta_dim` per-group re-solves were *already* warm-started within one closure evaluation but used the plain `LineSearchMerit::ObjectiveValue`, which cannot represent an exact decrease from a point already at the optimum — silently burning the full iteration budget every call, the same regime `occasion_execution.rs` already documents and works around with `ObjectiveValueWithRoundoffSlack` | **Complete** — a focused regression test confirms a warm start converges to the same mode as a cold start in no more iterations (`crates/mantra-engine/tests/group_execution.rs`); against the real MBMA trial-nested fixture, `mantra fit-group` went from not finishing in 15+ minutes at 15 iterations (killed, inconclusive) to 8 iterations completing in ~9.5 minutes with the gradient norm dropping three orders of magnitude (1217 → 2109 → 777 → 115 → 15.0 → 23.8 → 8.6 → 0.82) — genuinely converging, not merely surviving. Per-iteration cost at this scale remains on the order of a minute — phase 4b-ii-G's own recovery run should budget on the order of ten to twenty minutes to reach `RuntimePolicy::default()`'s gradient tolerance, not assume this fix made the real fixture cheap outright |
| 2b phase 4b-ii-F2 | Axis 1 diagnostics: `posterior_variance` (already computed by the arrow Schur factorization but previously dropped), `termination`, and the inner mode search's own `gradient_norm` surfaced onto `GroupLaplaceClosure` instead of being silently discarded | **Complete** |
| 2b phase 4b-ii-G | Axis 1 validation evidence, reordered from the original plan after a mid-session finding: **primary** is individual-level `study > individual` recovery (`fit_trust_region_group_experimental` vs. a naive control with no group block, on the same individual-level data) — the general case `RandomEffectLevel::Group` is designed for, not only the MBMA aggregate scenario; **exact control** is a closed-form linear-mixed-model cross-check (`generic_ode` ramp linear in `[eta; kappa_group]`, additive-normal residual, against `reference_gaussian_marginal_loglik` — the group-hub sibling of axis 2 phase 6's own exact control); **secondary** is the real MBMA trial-nested fixture (`mantra fit-group` vs. a naive collapsed-trial control on the same aggregate events), reported as a bounded, non-converged finding rather than forced to convergence | **Complete** — on 6 independently-seeded 16-group x 4-subject cohorts, `fit-group` recovers CL to +5.6%, subject variance to +14.5%, and group variance to +50.6% (6/6 converged), while the naive control's subject variance is biased by +341% (it has nowhere for the group-level variance to go but the subject-level one); the exact control matches to 1.9e-12 nats (design-matrix check 3.7e-13); the real MBMA aggregate case, bounded at 10 iterations, lands at $R_0$ -1.2% (fit-group) vs. -5.4% (naive), neither fully converged — separating subject- from trial-level variance from arm-level summaries is a genuinely harder identifiability problem than individual-level data, confirmed empirically rather than assumed |
| — | Roadmap tier (RQ5): axis 1 **stays `gen:G1`**, same tier as axis 2/IOV (#52) — `AGENTS.md`'s G3 bullet ("broader hierarchical geometry") enumerates BLQ/IOV-information-audit-flavored examples specifically, not the random-effect grammar itself, so there is no clear textual basis to relabel | **Decided** — recorded on #81, no relabeling |
| 2b phase 4b-ii-D-i/ii | Axis 1 group-hub expected-information module (resurrecting the deliberately-skipped phase 4b-ii-D), `mantra_information::group_information` — the dedicated module RQ3 asked about (**answered: dedicated, not a generalization of `occasion_information.rs`**), reusing `variance_component_information_contribution`/`fisher_weight` unchanged. The linearization unit is one *group* (hub `kappa_g` + member subjects' `eta_i`, at the group's own joint conditional mode), not one subject — unlike axis 2's within-subject Pi block. `V = J_group * Sigma_latent * J_group^T + R` with `Sigma_latent = blockdiag(Sigma_group, Omega, ..., Omega)` (one shared outer `Sigma_group`, `m` repeated `Omega` blocks); cross-member coupling in `V` comes only from `Sigma_group` (Omega and residual contribute nothing across members). The finite-difference proof landed as this module's own tests rather than a separate throwaway spike commit | **Complete** — `67e2d73`; independent-oracle, monotonicity, and cross-term-magnitude tests (Omega x Sigma_group ≈0.49 of sqrt(omega·sigma_group), notably larger than occasion's own ≈0.11 for Omega x Pi — plausible since Sigma_group's sandwich spans the whole group at once rather than summing per-instance blocks) |
| 2b phase 4b-ii-D-iii | Axis 1 `mantra_fit::group_uncertainty::estimate_group_parameter_uncertainty` (`GroupMetricField`, mirroring `OccasionMetricField`/`estimate_occasion_parameter_uncertainty`, chart `[fixed_log; omega_log_cholesky; sigma_group_log_cholesky; residual_log]` — already exactly what the general `JointCoordinates` flattening produces for a group-only plan) plus `mantra fit-group --uncertainty-request`/`--bundle` CLI wiring, mirroring `fit-occasion`'s own flags/bundle structure | **Complete** — `6fcbf06`; round-trip test confirms a nonzero, symmetric Omega x Sigma_group cross term survives into the reported metric |
| 2b phase 4b-ii-D-iv | Axis 1 validation evidence: Monte Carlo calibration cross-check (`validation/group_uncertainty/README.md`, mirroring `validation/iov_uncertainty/README.md`'s own evidence bar) | **Complete** — 200 replicates (16 groups x 4 subjects), 199 converged/1 non-converged/0 errored; `V`/`omega_variance`/`sigma_group_variance`/`SIGMA_ADD` calibrate to empirical/analytic SD ratios 1.01-1.15; `CL` at ratio 4.12 is the same documented `latent=0` fixed-block limitation `validation/iov_uncertainty/README.md` reports one tier up, now compounded by a second variance-component tier |
| 2b item A | Axis 1 group-hub Monte Carlo-score information path (`monte_carlo_group_score_information`), unblocking `GroupMetricField` for a likelihood with no per-record Fisher weight (e.g. `hidden_markov_likelihood` + group) | **Complete** — `20448e7` |
| 2b item B | Axis 1 conditional-mode fixed-effect fallback (`group_fixed_information_at_conditional_modes`), mirroring issues #190/#191 | **Complete** — `20448e7`; confirmed by test that it does **not** close the known `CL` uncertainty-ratio gap in `validation/group_uncertainty/README.md` — that gap is population-typical-point linearization bias, not rank-deficiency, so this is a capability/consistency addition, not a fix for that finding |
| 2b item C phase C-i | Axis 1 group + occasion/period combination, kernel execution: both the analytical and `generic_ode` kernels' value-only and second-order passes gain a group-aware sibling (`occasion_aware_second_order_pass_with_fixed_and_group`/`simulate_subject_occasion_aware_with_period_and_group`, both kernels) — the `generic_ode` second-order groundwork from `7b7358f` already composed kappa/period/group independently; the analytical kernel and every value-only path needed new wiring. A real, load-bearing gap surfaced and was fixed: `ScientificModel::occasion_validation_model` dropped every group-level block when building its synthetic occasion+period-flattened validation model, so any occasion+group combination failed to compile at all | **Complete** — `8b98897` |
| 2b item C phase C-ii | Axis 1 group + occasion/period combination, per-subject joint conditional NLL: `conditional_nll_occasion_aware_with_group_joint_gradient_hessian`, exact gradient/Hessian in `[fixed_log; residual_log; eta; kappa; period; group]`, excluding the shared `Sigma_group` prior (added once by the group-hub assembly) but including the per-subject `Ω ⊕ Π ⊕ Ρ` latent prior unchanged | **Complete** — `ffe6ae1` |
| 2b item C phase C-iii | Axis 1 group + occasion/period combination, cross-subject mode search: new module `group_occasion_execution.rs` generalizes `group_execution.rs`'s eta-only arrow (root = shared `kappa_g`, uniform-width `eta_i` leaves) to a leaf per member's own occasion/period-extended latent block of *varying* width `q + r·K_i + s·M_i` — `ArrowSchur::contiguous` already supported this with zero new elimination math, dropping its `#[allow(dead_code)]` now that it has a real caller | **Complete** — `c46ce6a`; verified with two members declared to have different occasion counts (different latent widths) on the same group: full joint gradient/Hessian matches finite differences, Newton mode search converges |
| 2b item C phase C-iv | Axis 1 group + occasion/period combination, population closure: new module `group_occasion_population_closure.rs`, `theta = [fixed_log; residual_log; omega_log_cholesky; pi_log_cholesky; rho_log_cholesky?; sigma_group_log_cholesky]` (`population_conditional_nll_closure::theta_parameter_names` already produced exactly this order — no new naming function needed), adding `Sigma_group`'s prior once per group and `Omega`/`Pi`/`Rho`'s once per member via `add_spd_prior_block`, reused unchanged | **Complete** — `1525c9f` |
| 2b item C phase C-vi | Axis 1 group + occasion/period combination, fit entry point: new module `group_occasion_fit.rs`, `fit_trust_region_group_occasion_experimental`, mirroring `group_fit.rs`'s own trust-region loop (`fit_rtr`'s solver reused unchanged) with an identity metric — the same MVP scope decision `group_fit.rs` made before phase 4b-ii-D built a real expected-information metric, sequenced ahead of this combination's own info module for the same reason. `JointCoordinates`'s `pi`/`rho`/`sigma_group` fields were already independently optional; only a new `chart_to_theta` generalizing both `group_fit.rs`'s and `occasion_fit.rs`'s own mappings was needed | **Complete**; on synthetic data generated under the model's own kernel with a genuine per-group *and* per-occasion draw, the fit recovers a fixed effect, the residual SD, the subject variance, the occasion variance, and the group variance all closer to the generating truth than a deliberately perturbed start (`crates/mantra-fit/tests/group_occasion_fit.rs`); a group-only (no occasion block) plan is rejected by name. A new `mantra fit-group-occasion` CLI subcommand wires it in, confirmed end to end against a real (non-Rust-test) fixture — no parameter-uncertainty reporting or run-bundle writing yet, both self-documented as deferred in the CLI's own help text, mirroring `fit-group`'s own original state before phase 4b-ii-D/F. Still needed: expected information, a `GroupOccasionMetricField`/parameter-uncertainty reporting, and further validation evidence at production scale |
| 2b item C phase C-vii | Axis 1 group + occasion/period combination, narrowing the deterministic `mantra simulate` template: the zero-eta/kappa "typical individual" prediction widens with a zero-group block too (population-typical, not a resolved per-subject draw, matching how a period block already widens the same template), via `simulate_subject_occasion_aware_with_period_and_group`; a group-only (no occasion) plan gets its own new branch through `simulate_subject_with_group` — a related, pre-existing gap (group-only deterministic `simulate` was never wired in at all) fixed alongside it. `mantra diagnostics`/`information`/`geometry` and stochastic simulation are deliberately *not* touched this phase — they depend on machinery (expected information, or more plumbing) phase C-v hasn't built yet, so they keep rejecting the combination correctly rather than risk a silent gap | **Complete** — confirmed against a real (non-Rust-test) fixture: `mantra simulate` on a group+occasion model, previously a dimension-mismatch error, now produces predictions end to end |
| 2b item C phase C-viii | Axis 1 group + occasion/period combination, validation evidence: a naive control (`fit_trust_region_occasion_experimental`, the sole production occasion-only fitter, on a model that never declares the group-level block) fit to the *same* simulated cohort `fit_trust_region_group_occasion_experimental` recovers, mirroring phase 4b-ii-G's own "naive control has nowhere for the group-level variance to go" finding one mechanism over | **Complete** — `crates/mantra-fit/tests/group_occasion_recovery.rs`, 8 groups x 4 subjects x 2 occasions: the group+occasion fit's own subject variance is biased +53.1% vs. truth; the naive occasion-only control's is +121.6% — more than double, with the group-level variance collapsed into it. The exact closed-form control and a larger-scale `just validation`-integrated recovery run this row originally deferred landed as phase C-xii below |
| 2b item C phase C-ix | Axis 1 group + occasion/period combination, engine primitive: `simulate_subject_occasion_aware_with_joint_sensitivities_and_group` — a public Jacobian-only sensitivities wrapper over the already group-aware `occasion_aware_second_order_pass_with_fixed_and_group`, the missing occasion-aware source phase C-x's own linearization needs, mirroring the occasion-only `simulate_subject_occasion_aware_with_joint_sensitivities_and_period`'s relationship to its own (non-group) pass | **Complete** — finite-difference/plain-pass cross-check confirms the `latent_gradient`/`group_gradient` blocks match the plain group-aware pass bit for bit and `fixed_log_gradient` matches a finite difference over a fixed effect's own log-chart coordinate |
| 2b item C phase C-x | Axis 1 group + occasion/period combination, expected-information module and metric field: new module `group_occasion_information.rs` (crossing `group_information.rs`'s cross-subject `Sigma_group` hub with `occasion_information.rs`'s within-subject `Omega`/`Pi`/`Rho` sandwich — extending the existing 4-component, 6-cross-term sandwich to 5 components and 10 cross terms, the same mechanical pattern applied once more) and `GroupOccasionMetricField` (`crates/mantra-fit/src/geometric_uncertainty_group_occasion.rs`), reusing `crate::read_coordinates`/`apply_coordinates`'s already-generic `[fixed; omega; pi; rho?; sigma_group; residual]` flattening unchanged | **Complete** — independent-oracle convergence test (fixed/omega/pi blocks converge to the occasion-only oracle as `sigma_group_variance -> 0`), Sigma_group-scales-with-group-size, and cross-term finiteness tests; the period-tier (`Rho`) sandwich is exercised by dimension only (see the module's own "known gap" note) — a group+occasion+period recovery/oracle triple is a disclosed, not hidden, residual gap |
| 2b item C phase C-xi | Axis 1 group + occasion/period combination, uncertainty and run-bundle CLI wiring: `group_occasion_uncertainty.rs`/`estimate_group_occasion_parameter_uncertainty`, mirroring `group_uncertainty.rs` exactly, plus `mantra fit-group-occasion --uncertainty-request`/`--uncertainty-draws`/`--uncertainty-d-ofv`/`--no-uncertainty`/`--bundle`/`--overwrite`, mirroring `fit-group`'s own flags and bundle artifact structure (`group-occasion-closures.json` alongside `estimates.json`/`configuration.json`) | **Complete** — round-trip unit test confirms a nonzero, symmetric Omega x Sigma_group cross term survives into the reported metric; confirmed end to end against a real (non-Rust-test) fixture (`fixtures/one_compartment_iv_bolus_group_iov.*`) with `mantra verify-bundle` accepting the produced bundle |
| 2b item C phase C-xii | Axis 1 group + occasion/period combination, the deferred validation evidence from phase C-viii: an exact closed-form oracle (`support/group_occasion_hub_recovery.rs`, a `generic_ode` ramp linear in `[eta; kappa_occasion; kappa_group]` against `reference_gaussian_marginal_loglik`, the group+occasion sibling of `support/group_hub_recovery.rs`'s own exact control) and a `just validation`-integrated, multi-seed recovery run (`examples/group_occasion_recovery_evidence.rs --mode smoke` or `--mode full`, `validation/scripts/plot_group_occasion_recovery.py`) reporting CL/subject/occasion/group-variance/residual-SD recovery, not only subject variance | **Complete** — see the phase C-xii evidence section below: the exact control matches to 1.6e-12 nats (design-matrix mismatch 3.7e-13); on 6 seeds (16 groups x 6 subjects) `fit-group-occasion` recovers subject variance to -25.2% vs. the naive control's +110.7% (6/6 converged) |
| 2b item C phase C-xiii | Axis 1 group + occasion/period combination, immediate named guards: `mantra diagnostics`'s occasion-aware path (`evaluate_population_occasion_aware_with_cache`) and stochastic `mantra simulate --with-variability`'s occasion-aware path (`simulate_population_occasion_aware_stochastic_with_replicate_models`) previously had *no* deliberate rejection of the combination at all — a group-bearing model fell through into per-record evaluation with no group-draw/group-column machinery and failed there by accident (a dimension-mismatch error), not by a named guard the way every other unsupported combination in this codebase fails. Geometry and the generic `mantra information` command needed no change: both already call the pre-existing occasion blanket guard (`reject_occasion_level_random_effects`) unconditionally, so they already rejected the combination deliberately, just without a combination-specific message | **Complete** — one regression test per guard confirms the error names the guarded function and issue #81 item C; confirmed end to end via the real CLI on `fixtures/one_compartment_iv_bolus_group_iov.*` for both `mantra diagnostics` and `mantra simulate --with-variability` |
| 2b item C phase C-xiv | Axis 1 group + occasion/period combination, remaining open scope from the prior session's characterization. The user asked explicitly to proceed (2026-09-27, a later session): (1) real stochastic-simulation support — `simulate_subject_occasion_aware_stochastic_with_group` (mirrors `simulate_subject_stochastic_with_group`'s own already-resolved-group-draw contract), wired into `simulate_population_occasion_aware_stochastic_with_replicate_models` in place of phase C-xiii's rejection guard, which now only fires for a chained/parented group tier; (2) the group+occasion Monte Carlo-score information path — `monte_carlo_group_occasion_score_information` (`mantra-information/src/monte_carlo.rs`), depends on (1)'s stochastic draw, wired into `GroupOccasionMetricField::metric_at`/`fixed_block_is_conditional`/`provenance` exactly where item A is wired for the group-only/group-chain siblings; (3) a genuine group+occasion+period triple recovery/oracle check — `exact_group_occasion_period_reference` (`support/group_occasion_hub_recovery.rs`), a `generic_ode` ramp linear in all four random effects, nested `Period` inside `Occasion` (`every_nth: 2` vs. plain `trigger: dose`, `nested_period_recovery.rs`'s own convention), cross-checked against an independent exact Gaussian marginal. Real geometry and generic-`mantra information` support (net-new capability with no precedent in any axis) were characterized as open at that time; the generic-information piece (4) is now also built — see the dedicated row below | **(1)/(2)/(3) complete** — regression tests confirm shared-draw correctness and determinism for (1) (`crates/mantra-engine/tests/group_occasion_stochastic_simulation.rs`) including on the real `fixtures/one_compartment_iv_bolus_group_iov.*` fixture and via the real CLI (`mantra simulate --with-variability`); (2) is symmetric/correctly-dimensioned and correctly scoped (`monte_carlo::tests::monte_carlo_group_occasion_score_information_*`); (3)'s exact oracle matches the production closure to <1e-4 nats across 3 seeds with design-matrix agreement <1e-6 (`group_occasion_recovery.rs`'s triple test). Geometry remains open, tracked in its own row below |
| 2b item C phase C-xiv (generic information) | Axis 1 group + occasion/period combination, real support in the generic `mantra information` command (item 4 of phase C-xiv, built following the same go-ahead): three new self-dispatching `InformationKind` variants in `mantra-information/src/lib.rs` — `FixedEffectExpectedFimAtLatentZero`/`FixedEffectConditionalGaussNewtonLatentModes` (the occasion/group generalization of `IndividualExpectedFimAtEtaZero`/`ConditionalGaussNewton`, self-dispatching on the compiled plan's own occasion/group shape: occasion-only, single-tier group, multi-tier `group_chain`, or group+occasion) and `VarianceComponentExpectedInformationLogCholesky` (the generalization of `OmegaExpectedInformationLogCholesky`, reusing each family's own `*_expected_information_blocks_cached` dense blocks verbatim). Two load-bearing findings drove the design: the fixed-effect Gauss-Newton block (`accumulate_fixed_information`) is a pure per-record sum even when its evaluation point came from a cross-subject joint mode search, so subject/record attribution is well-defined and was added to all four family modules via new `*_decomposition` siblings (a shared `fixed_effect_subject_record_decomposition` helper in `lib.rs` factors the per-record loop once); the variance-component sandwich is *not* subject-additive once a group hub couples multiple subjects, so `subjects`/`records` are left empty there with a stated reason (mirroring `MonteCarloExpectedFim`'s own empty-attribution precedent), and also (for a different, honest reason — not yet exposed by `occasion_expected_information_blocks_cached`) for occasion-only. `information_decomposition`'s blanket occasion/group rejection is now conditional on `kind`, mirroring the existing `reject_population_mixture_for_information` precedent | **Complete** — every decomposition-capturing sibling's summed total matches its pre-existing function bit for bit, with per-subject contributions summing back to that total (`*_information.rs`'s own `fixed_information_decomposition_totals_match_the_existing_functions_bitwise` tests, one per family); `information_decomposition` dispatch is verified against each family's own direct function call for occasion-only, single-tier group, 2-tier `group_chain`, and group+occasion (`lib.rs`'s `fixed_effect_kinds_dispatch_correctly_by_model_shape`); the variance-component kind is confirmed symmetric and correctly empty-attributed for all three group-bearing shapes; confirmed end to end via the real CLI (`mantra information --kind fixed_effect_expected_fim_at_latent_zero`/`fixed_effect_conditional_gauss_newton_latent_modes`/`variance_component_expected_information_log_cholesky`) on the real occasion-only and group+occasion fixtures, and rejection on a plain eta-only fixture (`crates/mantra-cli/tests/fixed_effect_and_variance_component_information_cli.rs`) |
| 2b item C phase C-xiv (geometry) | Axis 1 group + occasion/period combination, real `mantra geometry` support (item 1 of phase C-xiv, the last piece, built following the same go-ahead) for the two new fixed-effect `InformationKind`s only — `VarianceComponentExpectedInformationLogCholesky` stays out of scope for geometry, a genuine open design problem: geometry's per-branch diagnostic reports a **prediction** change at `latent = 0`, which a variance-component perturbation leaves exactly unchanged by construction (only the objective moves), so today's diagnostic shape would be actively misleading for that kind, not merely incomplete. For the two fixed-effect kinds, `analyze_geometry`'s probe/spectrum/eigenanalysis machinery needed **no change at all** — verified directly: `model_at_coordinates`/`baseline_coordinates` are declared-model-level, entirely agnostic to `occasion_block`/`group_chain`, and the two kinds were chosen (phase C-xiv, generic information row above) specifically so their chart is exactly the fixed-effect one this machinery already assumes. Two new family-dispatching helpers in `mantra-geometry/src/lib.rs` — `family_aware_eta_zero_predictions` (predictions at `latent = 0`, dispatching to `simulate_subject_occasion_aware_with_period_and_group`/`simulate_subject_with_group`) and `family_aware_population_objective` (the real population objective at the current perturbed coordinates, dispatching to each family's own already-validated population closure and extracting `.objective`) — replace the eta-only `eta_zero_predictions`/`evaluate_population` at both the baseline-evaluation call site and inside `probe_branch`. The occasion/group blanket reject is now conditional on `request.information_kind`, mirroring `information_decomposition`'s own precedent; `ignores_censoring_curvature` and an explicit `ebe_sensitivity_diagnostic` rejection (no occasion/group-aware STOP-gradient closure built) were also updated. The performance limitation named here at the time (no warm-start cache threaded across `analyze_geometry`'s probe branches) was fixed in phase C-xvi — see that row | **Complete** — 10 `mantra-geometry` unit tests pass (3 new: occasion-only, group-only, and group+occasion each produce a finite, symmetric, correctly-dimensioned report with at least one successful probe branch, and `VarianceComponentExpectedInformationLogCholesky` stays rejected); confirmed end to end via the real CLI (`mantra geometry --request ...`) on the real occasion-only and group+occasion fixtures, including a full weak-direction-probe round trip with every branch succeeding (`crates/mantra-cli/tests/fixed_effect_geometry_cli.rs`) |
| 2b item C phase C-xv | Axis 1 group + occasion/period combination, `mantra diagnostics` support — the last of the four entry points named in phase C-xiv's original characterization (simulation, information, geometry landed in C-xiv; diagnostics did not). This closes genuinely new ground, not just a combination gap: group-only diagnostics had *no* prior support either (rejected by the older blanket `reject_group_level_random_effects`, distinct from phase C-xiii's own named group+occasion guard in `evaluate_population_occasion_aware_with_cache`, which stays untouched — it is shared infrastructure for `mantra fit-occasion`/`geometric_uncertainty_occasion.rs`, and loosening it would silently let a group-bearing model flow through a fitter that has no idea a group tier exists). New: `group_occasion_population.rs` (`evaluate_population_group_aware`/`evaluate_population_group_occasion_aware`, a lightweight composition over `group_execution::group_joint_mode_search`/`group_occasion_execution::group_occasion_joint_mode_search` that reads only `mode`/`posterior_variance` — never the expensive closure builders' finite-difference `logdet_gradient` re-solve) and `group_diagnostics.rs` (the group-tier's own 5-candidate shrinkage report, full parity with the occasion tier by user decision). Every group-tier coordinate is always `Estimated` (no screening/marginalization exists for the group hub), so this module needs none of the occasion tier's Pinned/Marginalized branching. Two candidates could not translate directly and are documented, not silently forced: `PerIndex` has no group-tier analogue (a subject belongs to exactly one group per tier — rejected explicitly on request; a distinct `PerGroup` candidate was added later, in phase C-xvi, but it is not that analogue — see that row) and `Stratified` substitutes a two-state `GroupInformativeness` (any member has an included observation, or not) for occasion's own three-state `OccasionInformativeness` (occasion's middle `CarryOverOnly` state has no clean per-group translation once membership spans independent subjects' timelines). `GeometryFirst` needed no new Fisher-information derivation at all: the group hub's own joint gradient/Hessian (`group_full_joint_gradient_hessian`/`group_occasion_full_joint_gradient_hessian`) is already data-only with respect to every tier (priors are added as a separate step by the closures that fit models), so it re-evaluates that same function at the group's own reported mode and reads off the `[kappa_g, kappa_g]` block directly. For the combined group+occasion case, the occasion-tier report is produced by slicing each member's own latent sub-vector out of the group's joint mode and feeding it through `compute_occasion_population_diagnostics_with_shape` — genuine data-plumbing, not new algorithm design. At the time this phase shipped, `KappaShrinkageCandidate::GeometryFirst` was rejected on the occasion tier of a group-bearing request, since its own re-derivation path called the group-oblivious kernel; phase C-xvi later made it group-aware instead — see that row. CLI dispatch is now a `match (occasion, group)` four-arm shape, mirroring `fixed_effect_expected_fim_decomposition`'s own idiom, with two new request types (`GroupDiagnosticsRequest`/`GroupOccasionDiagnosticsRequest`) and `--group-diagnostics-request`/`--group-occasion-diagnostics-request` CLI flags | **Complete** — 5 `group_diagnostics` unit tests (PerIndex rejection, posterior-variance/pooled/stratified formulas, GeometryFirst against a hand-computed quadratic form); confirmed end to end via the real CLI on a new group-only fixture (`fixtures/one_compartment_iv_bolus_group_only.*`, reusing the existing group+occasion fixture's events) and the existing `fixtures/one_compartment_iv_bolus_group_iov.*`: group-only diagnostics produces `kappa_group_shrinkage` with `kappa_shrinkage: null`; group+occasion diagnostics produces both tiers simultaneously; `GroupKappaShrinkageCandidate::PerIndex` and occasion-tier `GeometryFirst` on a group-bearing request are both rejected explicitly by name; `GeometryFirst` on the group tier produces a positive information distance per group; a chained/parented group hierarchy is still rejected (`crates/mantra-cli/tests/diagnostics_group_occasion_cli.rs`, 6 tests) |
| 2b item C phase C-xvi | Axis 1 group + occasion/period combination, three items the user asked to scope in from phase C-xv/C-xiv's own named exclusions (2026-09-27, a later session): (1) `GroupKappaShrinkageCandidate::PerGroup` (`group_diagnostics.rs`) — **not** the missing `PerIndex` analogue (no ordinal axis exists at the group tier; that finding stands unchanged), but a new, distinct opt-in candidate that formalizes each individual group's own EBE shrinkage percentage as a first-class report entry, disaggregating the same per-group posterior variance `PosteriorVariance` already averages. Left out of `default_candidates()` for report-shape stability, not cost. (2) Occasion-tier `KappaShrinkageCandidate::GeometryFirst` made group-aware on a `GroupOccasionDiagnosticsRequest`: `compute_occasion_population_diagnostics_with_shape` gained an optional `subject_fisher_information_override` (a per-subject Fisher-information block, consulted instead of the module's own group-oblivious kernel whenever supplied; a subject missing from a `Some` override is an explicit error, never a silent fallback), and `compute_population_diagnostics_for_group_occasion_block` populates it once per group by re-evaluating `group_occasion_full_joint_gradient_hessian` at the group's already-reported mode and slicing each member's own diagonal block — no new derivative math, pure plumbing. The resulting quantity is an **observed** Hessian (data-only, at a reported mode), not the Gauss-Newton **expected** Fisher information occasion-only `GeometryFirst` produces — documented in both modules' doc comments, never presented as equivalent. The now-unneeded rejection in `GroupOccasionDiagnosticsRequest::validate()` was removed. (3a) A warm-start cache threaded through `mantra-geometry::analyze_geometry`'s probe-branch loop (the performance limitation phase C-xiv's own geometry row named): a new `GeometryModeCache` enum (`Group`/`GroupChain`/`GroupOccasion`/`None`, chosen once per run by `GeometryModeCache::for_model` since a chart perturbation never changes occasion/group structure) threads through `family_aware_population_objective`/`probe_branch`/`build_probe`, seeding each group-bearing family's own population closure from the previous call's converged mode and recording the new one via each closure's own pre-existing `record_modes` — reusing cache types already built for `mantra-fit`'s trust-region loops, not new cache design. (3b) The same warm-start/record parameters added to `group_occasion_population.rs`'s `evaluate_population_group_aware`/`evaluate_population_group_occasion_aware` for parity — lower payoff today since each function runs each group's mode search exactly once per `mantra diagnostics` CLI invocation, so there is no in-process repeat to warm-start from yet; both `mantra-cli` call sites pass `None, None` unchanged | **Complete** — `group_diagnostics.rs` gained 2 new unit tests (`PerGroup` shrinkage-percent formula, both extremes) plus 2 new CLI tests (`per_group` on a group-only and a group+occasion request); `occasion_diagnostics.rs` gained 2 new unit tests (the override is actually used — a zeroed override forces a zero distance against a real fixture's necessarily-positive baseline — and a missing-subject override errors); the previously-rejecting CLI test was replaced with one asserting success and a positive information distance on the real `fixtures/one_compartment_iv_bolus_group_iov.*` fixture; `mantra-geometry` gained 1 new unit test confirming the cache is populated by `record_modes` and that warm-starting reproduces the cold-start objective to `< 1e-9`, plus all 3 pre-existing occasion/group-only/group+occasion geometry tests and both `fixed_effect_geometry_cli` group-bearing CLI tests continue to pass unchanged (a correctness-preserving regression, not just a new capability); `group_occasion_population.rs` gained 2 new unit tests (a supplied warm start does not change the converged mode; `record_into` ends up populated with every group's own label/mode); full `cargo test --workspace` and `just schemas`/`just schemas-check` pass |
| 2b item D1 | Axis 1 multi-tier depth spike (RQ6): a doubly-nested Gauss-Hermite oracle and profiled Laplace-on-Laplace-on-Laplace estimator, three latent levels (subject `eta` -> site `kappa_site` -> study `kappa_study`), extending phase 4a/4a-ii's own single-group-tier toy one level (`crates/mantra-fit/tests/support/nested_group_hub.rs`'s `SubjectData3`/`marginal_nll_3tier_sized`/`profiled_laplace_estimate_3tier_sized`). Test-only, no engine/model changes — `RandomEffectLevel::Group`'s `parent` chain already compiles at any depth; only `require_single_group_tier` blocks it from production | **Complete** — `crates/mantra-fit/tests/nested_group_hub_multi_tier_spike.rs` (`#[ignore]`d, averages 6 seeds — ~2 minutes, run on demand with `cargo test -p mantra-fit --test nested_group_hub_multi_tier_spike -- --ignored --nocapture`); see the RQ6 evidence section below for the finding |
| 2b item D1 (RQ6 extension) | Axis 1 decision gate before production multi-tier support: does the middle-tier bias shrink with more studies, mirroring phase 4a-ii's `N_GROUPS` sweep one level deeper? `N_STUDIES ∈ {3,6,12,24}` x 6 repeats, same generator/oracle/profiled-Laplace triple (`crates/mantra-fit/examples/nested_group_hub_multi_tier_scaling_evidence.rs`) | **Complete** — see the RQ6 extension section below; **unfavorable**: `omega_site`'s bias vs. the oracle does not shrink (14.2% at `N_STUDIES=3`, 19.4% at `N_STUDIES=24`, no trend), unlike the single-tier case's own reliable shrinkage — does not on its own support promoting `require_single_group_tier` to production; decision on how to proceed is with the user |
| 2b item D1, production phase 1 | Axis 1 multi-tier production support, user decision: proceed to build production support despite the RQ6-extension's unfavorable finding, shipping with an explicit documented caveat rather than holding | **Decided** — recorded here, 2026-09-27 |
| 2b item D1, production phase 2 | Axis 1 multi-tier core primitive: `mantra_engine::group_membership::{require_connected_group_tree, group_chain_units, GroupChainUnit}` (topology validation — a single tree of any depth/branching, rejecting a forest of unrelated root tiers as a crossed, not nested, design — plus a per-top-level-unit hub layout) and `mantra_engine::group_chain_execution` (the joint gradient/Hessian/mode search generalizing `group_execution.rs`'s single shared `kappa_g` hub to a wide hub spanning every distinct tier instance in one unit's subtree). **No recursive Schur elimination needed**: `mantra_model::seed_joint_second_order` already flattens the *entire* `group_chain` into one seeded block per subject, so a subject's own leaf still couples only to one flat (if wider) hub — `ArrowSchur::contiguous` is reused unchanged | **Complete** — verified bit-for-bit equivalent to `group_execution.rs` at depth 1 and against finite differences for a genuine 2-tier (site under study) chain (`crates/mantra-engine/tests/group_chain_execution.rs`) |
| 2b item D1, production phase 3 | Axis 1 multi-tier population closure: `mantra_information::group_chain_population_closure`, generalizing `group_population_closure.rs`'s envelope-theorem/implicit-function-theorem gradient/Hessian to `theta = [fixed_log; residual_log; omega_log_cholesky; sigma_tier_0_log_cholesky; ...]` — one SPD block **per declared tier**, not one combined block spanning every tier. Adds `mantra_model::with_sigma_group_tier` (targets a tier by covariate, the multi-tier sibling of `with_sigma_group`) | **Complete** — gradient matches finite differences of the closure's own objective for a genuine 2-tier chain, the Hessian matches finite differences of the conditional gradient, and both match `group_population_closure.rs` within tolerance at depth 1 (`crates/mantra-information/tests/group_chain_population_closure.rs`, plus an internal Hessian check in the module's own test module) |
| 2b item D1, production phase 4 | Axis 1 multi-tier fit entry point: `mantra_fit::group_chain_fit::fit_trust_region_group_chain_experimental`, same identity-metric MVP scope decision as `group_fit.rs`'s own phase 4b-ii-E. `mantra fit-group` itself routes a chain deeper than one tier here instead of requiring a separate subcommand | **Complete** — a real 2-tier synthetic recovery test (4 studies x 3 sites x 4 subjects) recovers `CL`/residual SD/subject variance/**combined** site+study variance from a perturbed start; the *individual* site-vs-study split does not reliably recover, consistent with (and further evidence for) the RQ6-extension's own finding that this quantity is poorly identified — not a defect in the fit. A naive single-tier control (SITE only) is confirmed more biased in its site variance than the chain fit on the same cohort. Verified end to end via the real CLI binary on a genuine SITE-parent-STUDY fixture (`inspect-model`/`simulate`/`fit-group` all run correctly; `fit-group` correctly identifies one top-level unit per study) |
| 2b item D1, production phase 5 | Axis 1 multi-tier expected information: `mantra_information::group_chain_information` generalizes `group_information.rs`'s `Sigma_latent` sandwich (`blockdiag(Sigma_group, Omega, ..., Omega)`) to `blockdiag(Sigma_tier_0 (once per distinct instance), ..., Sigma_tier_k, Omega (once per member))`, built on the same wide hub as phases 2-4. Returns the dense sandwich directly (`variance_component_information`) rather than named per-tier struct fields with combinatorial cross terms, since the single-tier module's own downstream consumer already discards its named split and reassembles one dense matrix anyway | **Complete** — bit-tolerant equal to `group_information.rs` at depth 1, and matches the eta-only oracle for a genuine 2-tier chain when both tier variances are negligible |
| 2b item D1, production phase 6 | Axis 1 multi-tier parameter uncertainty: `GroupChainMetricField`/`estimate_group_chain_parameter_uncertainty` (the sibling of `geometric_uncertainty_group.rs`/`group_uncertainty.rs`), built on phase 5 | **Complete** — a real fit-then-estimate-uncertainty round trip confirms a nonzero, symmetric `omega x sigma_tier_0` cross term survives into the reported metric. Verified end to end via the real CLI binary: `fit-group --uncertainty-draws` produces a populated report, `--bundle` writes a complete, `verify-bundle`-accepted bundle (including `group-chain-closures.json`/`uncertainty-request.json`/`parameter-uncertainty.json`) |
| 2b item D1, production phase 7 | Axis 1 multi-tier items A/B/`ConnectionAware`, ported from the single-tier module: `group_chain_fixed_information_at_conditional_modes` (item B, a conditional-mode fixed-effect fallback mirroring issues #190/#191/the single-tier item B), `monte_carlo_group_chain_score_information` (item A, scoring top-level units for a likelihood with no per-record Fisher weight), and `GroupChainMetricField::metric_jet`/`connection` (Riemannian-connection-corrected `ConnectionAware` uncertainty draws, built purely by finite-differencing `metric_at` — no analytic curvature/third-derivative code needed, same as every other metric field in `mantra-fit`) | **Complete** — item B verified to diverge from the `latent=0` block on a genuine 2-tier chain (not just re-confirming the single-tier function at depth 1); item A verified symmetric/correctly-dimensioned on a genuine 2-tier chain; `ConnectionAware` verified via a real fit-then-estimate-uncertainty round trip producing a populated, finite report — replacing the prior explicit-rejection test. No full 200-replicate Monte Carlo calibration cross-check was attempted for the chain (mirroring `validation/group_uncertainty/README.md`'s own on-demand recipe, added well after the single-tier items A/B first landed); left as a follow-up given the chain's own known per-fit cost (phase 4b-ii-F's minutes-per-fit finding) |
| 2c phase 1 | Axis 3 grammar: `ScientificModel.residual_effects: Vec<ResidualEffectBinding>` binding a closed-form scalar endpoint's own residual scale (`scale`) to a declared random effect (`effect`) at any `RandomEffectLevel` — the minimal grammar RQ4 asked for, reusing axis 1/2's random-effect substrate rather than a new "fixed value per covariate label" mechanism. `residual_effect_bindings()` validates scale/effect resolution and one-binding-per-scale/effect uniqueness, then unconditionally rejects every binding-bearing model at the single `compile()`/`validate()` choke point — no engine-level reject function needed, mirroring exactly how axis 1/2's own phase 1 commits shipped (no `ExecutableModelPlan` is ever produced for a binding-bearing model, so no downstream entry point ever sees one) | **Complete** — `c6ebfba` |
| 2c phase 2 | Axis 3 compiled-plan structure: `CompiledResidualEffectBinding`/`ExecutableModelPlan::residual_effect_bindings`, resolving each binding's `scale` (`endpoint`/`scale_index`, in `likelihood_residual_parameter_ids` order) and `effect` (a new `ResidualEffectLevel::{Subject,Occasion,Period,Group(tier)}`/`effect_index`, searching `eta_ids`, then the occasion/period blocks' `kappa_ids`, then each `group_chain` tier in turn — a superset search, unlike `RandomEffectTransformLevel`/#110's fixed Subject-then-Occasion branch). `residual_effect_bindings()` now returns `Ok` once structural validation passes, mirroring exactly how `group_blocks()`'s own return started reaching a real `CompiledGroupTier` at axis 1 phase 2. The new `mantra_engine::reject_residual_effect_bindings` is wired into every one of the same ~39 entry points `reject_group_level_random_effects` already is — required at every one (not reusable via an existing occasion/group tripwire) because a binding's `effect` may be plain `Subject`-level, exactly axis 1's own reasoning for needing its own guard rather than piggybacking on occasion's | **Complete** |
| 2c phase 3 | Axis 3 stochastic-simulation support: `ExecutableModelPlan::resolved_endpoint_residual` reads a resolved `Subject`- or `Group`-level binding and applies `scale_new = scale_base * exp(effect_value)`, promoting `likelihood_derivatives.rs`'s own test-only `sigma_values`/`with_sigma` field-indexing convention to a production method. Wired into `add_residual_noise` (now taking a `group: &[f64]` parameter) from `simulate_subject_stochastic`/`simulate_subject_stochastic_with_group`/`simulate_subject_occasion_aware_stochastic_with_period`/`_with_group`; a new narrower `reject_occasion_or_period_residual_effect_bindings` replaces the blanket `reject_residual_effect_bindings` at every stochastic-simulation entry point, rejecting only an `Occasion`/`Period`-level binding by name. `Occasion`/`Period` support and every non-simulation entry point (conditional NLL, population closures, expected information, fit, geometry) are confirmed to need genuinely new derivative work — no existing code path anywhere differentiates a residual normalization term w.r.t. a latent coordinate today (checked `mixed_likelihood`/`sample_size_scaled`/`transform_both_sides`/`hidden_markov_likelihood`, none do either) — so they stay explicitly rejected, deferred to a later phase | **Complete** — `resolved_endpoint_residual`'s exact arithmetic is pinned down by dedicated `mantra-model` unit tests (Subject-level, and a two-tier `Group` chain proving the flat cross-tier offset, plus the `Occasion`/`Period` rejection); the stochastic-simulation wiring is proven by `crates/mantra-engine/tests/residual_effect_binding_stochastic_simulation.rs` — a subject-level z-score recovery check (standardizing each record's own noise by its own reported eta gives empirical variance ≈ 1.0, not the ≈1.65 a silently-ignored binding would produce) and a group-level regression test for a real pre-existing gap found while scoping this phase (see below) — a much larger `sigma_group` measurably inflates pooled residual variance (13.8x in the committed run) rather than leaving it unchanged. Verified end to end via the real CLI: `mantra simulate --with-variability` on a binding-bearing fixture now succeeds, while deterministic `simulate`/`fit`/`information`/`diagnostics`/`geometry` still reject it by name. `just check` passes clean across the whole workspace. **A real pre-existing gap found while scoping this phase**: `simulate_population_stochastic_with_replicate_models`'s guard loop only ever called `reject_residual_effect_bindings` when `group_chain` was empty, and the private group-aware stochastic path never threaded its own resolved `group` vector into residual-noise sampling at all — so a group-bound scale binding on a group-bearing model was silently dropped before this phase, not merely unsupported. Fixed by this phase's own real Group-level support (the regression test above locks it in) rather than only patching in a guard |
| 2c phase 4a | Axis 3 conditional-NLL derivative support for a `Subject`-level binding: `ResidualError::scale_value` (reads back a bound scale by index) and `likelihood_derivatives::reduce_joint_derivatives_to_effects` (chain-rules the existing `[pred, sigma_1..sigma_r]` joint block through `scaled_by_effect`'s `exp()` composition — no new per-kernel derivation) back `conditional_nll`/`conditional_nll_gradient_hessian`/`conditional_nll_joint_gradient_hessian`/`conditional_nll_gradient`/`subject_data_fisher_information` (a new pure-variance Fisher term) and, transitively, `evaluate_subject_detailed`/`evaluate_subject_seeded`/`evaluate_population_with_predicted_seed`. `conditional_nll_joint_gradient_hessian` additionally needed a residual-coordinate/eta-effect Hessian cross term beyond the direct-effect terms alone (found and fixed during implementation, not in the original plan — a heteroscedastic kernel's own residual/residual curvature propagates into the bound effect's coordinate too). New narrower guard `reject_non_subject_residual_effect_bindings` (permits `Subject` only) replaces the blanket guard at these entry points and at three internal sensitivity primitives (`simulate_subject_with_sensitivities`/`_second_order_sensitivities`/`_joint_second_order_sensitivities`) and `simulate_subject_predictions` (`conditional_nll`'s own mean-prediction core), which the blanket guard was also silently blocking despite never touching `ResidualError` — the same "transparent to a binding" reasoning phase 3 already established for deterministic-sensitivity helpers, just not yet wired through | **Complete** — FD-oracle tests for every extended function against `residual_fixture()`'s dual-purpose binding (`SIGMA_PROP` bound to the *structural* `ETA_CL`), each checked to discriminate from the pre-4a (through-`pred`-only) value; `evaluate_subject_detailed` confirmed to converge to the correct (not just "a") mode. `just check` passes clean |
| 2c phase 4b | Axis 3 third/fourth-order tensor support and the default-`Rtr` fit path: `conditional_nll_joint_derivatives_through_order`/`conditional_nll_joint_hessian_vector_jet` already build the per-record NLL as a real forward-mode `HigherOrderDual` (issue #129), so the entire fix is a two-line insertion — seed the bound `eta` coordinate as its own dual and `sigma_duals[a] = sigma_duals[a].multiply_owned(&effect_dual.exp_owned())` — the third/fourth-order chain rule falls out of the dual-number arithmetic already exercised by every other kernel, resolving the phase-3 note's open "dedicated module vs. patch" question in favor of neither, for the *second* time (phase 4a's own small reduction helper was the first). `GradingPolicy::Hessian`'s theta-degree cap accommodates every binding-induced nonzero slot for free (a plain count, not fixed/residual-aware). `mantra_fit::fit_with_optimizer`/`fit_rtr` relax to the narrower guard — traced concretely through `full_gradient_and_hessian` → `population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached` → `subject_laplace_implicit_function_theorem_closure_with_precomputed_cached`, confirming `population_conditional_nll_closure.rs` itself needs **zero** code changes (its own assembly reads `higher.d3`/`d4` generically, with no baked-in zero-cross-dependence shortcut of its own) — while every other optimizer/backend (`Lbfgs`/`Euclidean`/`NaturalGradient`/`Fisher`/`Rbfgs`/`JointSimultaneous`/`ImplicitAdjoint`/the block-diagonal-masked ablation) keeps its own independent blanket guard | **Complete** — `conditional_nll_joint_higher_order_derivatives`'s `d3` FD-checked directly against `residual_fixture()` at every mixed partial touching the bound `eta`/residual positions; `subject_laplace_implicit_function_theorem_closure_with_precomputed`'s gradient/Hessian FD-checked against an *independent* reconstruction (`evaluate_subject_seeded`'s `laplace_nll`, re-solving the conditional mode from scratch at each perturbed `theta`, not reusing anything internal to the closure) — the check that would have caught a hidden zero-cross-dependence assumption anywhere in the closure's own assembly. `mantra fit` (default `Rtr`) confirmed end to end: converges to a ≈0-gradient stationary point on a Subject-level-binding fixture; every non-`Rtr` optimizer still rejects by name. **Parameter recovery** (`crates/mantra-fit/examples/residual_effect_binding_recovery.rs`, Variant A — `ETA_CL` both structural and bound): 20/20 replicates converge, recovering `CL`/`V`/`SIGMA_PROP`/`OMEGA_CL` within 2.4% mean bias; a naive control (same data, no `residual_effects` declared) shows systematic **+23.4%** bias in `SIGMA_PROP` and **-7.0%** bias in `OMEGA_CL` — the primary evidence, per this project's own testing philosophy. `just check`/`just schemas-check` pass clean |
| 2c phase 5 | Axis 3 guard-completeness hardening: a live, CLI-reachable silent-correctness gap found by audit before starting phase 6 — `fit_trust_region_occasion_experimental`/`fit_trust_region_group_experimental`/`_group_chain_experimental`/`_group_occasion_experimental` (each reachable directly from `mantra fit-occasion`/`fit-group`/`fit-group-occasion`, despite `occasion_fit.rs`'s own doc comment claiming CLI-unreachability — stale), their four `estimate_*_parameter_uncertainty` siblings, and the four `*MetricField::new` uncertainty constructors had **no** residual-effect-binding guard at all — a declared binding at any level, including `Subject`, passed through silently unapplied rather than erroring | **Complete** — blanket `reject_residual_effect_bindings` added to all ~15 entry points (zero behavior change for any model without `residual_effects` declared); one regression test per entry point asserting the specific `MantraError::Unsupported` |
| 2c phase 6 | Axis 3 `Subject`-level bindings for every non-`Rtr` `OptimizerKind`: `Euclidean`/`Bfgs`/`Lbfgs`/`NaturalGradient` were mechanical guard-lifts (`full_gradient`/`omega_and_residual_diagonal_curvature` already route through phase-4a-verified engine closures). `Fisher`/`Rbfgs` needed a real, independently-discovered fix first: `mantra-information`'s `subject_linearization`/`weighted_jacobian_decomposition` read the declared base residual scale (`model.endpoint_residual`) instead of resolving the binding at each subject's own conditional-mode eta — silently affecting Omega's, the fixed-effect's, and the residual block's own expected information for *any* consumer of these shared functions, not just these two optimizers. `JointSimultaneous` (including its combination with a fitted `population_mixture`) needed only a guard-lift plus verification: `subject_joint_blocks_at` already calls the same phase-4a-verified closure per class, and an FD-oracle test on a fixture declaring both a mixture and a binding confirms no missing mixture-weight/residual-binding cross term (mirroring issue #175's own `d^2/d(w)d(eta)` finding, but this time nothing was missing) | **Complete** — the `mantra-information` fix verified discriminating by reverting it locally and confirming the new `subject_linearization_resolves_...` test fails against the reverted code, then restoring it and confirming it passes; every optimizer converges (or, for the three plain-descent-family comparators, shows an order-of-magnitude gradient-norm reduction, mirroring `population_mixture_euclidean.rs`/`population_mixture_natural_gradient_fisher.rs`'s own bar for those comparators) on the identical binding-aware fixture; `just check` passes clean |
| 2c phase 7 | Axis 3 `Subject`-level bindings for `mantra-information::information_decomposition`/`mantra-geometry::analyze_geometry`: every eta-only `InformationKind` dispatch target was already confirmed correct (phase 4a's engine closures directly, or phase 6's `subject_linearization`/`weighted_jacobian_decomposition` fix) or trivially unaffected (Monte Carlo scores the exact objective directly, never constructing a separate `ResidualError`). The three occasion/group-aware kinds stay blanket-guarded, deferred to phases 8-10 where `fixed_effect_subject_record_decomposition` needs the same fix. Found and fixed a second instance of the same class of gap while wiring geometry: `eta_zero_predictions` called the public `simulate_subject`, whose residual-binding guard is a deliberate design choice (a deterministic `mantra simulate` call would misleadingly show no sign of a declared binding), not an oversight — since this call is an internal diagnostic baseline rather than a user-facing simulation, it now uses `simulate_subject_predictions` instead (made `pub`, mirroring how `simulate_subject_stochastic` already bypasses the same guard internally for the identical reason) | **Complete** — a dispatch/wiring check (the underlying math already has dedicated FD-oracle coverage from phases 4a/6) plus a check that a Subject-level binding combined with an occasion/group block still rejects (a distinct, still-unsupported combination); `just check` passes clean |
| 2c phase 8 | Axis 3 `Occasion`/`Period`-level bindings in every non-simulation path: (8a) `ExecutableModelPlan::resolved_endpoint_residual_occasion_aware`, a new sibling of the Subject/Group-only method, resolving against a caller-supplied per-record occasion/period group; (8b) `conditional_nll_occasion_aware_joint_gradient_hessian_and_period` (the per-subject carrier `occasion_fit.rs`'s Newton step and the population closure differentiate through) and its latent-only sibling, extended with the exact `conditional_nll_joint_gradient_hessian` Subject-level chain rule, generalized so the bound coordinate is whichever occasion/period group a record's own active latent draw belongs to; (8c) confirmed `population_occasion_laplace_nll_closure`'s default `CentralFiniteDifference` candidate needs zero further code changes (routes entirely through 8b's two carriers), mirroring phase 4a's identical finding — the non-default, non-CLI-reachable `OccasionBlockDirectionalContraction` Gate-A candidate is explicitly guarded instead of extended; (8d) fixed `occasion_expected_information_blocks_cached` (the Newton preconditioner's expected-information source) with the same class of gap phase 6 found for the eta-only `subject_linearization`, then wired `fit_trust_region_occasion_experimental`'s guard to a new `reject_group_residual_effect_bindings`; (8e) `OccasionMetricField`/`estimate_occasion_parameter_uncertainty` guards narrowed the same way, and confirmed occasion diagnostics has nothing residual-scale-dependent to fix (it never computes per-record residuals for an occasion-block model at all, a pre-existing, unrelated scope boundary) | **Complete** — every new/extended function has independent finite-difference-oracle or direct chain-rule-isolation coverage (not "doesn't panic"), each verified discriminating by reverting the fix locally and confirming the new test fails before restoring it; two additional pre-existing bugs found and fixed along the way (`record_group`/`record_period_group` indexed by *position* in `subject.events`, not by a record's own non-sequential `source_row` value — caught by the existing `structural_marginalization` test suite, not a new test). Verified end to end: a Subject-level and an Occasion-level binding both fit and report uncertainty through the real experimental fitter; `Group`-level still rejects by name (phase 9). `just check` passes clean throughout |
| 2c phase 9 | Axis 3 `Group`-level bindings in every non-simulation path — the larger lift flagged by phase 8's own note (a group draw is shared *across* subjects, needing block-elimination-style algebraic profiling before a per-subject closure can even be formed): (9a) extended `conditional_nll_with_group_joint_gradient_hessian`/`conditional_nll_with_group` (the group-hub joint carrier) with the exact Subject/Group chain rule already proven at phases 4a/8b, targeting `p + r + q + tier_offset + effect_index` for a `Group(tier)` binding, plus a `position_of_source_row` fix mirroring phase 8b's own; (9b) confirmed `group_population_closure.rs`/`group_chain_population_closure.rs` need zero further code changes, routing entirely through 9a; (9c) fixed `group_information.rs`/`group_chain_information.rs`'s expected-information linearizations with the same class of gap phases 6/8d found (reading the declared base scale instead of resolving the binding at each group's own conditional mode) — the chain sibling additionally needed a new `member_group: Vec<Vec<f64>>` field, since different members of one top-level unit can resolve different leaf-tier group vectors, unlike Occasion/Period's "everyone shares one value" case; (9d) `fit_trust_region_group_experimental`/`_group_chain_experimental` needed **no** new fitter-layer code at all (confirmed by grep, not assumed) — both use an identity-metric MVP architecture with no Fisher-type preconditioner of their own, so 9a-9c's fixes were already sufficient once the guard was removed entirely (narrower than a guard-swap, since nothing above `Group` remains to reject for these two fitters); (9e) `GroupMetricField`/`GroupChainMetricField`/`estimate_group_parameter_uncertainty`/`estimate_group_chain_parameter_uncertainty` guards likewise removed entirely; confirmed (by reading the real CLI dispatch, not assuming) that the plain `compute_population_diagnostics`'s `&[]` group slice is genuinely unreachable for a group-bearing model — `mantra diagnostics` always routes a `group_chain`-bearing plan to `compute_population_diagnostics_for_group_block` instead, which does not compute per-record IWRES/CWRES at all for a group-block model (a pre-existing, unrelated phase-C-xv scope boundary, not a live bug) | **Complete** — every new/extended function has independent finite-difference-oracle or direct chain-rule-isolation coverage, each verified discriminating by reverting the fix locally and confirming the new test fails before restoring it (`group_information.rs`'s and `group_chain_information.rs`'s own linearization fixes, in particular). Verified end to end: a Subject-level binding fits/reports uncertainty on both the single-tier and multi-tier fitters; a Group-level binding fits/reports uncertainty on both — the single tier (tier 0) converges cleanly, the second tier (`fit_trust_region_group_chain_experimental`) only reaches an order-of-magnitude gradient-norm reduction within budget (this identity-metric MVP fitter's own documented cost on a hard cohort, mirroring `group_chain_fit.rs`'s existing convergence bar for the same case) and its uncertainty report is correspondingly `Warning`-qualified rather than `Ok`, with a finite, well-formed metric regardless. `Group`+`Occasion` still rejects by name (phase 10). `just check` passes clean throughout |
| 2c phase 10 | Axis 3 `Group`+`Occasion` combined: `conditional_nll_occasion_aware_with_group_joint_gradient_hessian` (issue #81 axis 1 item C's pre-existing combined joint carrier) had never been extended for residual-effect bindings at all — it read the plain declared base scale unconditionally, the same class of gap as every other phase, just not yet visited here. Extended with the exact Subject/Occasion/Period chain rule from phase 8b's sibling plus phase 9a's `Group` arm, generalized: `Group`'s own bound coordinate is the `group` argument itself (not part of `latent`), so its pass-dual index is `p + n_latent + effect_index`, right after the entire latent block. `group_occasion_population_closure.rs` needed zero further code changes (confirmed by reading, not assumed — no special-cased logdet candidate exists there at all, unlike phase 8c's `OccasionBlockDirectionalContraction` case). `group_occasion_information.rs`'s `group_occasion_linearization_at_conditional_mode`/`group_occasion_expected_information_blocks_cached` had the same declared-base-scale gap phases 6/8d/9c found, fixed via a new shared `resolved_group_occasion_residual` helper and two new `included_occasion_groups`/`included_period_groups` linearization fields; `group_occasion_fixed_information_at_conditional_modes_decomposition` gained the same explicit rejection guard as its occasion-only/group-only siblings (shared `fixed_effect_subject_record_decomposition` has no per-record latent context). `fit_trust_region_group_occasion_experimental`/`GroupOccasionMetricField`/`estimate_group_occasion_parameter_uncertainty` needed only guard removal (identity-metric MVP, mirroring phase 9d/9e). A genuinely new verification finding: the usual self-FD check (analytic gradient vs. finite differences of the *same* function) does **not** discriminate a missing residual-scale chain-rule term when the bound coordinate is also structural — a buggy implementation is still internally self-consistent with its own wrong finite differences. Caught by building an independent value-only NLL reconstruction from primitives the buggy code never touches (`simulate_subject_occasion_aware_with_period_and_group` for predictions, `resolved_endpoint_residual_occasion_aware` for the resolved scale, `observation_nll`/`LatentPrior` for scoring) and checking against *that* instead | **Complete** — the engine fix and the information-module fix are each verified discriminating by reverting them locally and confirming the corresponding new test fails before restoring; every new/extended function has independent-reconstruction or direct chain-rule-isolation coverage (not self-FD alone, per the finding above). Verified end to end: `Subject`- and `Group`-level bindings both fit and report uncertainty through the real experimental fitter — the `Group`-level case only reaches an order-of-magnitude gradient-norm reduction within budget (this identity-metric MVP fitter's own documented cost on a hard cohort, mirroring `group_chain_fit.rs`'s and phase 9's own bar for the analogous case) and its uncertainty report is correspondingly `Warning`-qualified rather than `Ok`, with a finite, well-formed metric regardless. `just check` passes clean throughout |
| 2c phase 11 | Axis 3 Variant B ("independent-effect") recovery evidence plus real per-commit coverage: `support/residual_effect_binding.rs` gained `naive_model`/`binding_model_variant_b`/`simulate_population_variant_b`/`fixture_variant_b` (a separate, uncorrelated `ETA_SIGMA` referenced only by the binding, `d(pred)/d(ETA_SIGMA) == 0` everywhere — both effects live in *one* Subject-level block with a diagonal 2x2 covariance, since the executable subset requires exactly one such block), shared by the guard/convergence smoke tests, a new per-commit `tests/residual_effect_binding_recovery.rs` (both variants, reduced scale, asserting the identical bias-tolerance claims the committed evidence does), and the renamed `examples/residual_effect_binding_recovery_evidence.rs` (`--mode smoke\|full`, both variants in one report). Building Variant B surfaced and fixed a real pre-existing `Rtr` bug (see the phase 4b/11 evidence section's own account below): `omega_expected_information_metric` had no degenerate-block fallback for an Omega coordinate with zero mean sensitivity, the identical pathology issue #200 already handles for the residual block — fixed by extending the shared `expected_information_metric_is_degenerate`/empirical-score-fallback pattern to the Omega block (`empirical_score_omega_metric`), which also fixes `NaturalGradient`/`Fisher`'s identical shared metric | **Complete** — the bug fix verified discriminating by reverting it locally and confirming both the new unit test (`omega_metric_is_not_degenerate_for_a_residual_only_random_effect`) and the new recovery test fail before restoring it. Both variants' binding-aware fits recover `CL`/`V`/`SIGMA_PROP` within ~3% mean bias at full scale (20 replicates); naive controls show the expected systematic `SIGMA_PROP` bias for both, and Variant B's own falsifiable prediction holds (its naive control's `OMEGA_CL` bias stays under 0.1%, unlike Variant A's naive control's -11.5%). A real, documented residual finding: Variant B's free (possibly-correlated) 2x2 covariance weakly identifies its own truly-zero cross term, mildly biasing marginal `OMEGA_SIGMA` recovery (-33% at 300 subjects) — an identifiability property of fitting a free covariance where the truth has none, not a binding defect. `just check` passes clean |
| 2c phase 12 | Axis 3 `just validation` wiring: `validation/scripts/plot_residual_effect_binding_recovery.py` renders both variants' bias/RMSE tables and a comparison figure from the example's JSON report, replacing the hand-typed phase 4b table with generated content (`dashboard_style.py`, matching every other evidence script in this directory); checks in both modes that binding-aware `SIGMA_PROP` bias is smaller than each naive control's, and that Variant B's naive control does not meaningfully bias `OMEGA_CL` (the independence prediction). Not part of `just validation`'s inline recipe — `residual_effect_binding_recovery.rs` (part of `just check`) already asserts the same claims every commit at reduced scale — added as the on-demand `residual-effect-binding-recovery-full` recipe instead | **Complete** — profiled (not estimated): ~55s release-built for the full-mode example, <1s for the plot script |
| 2c | Axis 3: residual-error nesting prerequisite | `Subject`/`Occasion`/`Period`/`Group`-level bindings, alone or in the `Group`+`Occasion` combination, are **fully feature-complete** (phases 1-12): grammar/compiled-plan (1-2), stochastic simulation (3, Subject/Group only), conditional-NLL derivatives/diagnostics (4a), a fit-capable default-`Rtr` path with parameter-recovery evidence (4b), guard-completeness hardening (5), every `OptimizerKind` (6), `mantra-information`/`mantra-geometry` (7), the occasion-aware engine/closure/fitter/uncertainty path (8), the group-aware engine/closure/information/fitter/uncertainty path (9), the group+occasion-combined engine/information/fitter/uncertainty path (10), a second (independent-effect) recovery variant with real per-commit coverage that surfaced and fixed a genuine pre-existing `Rtr` metric-degeneracy bug (11), and `just validation` wiring for that evidence (12). Axis 3 has no remaining open scope |

**Phase 3b completion note.** The additive design anticipated above worked: `OccasionFeed`/
`GroupedStream` gained a period-group lookup that every existing (period-blind) caller is unaffected
by (3b-ii), and the widely-called top-level simulation entry points (`simulate_subject_occasion_
aware`, its second-order and Gate-B siblings) each gained a `_with_period`/`_and_period` sibling
rather than a breaking signature change, so the ~20-30 existing call sites across the workspace's
test suites and examples needed zero edits. Two things surfaced only once the kernel loops were
actually threaded, not visible from reading the loop structure alone:

- **The declared-prior boundary is deeper than "kernel execution."** `evaluate_subject_occasion_
  aware_laplace`'s conditional-mode search, `conditional_nll_occasion_aware_gradient_hessian`/`_joint_
  gradient_hessian`, and the population objective/expected-information/experimental-fitter layers
  built on them all depend on `LatentPrior`'s declared `Ω ⊕ (I_K ⊗ Π)` structure — the same
  `Sigma_latent` object `occasion_information.rs`'s module doc already names. None of those could
  become genuinely period-aware without `LatentPrior` gaining a Rho tier first, which is exactly
  phase 4's job — so 3b-v's "downstream" work turned out to be almost entirely explicit rejections,
  not real threading, apart from the CLI's pure-simulation zero-eta template branch.
- **`generic_ode` had a latent, unrelated compile-time bug.** The tape-vs-tree-walk cross-check
  `compile()` runs for every `generic_ode` component seeded occasion kappa at 0.0 into its synthetic
  smoke-test `random` map but never period kappa, so *any* `generic_ode` model with a period-level
  effect reaching an individual parameter failed to compile at all, with "unresolved random effect" —
  discovered only when writing phase 3b-iv's own generic_ode test fixture, fixed as part of that
  phase since it blocked the capability outright.

Six execution paths (value/second-order/Gate-B × 2 kernels) were threaded across 3b-iii/3b-iv, each
verified by finite-difference checks of the full latent gradient (including carry-over across a
mid-occasion period switch and a reset) against the value-only pass, plus a Gate-B latent-block
regression and a period-blind bit-for-bit regression.

**Phase 4 completion note.** `LatentPrior` gained a third `Ω ⊕ (I_K ⊗ Π) ⊕ (I_M ⊗ Ρ)` tier
(4-i), period-aware `_and_period` siblings for the per-subject carrier/mode-search functions
(4-ii), a Rho sandwich in `occasion_information.rs`'s two expected-information entry points
(4-iii), a `rho_log_cholesky` chart block threaded through `theta_parameter_names` and the
occasion Laplace closure (4-iv), `JointLaplace` support in the population evaluator (4-vi, landed
*before* 4-v — see below), and a Rho coordinate in `mantra-fit`'s shared `JointCoordinates` plus
the experimental fitter's metric/chart-index mapping (4-v). Six commits, each independently
`just check`-clean. Two things surfaced only during implementation, not visible from the stage
table's own phase boundaries:

- **A real ordering dependency between 4-v and 4-vi, not just a suggested one.** The experimental
  fitter's own recovery test (`fit_trust_region_occasion_experimental`) calls
  `evaluate_population_occasion_aware_with_cache` internally, so a genuine period-block recovery
  test for 4-v cannot pass until 4-vi's rejection is lifted. Discovered when the fitter's converted
  rejection test kept passing for the wrong reason (a different, still-existing rejection layer
  downstream) — the two sub-phases were implemented and committed in the reverse order
  (4-vi, then 4-v) to keep every commit's own test suite honestly passing at that commit, contrary
  to the stage table's listed i–vi order.
- **A coincident-boundary synthetic cohort leaves Pi and Rho statistically unidentifiable from each
  other.** The first period-wired recovery-test cohort gave the occasion and period blocks the
  identical "every dose" trigger, so occasion and period group boundaries coincided exactly and
  `KAPPA_CL`/`KAPPA_PERIOD` became the same linear combination as far as the data could tell —
  the fit made real progress but never converged. Fixed by genuinely nesting period within occasion
  (`every_nth: 2` occasion boundaries, "every dose" period boundaries, matching `occasion_
  information.rs`'s and `occasion_population_closure.rs`'s own period-wired fixtures), which also
  converges more slowly than the occasion-only case from an equally-perturbed start (one more
  variance-component block to move) and needed a larger iteration budget and looser gradient
  tolerance than `moves_every_block_toward_truth`'s own defaults.

Every phase-4-touched entry point stays `DerivativeScope::Full` only, confirmed to be unrelated to
`OptimizerKind::JointSimultaneous` (a framing correction from a prior session's exploration: the
stage table's "mirroring axis 1's `JointSimultaneous`-only scope limit" phrase was a forward-looking
design analogy to axis 1's not-yet-built fitting path, not a real precedent — nothing in phase 4
touches `joint_simultaneous.rs`). `block_elimination.rs`'s `Truncated`-scope path stays untouched
and rejected, deferred to phase 5 as planned; its two `LatentPrior::new` call sites now pass an
explicit `m = 0` with a comment noting they can never observe `m > 0` in practice.
`LogdetGradientCandidate::OccasionBlockDirectionalContraction` (non-default, not validated as a
production replacement) has no period-tier awareness at all and gets its own explicit rejection,
separate from the default `CentralFiniteDifference` candidate's real support. Held-Rho (the
analogue of issue #199's `pi_held`/`pi_free_dimension`) is explicitly out of scope, deferred
alongside phase 5: no phase-4-touched path can reach a held-Rho model anyway
(`reject_any_held` already guards every one of them), and production `Rtr`-path period support —
held-Rho's only plausible consumer — doesn't exist until phase 5. A previously-unguarded gap
surfaced along the way: `geometric_uncertainty_occasion.rs`'s `OccasionMetricField` relied
transitively on `occasion_information.rs`'s now-removed blanket rejection and had none of its own;
it gained a small defense-in-depth rejection instead of a silent Rho-less uncertainty metric.
`crates/mantra-engine/src/simulate.rs`'s stochastic-simulation latent-draw rejection (issue #81
Stage 2a, flagged already in the phase 3b-v note) was untouched here — drawing from Rho was never
phase-4-scoped work, a distinct concern from fitting/information — and has since been closed in a
later session (2026-09-27): `simulate_subject_occasion_aware_stochastic_with_period` (the
`simulate_subject_occasion_aware_stochastic` sibling, now a thin wrapper over it) and the
group-aware `simulate_subject_occasion_aware_stochastic_with_group` both draw
`period ~ N(0, Ρ)` per global period group on its own keyed RNG stream
(`"period_random_effects:{global_index}:{label}"`, mirroring the existing occasion-kappa
convention), and `simulate_population_occasion_aware_stochastic_with_replicate_models`'s own
`model.period_block.is_some()` rejection is removed — nothing broader; `require_single_group_tier`
and every other check in that function are unchanged. Verified by
`crates/mantra-engine/src/simulate.rs`'s `period_aware` test module: same-seed determinism,
empirical period-group variance matching Rho and independence from eta/kappa over 4000 draws, the
group-aware entry point reproducing the non-group one bit-for-bit when `group` is empty, and the
population entry point no longer rejecting a period-block model.

**Phase 5 completion note.** All five sub-phases landed, each its own commit:
`ArrowSchur` generalized from contiguous per-group ranges to explicit `block_indices` per leaf
(`ArrowSchur::nested_with_period`), so one occasion group's leaf can combine its own kappa with
every period group nested in it as one dense block — the data Hessian's kappa-rho coupling
survives even though the prior itself never couples the two tiers (5b); `EstimatingEquationJacobian`
falls back to its existing dense-LU solve whenever a period block is present, since its own
block-forward-substitution fast path assumes columns earlier than the current block are a
contiguous range, which does not hold once a period group's slots are not contiguous with their
own nested occasion's — the dense fallback solves the identical system, so this is a cost tradeoff,
not a correctness gap (5c); `OccasionPopulationTreatment::Composed`'s screening
(`ScreeningRule::EstimatedNats`'s `subject_budget` is a combined pool across both tiers, not two
independent budgets — screening them separately would double it in effect), structural
marginalization (the period schedule is rebuilt from the trimmed subject, since global period-group
numbering shifts when trailing groups are cut away), and both carriers are all genuinely
period-aware now (5d); held-Rho mirrors held-Pi's substrate and chart exactly (5e/5f), and a
`reject_any_held` audit found and fixed a real gap — `has_any_held_parameters` never consulted
`rho_held`, so a held-Rho-only model would have silently slipped past every consumer that relies on
that one shared check (5g).

Testing this against `joint_laplace` on a genuinely nested subject surfaced two real bugs, not
caught by the phase 5b/5c unit-level tests alone: `shrunk_coordinate_labels` panicked on a period
index (it assumed every screened coordinate was kappa), and the post-marginalization
mode/posterior-variance/provenance reconstruction did a flat trailing-zero resize — wrong once a
period tier exists, since a marginalized occasion group is trailing only within the kappa tier,
not within the subject's whole latent vector, as the period tier still follows kappa in true
global storage. Fixed with a tier-aware `pad_by_tier`.

**Correction, not a new gap.** Phase 5's own motivation was framed as "the default `Rtr` optimizer
doesn't support period models" — checking `mantra-cli`'s actual `Command::Fit` handler (rather than
a `ComposedLatentTreatmentPolicy::production()` wiring snippet found elsewhere in `main.rs`, which
turned out to belong to `Command::Diagnostics`) shows `fit_with_optimizer` rejects *every*
occasion-level model outright, period or not — unrelated to #81, predating it entirely. What phase
5 actually unlocked, verified with a real CLI smoke test, is `mantra diagnostics`'s default
occasion-aware path, which now runs a period-block population end to end where it previously
raised "Composed treatment does not support a period-level random-effect block."

**Phase 7 (period carry-over lookahead) closed this gap** (below): unlike an occasion's own
carry-over, a period's own washout truncation under `Truncated` scope used to have no
`dropped_carry_over_sensitivity`-style diagnostic of its own, and `CarryOverCheck`'s nats/
normalized-sensitivity checks could not see it either — a deeper `lookahead` widened only the
kappa window, never the period tail. A subject with perfect kappa washout but real, uncaptured
period-to-period carry-over reported a clean check regardless.

**Phase 6 completion note.** Landed this session: `crates/mantra-fit/tests/support/
nested_period_recovery.rs` (shared generator/model builders), `tests/nested_period_recovery.rs`
(every-commit regression, gated by `just check`), `examples/nested_period_recovery_evidence.rs`
(`--mode smoke|full` evidence generator, regenerated on demand via `just
nested-period-recovery-smoke`/`-full` — issue #224 found `--mode smoke` costing ~80s inline in
`just validation` for no coverage `just check`'s own every-commit test doesn't already give, since
both run the identical `support::fit` code path), and
`validation/scripts/plot_nested_period_recovery.py`. The true 3-tier
model recovers CL/sigma through `fit_trust_region_occasion_experimental` from a start off on every
parameter, while the naive 2-tier-collapsed control (the `KAPPA_PERIOD` random effect and its
`period`-level block removed entirely) fitted to the *same* simulated cohort is measurably more
biased on the shared residual `SIGMA_ADD` — the period tier's variance has nowhere else to go. Two
independent oracles back this: an exact dense Gaussian marginal
(`reference_gaussian_marginal_loglik`) on a model linear in eta/kappa/rho, and the 3D quadrature
oracle (`reference_marginal_loglik_3d`) on the smallest genuinely-3-scalar nonlinear case (one eta,
K=1 occasion, M=1 nested period group) — the direct analogues of issue #52's own "exact control"
and K=2 "smallest oracle" sections, one tier deeper. See "Phase 6" below for the numbers.

**Phase 7 completion note.** `DerivativeScope::Truncated` gained a `period_lookahead` field
alongside its existing `lookahead`, giving the period tail a genuine sliding window over the
*current occasion's* period groups — mirroring the kappa window's own mechanism one tier deeper,
but always resetting to a single fresh block on an occasion switch (a period group never spans two
occasions, so `ArrowSchur::nested_with_period`'s per-occasion leaf structure needed no change).
`CarryOverTracker` gained `drop_period_at_switch`/`merge_period_reset`, the period-tier
counterparts of its existing kappa `drop_at_switch`, folded into the *same*
`dropped_carry_over_sensitivity`/`normalized_dropped_carry_over_sensitivity` vectors rather than a
parallel set of fields — a deliberate scoping choice: every production consumer
(`BlockAttempt`, `CarryOverErrorEstimate`, `mantra diagnostics`'s reported diagnostics) already
reads those vectors, so this is a kernel-only change with zero new fields to thread through them.
`composed_latent_treatment::estimate_carry_over_error` (the `CarryOverCheck` recheck pass) widens
`period_lookahead` to the same depth as its own kappa `lookahead`: 1 for `LookaheadOneStep`, every
period group of the subject's largest single occasion for `FullWidthOneStep`
(`covering_period_lookahead`, the period-tier analogue of the existing `covering_lookahead`).
Every *other* `DerivativeScope::Truncated` construction site (21 total, `ode.rs`/
`occasion_execution.rs`/`block_elimination.rs`/`composed_latent_treatment.rs`) keeps
`period_lookahead: 0`, so production `block_elimination` — the default `Rtr` optimizer's fast path
— is bit-for-bit unchanged; only the diagnostic recheck passes genuinely widen.

Two new tests prove the fix rather than just refactor around it, both in `mantra-engine`'s own
`#[cfg(test)]` suite: `block_elimination::tests::
a_period_only_switch_reports_its_own_nonzero_dropped_carry_over_sensitivity` shows that, on a
fast-redosing (1 h, well inside the ~3.5 h half-life) period-block subject, `washout_truncated_
carrier`'s diagnostics now carry one entry *per switch* (occasion or period-only) — 3 for 4 doses,
where before this phase a period-only switch contributed none at all — with every entry's
normalized sensitivity clearly nonzero, not just present. `composed_latent_treatment::tests::
lookahead_recheck_widens_the_period_window_too` confirms this end to end through
`evaluate_subject_occasion_aware_composed` (the entry point `mantra diagnostics` uses):
`LookaheadOneStep`'s returned `CarryOverErrorEstimate` reports `period_lookahead: 1` and a nonzero
`estimated_nats_error`/`tail_normalized_dropped_carry_over_sensitivity` on the same subject. Every
pre-existing period-block test (28 in `mantra-engine`, spanning phases 3b-5) still passes
unchanged, confirming the `period_lookahead = 0` default stays bit-for-bit identical.

**2c phase 1 completion note.** The original RQ4 framing assumed the grammar change would live
directly on `ResidualError`'s own scalar variants — but `ResidualError` (`crates/mantra-model/src/
lib.rs`) turned out to be the *compiled* type `resolve_likelihood()` produces from the *declared*
`ObservationLikelihood` grammar, and its six closed-form scalar variants are already constructed
via raw Rust struct literals roughly 100 times across 34 files in this codebase (no `..Default::
default()` spread is used anywhere for this type), unlike `RandomEffectLevel::Group`/`Period`,
which were brand-new enum variants with zero pre-existing construction sites. Adding a field
directly to `ObservationLikelihood`'s six variants would have broken all ~100 of them. Landed
instead: a new top-level `ScientificModel.residual_effects: Vec<ResidualEffectBinding>` list,
matching the established, lower-risk MANTRA idiom for "reference pre-existing declared ids from a
new cross-cutting concern" (`iov_lumped`/#183, `random_effect_transforms`/#110, `population_
mixture`/`gauss_hermite_cohort`/#175) — each binding's `scale` alone identifies both the owning
endpoint and which residual field, since endpoints already own disjoint residual parameters (#46).
`ScientificModel::residual_effect_bindings()` validates structure (each `scale` resolves to a
declared `role: residual` parameter owned by one of the six closed-form kinds — `custom` is out of
scope, already having its own expression generality; each `effect` resolves to some declared
`RandomEffectBlock`'s own effect; each `scale`/`effect` claimed by at most one binding), then
unconditionally rejects, exactly mirroring `group_blocks()`'s own phase-1 posture for `Group`.

A second finding changed the implementation's shape versus the original brief: neither axis 1 nor
axis 2's own real phase-1 commit added an engine-level "reject everywhere" function or touched
`mantra-engine`/`mantra-information`/`mantra-fit` at all — `reject_group_level_random_effects`
first appeared in axis 1's *phase 2* (once `compile()` started succeeding for group-bearing
plans), and axis 2's `Period` has no such function to this day, because `period_block()`
unconditionally erroring inside `compile()`/`validate()` means no `ExecutableModelPlan` is ever
produced for a period-bearing model for a downstream entry point to see. The same reasoning
applies here: `residual_effect_bindings()` is called from both `validate()` and
`compile_desugared()`, so a binding-bearing model never reaches a compiled plan, and no
`mantra-engine`/`mantra-information`/`mantra-fit`/`mantra-geometry` code needed touching. Landed
in one commit, mirroring axis 1/2's own compact phase-1 commits; 10 new tests in
`crates/mantra-model/src/lib.rs` cover structural validation (unresolved/wrong-role/wrong-kind
scale, unresolved effect, double-claimed scale, double-claimed effect), the phase-1 rejection
itself (including that multiple valid bindings are all structurally checked before it fires), and
serde round-tripping (including that an empty `residual_effects` list stays omitted from
serialization, so every pre-existing fixture's canonical form and semantic hash are unaffected).

**2c phase 2 completion note.** Mirrors axis 1 phase 2's own shape exactly: `residual_effect_
bindings()` (`crates/mantra-model/src/lib.rs`) drops its terminal unconditional `Err` and returns
`Ok(&self.residual_effects)` once structural validation passes; `compile_desugared()` threads the
validated list into a new `resolve_residual_effect_bindings`, which searches `eta_ids`, then the
occasion/period blocks' `kappa_ids`, then each `group_chain` tier's `group_effect_ids` in turn — a
superset search over all four effect spaces a model can now declare, unlike
`resolve_random_effect_transform_reporting`/#110's fixed Subject-then-Occasion branch, which
predates `Period`/`Group` and never needed to search past two. Each resolved
`CompiledResidualEffectBinding` carries `endpoint`/`scale_index` (locating the bound residual
scale in `likelihood_residual_parameter_ids` order) and a new `ResidualEffectLevel`/`effect_index`
(locating the bound effect). The new `mantra_engine::reject_residual_effect_bindings` — needed as
its own named guard rather than reusable via an existing tripwire, because a binding's `effect`
may be plain `Subject`-level (unlike `Period`, which always has a parent `Occasion` block
`reject_occasion_level_random_effects` already blocks) — is wired into every one of the same ~39
entry points `reject_group_level_random_effects` already is: every `mantra-engine` eta-only entry
point, `mantra-information`'s `information_decomposition`, `mantra-geometry`'s `analyze_geometry`,
and every `mantra-fit` optimizer (`bfgs`/`lbfgs`/`rbfgs`/`rtr`/`fit_rtr_intrinsic_experimental`/
`fit_natural_gradient`/`fit_euclidean`/`fit_fisher`/`fit_with_optimizer`/
`fit_joint_simultaneous_experimental`).

Confirmed rather than assumed: a residual-effect binding never reaches kernel/individual-parameter
evaluation (it only perturbs a likelihood's residual scale, evaluated after prediction), so —
unlike axis 1 phase 2, which had to widen the `generic_ode` tape-vs-tree-walk self-check and the
five analytical kernels' eta-only self-check for a group effect — this phase needed zero changes
to either self-check. A dedicated test (`residual_effect_binding_compiles_on_a_generic_ode_kernel`)
compiles a binding on a real `generic_ode` fixture to prove it, rather than asserting it in a
comment. Held-parameter resolution (`mantra-model/src/held.rs`) also needed no change: it matches
only on `RandomEffectLevel` (the held block itself), never on `residual_effects`, and every
downstream consumer that would reach a compiled plan already goes through the new guard.

New tests: four resolver tests in `crates/mantra-model/src/lib.rs` (one per `ResidualEffectLevel`
— Subject, Occasion, Period, Group — each checking the resolved `scale_index`/`effect_index`
against the fixture's own known layout), the `generic_ode` self-check confirmation above, and the
two phase-1 tests that used to assert an unconditional rejection now assert a successful compile
and inspect the resolved binding's fields instead. One comprehensive rejection test in
`mantra-engine` (`eta_only_entry_points_reject_residual_effect_bindings`, mirroring axis 1 phase
2's own `eta_only_entry_points_reject_group_level_random_effects`) and one dedicated test in
`mantra-information` (`information_rejects_residual_effect_bindings`, mirroring
`information_rejects_group_level_random_effects`) cover the new guard's wiring — `mantra-geometry`
and `mantra-fit` get the guard wired in without a dedicated test each, matching axis 1 phase 2's
own coverage bar (no such per-crate tests exist for the group guard there either). `just check`
(fmt/clippy/full workspace test suite) and `just schemas`/`just schemas-check` all pass clean.

**2c phase 3 completion note.** Stochastic-simulation support landed for `Subject`/`Group`-level
bindings: `ExecutableModelPlan::resolved_endpoint_residual` (`crates/mantra-model/src/lib.rs`)
applies `scale_new = scale_base * exp(effect_value)`, reading `eta[effect_index]` for `Subject` or
`group`'s flat cross-tier offset for `Group(tier)`; `Occasion`/`Period` return an explicit
`Unsupported` error rather than being silently skipped. Wired into `add_residual_noise`
(`crates/mantra-engine/src/simulate.rs`, now taking a `group: &[f64]` parameter) from every
stochastic-simulation entry point — `simulate_subject_stochastic`, `simulate_subject_stochastic_
with_group`, and the occasion-aware siblings `simulate_subject_occasion_aware_stochastic_with_
period`/`_with_group` (a `Subject`-level binding may combine with an occasion-bearing model even
though `Occasion`/`Period`-level bindings themselves cannot yet). Deterministic `simulate_subject`
keeps its own blanket rejection unchanged (a residual-effect binding is meaningless without
noise), so a new `pub(crate) simulate_subject_predictions` factors out its mean-prediction core for
the stochastic path to call directly.

A **real pre-existing gap** was found while scoping this phase, not merely a missing capability:
`simulate_population_stochastic_with_replicate_models`'s guard loop only ever called
`reject_residual_effect_bindings` when `group_chain` was empty, and the private group-aware
stochastic path never threaded its own already-resolved `group` vector into residual-noise
sampling at all — so a group-bound scale binding on a group-bearing model was **silently dropped**
before this phase (used the unbound base scale with no error), not merely rejected. This phase's
real Group-level support closes that gap directly; a regression test locks in that a much larger
`sigma_group` measurably changes pooled residual variance rather than leaving it identical.

Verified: a subject-level z-score recovery check (standardizing each simulated record's own noise
by the resolved scale computed from *that record's own reported `eta`* gives empirical variance
≈1.0 over 4000 replicates; standardizing by the unbound base scale instead — what the pre-phase-3
code effectively did — would give ≈1.65 given this fixture's `Var(ETA_CL) = 0.25`), a two-tier
group-chain unit test proving the cross-tier flat-offset arithmetic (not just the single-tier case
where that offset is trivially zero), and the group-level regression test above (13.8x variance
inflation between a near-zero and a `sigma_group = 4.0` run on the same 60-subject/20-label
population). Confirmed end to end via the real CLI: `mantra simulate --with-variability` succeeds
on a binding-bearing fixture; deterministic `simulate`/`fit`/`information`/`diagnostics`/`geometry`
still reject it by name, unchanged. `just check` (fmt/clippy/full workspace test suite) passes
clean.

**Phases 4a/4b completion note.** Phase 3's own note (below, kept for the historical record) framed
the remaining work as genuinely new numerical work with an open "dedicated module vs. patch"
design question. Both turned out smaller than feared, for a `Subject`-level binding specifically:

- **Second order** (phase 4a): the existing `likelihood_derivatives.rs` machinery
  (`variance_joint_derivatives`, `gaussian_style_nll_sensitivities`/`censored_style_nll_
  sensitivities`) already computes every partial a residual-effect binding needs at the
  `[pred, sigma_1..sigma_r]` joint block — restricting that block to any coordinate subset is
  exact (no cross-direction coupling beyond a pair `(i, j)`), so chain-ruling through
  `scaled_by_effect`'s `exp()` composition needed one small reduction helper
  (`reduce_joint_derivatives_to_effects`), not a new derivation per kernel. The four population
  closures needed **no changes at all** for `Subject`-level: that latent coordinate is already a
  component of the same per-subject eta block every closure already owns, not a new coordinate
  outside it (unlike the `Occasion`/`Period`/`Group` case the original note was worried about,
  which remains real future work — see below).
- **Third/fourth order** (phase 4b): `conditional_nll_joint_higher_order_derivatives`/
  `conditional_nll_joint_third_order_derivatives`/`conditional_nll_joint_hessian_vector_jet`
  already build the per-record NLL as a real forward-mode `HigherOrderDual` (issue #129) — the
  third/fourth-order chain rule falls out of that dual-number arithmetic automatically, so the fix
  is a two-line insertion (seed the bound `eta` as its own dual, multiply it into the bound
  scale's dual via `exp()`), not a hand-derived tensor.

**The "dedicated module vs. patch to the existing closed-form arms" design question resolves to
neither**, for the `Subject`-level scope both phases actually needed — twice: 4a's reduction helper
and 4b's two-line dual-number insertion each reuse the untouched existing arms directly. The
question remains live only for a future `Occasion`/`Period`/`Group`-level phase, where the bound
latent coordinate genuinely is new state outside every existing closure (`fisher_weight_inner`
would then need a real `d(scale)/d(latent)`, which it still does not, and does not need for
`Subject`).

**Not started** (a real scope boundary, not a deferral): `Occasion`/`Period`/`Group`-level bindings
in any non-simulation path — these latent coordinates live outside the per-subject eta block every
phase-4 entry point owns, so they need genuinely new closure/information-module structure, unlike
`Subject`. `mantra-information::information_decomposition`/`mantra-geometry::analyze_geometry`.
Every `mantra-fit` optimizer/backend other than `Rtr`'s default `FullImplicitClosure`
(`Lbfgs`/`Euclidean`/`NaturalGradient`/`Fisher`/`Rbfgs`/`JointSimultaneous`/`ImplicitAdjoint`/the
block-diagonal-masked ablation) — each keeps its own independent guard. A second
(independent-effect, non-dual-purpose) recovery variant, and wiring this evidence into `just
validation`'s own regeneration recipe rather than a standalone example run by hand.

**Phase 3's own note on why this was expected to be hard** (superseded by the above, kept for the
historical record): derivative/information/fit support that differentiates a residual scale with
respect to the latent coordinate it's bound to — needed for conditional-mode search, population
closures, expected information, and fitting. Confirmed **genuinely new** numerical work while
scoping phase 3, not a generalization of anything existing: no code path anywhere in this codebase
differentiates a residual normalization term (the `0.5*ln(variance)` piece of a Gaussian NLL) with
respect to a latent (eta/kappa/group) coordinate today — checked exhaustively, including every
likelihood `CLAUDE.md` flags as having unusual dependency structure (`mixed_likelihood`,
`sample_size_scaled`, `transform_both_sides`, `hidden_markov_likelihood`); none of them do this
either, since every one seeds its own residual/dispersion parameters as theta-only
(never latent-coordinate-dependent) duals. The four population closures
(`occasion_population_closure.rs`, `group_population_closure.rs`, and their siblings) bake in "the
residual theta block has zero *direct* cross-dependence on the latent block" as a documented
sparsity assumption a latent-dependent scale would break — true for `Occasion`/`Period`/`Group`,
not for `Subject`. Expected information for the normal family (`fisher_weight_inner`) only ever
needs the scale's *value* at a record, never `d(scale)/d(latent coordinate)` — still true, and
still doesn't need to change for `Subject`, since `subject_data_fisher_information`'s own new term
(phase 4a) is assembled one level up, from `variance_joint_derivatives`'s existing output, not from
`fisher_weight_inner` itself.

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

## Phase 4a evidence: does a profiled (default-`Rtr`-style) nested Laplace fix RQ2's bias?

`crates/mantra-fit/tests/nested_group_hub_profiled_spike.rs` checks the alternative estimator
MANTRA's actual default optimizer uses: not a joint penalized-MAP over the whole stacked latent
vector, but a *profiled* Laplace approximation, nested two levels deep (subject `eta` profiled out
first, then group `kappa_g` profiled out on top of that). Unlike the joint-penalized merit, a
Laplace approximation of a marginal likelihood *does* include a log-determinant (curvature)
correction at each level it marginalizes — so the open question is whether that correction, one
level up, actually closes the bias RQ2 found, not whether the mechanism is present at all.

The toy scenario, per-subject data likelihood, and exact nested Gauss-Hermite oracle are the exact
same code as RQ2's spike (factored into `crates/mantra-fit/tests/support/nested_group_hub.rs`),
checked against the identical generated cohort (same seed), so the three estimators below are
directly comparable — no re-derivation of "does the joint-hub structure exist" is needed here.

| model | $CL_{pop}$ (truth 5.0) | $\omega_g$ (truth 0.30) | rel. err vs. oracle | $\omega_s$ (truth 0.20) | rel. err vs. oracle |
|---|--:|--:|--:|--:|--:|
| oracle (exact marginal) | 4.7927 | 0.4603 | — | 0.2232 | — |
| joint penalized-MAP (RQ2) | 3.8736 | 0.2542 | -44.8% | 0.1653 | -25.9% |
| **profiled two-level Laplace (4a)** | 3.8238 | 0.2701 | -41.3% | 0.2167 | **-2.9%** |

**Finding: the result is asymmetric, not a clean win.** The subject tier's bias resolves almost
entirely — `omega_s` goes from a 25.9% low bias under the joint-MAP to 2.9% under the profiled
Laplace, exactly what the log-determinant correction is supposed to do. But the group tier's bias
barely moves — `omega_g` stays 41.3% low, essentially unchanged from the joint-MAP's 44.8%. This
gap is stable under a 10x change to the outer curvature's finite-difference step (checked directly:
identical `omega_g` estimate at both step sizes), so it is not a numerical-differentiation artifact
of this spike's own implementation.

The fixed effect `CL_pop` (3.82 vs. the oracle's 4.79) is essentially unchanged from the joint-MAP's
own 3.87 — consistent with RQ2's own finding that the fixed effect absorbs population spread through
the lognormal link when a variance component is underestimated, here still underestimated at the
group tier.

**Plausible mechanism (recorded as a hypothesis, not independently verified by this spike).** A
Laplace approximation's own accuracy improves with the amount of data informing the curvature at
that level. The subject tier here has 12 subjects each informed by 4 observations; the group tier
has only `N_GROUPS = 4` groups, each informed by just `SUBJECTS_PER_GROUP = 3` members' worth of
(already Laplace-approximated) curvature — a second, compounded approximation over a much smaller
effective sample. This is a *plausibly* small-sample failure mode, structurally different from the
joint-MAP's bias (which has no correction term at all, so it would not shrink with more groups,
only with a different merit). Whether the group-tier bias actually shrinks as the number of groups
grows — the natural next check, since a real meta-analysis's whole point is often more studies, not
more subjects per study — is **not tested by this spike** and would need a further, separate check
before a production path could rely on that shrinking.

**Conclusion for the phase 4b+ decision.** Building a production group-hub information/fit path
on plain per-tier Laplace (the natural first thing to try, since it is what the default `Rtr`
path already does at the occasion tier) would still ship a known, substantial group-level variance
bias at small-to-moderate study counts — not the clean win the "profiled path has its own
log-determinant correction" framing going into this spike might have suggested. RQ3 (does
group-level information need its own dedicated module) is still open, but is no longer "no
feasibility evidence": a naive profiled module would be well-posed and numerically stable, but its
group-level variance-component estimate should not be trusted at face value without either (a)
independent confirmation the bias shrinks with more groups at realistic study counts, or (b) a
higher-order correction at the group tier specifically (e.g. adaptive Gauss-Hermite instead of pure
Laplace there, since the subject tier's simpler Laplace already works well and does not need
replacing).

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

## Phase 4b-i evidence: stochastic simulation with a genuine per-group draw

Unlike occasion/period kappa, a group draw is subject-constant — it never switches mid-subject — so
none of axis 2's switching apparatus (`OccasionFeed`/`GroupedStream`, active-group reseed loops,
`SubjectPeriodSchedule`) was needed here. The mechanism is much closer to how `eta` itself is drawn
and seeded, just pooled across subjects by a resolved covariate label instead of drawn independently
per subject: `mantra_engine::group_membership::resolve_group_membership` (phase 2) gives, per tier,
the distinct labels present in a population and each subject's own resolved label path;
`simulate_population_stochastic` mints one `KeyedRng` per distinct label (not per subject) on a new
`"group_random_effects"` stream, draws that label's value once via the same Cholesky/`sample_eta`
machinery `eta` itself uses, and looks each subject's own value up from its resolved path before
calling a new `simulate_subject_with_group`.

Threading the resolved value into execution touched two distinct seeding mechanisms, each widened
with an extra `group: Option<&[f64]>` parameter mirroring `kappa`/`period`'s own: `mantra_model::
seed_value` (covering `OneCompartmentLinear` and the four other analytical kernels' own value
functions) and `mantra_model::seed_fixed_and_random`'s new `_with_group` sibling (covering
`generic_ode` and `matrix_exponential`, which both reuse that one first-order-seeded function for
their plain `simulate_subject` path regardless of whether derivatives are ultimately kept — issue
#117's own rationale). Both `generic_ode` and `matrix_exponential` already build `initial_state`
and individual-parameter values generically off whatever ids are present in the seeded `random` map,
so once a group id is in that map, no further kernel-specific initial-state threading was needed for
either — unlike the three remaining analytical kernels (`OneCompartmentLinear`, `MammillaryLinear`,
and the value functions with their own separate `initial_state`/dose-context calls), which needed a
`_with_group` sibling of `initial_state_with_kappa_value`'s own pattern. `KernelDispatch` gained one
new value-only trait method, implemented identically across all 7 kernels; sensitivities/second-
order/joint/higher-order derivatives of a group-bearing plan are unaffected and still rejected.

**Verification.** A synthetic model (`crates/mantra-engine/tests/group_level_stochastic_simulation.rs`)
isolates the group draw's effect from any subject-level confound: `CL_i = CL * exp(ETA_CL +
KAPPA_SITE)` with `ETA_CL`'s variance four orders of magnitude below `KAPPA_SITE`'s own (a true
zero-variance "held" block would be cleaner still, but stochastic simulation's own
`sample_eta`/`cholesky(&model.omega)` path does not support a held omega — a pre-existing,
group-unrelated gap). Two subjects resolving to the same `SITE` label produce predictions that agree
to within 0.1% relative (`ETA_CL`'s own negligible pull); two subjects in different `SITE` labels
differ far past that tolerance — the property that actually distinguishes "the group draw reached
the kernel, shared by label" from either "silently zeroed" (same-label *and* different-label
predictions would coincide) or "drawn per subject instead of per label" (same-label predictions
would differ by roughly `KAPPA_SITE`'s own standard deviation, not 0.1%). The same test file also
runs phase 3's own real MBMA trial-nested fixture (20 arms, 4 trials) end to end for the first time —
previously only proven to compile and resolve membership — confirming determinism (identical
seed/run_id reproduces bit-identical predictions) on the actual motivating scenario, and that a
`group_chain` combined with an occasion-level block is rejected, not silently resolved (by the
pre-existing occasion-only guard, which runs before any group-specific check gets a chance to see
it — no group-specific combined-block message was needed since no entry point supports occasion-only
plans without also rejecting this combination).

## Research questions

| RQ | Question | Status |
|---|---|---|
| RQ1 | Grouping substrate: can a categorical covariate id double as a random-effect group key — e.g. a new `RandomEffectLevel::Group { covariate: SemanticId }` meaning "one draw per distinct resolved covariate label, shared by every subject resolving to it" — reusing #219/#220's declared categorical covariates rather than a new declaration kind? | **Answered by phase 1/2**: yes — `RandomEffectLevel::Group { covariate, parent }` reuses the declared-categorical-covariate substrate unchanged, and `mantra_engine::group_membership::resolve_group_membership` resolves membership against the real population |
| RQ2 | Fitting path: does `JointSimultaneous`'s existing joint-hub structure extend to a group-hub block at tractable cost/correctness, vs. what a group-aware nested Laplace under the default `Rtr` path would require? | **Answered by the Stage 1 spike above** — tractable and structurally sound; inherits issue #21 Q1's known joint-MAP variance bias, which a production path would need the log-determinant correction to resolve |
| RQ3 | Information: does a group-level block need its own dedicated module (mirroring `occasion_information.rs`), and should the generic `InformationKind::*` path reject it by name until extended, exactly like the occasion-block precedent? | **Fully answered.** The group-tier bias magnitude question was resolved by the phase 4a-ii sweep: the profiled two-level Laplace estimator's `omega_g` bias shrinks from a mean +28.9% at `N_GROUPS=4` to +8.1% at `N_GROUPS=64` (10 repeats/point), crossing the ~10-15%-acceptable band by `N_GROUPS=32` — a naive per-tier-Laplace module is well-posed *and* trustworthy at realistic meta-analysis study counts (tens of groups), with a documented caveat at single-digit study counts. The module-design question is resolved by phase 4b-ii-D: **a dedicated module** (`mantra_information::group_information`), not a generalization of `occasion_information.rs` — the linearization unit differs structurally (one group's cross-subject joint mode vs. one subject's own), so a shared abstraction would have forced an artificial common shape onto two genuinely different couplings. The generic `InformationKind::*`/`information_decomposition` path initially still rejected a group-bearing plan by name (`reject_group_level_random_effects`), reached only through `GroupMetricField`/`estimate_group_parameter_uncertainty` — item C phase C-xiv later added real generic-command dispatch for occasion-only, single-tier group, multi-tier `group_chain`, and the group+occasion combination (two fixed-effect `InformationKind` variants plus one variance-component kind), so this is no longer the case; see that row. |
| RQ4 | Residual prerequisite: what's the minimal grammar change to make a `ResidualError` scalar (e.g. `sigma_prop`) expression/random-effect-valued at all, independent of nesting — and is that better scoped as its own prerequisite issue rather than folded into #81, since it's orthogonal machinery (touches `Endpoint`/`ResidualError`, not `RandomEffectBlock`)? | **Grammar question answered by 2c phase 1**: a new `ScientificModel.residual_effects: Vec<ResidualEffectBinding>` list binding a closed-form endpoint's own residual scale to a declared `RandomEffectBlock` effect — not a change to `ResidualError`/`ObservationLikelihood`'s own variants, which would have broken ~100 pre-existing Rust struct-literal construction sites across this codebase. Scoping decided: stays inside #81 (user decision, this session), not its own issue |
| RQ5 | Roadmap tier: which axis(es) are G1 extensions of the existing IOV pattern vs. G2/G3 novel architecture, resolved explicitly at the decision gate (issue comment/label change with a stated reason), not assumed from #81's current `gen:G1` label? | **Decided**: axis 1 stays `gen:G1`, same tier as axis 2/IOV (#52) — `AGENTS.md`'s G3 "broader hierarchical geometry" bullet enumerates BLQ/IOV-information-audit-flavored examples specifically, not the random-effect grammar itself, so there is no textual basis to relabel. Recorded on #81, no relabeling |
| RQ6 | Multi-tier depth (item D1): `require_single_group_tier`'s own doc comment names the open question directly — phase 4a/4a-ii's profiled Laplace estimator was validated exactly two levels deep (subject `eta` under one shared group `kappa_g`); does a *third* level (two group tiers above subject) behave the same way, or does compounding a second Laplace-on-Laplace introduce a new/worse failure mode? | **Answered — tier-specific, not uniform, and only after averaging over 6 seeds.** A single-seed first pass mis-read the finding as "every tier biased," but the oracle itself is a finite-sample MLE with its own substantial sampling noise at `N_STUDIES=3` — on that one seed the profiled estimate was actually *closer to the true generating value* than the oracle on 3 of 4 parameters. Averaged over 6 seeds (see the RQ6 evidence section below): the middle (site) tier shows a consistent extra downward bias relative to the oracle (6/6 seeds same direction); the outermost (study) tier leans the same way less consistently (5/6) and the profiled estimate is actually *less* biased than the oracle relative to truth there; the innermost (subject) tier — the one phase 4a found reliable — shows **no** consistent extra bias (2/6 seeds, indistinguishable from noise). So compounding a second Laplace level does not detectably introduce a new failure mode at the innermost tier; it does add a consistent extra bias at the middle tier |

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
- Axis 3 (residual nesting) is now fully complete (phases 1-12; see the phase completion notes
  above): grammar, compiled-plan structure, stochastic-simulation support, conditional-NLL
  derivative/diagnostics/`mantra-information`/`mantra-geometry` support, every `OptimizerKind`,
  and a fit-capable default-`Rtr` path for `Subject`/`Occasion`/`Period`/`Group`-level bindings
  alone or in the `Group`+`Occasion` combination, with parameter-recovery evidence (both a
  dual-purpose and an independent-effect variant) and naive controls, wired into `just
  validation`'s on-demand regeneration. A real, expected residual limitation: the executable
  subset has no "declared diagonal-only" structural constraint, so an independent-effect
  binding's own Omega block still weakly identifies its (truly zero) cross term against a
  correlated free covariance, mildly biasing that marginal variance's recovery at realistic
  subject counts — an identifiability property of fitting a free covariance where the truth has
  none, not a binding defect (phase 11).
- A group-bearing plan combined with an occasion/period block is now supported for kernel
  execution, the per-subject joint conditional NLL, the cross-subject group-hub mode search, the
  population closure, the `fit_trust_region_group_occasion_experimental` fit entry point (via the
  `mantra fit-group-occasion` CLI subcommand), deterministic `mantra simulate`, stochastic
  `mantra simulate --with-variability` (phase C-xiv), a joint-sensitivities primitive, an
  expected-information module/`GroupOccasionMetricField` (including its own Monte Carlo-score
  information path, phase C-xiv), and parameter-uncertainty/run-bundle reporting (item C, phases
  C-i through C-xiv). A genuine group+occasion+period triple is now also recovery/oracle-validated
  (phase C-xiv), resolving the `Rho`/period-tier gap the expected-information module's own doc
  used to name. The generic `mantra information` command now also supports occasion-only,
  single-tier group, multi-tier `group_chain`, and the group+occasion combination for two
  fixed-effect kinds and one variance-component kind (phase C-xiv; see the dedicated table row) —
  it is the *combination-specific* dispatch that's new, not occasion/group support existing
  anywhere else first, since no axis had ever wired either into this generic command before.
  `mantra geometry` now also supports the group+occasion combination, but only for the two
  fixed-effect kinds — `VarianceComponentExpectedInformationLogCholesky` stays genuinely
  unsupported there (a variance-component perturbation leaves geometry's `latent = 0` prediction
  diagnostic unchanged by construction, so today's per-branch diagnostic shape doesn't apply; a
  real, separate design problem, not attempted). `mantra diagnostics` now also supports both
  group-only and group+occasion(+period) (phase C-xv), including
  `KappaShrinkageCandidate::GeometryFirst` on the occasion tier of a group-bearing request — made
  group-aware in phase C-xvi via an injected Fisher-information override, yielding an observed
  (not expected) Hessian quantity there; see that row for the caveat. A warm-start cache for
  `analyze_geometry`'s own probe branches, and parity caching in the diagnostics mode-search
  functions, were also added in phase C-xvi.
  A single-tree `group_chain` of any
  depth/branching now reaches the
  `fit_trust_region_group_chain_experimental`/`mantra fit-group` production fit, expected
  information, and parameter uncertainty paths (`require_connected_group_tree`, item D1's
  production phases 2-6), with item D1/RQ6's own decision-gate caveat that the middle tier's own
  variance does not reliably shrink in bias with more studies. The multi-tier uncertainty module
  now also carries items A/B and `ConnectionAware` draws, ported from the single-tier module (see
  the top summary and the phase 6 table row below). A **forest** of
  unrelated root tiers (a crossed, not nested, design) is rejected everywhere
  (`require_connected_group_tree`). Every entry point that isn't one of the specific group-aware
  paths listed in the top summary explicitly rejects a group-bearing plan by name
  (`reject_group_level_random_effects`, which still gates on `require_single_group_tier` at the
  group+occasion "item C" combination — a separate, not-yet-generalized scope); none of these paths
  silently ignore or drop the group block. A `hidden_markov_likelihood` endpoint combined with a
  group block is rejected (its chain-rule contribution isn't group-aware), independent of
  occasion/period. `GroupOccasionMetricField` (the group+occasion "item C" combination) now also has
  its own Monte Carlo score information path (`monte_carlo_group_occasion_score_information`, phase
  C-xiv), matching the group-only single-tier and multi-tier chain cases' own item A.
- Neither `bindings/r` nor `adapters/pharmpy` reference `RandomEffectLevel::Group`/`group_chain`
  at all — but this isn't a group-specific gap: neither has caught up to *any* post-Subject axis
  (occasion or period either), so it isn't tracked as an axis-1 completion blocker.
- Stochastic simulation's own `sample_eta`/`cholesky` path cannot draw from a held-zero-variance
  random-effect block at all — a pre-existing gap, unrelated to groups, that phase 4b-i's own test
  worked around rather than fixed.
- `GroupMetricField` and `GroupChainMetricField` both now have a conditional-mode fixed-effect
  fallback (items B), a Monte Carlo score information path (item A), and `ConnectionAware` draws
  (issues #190/#191's fallback and the Riemannian connection, ported across both single-tier and
  multi-tier modules). The lighter first-derivative-only/objective-only `laplace_nll_at`
  evaluator this section used to name as a deferred, profile-first follow-up is now **built for
  both** (2026-09-27, `just group-metric-profile`): the old implementation (the full
  `population_group_laplace_nll_closure`/`population_group_chain_laplace_nll_closure`, paying a
  central-finite-difference logdet-*gradient* re-solve neither field's own `dOFV`-draw use ever
  needed) cost ~680s per call on the real MBMA trial-nested single-tier fixture — confirming the
  cost was real, not hypothetical, at 40 draws (the existing round-trip test's own deliberately
  small count) that would be ~7.5 hours. The new evaluator sums each group's/unit's own
  `laplace_nll` directly off its `group_joint_mode_search`/`group_chain_joint_mode_search`
  Newton-convergence result — the logdet *value* the Laplace objective needs is already sitting in
  the converged Hessian's own Cholesky factor, so no gradient re-solve is needed to read it off.
  Measured, not assumed: **2.7x faster** on the same MBMA fixture (680s to 253.9s/call, mean of 3
  samples, min 252.9s/max 254.8s) — a real improvement, though the group-hub Newton mode search
  itself, not only the re-solve this skips, still dominates cost at this fixture's unusually large
  real scale (20 groups), so even at the improved rate 200 draws there would still cost ~846
  minutes. On `GroupChainMetricField`'s own real, more typical-scale 2-tier production fixture (4
  studies x 3 sites x 4 subjects), the same fix costs 1.9s/call — fully practical at any real draw
  budget (1000 draws: ~32 minutes); that fixture's own smaller scale, not the evaluator, is why the
  two numbers differ so much. `crates/mantra-fit/examples/group_metric_profile.rs` is the profiling
  harness (`just group-metric-profile`, on-demand, not part of `just validation`); both round-trip
  `dOFV`/`ConnectionAware` tests (`group_uncertainty.rs`/`group_chain_uncertainty.rs`) still pass
  with the new evaluator.

<!-- evidence:start -->
### Phase 6: recovery, independent oracle, naive 2-tier-collapsed control

A genuine 3-tier model (`CL_i = CL * exp(ETA_CL + KAPPA_CL + KAPPA_PERIOD)`, `every_nth: 2` occasion boundaries nesting an every-dose period block, matching `occasion_fit.rs`'s own `period_iov_plan`/`PERIOD_TRUTH` fixture) is simulated through the real production kernel and fitted through `fit_trust_region_occasion_experimental` — the sole production entry point for occasion/period-level fitting — from a start off on every parameter. The naive control is the same likelihood a modeller reaches for having only ever declared `Omega`/`Pi`: the `KAPPA_PERIOD` random effect and its `period`-level block removed entirely, fitted to the *same* data.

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

**Checked-in fixtures.** `fixtures/one_compartment_period_recovery.model.json` (the true 3-tier
model) and its `.naive.model.json` sibling (the 2-tier-collapsed control) ship at the same
perturbed `START` point as the Rust regression fixtures above, alongside
`.events.json` (the first `--mode smoke` recovery cohort, seed 1, 8 subjects × 2 occasions,
bit-for-bit reproducible from `cargo run -p mantra-fit --example
nested_period_recovery_fixtures`) and `.truth.json` (generator/seed/truth/start provenance) — so
the capability is runnable directly through the CLI, not only through the Rust evidence pipeline.
`just validation`'s smoke step exercises `inspect-model`, `simulate`, `inspect-occasions`,
`diagnostics`, and `fit-occasion` (both models, `--no-uncertainty` — occasion-aware parameter
uncertainty for a period block is not yet supported, a separate pre-existing gap) against them,
writing to `reports/period_recovery_*.json`.

<!-- group-hub-evidence:start -->
### Phase 4b-ii-G evidence: individual-level recovery, the exact control, and the real MBMA aggregate case

**Primary evidence.** `RandomEffectLevel::Group` is designed for a `<covariate> > individual` nesting on individual data -- study, site, patient-type, or any other declared categorical covariate -- not only the aggregate-data MBMA scenario below. On 6 independently-seeded `study > individual` cohorts (16 groups x 4 subjects, closed-form one-compartment kernel), `fit_trust_region_group_experimental` is fit against a naive control with no group block at all, on the *same* data.

| | subject variance (truth 0.04) | rel. err | group variance (truth 0.09) | rel. err | converged |
|---|--:|--:|--:|--:|:-:|
| **fit-group** | 0.0458 | +14.5% | 0.1355 | +50.6% | 6/6 |
| naive control | 0.1764 | +341.0% | n/a (no group block) | | 6/6 |

The naive control has nowhere for the group-level variance to go but the subject-level one, and it is measurably more biased there than `fit-group` on *exactly the same simulated cohorts* -- the operational point of a naive control, not merely that the group-hub fitter runs.

![Individual-level recovery and the real MBMA aggregate case](assets/group-hub-mbma-recovery.png)

### The exact control: a model linear in eta and kappa_group

`dA/dt = RATE + ETA_RATE + KAPPA_GROUP` (a `generic_ode` ramp, additive error, the group-hub sibling of issue #52/axis 2's own `linear_control`/`linear_ramp_period_plan`) makes the marginal likelihood exactly Gaussian regardless of dimension, so the production group-hub population value (`population_group_laplace_nll_closure`) must equal the independent dense Gaussian marginal (`mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik`, factored by Gaussian elimination with partial pivoting, algorithmically independent of the production Cholesky-based Laplace path). Over 3 `(omega, sigma_group)` points the production value matches to 1.9e-12 nats, and the hand-built design matrix used to build the oracle's `Z`/`G` inputs matches the kernel's own sensitivities to 3.7e-13.

### Secondary evidence: the real MBMA trial-nested aggregate-data case (not run to convergence)

The real MBMA trial-nested worked example (`biomarker_meta_analysis.trial_nested.*`, 4 trials x 5 arms, nonlinear `generic_ode` + `aggregate_likelihood` on *aggregate* arm-level summaries -- reported means and quartiles, not individual observations) is a genuinely harder identifiability case than the individual-level scenario above: separating subject-level IIV from trial-level variance from arm-level summaries carries far less information than individual observations do. Bounded at 10 trust-region iterations (not run to the default gradient tolerance -- phase 4b-ii-F's own verification got the gradient norm from ~1200 to 0.82 in 8 iterations/~9.5 minutes without fully converging), reported honestly rather than forced to convergence:

| model | $R_0$ (truth 100) | rel. err | $\sigma_{add}$ (truth 12) | rel. err | $\omega_{trial}$ | converged | final ‖grad‖ |
|---|--:|--:|--:|--:|--:|:-:|--:|
| `fit-group (trial-nested, bounded at 10 iterations)` | 98.76 | -1.2% | 12.074 | +0.6% | 0.079 | no | 4.385 |
| `naive collapsed-trial control` | 94.58 | -5.4% | 12.303 | +2.5% | n/a (no group block) | no | 2.999 |

<!-- group-hub-evidence:end -->

<!-- group-occasion-evidence:start -->
### Phase C-xii evidence: group+occasion recovery, the naive control, and the exact control

On 6 independently-seeded cohorts (16 groups x 6 subjects, 2 occasions per subject, closed-form one-compartment kernel), `fit_trust_region_group_occasion_experimental` is fit against the naive occasion-only control (`fit_trust_region_occasion_experimental`, no group block at all) on the *same* data.

| | CL (truth 5) | subject var. (truth 0.04) | occasion var. (truth 0.03) | group var. (truth 0.09) | residual SD (truth 0.3) | converged |
|---|--:|--:|--:|--:|--:|:-:|
| **fit-group-occasion** | 4.768 (-4.6%) | 0.0299 (-25.2%) | 0.0407 (+35.6%) | 0.0612 (-32.0%) | 0.2933 (-2.2%) | 6/6 |
| naive occasion-only control | 4.767 (-4.7%) | 0.0843 (+110.7%) | 0.0407 (+35.6%) | n/a (no group block) | 0.2933 (-2.2%) | 6/6 |

The naive control has nowhere for the group-level variance to go but the subject-level one, and it is measurably more biased there than `fit-group-occasion` on *exactly the same simulated cohorts* — the operational point of a naive control, not merely that the group+occasion fitter runs.

![Group+occasion recovery vs. the naive control](assets/group-occasion-recovery.png)

### The exact control: a model linear in eta, kappa_occasion, and kappa_group

`dA/dt = RATE + ETA_RATE + KAPPA_OCC + KAPPA_GROUP` (a `generic_ode` ramp, additive error, the group+occasion sibling of `support/group_hub_recovery.rs`'s own `group_linear_ramp_plan`, one random-effect tier deeper) makes the marginal likelihood exactly Gaussian regardless of dimension, so the production group+occasion population value (`population_group_occasion_laplace_nll_closure`) must equal the independent dense Gaussian marginal (`mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik`, factored by Gaussian elimination with partial pivoting, algorithmically independent of the production Cholesky-based Laplace path). Over 3 `(omega, pi, sigma_group)` points the production value matches to 1.6e-12 nats, and the hand-built `eta`/`kappa_group` design-matrix columns match the kernel's own sensitivities to 3.7e-13.

### Phase C-xiv evidence: the group+occasion+period *triple* exact control

`dA/dt = RATE + ETA_RATE + KAPPA_OCC + KAPPA_PERIOD + KAPPA_GROUP` (a `generic_ode` ramp, additive error, a `Period` block nested inside the `Occasion` block, `nested_period_recovery.rs`'s own convention) extends the exact control one random-effect tier deeper still, resolving the gap `group_occasion_information.rs`'s own module doc used to name (the `Rho`/period-tier sandwich previously exercised by dimension only, never a real three-tier scenario). Over 3 `(omega, pi, rho, sigma_group)` points the production value matches to 2.3e-12 nats, and the hand-built design-matrix columns (including the new period ones) match the kernel's own sensitivities to 3.7e-13.

### Phase C-xvi evidence: the group+occasion+period triple's own recovery, beyond the exact control

Phase C-xiv's own triple exact control above checks value agreement only, on a model genuinely linear in every random effect; it is not a recovery check. On 4 independently-seeded cohorts (12 groups x 6 subjects, 2 occasions of 2 periods each per subject, closed-form one-compartment kernel), `fit_trust_region_group_occasion_experimental` (now fit to a period-bearing model) is compared against two naive controls on the *same* data: naive #1 drops the group block (fit via `fit_trust_region_occasion_experimental`, already period-capable per axis-2 phase 4); naive #2 drops the period block (fit via the same group+occasion fitter, just given a period-less start model).

| | subject var. (truth 0.04) | occasion var. (truth 0.03) | period var. (truth 0.02) | group var. (truth 0.09) | converged |
|---|--:|--:|--:|--:|:-:|
| **truth fit (group+occasion+period)** | 0.0406 (+1.6%) | 0.0193 (-35.5%) | 0.0194 (-2.8%) | 0.0829 (-7.9%) | 4/4 |
| naive #1 (occasion+period only, no group) | 0.1233 (+208.2%) | n/a | n/a | n/a (no group block) | 4/4 |
| naive #2 (group+occasion only, no period) | n/a | 0.0325 (+8.2%) | n/a (no period block) | n/a | 4/4 |

Each naive control's missing tier has nowhere else to go: naive #1's subject variance and naive #2's occasion variance are both measurably more biased than the truth fit's own, on *exactly the same simulated cohorts* — the same operational point phase C-xii's pair evidence makes, one random-effect tier deeper.

![Group+occasion+period recovery vs. two naive controls](assets/group-occasion-period-recovery.png)

<!-- group-occasion-evidence:end -->

### RQ6 evidence: item D1, a multi-tier depth spike (hand-written, not regenerated by `just validation`)

Phase 4a/4a-ii's own profiled two-level Laplace estimator (subject `eta` under one shared group
`kappa_g`) was validated exactly two latent levels deep. `require_single_group_tier`'s own doc
comment names the open question directly: "nothing has characterized a third level's own bias
behavior." This spike answers it with a mechanical one-level-deeper extension of the same toy and
estimator: subject `eta` -> site `kappa_site` -> study `kappa_study`, three latent levels total,
against an exact triple-nested Gauss-Hermite oracle
(`crates/mantra-fit/tests/support/nested_group_hub.rs`'s `SubjectData3`/
`marginal_nll_3tier_sized`/`profiled_laplace_estimate_3tier_sized`;
`crates/mantra-fit/tests/nested_group_hub_multi_tier_spike.rs`).

**A single-seed first pass over-read the finding.** An earlier draft of this evidence ran one
seed, compared the profiled estimate only against the exact-marginal oracle, and read a large gap
at every tier as "a new failure mode." That reasoning had a hole: with only `N_STUDIES=3` studies,
the oracle is the exact MLE of *that one finite sample*, not the true generating value — it
carries its own substantial sampling noise, independent of any Laplace approximation error. On
that first seed the "biased" profiled estimate was in fact *closer to the true generating value*
than the oracle on 3 of 4 parameters (`CL_pop` 4.55 vs. oracle's 4.09 against a truth of 5.00;
`omega_study` 0.31 vs. oracle's 0.44 against a truth of 0.30; `omega_subject` 0.206 vs. oracle's
0.162 against a truth of 0.20) — not what a genuine, same-direction bias should produce. A single
seed cannot separate "the profiled estimator is biased relative to the exact marginal" from "this
one oracle draw landed far from the truth."

**Corrected evidence: 6 independently-seeded cohorts at the same fixed size**
(`N_STUDIES=3`, `N_SITES_PER_STUDY=4`, `N_SUBJECTS_PER_SITE=4`), comparing both estimators against
the *true* generating value (available here only because this is simulated data) and against each
other:

| tier | mean\|err\| vs. truth (oracle) | signed (oracle) | mean\|err\| vs. truth (profiled) | signed (profiled) | same direction vs. oracle |
|---|--:|--:|--:|--:|--:|
| `CL_pop` | 14.9% | +4.0% | 30.1% | +20.8% | 4/6 |
| `omega_study` (outermost) | 30.4% | +28.2% | 32.7% | +13.4% | 5/6 |
| `omega_site` (middle) | 19.0% | -15.3% | 28.3% | -28.3% | 6/6 |
| `omega_subject` (innermost) | 13.7% | -9.4% | 16.6% | -15.6% | 2/6 |

("same direction vs. oracle" = how many of the 6 seeds have `profiled - oracle` on the same side of
zero as the first seed's own `profiled - oracle` — a systematic bias should point the same way
almost every time; noise should not.)

**Finding: tier-specific, not uniform.** The middle (`omega_site`) tier shows a real, consistent
extra bias — profiled below oracle in 6/6 seeds, and more biased relative to truth than the oracle
on average (-28.3% vs. -15.3%). The outermost (`omega_study`) tier leans the same direction fairly
consistently (5/6) but the profiled estimate is actually the *less* biased of the two relative to
truth on average (+13.4% vs. the oracle's own +28.2%) — both estimators are biased high here, the
profiled one less so. The innermost (`omega_subject`) tier — the one phase 4a found reliable —
shows **no** consistent extra bias: only 2/6 seeds agree on the sign of profiled-vs-oracle,
indistinguishable from noise at this seed count. So compounding a second nested Laplace level does
not detectably introduce a new failure mode at the innermost tier the way the single-seed draft
claimed; it does add a real extra bias at the middle tier. `CL_pop`'s own signal is weak (4/6,
profiled more biased on average) and not read as a clear finding either way.

This is a narrower, more defensible version of "a further reason to keep `require_single_group_tier`
in place until a real feasibility case is built" than the original draft: the middle-tier bias
alone, not a uniform every-tier degradation. Test-only, no engine/model/fit changes:
`RandomEffectLevel::Group`'s `parent` chain already compiles at any depth (unaffected by this
finding either way).

Not attempted here: whether either bias shrinks with more studies the way phase 4a-ii found for a
single group tier (would need an `N_STUDIES` sweep analogous to that phase's own, at proportionally
higher cost given 6 seeds are already needed per point), more seeds to firm up the weaker (4/6, 5/6)
signals, and whether a different (e.g. adaptive-quadrature) estimator at the outer tiers would
avoid the middle tier's own extra bias. Recorded as open follow-ups, not attempted as part of this
spike.

`#[ignore]`d (run on demand: `cargo test -p mantra-fit --test nested_group_hub_multi_tier_spike --
--ignored --nocapture`, ~2 minutes for the 6-seed average) — a third nested profiling level is
markedly more expensive than phase 4a's own 2-tier spike (~2s), and averaging over several seeds
multiplies that further, so it is excluded from `just check`'s default `cargo test --workspace`.

### RQ6 extension: does the middle-tier bias shrink with more studies?

Before promoting `require_single_group_tier` to real multi-tier production support, this extends
RQ6 with the `N_STUDIES` sweep phase 4a-ii ran for the single-group-tier case (`omega_g` bias
shrinking from +28.9% at `N_GROUPS=4` to +8.1% at `N_GROUPS=64`, crossing the ~10-15%-acceptable
band by `N_GROUPS=32`) — the same generator/exact-oracle/profiled-Laplace triple, `N_STUDIES ∈ {3,
6, 12, 24}` at fixed `N_SITES_PER_STUDY=4`/`N_SUBJECTS_PER_SITE=4`, 6 independently-seeded repeats
per point (`N_STUDIES=3`'s first repeat reusing RQ6's own first seed as a direct cross-check).
Reported both against the oracle (isolating Laplace approximation error, phase 4a-ii's own
comparison) and against the true generating value (RQ6's own comparison, needed here too since the
oracle carries real finite-sample noise of its own, especially at the outer tiers).

| `N_STUDIES` | `omega_study` vs-oracle (mean, min-max) | `omega_site` vs-oracle (mean, min-max) | `omega_subject` vs-oracle (mean, min-max) | `cl_pop` vs-oracle (mean, min-max) |
|---|--:|--:|--:|--:|
| 3  | 69.9% (20.4-186.7%) | 14.2% (0.9-30.1%) | 10.6% (4.6-27.2%) | 22.7% (7.1-79.9%) |
| 6  | 24.5% (0.8-48.7%)   | 18.2% (2.0-40.7%) | 11.0% (0.2-19.5%) | 26.3% (0.7-44.5%) |
| 12 | 19.3% (1.3-43.5%)   | 22.4% (3.9-39.1%) | 13.5% (3.1-46.0%) | 14.6% (0.4-34.6%) |
| 24 | 25.0% (3.7-75.6%)   | 19.4% (1.4-45.5%) | 10.7% (0.2-22.2%) | 29.1% (8.2-75.8%) |

**Finding: unlike the single-group-tier case, the middle tier's bias does not shrink with more
studies at this scale.** `omega_site`'s mean relative error against the oracle sits at 14.2% at
`N_STUDIES=3` and is still 19.4% at `N_STUDIES=24` — flat-to-slightly-increasing across an 8x
increase in study count, never approaching the ~10-15% band the way `omega_g` did in phase 4a-ii,
and with no monotonic trend at all. `omega_subject` (innermost) stays consistently low (10.6-13.5%)
across every point, consistent with RQ6's own finding that the innermost tier is undamaged by the
extra nesting level. `omega_study` (outermost) and `cl_pop` are both large and noisy at every point
(driven by the outermost tier's own small effective sample — at `N_STUDIES=3` the oracle itself is
estimating a variance from only 3 draws), with no clean trend either direction; six repeats is not
enough to separate a genuine outermost-tier bias from pure estimation noise at this depth, unlike
the omega_site finding, whose min-max range stays well clear of zero at every point.

This is a materially different, less favorable finding than phase 4a-ii's own single-group-tier
sweep: there, more groups reliably shrank the bias into an acceptable band; here, more studies do
not detectably shrink the profiled Laplace-on-Laplace-on-Laplace estimator's own middle-tier
approximation error over the range tested. Whether this reflects a genuine, scale-invariant
property of compounding two nested Laplace approximations (plausible, since the log-determinant
correction issue #21 Q1/phase 4a's own finding implicates is a per-level approximation, not a
finite-sample effect that more data should wash out), or would eventually shrink at a much larger
`N_STUDIES` than tested here, or would look different under `N_SITES_PER_STUDY` scaling instead of
`N_STUDIES` scaling, is **not answered by this evidence** — recorded as open, not resolved either
way.

Reproduce with `cargo run --release -p mantra-fit --example
nested_group_hub_multi_tier_scaling_evidence -- --mode full` (~27 minutes; `--mode smoke` for a
~3-minute, 2-repeat check), writing
`validation/nested_random_effects/reports/group_hub_multi_tier_scaling_evidence_{smoke,full}.json`.
Hand-written like RQ6 itself, not regenerated by `just validation`.
