# Optimizer-plumbing consolidation (issue #231)

Issue #231 gives the mechanical, cross-cutting parts of `mantra-fit` one owner each: the coordinate
layout, the optimizer catalog and capability table, the population-fit run context and Armijo search,
the trust-region controller, and the metric/uncertainty orchestration. It is a refactor. The scientific
algorithms, defaults, thresholds and estimates are not supposed to move, and this directory holds the
evidence that they did not.

## The invariance gate

`just consolidation-invariance <baseline-rev>` builds two copies of the code on this machine — the
baseline commit, in a git worktree under `target/`, and the working tree — runs every fit path in both,
and compares the results **byte for byte**:

- `crates/mantra-fit/examples/fit_characterization.rs` writes one document per case holding the whole
  serialized result (fitted model, objective, convergence flag, iteration trace with rejection reasons
  and evaluation counts, boundary diagnostics, subject failures) or the error text. It covers all eight
  `OptimizerKind`s, the two experimental RTR variants, the occasion, group, group+occasion and
  group-chain fitters, and the five uncertainty reports with affine and connection-aware draws.
- `validation/scripts/consolidation_invariance.py` adds the CLI surface: the `--help` text of every fit
  command and the stdout, stderr, exit status and output file of `fit`, `fit-occasion`, `fit-group` and
  `fit-group-occasion`, including the rejection paths.

Every case also runs at 1 and 4 threads inside one build and the two documents must agree, which
extends the fit-level thread-count invariance check from two optimizers to every path.

There is no committed snapshot of floating-point output. `exp`, `ln` and `pow` come from the platform
`libm`, so exact floats are a property of one machine; two builds on the same machine is the comparison
that means "the refactor changed nothing". `reports/invariance.json` records, per case, a SHA-256 of
each side and nothing else.

A commit that is *meant* to change behavior (the defect fixes listed below) declares the cases it
alters with `--expect '<pattern>'`. The gate then fails if any other case differs, and also if a
declared pattern matches nothing, so a fix that silently does nothing is caught as well.

### Latest run

<!-- invariance-table:begin -->
Baseline `ef2009c480` against dirty working tree on `ef2009c480`: **255 of 255 cases byte-identical**.

| Case group | Cases | Identical | Differing |
|---|---:|---:|---:|
| `backend` | 16 | 16 | 0 |
| `base` | 27 | 27 | 0 |
| `canonicalize` | 8 | 8 | 0 |
| `cli/fit` | 7 | 7 | 0 |
| `cli/fit-group` | 1 | 1 | 0 |
| `cli/fit-group-occasion` | 1 | 1 | 0 |
| `cli/fit-occasion` | 1 | 1 | 0 |
| `cli/help` | 7 | 7 | 0 |
| `failures` | 24 | 24 | 0 |
| `fixed-metric` | 16 | 16 | 0 |
| `generic-ode` | 8 | 8 | 0 |
| `group` | 1 | 1 | 0 |
| `group-chain` | 1 | 1 | 0 |
| `group-occasion` | 1 | 1 | 0 |
| `held` | 8 | 8 | 0 |
| `iov-lumped` | 8 | 8 | 0 |
| `mixture` | 24 | 24 | 0 |
| `occasion` | 5 | 5 | 0 |
| `predictor` | 16 | 16 | 0 |
| `rejected-occasion` | 8 | 8 | 0 |
| `stopping` | 56 | 56 | 0 |
| `uncertainty/eta-only` | 3 | 3 | 0 |
| `uncertainty/group` | 2 | 2 | 0 |
| `uncertainty/group-chain` | 2 | 2 | 0 |
| `uncertainty/group-occasion` | 2 | 2 | 0 |
| `uncertainty/occasion` | 2 | 2 | 0 |
<!-- invariance-table:end -->

### What the cases exercise

| Group | Fixture | Arms |
|---|---|---|
| `base` | `validation/basic` simple oral model, 8 subjects | 8 optimizers at 0, 1 and 6 iterations; intrinsic-Hessian RTR; cross-block-masked RTR; adaptive-curvature RTR |
| `stopping` | same; the occasion, period, group, group+occasion and group-chain cohorts | every optimizer and latent fitter under four stopping configurations: run to convergence, a loose gradient tolerance, a start that already satisfies the gradient test, and a loose plateau tolerance |
| `predictor` | same | 8 optimizers under both eta-predictor modes |
| `fixed-metric` | same | 8 optimizers under both non-default fixed-effect metrics (four are the pinned rejection) |
| `backend` | same | 8 optimizers under the full-implicit-closure and implicit-adjoint Laplace gradient backends |
| `held` | same, with `simple_initial.held-request.json` | 8 optimizers |
| `failures` | `validation/error-handling` mixed population (one subject fails) | 8 optimizers, failures captured with and without retry, and uncaptured (the error) |
| `iov-lumped` | `fixtures/one_compartment_oral_iov_lumped` | 8 optimizers |
| `canonicalize` | simple oral model with `Ka` re-declared `nonnegative` | 8 optimizers; the square chart that `canonicalize_fixed_coordinates` exists for |
| `mixture` | `validation/population_mixture` two-class model, simulated population | 8 optimizers with fixed weights, fitted weights, and fitted weights with the eta predictor |
| `generic-ode` | `validation/transit_absorption` population, first 8 subjects | 8 optimizers (the quasi-Newton family resolves to the adjoint backend here) |
| `rejected-occasion` | `fixtures/one_compartment_oral_iov_formulation` | 8 optimizers; the dispatcher's rejection text |
| `occasion` | same fixture, and the `nested_random_effects` period fixture | 4 inner treatments; period block |
| `group`, `group-occasion` | `fixtures/one_compartment_iv_bolus_group_*` | the two single-tier fitters |
| `group-chain` | `tests/support/group_chain.rs` three-tier cohort | the chain fitter |
| `uncertainty/*` | fits of the above | eta-only (also with held parameters), occasion, group, group+occasion, group-chain; affine and connection-aware draws with dOFV |

Short iteration budgets never converge, so the `stopping` group is what characterizes the gradient
test, each optimizer's plateau rule, the already-converged trace entry and R-BFGS's deferred exit. The
two-subject IOV fixture stalls at the minimum radius under every stopping configuration (which
characterizes that exit); the period cohort is the occasion fit that reaches the other two.

### The gate fails when the code changes

Each row is one deliberate one-line change to the baseline, rebuilt and run against the unmodified
outputs. Every one is detected; the ones a single case catches are caught by the `stopping` group.

| Mutation | Cases that differ |
|---|---:|
| Descent Armijo budget 20 → 3 trials | 1 of 24 `natural-gradient` cases |
| BFGS plateau threshold halved | 1 of 24 `bfgs` cases |
| R-BFGS plateau threshold halved | 1 of 24 `rbfgs` cases |
| RTR plateau step gate `1e-5` → `1e-9` | 1 of 56 `stopping` cases |
| Group plateau rule made absolute | 1 of 4 `stopping/group` cases |
| Group-chain plateau rule made absolute | 2 of 7 `group-chain` cases |
| Group+occasion plateau rule made absolute | 1 of 7 `group-occasion` cases |
| Trust-region shrink factor 0.25 → 0.3 | 18 of 21 `group*` cases |
| `joint_norm` drops the residual block | 21 of 24 `natural-gradient` cases |
| Group-chain dOFV scale 2 → 2.5 | 2 of 2 `uncertainty/group-chain` cases |

Limits. The `canonicalize` case declares the domain that needs canonicalizing but does not prove a
step crossed zero, so the reflection itself may not be exercised. Hidden-Markov (Monte Carlo metric),
multi-endpoint, residual-effect-binding and large-scale fits are not in this gate; they stay covered at
tolerance, not bitwise, by `just check`, `just check-heavy` and `just validation`.

## Change fan-out before and after the consolidation

What had to be edited, at the baseline and now, for four routine extensions.
[`docs/extending-optimizers.md`](../../docs/extending-optimizers.md) and
[`docs/extending-parameter-blocks.md`](../../docs/extending-parameter-blocks.md) are the guides.

| Extension | Edits required before | Edits required now |
|---|---|---|
| Add a public optimizer | the `OptimizerKind` variant and `FromStr` arm (`mantra-fit/src/lib.rs`); the dispatch arm; the CLI `value_parser` literal (`mantra-cli/src/main.rs`); four hand-written all-optimizer arrays in `lib.rs` tests and two in `tests/`; seven benchmark/profile example tables; one CLI test list; `bench_optimizers.py` and six colour/label/linestyle dictionaries in the two optimizer plot scripts (a missing key raises); three occasion/group/residual-binding guards repeated in the new entry point | the variant and its `OptimizerSpec` (`catalog.rs`); the dispatch arm, which the compiler demands (`dispatch.rs`); the fitter itself, on `FitRunContext` and the shared search or controller. The CLI values, default, help and `mantra optimizers` follow the catalog. The conformance table, the benchmark tables and the scaling verifiers refuse to run until the optimizer is included or excluded by name |
| Add a coordinate block | the `JointCoordinates` struct; about ten struct literals; `to_vec`, `with_vec`, `to_theta_order_vec`, `block_lengths`; `step_joint`, `joint_norm`, `joint_dot`; `read_coordinates`, `apply_coordinates`; three theta-order slicing copies in `lib.rs`, two in `rtr.rs`, a `chart_to_theta` in each of `occasion_fit.rs`, `group_fit.rs`, `group_occasion_fit.rs`, and `joint_simultaneous.rs`'s inverse; two metric-assembly offset tables | the `ParameterBlockKind` variant and its place in the two orders (`coordinates.rs`); reading and applying it (`chart.rs`); its metric block. Every permutation, range, norm and inner product follows the layout |
| Add an optimizer capability restriction | a validator call in each affected entry point (which optimizers call it *is* the capability); the hand-written list inside the error text; the CLI flag's doc comment | one field on `OptimizerSpec` and one validator the dispatcher calls (`capabilities.rs`); the optimizer list in the message is generated |
| Add a latent-treatment fit and uncertainty path | a new trust-region loop (six existing copies), a new metric field (five), a new uncertainty pipeline (five), a new CLI arm with its own request builder and bundle block | a `LatentClosure` (or `TrustRegionProblem`) for the fit; a metric field with the two adapter macros; the structure's own request/report types, guards and fit qualification around `uncertainty_pipeline`; the CLI arm |

## The group-family plateau rule, measured under both rules

The group, group+occasion and group-chain fitters end a fit on a *relative* objective plateau with
no step gate: an accepted step that changes the objective by at most
`objective_tolerance * (1 + |objective|)` while the gradient norm is inside
`gradient_tolerance * plateau_gradient_multiplier`. RTR, the intrinsic comparator and the occasion
fitter use an *absolute* change below `objective_tolerance`, a step shorter than `1e-5`, and the
same gradient bound; the occasion fitter moved to it under issue #246, where the relative rule
stopped along a flat valley at start-dependent objectives. The consolidation keeps both rules, as
`PlateauRule::RelativeToAcceptedObjective` and `PlateauRule::AbsoluteWithStepGate`. Whether the
group family should move is a decision, not a refactor, so it is measured here and left unchanged.

`just plateau-rule-study` runs every test and evidence suite that reaches a group fitter under
both rules, from a pinned worktree with `plateau_rule_study.patch` applied (an environment switch
for the rule and one log line per fit; no production code reads either). Fits are paired across
the two runs by their initial objective and dimension.

<!-- plateau-study:begin -->
Measured at `e2c40cbb2b5cde8b39a86fce6e7954a7e7f36ac1` (the three group fitters on the shared controller, behavior unchanged) with the study patch applied. *Relative* is what ships today.

| Suite | Outcome (relative) | Outcome (absolute) | Fits | Converged (rel / abs) | Iterations (rel / abs) | Fits ending elsewhere | Objective shift, abs − rel (min … max) | Largest coordinate shift | Largest gradient norm at stop (rel / abs) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `tests/group_fit` | 4 passed, 0 failed | 2 passed, 2 failed | 3 | 3 / 1 | 79 / 115 | 3 | -8.86e-05 … -4.73e-09 | 0.03943 | 0.005473 / 0.01354 |
| `tests/group_hub_recovery` | 2 passed, 0 failed | 2 passed, 0 failed | 1 | 1 / 1 | 35 / 35 | 0 | 0 … 0 | 0 | 6.44e-04 / 6.44e-04 |
| `tests/group_occasion_fit` | 4 passed, 0 failed | 2 passed, 2 failed | 3 | 2 / 0 | 802 / 830 | 2 | -1.21e-04 … -1.92e-08 | 0.01934 | 0.009552 / 0.01056 |
| `tests/group_occasion_recovery` | 4 passed, 0 failed | 4 passed, 0 failed | 3 | 3 / 3 | 130 / 158 | 3 | -8.80e-07 … -1.80e-07 | 5.80e-04 | 0.00921 / 0.003913 |
| `tests/group_chain_fit` | 5 passed, 0 failed | 5 passed, 0 failed | 5 | 3 / 2 | 805 / 870 | 3 | -1.01e-04 … -1.43e-07 | 0.02081 | 0.06439 / 0.06439 |
| `tests/group_chain_uncertainty` | 9 passed, 0 failed | 9 passed, 0 failed | 8 | 5 / 2 | 1517 / 1670 | 5 | -1.01e-04 … -1.43e-07 | 0.02081 | 0.06439 / 0.06439 |
| `cli/fit_group_occasion_cli` | 6 passed, 0 failed | 6 passed, 0 failed | 3 | 3 / 3 | 75 / 96 | 3 | -4.72e-05 … -4.72e-05 | 2.475 | 8.12e-04 / 7.02e-06 |
| `evidence/fit_characterization (group cases)` | ran | ran | 42 | 22 / 18 | 560 / 754 | 12 | -0.2586 … -2.73e-05 | 7.082 | 109 / 109 |
| `evidence/group_hub_mbma_recovery (smoke)` | ran | ran | 2 | 2 / 2 | 49 / 49 | 0 | 0 … 0 | 0 | 8.05e-04 / 8.05e-04 |
| `evidence/group_occasion_recovery (smoke)` | ran | ran | 6 | 6 / 6 | 229 / 291 | 6 | -3.96e-06 … -1.80e-07 | 0.00136 | 0.00921 / 0.003913 |
| `evidence/group_uncertainty_monte_carlo` | ran | ran | 201 | 200 / 200 | 4398 / 5744 | 200 | -2.03e-06 … -1.76e-09 | 9.18e-04 | 0.2998 / 0.2998 |

Across all suites: 277 fits; 250 report convergence under the relative rule, 238 under the absolute rule; 237 end at a different point. How each rule stopped: relative — 27 on the iteration budget, 10 on the gradient tolerance, 240 on the plateau rule; absolute — 39 on the iteration budget, 37 on the gradient tolerance, 201 on the plateau rule.

![Group-family fits under either plateau rule](reports/plateau_rule_study.png)
<!-- plateau-study:end -->

What the pairs show:

- **The absolute rule never ends higher.** Every fit that ends at a different point ends at a lower
  objective under it. In the recovery and Monte Carlo suites the difference is small (at most
  `1.2e-4` in the objective and `0.04` in a coordinate); the large shifts are in the
  characterization harness's deliberately loose stopping configurations, where the relative rule
  stops at gradient norms above 1.
- **It stops at a smaller gradient.** Among plateau stops, the median gradient norm is `5.8e-3`
  under the relative rule and `3.5e-4` under the absolute rule; 37 fits reach the primary gradient
  tolerance instead of 10.
- **A flat direction is where the relative rule stops early.** The three `fit_group_occasion_cli`
  fits differ by `4.7e-5` in the objective and by 2.5 in one coordinate: the same valley issue #246
  recorded for the occasion fitter.
- **It costs iterations.** 22% more in total (8,679 to 10,612), and 12 fits that report
  convergence under the relative rule exhaust their budget under the absolute rule; none go the
  other way. Four tests fail for that reason alone, each on `assert!(result.converged)` inside a
  fixed budget: `fit_converges_and_recovers_every_parameter_closer_to_truth_than_the_perturbed_start`
  in `group_fit` and in `group_occasion_fit`, `fits_a_group_level_residual_effect_binding`, and
  `fits_a_subject_level_residual_effect_binding`. The recovery suites (`group_hub_recovery`,
  `group_occasion_recovery`, `group_chain_fit`, `group_chain_uncertainty`) pass under both rules.

## Divergences found between the copies

Mapping the copies before merging them turned up differences that are behavior, not style. The
refactor keeps each one, as a named per-optimizer policy value. Those marked **defect** are fixed in
their own commits, each with a test that fails before the fix and a declared `--expect` pattern.

| Where | Difference | Disposition |
|---|---|---|
| Armijo search | 20 trials in the descent family, 25 in BFGS/L-BFGS/R-BFGS | kept |
| Plateau rule, line search | descent: signed decrease, `<=`, pre-step gradient norm; BFGS: absolute change; R-BFGS: relative, strict `<`, next-point Riemannian norm, deferred by one trace entry | kept |
| Plateau rule, trust region | RTR, intrinsic and occasion use an absolute tolerance with a step gate; group, group+occasion and group-chain use the relative rule the occasion fitter left under #246 | kept as a named `PlateauRule`; **measured under both rules** above, decision open |
| Gradient norm | Euclidean in descent and BFGS, Riemannian in R-BFGS and RTR | kept |
| `max_iterations = 0` | descent and BFGS never test the gradient; R-BFGS and RTR do | kept |
| BFGS plateau exit | leaves the loop before recording the final accepted evaluation's subject failures | **defect**, fixed; no observable change (the closing evaluation re-captures the same failures), so no test can fail before it |
| R-BFGS transport failure | stops after committing the step's trace and caches but without adopting the stepped model | **defect**, fixed; the transport only fails on a factor that has just factorized, so no input reaches it and no test can fail before it |
| Trial counter | R-BFGS and the experimental intrinsic-Hessian RTR never count trial evaluations | **defect**, fixed (changes the `evaluations.trial` counts of every `rbfgs` and `rtr-intrinsic` case, nothing else) |
| Trial counter, other fitters | `joint-simultaneous` and the occasion/group fitters do not instrument their trial evaluations at all | kept |
| `joint_norm`, `joint_dot`, `block_lengths` | omit the group covariance block (and `block_lengths` the mixture weights); latent, because every caller that reaches them has those blocks empty | **defect**, fixed (`4d92073d`; no reachable case changes) |
| Group-chain uncertainty | labels connection-aware draws "affine" in provenance | **defect**, fixed (changes `uncertainty/group-chain/connection-aware`'s `draw_approximation`) |
| CLI `--optimizer` | rejects six spellings the library accepts; two flag descriptions (`--eta-predictor`, `--held-request`) contradict the library | **defect**, fixed (changes `cli/fit/unadvertised-alias`, `cli/help/fit`) |
| Evaluation counters | only `fit_with_optimizer` resets the thread-local counters, so a fitter called directly reports earlier work on the thread in its first trace entry | **defect** (found by this harness), fixed; the harness already reset them per case, so no case changes |
