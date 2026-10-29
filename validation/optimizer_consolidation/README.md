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
  `fit-group-occasion` (issue #231; since issue #185 the three structured commands are `mantra fit` on
  an occasion-, group- or group- and occasion-level plan), including the rejection paths.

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
Baseline `6df42ebe73` against dirty working tree on `cb049d8fe6`: **254 of 255 cases byte-identical**; declared intentional differences: 1.

| Case group | Cases | Identical | Differing |
|---|---:|---:|---:|
| `backend` | 16 | 16 | 0 |
| `base` | 27 | 27 | 0 |
| `canonicalize` | 8 | 8 | 0 |
| `cli/fit` | 7 | 7 | 0 |
| `cli/fit-group` | 1 | 1 | 0 |
| `cli/fit-group-occasion` | 1 | 1 | 0 |
| `cli/fit-occasion` | 1 | 1 | 0 |
| `cli/help` | 7 | 6 | 1 |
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

<!-- latest-note:start -->
This run (`6df42ebe73` against `cb049d8fe6`) declares 1 pattern (`cli/help/fit`) and 1 case differs: `cli/help/fit`. Every other one of the 255 cases is byte-identical.
<!-- latest-note:end -->

### The whole of issue #231

<!-- whole-issue:start -->
Baseline `396331aa15` against a dirty working tree on `1773f84326` (`reports/invariance_36bc1432.json`, the run recorded when the issue's last stage landed): **208 of 255 cases byte-identical**, and the 47 that differ are every intentional change at once:

| Cases | What differs | Commit |
|---:|---|---|
| 24 | R-BFGS (20) and intrinsic-Hessian RTR (4): `evaluations.trial` in the iteration trace, and nothing else | `c1a57233` |
| 20 | group, group+occasion and group-chain fits, the uncertainty reports computed at those fits, and the `fit-group` / `fit-group-occasion` CLI cases: the log-determinant curvature estimate and the shared plateau rule | `0fab6436` |
| 2 | `--help` text: the `optimizers` subcommand and the corrected `fit` flag descriptions | `79b7b3d2`, `1e866fb8` |
| 1 | a library optimizer spelling the CLI used to reject is now accepted | `1e866fb8` |
<!-- whole-issue:end -->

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

The gate is only evidence if a wrong implementation moves some case. The `stopping` group exists so
that a change to a plateau rule or a stopping test has a case that reaches it: short iteration
budgets never converge, so without it the gradient test and each optimizer's plateau rule would not
be exercised. A campaign of deliberate one-line changes to the baseline is in History.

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
stopped along a flat valley at start-dependent objectives. The consolidation first kept both
rules as a named policy value and measured the group family under each; that measurement is this
section, and what it led to is the next one.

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

<!-- plateau-reading:start -->
- **The absolute rule never ends higher.** Every fit that ends at a different point ends at a lower
  objective under it. In the recovery and Monte Carlo suites the difference is small (at most
  `1.2e-4` in the objective and `0.04` in a coordinate); the large shifts are in the
  characterization harness's deliberately loose stopping configurations, where the relative rule
  stops at gradient norms as large as 109.
- **It stops at a smaller gradient.** The median gradient norm at stop, over all 277 fits, is
  `6.5e-3` under the relative rule and `3.8e-4` under the absolute rule; 37 fits reach the primary gradient
  tolerance instead of 10.
- **A flat direction is where the relative rule stops early.** The 3 `fit_group_occasion_cli`
  fits differ by `4.7e-5` in the objective and by 2.5 in one coordinate: the same valley issue #246
  recorded for the occasion fitter.
- **It costs iterations.** 22% more in total (8,679 to 10,612), and 12 fits that report
  convergence under the relative rule exhaust their budget under the absolute rule; none go the
  other way. 4 tests fail under it, each on `assert!(result.converged)`:
  `fit_converges_and_recovers_every_parameter_closer_to_truth_than_the_perturbed_start` in
  `group_fit` and in `group_occasion_fit`, `fits_a_group_level_residual_effect_binding`, and
  `fits_a_subject_level_residual_effect_binding`. The recovery suites (`group_hub_recovery`,
  `group_occasion_recovery`, `group_chain_fit`, `group_chain_uncertainty`) pass under both rules.
<!-- plateau-reading:end -->

### Why the fits stalled, and the change made

Raising the budgets did not make those failing tests pass, so the stopping rule was not the cause.
At the point where the group+occasion fit stalled, the closure gradient agreed with central finite
differences of the objective and did not depend on the log-determinant step or the mode tolerance,
but the model Hessian's diagonal in the Omega, Pi and Sigma_group directions disagreed with the
objective's finite-difference curvature there in magnitude and, in two directions, in sign.

The gradient is right and the quadratic model is wrong. The group closures return the Hessian of
the conditional term only; the curvature of the `0.5 log det` term is missing, and in the variance
directions that is most of the curvature and its sign. The model mispredicts, the radius settles
small, and the fit descends slowly. The relative rule read that as a plateau; the absolute rule
correctly did not. The occasion fitter had the same defect and fixed it under #246 with a
symmetric-rank-one secant estimate of that curvature, built from the change of the log-determinant
gradient over accepted steps.

The group, group+occasion and group-chain fitters now carry the same estimate
(`trust_region::IdentityMetricProblem`), and every trust-region fitter stops on one rule; the
relative rule is gone. This is the one change in issue #231 that alters fitted values.

With the estimate, the perturbed-start and residual-binding fits of `group_fit` and
`group_occasion_fit`, and the run-to-convergence cases of the characterization harness for the
group, group+occasion and group-chain fitters, stop on the gradient tolerance or the shared absolute
plateau rule inside the budget (the earlier stops, and their iteration counts, gradient norms and
objectives, are in the History section). At a short fixed budget the two paths are simply
different, and neither is converged.

Every group test and recovery suite passes on its original iteration budget. The two
perturbed-start tests now also assert that the fit stops inside its gradient tolerance, which the
earlier fits did not.

One thing the lower optimum shows: on the group+occasion fixture (4 groups) it has the group
variance going to zero, where the earlier fit stopped short of that and reported convergence (the
two estimates are in the History section). That is a
boundary estimate on a small fixture, not a change in what the fitter can recover; the recovery
evidence below is regenerated under the new fits.

## Divergences found between the copies

Mapping the copies before merging them turned up differences that are behavior, not style. The
refactor keeps each one, as a named per-optimizer policy value. Issue #263 made the plateau form,
the trust-region step gate, acceptance ratio and radius bounds and the Armijo constants declarable per call
(`FitConfig::stopping`, `docs/extending-optimizers.md`); an undeclared policy is every row below, unchanged. Those marked **defect** are fixed in
their own commits, each with a test that fails before the fix and a declared `--expect` pattern.

| Where | Difference | Disposition |
|---|---|---|
| Armijo search | 20 trials in the descent family, 25 in BFGS/L-BFGS/R-BFGS | kept |
| Plateau rule, line search | descent: signed decrease, `<=`, pre-step gradient norm; BFGS: absolute change; R-BFGS: relative, strict `<`, next-point Riemannian norm, deferred by one trace entry | kept |
| Plateau rule, trust region | RTR, intrinsic and occasion use an absolute tolerance with a step gate; group, group+occasion and group-chain used the relative rule the occasion fitter left under #246 | measured under both rules above; the cause was missing log-determinant curvature in the group fitters' model, **fixed**, and the group family moved to the shared rule (changes every group fit) |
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

## History

- 2026-10-05 (`36bc1432`): the invariance run of the whole of issue #231 against the harness
  baseline (`396331aa`) was recorded as the page's latest run; it is kept as
  `reports/invariance_36bc1432.json` and read in the section above, and `reports/invariance.json`
  now holds the latest gate run (issue #276, #283).
- 2026-10-05 (`0fab6436`, issue #231): the group, group+occasion and group-chain fitters took the
  log-determinant curvature estimate and the shared plateau rule. Before: budget-raising did not
  help (one test needed 123 iterations instead of 60, two ended in a collapsed trust region at a
  gradient norm of about `2e-4` against a `1e-4` tolerance, one had not converged after 3,000
  iterations); at the stall the model Hessian's diagonal in the Omega, Pi and Sigma_group
  directions was 1.74, -3.59, -0.149 against finite-difference curvatures of 7.63, 6.15, 0.0152, the
  closure gradient agreed with finite differences to about `1e-6`, and the radius settled near
  `1e-3` with about `5e-6` descent per iteration. Fits, before and after: `group_fit` perturbed
  start 35 of 60 iterations (relative plateau, gradient norm `5.5e-3`) then 19 (gradient tolerance,
  `2.8e-5`); residual bindings: relative plateau then 10 (`1.9e-6`) and 25 then 17 (`3.7e-5`);
  `group_occasion_fit` perturbed start about 370 of 400 (relative plateau, gradient norm about
  `1e-2`, objective 19.0626) then 36 (gradient tolerance `9.0e-5`, objective 19.0598); its
  subject-level residual binding then 24, absolute plateau (step `9.5e-7`). Characterization
  run-to-convergence cases, iterations, gradient norm, objective, before then after:
  `stopping/group` 22, `5.5e-4`, -7.333451 then 33, `8.3e-6`, -7.333475; `stopping/group-occasion` 25,
  `8.1e-4`, -7.333431 then 34, `8.9e-6`, -7.333474; `stopping/group-chain` 40 (budget, not
  converged), `0.63`, 59.496544 then 15, `2.6e-6`, 59.485250. At 12 iterations `cli/fit-group` was
  at -6.96 and is at -6.52, `cli/fit-group-occasion` was at -6.97 and is at -7.05. The group+occasion
  fixture's group variance stopped at `3.3e-4` and went to `5.6e-6`. These were test and harness
  outputs, not reports; see git history at `0fab6436`.
- 2026-10-05 (`396331aa`, issue #231): a hand-run campaign of ten deliberate one-line changes to the
  baseline, each rebuilt and run against the unmodified outputs; each moved at least one case, and
  the ones a single case caught were caught by the `stopping` group. The changes: the descent Armijo
  budget 20 to 3 trials; the BFGS plateau threshold halved; the R-BFGS plateau threshold halved; the
  RTR plateau step gate `1e-5` to `1e-9`; the group, the group-chain and the group+occasion plateau
  rules made absolute; the trust-region shrink factor 0.25 to 0.3; `joint_norm` dropping the residual
  block; the group-chain dOFV scale 2 to 2.5. The per-change counts were not recorded in a report; see
  git history at `396331aa`.
- 2026-10-05 (`0fab6436`, issue #231): on the group+occasion fixture (4 groups) the other five
  estimates agreed between the earlier and the lower optimum to about three significant figures; see
  git history at `0fab6436`.
