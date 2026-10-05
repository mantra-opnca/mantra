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
Baseline `a6bbc88d74` against dirty working tree on `a6bbc88d74`: **254 of 255 cases byte-identical**; declared intentional differences: 1.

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
| `uncertainty/group-chain` | 2 | 1 | 1 |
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

## Change fan-out before the consolidation

What had to be edited, at the baseline, for four routine extensions. The "after" column is filled in
when the issue closes.

| Extension | Edits required before | After |
|---|---|---|
| Add a public optimizer | the `OptimizerKind` variant and `FromStr` arm (`mantra-fit/src/lib.rs`); the dispatch arm; the CLI `value_parser` literal (`mantra-cli/src/main.rs`); four hand-written all-optimizer arrays in `lib.rs` tests and two in `tests/`; seven benchmark/profile example tables; one CLI test list; `bench_optimizers.py` and six colour/label/linestyle dictionaries in the two optimizer plot scripts (a missing key raises); three occasion/group/residual-binding guards repeated in the new entry point | — |
| Add a coordinate block | the `JointCoordinates` struct; about ten struct literals; `to_vec`, `with_vec`, `to_theta_order_vec`, `block_lengths`; `step_joint`, `joint_norm`, `joint_dot`; `read_coordinates`, `apply_coordinates`; three theta-order slicing copies in `lib.rs`, two in `rtr.rs`, a `chart_to_theta` in each of `occasion_fit.rs`, `group_fit.rs`, `group_occasion_fit.rs`, and `joint_simultaneous.rs`'s inverse; two metric-assembly offset tables | — |
| Add an optimizer capability restriction | a validator call in each affected entry point (which optimizers call it *is* the capability); the hand-written list inside the error text; the CLI flag's doc comment | — |
| Add a latent-treatment fit and uncertainty path | a new trust-region loop (six existing copies), a new metric field (five), a new uncertainty pipeline (five), a new CLI arm with its own request builder and bundle block | — |

## Divergences found between the copies

Mapping the copies before merging them turned up differences that are behavior, not style. The
refactor keeps each one, as a named per-optimizer policy value. Those marked **defect** are fixed in
their own commits, each with a test that fails before the fix and a declared `--expect` pattern.

| Where | Difference | Disposition |
|---|---|---|
| Armijo search | 20 trials in the descent family, 25 in BFGS/L-BFGS/R-BFGS | kept |
| Plateau rule, line search | descent: signed decrease, `<=`, pre-step gradient norm; BFGS: absolute change; R-BFGS: relative, strict `<`, next-point Riemannian norm, deferred by one trace entry | kept |
| Plateau rule, trust region | RTR, intrinsic and occasion use an absolute tolerance with a step gate; group, group+occasion and group-chain use the relative rule the occasion fitter left under #246 | kept, then **measured under both rules** for a decision |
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
