# Population mixture / N-cohort models (issue #175)

This layer validates `population_mixture`, a population-level finite mixture over K discrete subject
classes in which a subject's marginal Laplace NLL sums (in log-space) each class's own
conditional-mode evaluation, weighted by that class's mixing probability; and
`gauss_hermite_cohort`, a convenience sugar that discretizes one or more continuous log-normal random
effects into a Gauss-Hermite "N-cohort" population (a `population_mixture` whose classes sit at the
exact quadrature nodes with the exact quadrature weights, desugared at compile time), following
Krzyzanski 2026, *Cohort population analysis of sparse data*, JPKPD
([`refs/Krzyzanski-2026-Mixture.pdf`](../../refs/Krzyzanski-2026-Mixture.pdf)). The evidence has to
show that the class-marginalized derivatives, every optimizer's wiring and the weight-simplex chart
actually separate classes that exist, and do not invent separation where there is none.

**MANTRA has no NONMEM integration and does not reproduce NONMEM's FOCE/IMP/SAEM estimation
methods.** Where this directory echoes the cited paper's comparison of those methods against cohort
estimation, it substitutes MANTRA's own default continuous-Omega `Rtr` population fit as the
reference estimator (see "Study I reproduction").

## Status

| Capability | Status |
|---|---|
| Grammar/compiler (`population_mixture`, `mixture_select`/`mixture_condition`, `gauss_hermite_cohort` desugaring) | Complete |
| Point evaluation/reporting (class-marginalized `evaluate_subject_seeded`, `mantra classify`, simulation) | Complete |
| Fitting: `Rtr`, `Bfgs`, `Lbfgs`, `Euclidean`, `Rbfgs`, `NaturalGradient`, `Fisher` (`FullImplicitClosure` backend) | Complete |
| Fitting: `Bfgs`/`Lbfgs`/`Rtr` under the `ImplicitAdjoint` gradient backend | Complete (`Bfgs`/`Lbfgs` gradient-only; `Rtr` additionally via `PopulationMixtureLaplaceHessianVectorOperator`, a Louis'-identity rank-K matrix-free Hessian-vector operator) |
| `eta_predictor` (`AcceptedStep`/`AcceptedStepAndLineSearch`) on all seven profiled optimizers, `MixtureWeights::Fixed` | Complete: each class's own `d(eta_hat)/d(theta)` is reused independently per class, with a cross-outer-iteration per-class mode cache (`mixture_information.rs`'s doc comment), through one shared closure branch, `full_gradient_with_sensitivities` |
| `eta_predictor` + `MixtureWeights::Fit`, all seven profiled optimizers | Complete: the weight block has no `d(eta_hat)/d(theta)` (envelope theorem), but its `d+w`-sized gradient/Hessian is carried through `full_gradient_and_hessian_with_sensitivities`/`full_gradient_with_sensitivities`, and the weight coordinates are stripped before any per-class predictor lookup |
| Per-class rho-test seeding | Complete: each class's trial-candidate evaluation warm-starts from its own predicted/last-accepted mode, not one seed blended across classes (`MixtureModeCache`, threaded into `evaluate_population_with_predicted_seed`/`evaluate_subject_seeded_mixture`, every optimizer's rho-test/line-search call site and `finalize_result`'s final re-evaluation) |
| `JointSimultaneous`, `MixtureWeights::Fixed` and `Fit` | Complete (see below) |
| Fisher/expected information for `MixtureWeights::Fit`'s weight block | Complete (BHHH/empirical-score metric, `mixture_weight_bhhh_metric`) |
| Uncertainty-aware simulation for a fitted mixture (`ObservedLaplaceHessian` metric) | Complete |
| `ExpectedBlockProduct` uncertainty metric for a mixture plan | Complete: fixed/Omega/residual via the Monte Carlo score-outer-product estimator `monte_carlo_metric` (the profiled optimizers' fitting metric for a mixture plan); weight block via `mixture_weight_bhhh_metric` |
| Validation evidence: checked-in `fixtures/` (including a standalone `MixtureWeights::Fit` fixture) and the dense, sparse and combined (`mixed`) Study I designs | Complete |

**`JointSimultaneous` with fitted weights.** The weight-simplex hub block
(`combine_mixture_classes_with_weight_block`, `crates/mantra-fit/src/joint_simultaneous.rs`) chains
the natural-weight quotient-rule derivatives `mixture_information.rs` uses for the profiled path
through the additive-log-ratio chart, plus a `d²/d(w)d(eta)` cross-block the profiled path has no
counterpart for (it profiles `eta` out first; `JointSimultaneous` carries `eta` as a live joint
coordinate). It is verified against a finite-difference oracle end to end (natural formulas, chart
chaining and hub embedding together):
`combine_mixture_classes_with_weight_block_matches_finite_differences_off_mode`.

**Open characteristic (not an implementation gap).** `JointSimultaneous` needs a more informative
starting point than the profiled optimizers on this fixture when class separation itself is being
fit. Independent finite-difference oracle tests confirm the math is exact, including the cross-class
and weight-eta Hessian terms; this is consistent with that optimizer's own documented
convergence-budget gap (`validation/joint_simultaneous_step/README.md` §13, which also holds the
Fixed-weight derivation and correctness evidence). It does not block `MixtureWeights::Fit`: the
weight-only recovery case (class-typical clearances at truth,
`fit_joint_simultaneous_recovers_unbalanced_mixture_weights`) converges within the same iteration
budget the other seven optimizers' `MixtureWeights::Fit` recovery tests use.

## Freestanding 2-class recovery (primary evidence)

`crates/mantra-fit/tests/population_mixture_recovery.rs` is the primary evidence: a 2-class oral
one-compartment model where `CL_i` picks between two independently fittable fixed parameters
(`CL_SLOW = 2.0 L/h`, `CL_FAST = 8.0 L/h`) by mixture class, fit to 10 synthetic subjects (5 per
class) from a shared or near-shared, uninformative start. Every parameter is estimated: the class
clearances, `V`, `Ka`, both residual scales and the full 3x3 Omega.

- **`Rtr`** starts both clearances at their exact shared midpoint (5.0). There the separating
  component of the class-marginalized gradient is exactly zero (every subject's two per-class
  predictions are identical, so every posterior class probability is 0.5/0.5): a genuine saddle.
  `Rtr` escapes it through the exact Hessian's negative curvature along the separating direction.
- **`Lbfgs`** is gradient-only and has no such mechanism, so it starts from a slightly asymmetric
  point (`4.8`/`5.2`), still a materially wrong, shared-looking guess.
- **Label switching.** The marginal likelihood is invariant under swapping which named parameter
  holds which true value at a symmetric start, so the tests check the *sorted* pair of fitted values
  against `{2.0, 8.0}`.
- **`MixtureWeights::Fit`** recovers an unbalanced true `0.3`/`0.7` split from a `0.5`/`0.5` start,
  through `Rtr`.
- **Naive control.** A single shared `CL` (no mixture) fit to the same data has nothing to separate.
  One log-normal clearance over two balanced classes belongs at their geometric mean
  (`sqrt(2 x 8) = 4.0`), with the class gap absorbed into the `ETA_CL` variance (`(ln 2)^2`), and the
  default `Rtr` puts it there. This is what shows the mixture's separation is doing real work rather
  than drifting toward informed-looking starting classes.

A broken class-marginalized gradient/Hessian, `Lbfgs` wiring or weight-simplex chart shows up here as
a fit that does not move, does not separate, or diverges.

**How the fits end.** The 10 subjects were generated with within-class etas of at most 0.1 and the
same five-value perturbation at the same five times for every subject, so two of the three variances
have almost nothing to explain: every fit drives Omega toward a singular matrix, and every result
says so (`Omega is near-singular`). Ending properly there depends on two rules:

- **Derivatives in the whitened basis (issue #280).** The Laplace closure works in the basis of the
  random effects where Omega is the identity. Reached through `Omega^-1`, the Omega-coordinate
  gradient and Hessian carry errors growing as the inverse and inverse square of Omega's smallest
  eigenvalue (`validation/omega_conditioning/`), and a fit nearing a singular Omega is given steps
  the objective does not follow. In the whitened basis the two `Rtr` mixture fits converge by the
  gradient tolerance.
- **The metric of a coordinate the data do not inform (issues #272, #280).** The log of a Cholesky
  pivot going to zero has negligible expected information and negligible empirical scores. Its Omega
  metric block stays the expected information, and that coordinate's own entry is the information
  the random effects would carry if observed, `(N/2) tr(S S)` in the whitened basis: the covariance
  manifold's own metric, an upper bound on what the data can hold. The empirical block replaces the
  expected one only where it informs a coordinate the expected one does not
  (`expected_block_or_empirical_repair`, `crates/mantra-fit/src/metric_blocks.rs`), one rule for the
  Omega and residual blocks; a block that keeps an uninformed coordinate is counted and reported in
  the fit's boundary diagnostics. A fit that follows a variance down is refused by name at
  `FitConfig::covariance_pivot_floor` and says so in its boundary diagnostics (issue #278,
  `validation/positive_definiteness/README.md`).

`Lbfgs` is gradient-only under the identity metric and ends at its iteration budget, still
descending (the second table below); it has not reached the singular region.

**The control's regression (issue #272).** The third table below is the control built and run at
historical commits (`validation/scripts/issue272_bisect.sh`, recorded in
`reports/issue272_bisect.json`; the same bits at one and at the default thread count).
`c9347b6d` gave the Omega metric block the residual block's fallback (replace the whole block by the
outer product of the subjects' finite-difference scores when a diagonal entry of the expected
information is negligible). That fallback was written for a random effect only a residual-effect
binding reads, whose mean sensitivity is exactly zero while its scores are not. A variance going to
zero meets the same test for a different reason (both its expected information and its scores
decay), so the replacement repaired nothing and exchanged the rest of the block for an outer product
of ten subjects' scores, which for a misspecified model is not an estimate of the expected
information; the fit stalled with every step rejected. `3ac4ed67` (issue #273's rounding floor for
the conditional-mode search) moved the stalled fit but did not make it converge. With the one-rule
fix and nothing else changed the control is bit for bit its pre-`c9347b6d` fit; issue #280 then
changed how it ends (by the gradient tolerance), not where. The control's earlier check (its `CL`
more than 1 from either class) could not have caught this: the start value 5.0 and both stalled fits
pass it. The checks declared in `validation/scripts/plot_population_mixture.py` and asserted by the
heavy test are the ones under the tables.

<!-- evidence:start -->
| Fit | Lower class-typical CL | Higher class-typical CL | Separation |
|---|---|---|---|
| Truth | 2.00 | 8.00 | 6.00 |
| Rtr (from exact shared midpoint) | 2.023 | 7.980 | 5.956 |
| Lbfgs (from a slightly perturbed start) | 2.018 | 7.951 | 5.933 |
| Naive single-class control | 4.015 (shared) | — | none: one clearance, at the classes' geometric mean (4.00) |

`MixtureWeights::Fit` recovers `w_slow = 0.300` from a misspecified 0.5 starting guess, against a true split of 0.3/0.7.

![Two-class recovery](assets/population-mixture-recovery.png)

| Fit | Converged | Ended on | Iterations | Rejected steps | Objective | Final gradient norm | Smallest Omega eigenvalue |
|---|---|---|---:|---:|---:|---:|---:|
| Rtr, two-class | yes | gradient tolerance | 15 of 60 | 2 | -60.888 | 2.9e-07 | 1.2e-13 |
| Lbfgs, two-class | no | iteration budget | 60 of 60 | 0 | -60.671 | 1.3e+01 | 1.9e-04 |
| Rtr, fitted weights | yes | gradient tolerance | 21 of 60 | 3 | -73.287 | 4.2e-06 | 4.1e-12 |
| Rtr, naive single-class control | yes | gradient tolerance | 23 of 60 | 3 | -44.538 | 5.4e-06 | 1.3e-08 |

Declared in the script before the run, for the control: it converges on the default `Rtr`; its `CL` is within `0.1` of the classes' geometric mean `4.00` (its start, `5.0`, is not); its `ETA_CL` variance is within `10%` of `(ln 2)^2 = 0.480`; the two-class `Rtr` fit's objective is more than `1` below the control's; and the control's result reports its nearly singular Omega.

Result: **passed** (control `CL = 4.015`, `ETA_CL` variance `0.479`, objective `-44.538` against the two-class fit's `-60.888`).

| Commit | Date | Commits after the first | Control CL | Converged | Iterations | Objective |
|---|---|---:|---:|---|---:|---:|
| `8b1c5b56` | 2026-09-27 | 0 | 4.0149 | yes | 36 | -44.5380 |
| `721ab3c0` | 2026-09-28 | 30 | 4.0149 | yes | 36 | -44.5380 |
| `047f5f33` | 2026-09-28 | 31 | 4.0149 | yes | 36 | -44.5380 |
| `c9347b6d` | 2026-09-28 | 32 | 4.8726 | no | 60 | -44.1581 |
| `3e1dfba6` | 2026-09-30 | 92 | 4.8726 | no | 60 | -44.1581 |
| `d9cbc059` | 2026-10-02 | 151 | 4.8726 | no | 60 | -44.1581 |
| `0c2b2889` | 2026-10-04 | 211 | 4.8726 | no | 60 | -44.1581 |
| `fa41d90a` | 2026-10-06 | 270 | 4.8726 | no | 60 | -44.1581 |
| `a38277e3` | 2026-10-09 | 329 | 4.8726 | no | 60 | -44.1581 |
| `8efc5e5f` | 2026-10-09 | 331 | 4.8726 | no | 60 | -44.1581 |
| `3ac4ed67` | 2026-10-10 | 332 | 4.4660 | no | 60 | -44.4210 |
| `a6e91b6c` | 2026-10-10 | 337 | 4.4660 | no | 60 | -44.4210 |
| working tree | | | 4.0149 | yes | 23 | -44.5380 |
<!-- evidence:end -->

## Study I reproduction: N-cohort vs. continuous-Omega, dense vs. sparse vs. mixed

This study reproduces the **qualitative** finding of the cited paper's Study I, that N-cohort
discretization is more robust than continuous random-effect estimation under sparse
(one-observation-per-subject) data, with estimators native to MANTRA on both sides. **It is not a
reproduction of the paper's NONMEM FOCE/IMP/SAEM results and claims no parity with them.** The
paper's "standard estimation methods" side is replaced by MANTRA's default continuous-Omega `Rtr`
population fit, chosen because it is what MANTRA implements, not because it is expected to match
FOCE/IMP/SAEM numerically.

**Model** (the paper's "Study I: Proof of concept"): one-compartment IV bolus, dose 100 mg, 20
subjects, true `CL = 0.3 L/h` (lognormal, `omega_CL = 0.2`), true `V = 3 L` (lognormal,
`omega_V = 0.3`), proportional residual error `CV = 0.1`, observation times `t = {1, 2, 4, 8, 16} h`.

- **Dense**: all 5 times per subject (100 observations).
- **Sparse**: exactly 1 observation per subject, each of the 5 times shared by 4 of the 20 subjects:
  the paper's sparse design and its stress case (20 observations).
- **Mixed**: one population combining both densities. The first 10 subjects (from the same seeded
  per-subject `CL_i`/`V_i` draw as `dense`/`sparse`, so a replicate's mixed population shares its
  per-subject truths with that replicate's dense and sparse populations) keep the full dense grid;
  the other 10 keep 1 observation each, round-robin across the 5 times (60 observations). It shows
  N-cohort robustness on one realistically heterogeneous design rather than only on two
  all-dense/all-sparse extremes.

**Mechanism.** `gauss_hermite_cohort` applied jointly to `log(CL)`/`log(V)` (the same quadrature order
`N` for both) is the direct match for the paper's `N x N`-cohort construction: an `N^2`-class
`population_mixture` with Gauss-Hermite product weights. The paper's "1-cohort = naive pooled"
baseline is not this mechanism at `N = 1` (that would give `1 x 1 = 1` class, and
`population_mixture` requires at least 2); it is a separate non-mixture structure with no
between-subject variability, where only the residual scale explains spread, as the paper describes it.

**Scaled-down grid.** The paper's grid is 100 replicate datasets x 5 cohort configurations
(`N = 1, 2, 3, 4, 5`) x 2 designs under NONMEM. This directory confirms the qualitative finding rather
than re-deriving the paper's Monte Carlo error bars, in two tiers:

- **Smoke tier** (in `just validation`; dense and mixed only): 2 replicate datasets, configurations
  `N = 1` (naive pooled), `2x2`, `3x3`, plus the continuous-Omega reference. Written to
  [`README.smoke.md`](README.smoke.md), `reports/evidence_smoke.json` and `-smoke` figures, never to
  this page.
- **Full tier** (`just validation-population-mixture-full`, on demand): 10 replicate datasets, the
  same four configurations, across dense, sparse and mixed. This page, `reports/evidence.json` and
  the unmarked figures are the full tier's.

Both tiers drop `N = 4, 5`. The paper reports diminishing returns at higher `N` (a 4x4-cohort already
estimated `CL`, `V`, `omega_CL`, `omega_V` to within 13% accuracy and precision on the dense dataset,
and stark differences from continuous methods persisted only up through 5x5), a trend `1/2/3` already
shows.

<!-- study1-evidence:start -->
Truth: `CL = 0.3`, `V = 3.0`, `omega_CL = 0.2`, `omega_V = 0.3`, `CV = 0.1`. `full` mode, 10 replicate seed(s): `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]`.

| Config | Design | CL %diff | V %diff | omega_CL %diff | omega_V %diff | CV %diff | Converged |
|---|---|---|---|---|---|---|---|
| 1-cohort (naive pooled) | dense | -3.0% | +3.6% | -100.0% | -100.0% | +205.7% | 10/10 |
| 2x2-cohort | dense | +16.9% | -11.8% | +68.0% | +14.3% | +123.6% | 10/10 |
| 3x3-cohort | dense | +8.1% | -17.6% | +86.3% | -1.6% | +71.4% | 10/10 |
| Continuous-Omega (Rtr) | dense | -2.1% | +2.6% | +45.4% | -8.6% | +2.2% | 10/10 |
| 1-cohort (naive pooled) | mixed | -3.0% | +4.8% | -100.0% | -100.0% | +206.3% | 10/10 |
| 2x2-cohort | mixed | +5.5% | -5.0% | +105.9% | -16.1% | +112.4% | 10/10 |
| 3x3-cohort | mixed | +3.4% | -16.3% | +130.9% | -6.4% | +55.3% | 10/10 |
| Continuous-Omega (Rtr) | mixed | +40.0% | -11.3% | +87.1% | +1.2% | -0.5% | 5/10 |
| 1-cohort (naive pooled) | sparse | +7.1% | -5.1% | -100.0% | -100.0% | +151.4% | 10/10 |
| 2x2-cohort | sparse | +20.2% | -11.9% | +50.3% | -22.8% | +33.4% | 10/10 |
| 3x3-cohort | sparse | +27.1% | -9.9% | +34.1% | +16.4% | -23.7% | 10/10 |
| Continuous-Omega (Rtr) | sparse | +45.0% | -20.8% | +122.0% | -1.3% | -99.5% | 3/10 |

On the mixed design, the qualitative finding the paper reports — continuous-Omega estimation struggling under sparser data while cohort discretization stays robust — reproduces here: the continuous-Omega reference converges only 5/10 replicates, against every cohort configuration converging on all replicates on the same data.

On the sparse design, the qualitative finding the paper reports — continuous-Omega estimation struggling under sparser data while cohort discretization stays robust — reproduces here: the continuous-Omega reference converges only 3/10 replicates, against every cohort configuration converging on all replicates on the same data.

![Study I recovery](assets/population-mixture-study1.png)
<!-- study1-evidence:end -->

## Uncertainty reporting for a fitted mixture weight

A `MixtureWeights::Fit` model's mixing probabilities get their own entries in
`estimate_parameter_uncertainty`'s `ParameterUncertaintyReport.parameter_summaries`, one per class,
alongside the fixed/residual/Omega entries; there is no separate report shape for the weight block.
This section is the narrative documentation of that shape (it is not in `docs/model-ir.md`, and the
run bundle in `mantra-interop` is a generic hash-verified wrapper around the CLI's JSON, not a typed
serializer of its own).

- Each class gets a `NaturalParameterKind::MixtureWeight` descriptor on the additive-log-ratio simplex
  chart (`mantra_manifolds::ProbabilitySimplexPoint`).
- Every class but one gets `ParameterDerivation::Independent` with its own free chart coordinate
  (`mixture_weight_phi_<k>`). The held-out reference class gets
  `ParameterDerivation::MixtureWeightReference { mixture }` with no coordinate of its own: its value
  and standard error are a nonlinear function of every other class's coordinate through
  `w_K = 1 - sum_k w_k`, not a copy or a suppressed value.
- A class's natural-scale point estimate and standard deviation are always reported, for either
  derivation.
- `ObservedLaplaceHessian` (default) and `ExpectedBlockProduct` report the block in the same shape;
  only the estimator differs (the exact observed Hessian's weight sub-block, including its cross
  curvature with theta, vs. the observed-data BHHH estimator `mixture_weight_bhhh_metric`).

A two-class example (`Rtr`, `ExpectedBlockProduct`, true split `0.3`/`0.7`, from a `0.5`/`0.5`
start) reports these entries:

| Class | Parameter | Coordinate chart | Derivation |
|---|---|---|---|
| SLOW | `mixture_weight[SLOW]` | `mixture_weight_phi_0` (additive-log-ratio) | `Independent` |
| FAST | `mixture_weight[FAST]` | `mixture_weight_reference_1` | `MixtureWeightReference { mixture: "COHORT" }` |

The two natural-scale standard deviations are identical (both are the delta-method image of the same
simplex coordinate's variance); the relative SE differs because it is `SD / estimate`. The estimates,
SDs and relative SEs of that example were measured once and no report holds them, so they are not
stated here (producer change pending: the evidence example does not emit this fit's
`parameter_summaries`).

## Regenerating

- Two-class recovery and the naive control (heavy tests, `#[ignore]`d in `just check`):
  `just check-heavy`, or
  `cargo test --release -p mantra-fit --test population_mixture_recovery -- --ignored`. The tables in
  the `evidence` block come from `crates/mantra-fit/examples/population_mixture_evidence.rs` through
  `validation/scripts/plot_population_mixture.py`.
- Control bisection: `validation/scripts/issue272_bisect.sh` (writes `reports/issue272_bisect.json`).
- Study I smoke tier: part of `just validation` (`population_mixture_evidence --mode smoke`).
- Study I full tier (this page): `just validation-population-mixture-full` (about 3 minutes). For a
  closer-to-paper grid or tighter error bars, raise the evidence binary's replicate count
  (`cargo run --release -p mantra-fit --example population_mixture_evidence -- --mode full`) and rerun
  the plot script with `--mode full`.

## History

- 2026-09-24 (`5c230062`, `261cc74b`): Study I reproduction added, then the mixed dense+sparse design.
- 2026-09-24 (`a5d72a10`): `JointSimultaneous`, `ExpectedBlockProduct` and `eta_predictor` on every optimizer; an earlier note that the weight-simplex block does not involve `eta` was wrong (the `d²/d(w)d(eta)` cross-block is required).
- 2026-09-28 (`c9347b6d`): the naive control regressed from converged to not converged, and `3ac4ed67` moved the stalled fit without making it converge; fixed by the one-rule metric repair (`2c58ef53`, issue #272); the bisection table above is the record.
- 2026-10-10 (`31c7687d`, issue #280): before the whitened closure the two-class `Rtr` fit ended with its trust region collapsed; superseded by the fit that ends on the gradient tolerance (first table above); see git history at `31c7687d`.
- 2026-10-11 to 2026-10-12 (issue #278): an absolute pivot test on a factor recovered from `L L^T` could refuse Omega mid-fit; replaced by the carried factor and a relative test.

<!-- evidence-tier: full -->
