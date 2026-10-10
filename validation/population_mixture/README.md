# Population mixture / N-cohort models (issue #175)

`population_mixture` is a population-level finite mixture over K discrete subject classes; a
subject's marginal Laplace NLL sums (in log-space) each class's own conditional-mode evaluation,
weighted by that class's mixing probability. `gauss_hermite_cohort` is a compact convenience
sugar (citing Krzyzanski 2026, *Cohort population analysis of sparse data*, JPKPD,
[`refs/Krzyzanski-2026-Mixture.pdf`](../../refs/Krzyzanski-2026-Mixture.pdf)) that discretizes one
or more continuous log-normal random effects into a Gauss-Hermite-quadrature "N-cohort" population
— a `population_mixture` whose classes sit at the exact quadrature nodes and whose weights are the
exact quadrature weights, desugared at compile time.

**MANTRA has no NONMEM integration and does not reproduce NONMEM's FOCE/IMP/SAEM estimation
methods.** Where this directory's evidence echoes the cited paper's own comparison of those methods
against cohort estimation, it substitutes MANTRA's own default continuous-Omega `Rtr` population
fit as the reference estimator instead — see "Study I reproduction" below for exactly what that
does and does not claim.

| Stage | Scope | Status |
|---|---|---|
| Grammar/compiler (`population_mixture`, `mixture_select`/`mixture_condition`, `gauss_hermite_cohort` desugaring) | Complete |
| Point evaluation/reporting (class-marginalized `evaluate_subject_seeded`, `mantra classify`, simulation) | Complete |
| Fitting: `Rtr`, `Bfgs`, `Lbfgs`, `Euclidean`, `Rbfgs`, `NaturalGradient`, `Fisher` (`FullImplicitClosure` backend, `eta_predictor::Off` only) | Complete |
| Fitting: `Bfgs`/`Lbfgs`/`Rtr` under the `ImplicitAdjoint` gradient backend | Complete (`Bfgs`/`Lbfgs` gradient-only; `Rtr` additionally via `PopulationMixtureLaplaceHessianVectorOperator`, a Louis'-identity rank-K matrix-free Hessian-vector operator — complete this session) |
| Fitting: `eta_predictor` (`AcceptedStep`/`AcceptedStepAndLineSearch`) + `Rtr`/`Bfgs`/`Lbfgs`/`Euclidean`/`Rbfgs`/`NaturalGradient`/`Fisher` (`FullImplicitClosure` backend), `MixtureWeights::Fixed` | Complete (each class's own already-computed `d(eta_hat)/d(theta)` is reused independently per class, plus a cross-outer-iteration per-class mode cache — see `mixture_information.rs`'s own doc comment; extended from `Rtr`-only to all seven optimizers via one shared closure branch, `full_gradient_with_sensitivities`) |
| Fitting: `eta_predictor` + `MixtureWeights::Fit`, all seven profiled optimizers | Complete (the weight block's own `d(eta_hat)/d(theta)` doesn't exist by the envelope theorem, but its `d+w`-sized gradient/Hessian is carried through `full_gradient_and_hessian_with_sensitivities`/`full_gradient_with_sensitivities`, and the weight coordinates are stripped before any per-class predictor lookup — extended from `Rtr`-only to all seven this session) |
| Rho-test per-class seeding: each mixture class's trial-candidate evaluation warm-starts from its own predicted/last-accepted mode, not one seed blended across classes | Complete (`MixtureModeCache` threaded into `evaluate_population_with_predicted_seed`/`evaluate_subject_seeded_mixture` and every optimizer's rho-test/line-search call site, plus `finalize_result`'s own final re-evaluation) |
| Fitting: `JointSimultaneous`, `MixtureWeights::Fixed` and `Fit` | Complete. `Fit`'s weight-simplex hub block (`combine_mixture_classes_with_weight_block`, `crates/mantra-fit/src/joint_simultaneous.rs`) chains the same natural-weight quotient-rule derivatives `mixture_information.rs` uses for the profiled path through the additive-log-ratio chart, plus a genuinely new `d²/d(w)d(eta)` cross-block the profiled path has no counterpart for (it profiles `eta` out before this point; `JointSimultaneous` carries it as a live joint coordinate) — FD-oracle-verified end to end (natural formulas, chart chaining, and hub embedding together), `combine_mixture_classes_with_weight_block_matches_finite_differences_off_mode`. See `validation/joint_simultaneous_step/README.md` §13 for the Fixed-weight derivation/correctness evidence and its honest recovery-robustness finding (needs a more informative starting point than the profiled optimizers on this fixture when class separation itself is being fit — not a bug, matches this optimizer's own already-documented convergence characteristics); the weight-only recovery case (class-typical clearances already at truth) converges cleanly within the same iteration budget as the other seven optimizers' own `MixtureWeights::Fit` recovery tests. |
| Fisher/expected-information for `MixtureWeights::Fit`'s weight block | Complete (BHHH/empirical-score metric, `mixture_weight_bhhh_metric`) |
| Uncertainty-aware simulation for a fitted mixture (`ObservedLaplaceHessian` metric) | Complete |
| `ExpectedBlockProduct` uncertainty metric for a mixture plan | Complete — this session (fixed/Omega/residual via the same Monte Carlo score-outer-product estimator `monte_carlo_metric` every profiled optimizer's own fitting metric already used for a mixture plan; weight block via `mixture_weight_bhhh_metric` — see "Uncertainty reporting" below) |
| Validation evidence, incl. checked-in `fixtures/` (now including a standalone `MixtureWeights::Fit` fixture) and a combined dense+sparse (`mixed`) Study I scenario | Complete |

## Freestanding 2-class recovery (every commit) — the primary evidence

`crates/mantra-fit/tests/population_mixture_recovery.rs` (part of `cargo test --workspace`, so it
runs on every commit) is the primary evidence: a 2-class oral one-compartment model where `CL_i`
picks between two real, independently fittable fixed parameters (`CL_SLOW = 2.0 L/h`,
`CL_FAST = 8.0 L/h`) by mixture class, fit to 10 synthetic subjects (5 generated under each class)
from a shared/near-shared, uninformative starting guess.

- **`Rtr`** separates `CL_SLOW`/`CL_FAST` back toward their true, well-separated values, starting
  both at their exact shared midpoint (5.0). At that exact point the class-marginalized gradient's
  separating component is *exactly* zero (every subject's two hypothetical per-class predictions
  are numerically identical, so every posterior class probability is exactly 0.5/0.5) — a genuine
  saddle, not a numerical fluke. `Rtr` escapes it because its trust-region step uses the exact
  Hessian's negative curvature along the separating direction.
- **`Lbfgs`** (this session's newly wired second optimizer) is gradient-only and has no such
  mechanism, so it is started from a slightly asymmetric point instead (`4.8`/`5.2`) — still a
  materially wrong, shared-looking guess — and separates from there.
- **Label switching.** Because the marginal likelihood is invariant under swapping which named
  parameter holds which true value at a symmetric start, which of `CL_SLOW`/`CL_FAST` ends up
  holding the lower vs. higher true value is decided by essentially arbitrary numerical
  tie-breaking. The tests check the *sorted* pair of fitted values against `{2.0, 8.0}`, which is
  the scientifically correct claim regardless of which label landed where.
- **`MixtureWeights::Fit`** recovers an unbalanced true `0.3`/`0.7` class split from a misspecified
  `0.5`/`0.5` starting guess, through `Rtr`.
- **The naive control**: fitting a single shared `CL` (no `population_mixture` at all) to the
  *same* two-class data cannot separate anything there is no structure to separate — it lands near
  the population-average clearance, far from either true class-typical value. A test that only
  checked "the mixture fit recovers" would be weak evidence without this: it is what shows the
  mixture's separation is doing real work, not an artifact of always drifting toward
  informed-looking starting classes.

A broken class-marginalized gradient/Hessian, a broken `Lbfgs` wiring, or a broken weight-simplex
chart would each show up here as a fit that doesn't move, doesn't separate, or diverges — not as a
subtler numerical discrepancy a finite/no-panic assertion would miss.

<!-- evidence:start -->
| Fit | Lower class-typical CL | Higher class-typical CL | Separation |
|---|---|---|---|
| Truth | 2.00 | 8.00 | 6.00 |
| Rtr (from exact shared midpoint) | 2.007 | 8.051 | 6.044 |
| Lbfgs (from a slightly perturbed start) | 2.026 | 8.001 | 5.975 |
| Naive single-class control | 4.466 (shared) | — | stays near the population average, not either class |

`MixtureWeights::Fit` recovers `w_slow = 0.300` from a misspecified 0.5 starting guess, against a true split of 0.3/0.7.

![Two-class recovery](assets/population-mixture-recovery.png)
<!-- evidence:end -->

## Study I reproduction: N-cohort vs. continuous-Omega, dense vs. sparse vs. mixed

This section reproduces the **qualitative** finding of the cited paper's Study I — that N-cohort
discretization is more robust than continuous random-effect estimation under sparse
(one-observation-per-subject) data — using two estimation paths native to MANTRA on both sides of
the comparison. **It is not a reproduction of the paper's NONMEM FOCE/IMP/SAEM results and makes no
claim of parity with those specific methods.** The paper's own "standard estimation methods" side
of the comparison is replaced here by MANTRA's own default continuous-Omega `Rtr` population fit —
a different, non-NONMEM estimator, chosen because it is what MANTRA actually implements, not
because it is expected to numerically match FOCE/IMP/SAEM.

**Model** (paper's Study I, Section "Study I: Proof of concept"): one-compartment IV bolus, dose
100 mg, 20 subjects, true `CL = 0.3 L/h` (lognormal, `omega_CL = 0.2`), true `V = 3 L` (lognormal,
`omega_V = 0.3`), proportional residual error `CV = 0.1`, observation times `t = {1, 2, 4, 8, 16} h`.
**Dense**: all 5 times per subject (100 total observations). **Sparse**: exactly 1 observation per
subject, each of the 5 times shared by 4 of the 20 subjects — the paper's own sparse design, and
its stress case (20 total observations). **Mixed** (issue #175): a single population combining both
sampling densities — the first 10 subjects (by the same seeded per-subject `CL_i`/`V_i` draw as
`dense`/`sparse`, so a given replicate's mixed population shares its per-subject truths with that
same replicate's dense/sparse populations) keep the full dense grid, the remaining 10 keep exactly
1 observation each, round-robin across the 5 times (60 total observations) — demonstrating N-cohort
robustness on a single, realistically heterogeneous sampling design, rather than only on two
separately-sampled all-dense/all-sparse extremes.

**Mechanism**: `gauss_hermite_cohort` applied jointly to `log(CL)`/`log(V)` (same quadrature order
`N` for both) is the direct, already-implemented match for the paper's `N x N`-cohort construction
— an `N^2`-class `population_mixture` with Gauss-Hermite product weights. The paper's own
"1-cohort = naive pooled" baseline is **not** expressed via this mechanism at `N = 1`: jointly
discretizing two parameters at order 1 each would produce exactly `1 x 1 = 1` class, and
`population_mixture` requires at least 2 — the 1-cohort baseline is genuinely a separate, simpler,
non-mixture structure (no between-subject variability at all; only the residual scale explains
spread), matching how the paper itself describes it.

**Scaled-down grid.** The paper's own grid is 100 replicate datasets x 5 cohort configurations
(`N = 1, 2, 3, 4, 5`) x 2 designs (dense/sparse), under NONMEM. Reproducing that scale here is
unnecessary for this suite's purpose — confirming that MANTRA's N-cohort mechanism reproduces the
paper's qualitative finding, not re-deriving its Monte Carlo error bars — and would cost minutes per
`just validation` run. This directory therefore uses a two-tier reduction:

- **Smoke tier** (part of the default `just validation`, dense and mixed only): 2 replicate
  datasets, cohort configurations `N = 1` (naive pooled), `2x2`, `3x3`, plus the continuous-Omega
  reference. Written to [`README.smoke.md`](README.smoke.md), `reports/evidence_smoke.json` and
  `-smoke` figures, never to this page.
- **Full tier** (`just validation-population-mixture-full`, on demand): 10 replicate datasets, the
  same four configurations, across dense, sparse, and mixed. This page, `reports/evidence.json` and
  the unmarked figures are the full tier's.

Both tiers drop `N = 4, 5` — the paper reports diminishing returns at higher `N` (its own text: a
4x4-cohort already sufficed to estimate `CL`, `V`, `omega_CL`, `omega_V` to within 13% accuracy and
precision for the dense dataset, and stark differences from continuous methods persisted only up
through 5x5, implying a higher `N` still would be needed to fully resemble them), a trend `1/2/3`
already demonstrates. A reader wanting a closer-to-paper-scale grid or tighter Monte Carlo error
bars can raise the evidence binary's replicate count directly
(`cargo run --release -p mantra-fit --example population_mixture_evidence -- --mode full`) and
rerun the plot script with `--mode full`.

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
| Continuous-Omega (Rtr) | sparse | +45.0% | -21.0% | +122.0% | -1.3% | -99.6% | 2/10 |

On the mixed design, the qualitative finding the paper reports — continuous-Omega estimation struggling under sparser data while cohort discretization stays robust — reproduces here: the continuous-Omega reference converges only 5/10 replicates, against every cohort configuration converging on all replicates on the same data.

On the sparse design, the qualitative finding the paper reports — continuous-Omega estimation struggling under sparser data while cohort discretization stays robust — reproduces here: the continuous-Omega reference converges only 2/10 replicates, against every cohort configuration converging on all replicates on the same data.

![Study I recovery](assets/population-mixture-study1.png)
<!-- study1-evidence:end -->

## Uncertainty reporting: how a fitted mixture weight's standard error is documented

A fitted `MixtureWeights::Fit` model's mixing probabilities get their own entries in
`estimate_parameter_uncertainty`'s `ParameterUncertaintyReport.parameter_summaries`, one per
class, alongside the ordinary fixed/residual/Omega entries — there is no separate report or
output shape for the weight block, and no narrative documentation of it existed anywhere before
this note (not in `docs/model-ir.md`, not here, and the "atomic" run bundle in
`mantra-interop` is a generic hash-verified file wrapper around whatever JSON the CLI already
wrote, not a typed serializer of its own — so this is the only place the shape is spelled out for
a reader rather than the Rust source). Each class gets a `NaturalParameterKind::MixtureWeight`
descriptor on the additive-log-ratio simplex chart (`mantra_manifolds::ProbabilitySimplexPoint`);
every class but one gets `ParameterDerivation::Independent` with its own free chart coordinate
(`mixture_weight_phi_<k>`), and the held-out reference class gets
`ParameterDerivation::MixtureWeightReference { mixture }` with no coordinate of its own (its value
and standard error are a genuine nonlinear function of every other class's coordinate via the
simplex's own `w_K = 1 - sum_k w_k`, not a copy or a suppressed value) — both a class's own
natural-scale point estimate and its standard deviation are always reported, never suppressed, for
either derivation. Both `ObservedLaplaceHessian` (default) and `ExpectedBlockProduct` metrics
report this block identically in shape; only the estimator behind the numbers differs (the exact
observed Hessian's weight sub-block including its cross curvature with theta, vs. the
observed-data BHHH estimator, `mixture_weight_bhhh_metric`). A real two-class example (`Rtr`,
`ExpectedBlockProduct`, true split `0.3`/`0.7`, from a `0.5`/`0.5` starting guess) reported:

| Class | Parameter | Coordinate chart | Derivation | Natural estimate | Natural SD | Relative SE |
|---|---|---|---|---|---|---|
| SLOW | `mixture_weight[SLOW]` | `mixture_weight_phi_0` (additive-log-ratio) | `Independent` | 0.300 | 0.145 | 48.3% |
| FAST | `mixture_weight[FAST]` | `mixture_weight_reference_1` | `MixtureWeightReference { mixture: "COHORT" }` | 0.700 | 0.145 | 20.7% |

The two classes' natural-scale standard deviations are identical here (both derived from the same
underlying simplex coordinate's variance via the delta method), while the relative SE differs
because it is scaled by each class's own point estimate (`SD / estimate`) — the same 0.145 natural
SD reads as a wide 48.3% RSE against SLOW's smaller 0.300 share and a tighter 20.7% RSE against
FAST's larger 0.700 share.

## Known limitations

Every capability item previously listed here has been resolved — see the stage table above.
`eta_predictor` + `MixtureWeights::Fit` works for all seven profiled optimizers,
`ExpectedBlockProduct` supports a `population_mixture` plan, and `JointSimultaneous` fits a
`population_mixture` plan under both `MixtureWeights::Fixed` and `Fit`. A previous session's own
scoping note claimed the weight-simplex block's derivatives "don't involve `eta`" — that turned
out not to be quite right: a genuinely new `d²/d(w)d(eta)` cross-block was required (see the
stage table row above and `combine_mixture_classes_with_weight_block`'s own doc comment for the
derivation), not merely a chart-chaining exercise over the existing theta/eta blocks.

One item remains, documented rather than silently left as a gap — a measured numerical
characteristic, not an implementation gap:

- **`JointSimultaneous`'s mixture recovery needs a more informative starting point than the
  profiled optimizers do on this fixture, when class separation itself is being fit.** Verified as
  a genuine convergence characteristic, not a derivation or wiring bug (independent
  finite-difference oracle tests confirm the math is exact, including the novel cross-class and
  weight-eta Hessian terms) — see `validation/joint_simultaneous_step/README.md` §13 for the full
  finding. Consistent with, not contradicting, that optimizer's own already-documented
  Tier-2-style convergence-budget gap. This does not block `MixtureWeights::Fit` specifically: the
  weight-only recovery case (class-typical clearances already at truth,
  `fit_joint_simultaneous_recovers_unbalanced_mixture_weights`) converges cleanly within the same
  iteration budget the other seven optimizers' own `MixtureWeights::Fit` recovery tests use.

<!-- evidence-tier: full -->
