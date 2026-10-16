# G1 simulation-estimation calibration ladder (issue #10)

`validation/basic/` shows that one fixed dataset recovers its truth parameters once, and says of
itself that broader stochastic coverage belongs in a population validation ladder. This is that
ladder. It checks that the `LaplaceContinuous` fitting pipeline recovers truth parameters *in
expectation*, across many independent simulated datasets and a progression of scenario
complexity, with calibrated uncertainty, and checks the estimates against independent external
NLME tools rather than against truth alone: a fit can converge and still miss truth because the
design is inadequate, a parameter is unidentifiable or the estimator has a known bias, and a
truth comparison alone cannot tell those apart from an implementation defect. The scenario
progression and required metrics are `docs/fim_riemannian_nlme_engine_scientific_development_spec.md`
§7.9 ("Layer F: simulation-estimation and design calibration") and §7.10 ("Calibration scenario
ladder", Tiers 0 to 9).

## Status and decisions

| Tier | Scenario | Purpose (spec §7.10) | Gate |
|---|---|---|---|
| 0 | Normal-normal random-intercept model | Closed-form marginal likelihood/FIM | Machine-precision objective/metric agreement |
| 1 | Analytical one-compartment IV, rich | Expected/observed information and natural gradient | Closed-form/simulation agreement, coordinate invariance |
| 2 | One-compartment oral, sparse | Eta shrinkage and correlated weak direction | Stable modes, calibrated uncertainty |
| 6 | Nonlinear (Michaelis-Menten) elimination, oral, sparse | Strong curvature | Curvature diagnostic and Laplace-approximation failure map |

- **Scope.** Tiers 0, 1, 2 and 6 are implemented. Tiers 3 (two-compartment sloppiness), 4
  (repeated dosing and IOV) and 5 (BLQ) are natural extensions of this harness and are not
  implemented. Tiers 7 (design-simplex optimization) and 8 (compositional model screening) belong
  to design and screening work (#45, #49). Tier 9 (multi-hundred-subject scale) is
  [`validation/large_scale/`](../large_scale/) and is not duplicated here.
- **Optimizer.** Every tier is fitted with `OptimizerKind::Rtr` with its dense `HessianAction`, and
  `rtr` is the `mantra fit --optimizer` default (#152, below). `NaturalGradient` stays supported
  for callers who select it. The matrix-free joint `HessianAction`
  (`laplace_gradient_backend = ImplicitAdjoint`) stays opt-in.
- **Coverage** is gated on the empirical `[0.025, 0.975]` interval of 1,000 chart-space
  uncertainty draws; the symmetric Wald interval is reported beside it.
- **Gates** (`validation/scripts/verify_calibration_ladder.py`, `THRESHOLDS`). Relative bias is
  bounded separately for plain structural/residual-model effects (`fixed`: 5%/5%/15% for Tiers
  0/1/2) and for `omega_*`/`SIGMA_*` terms (`boundary`: 25%/32%/40%, baselined from the full-scale
  numbers with headroom), because the boundary-term bias is a verified property of the estimator
  (below). Tier 6 has a deliberately loose relative-bias bound (a regression guard against a gross
  blowup, not an accuracy claim) and a Laplace-vs-quadrature ceiling; its coverage and
  empirical-SD-vs-SE checks are reported, not gated. Whether Tier 6 (or Tiers 1/2) earns a hard
  per-parameter accuracy gate is open. Convergence rates are reported per tier and not gated. In
  `--mode smoke`, Omega/residual-scale coverage is reported but not gated.
- **Full-mode verdict.** `verify_calibration_ladder.py --mode full` exits nonzero: every
  relative-bias gate passes, and 5 of the 17 gated Tier 0/1/2 coverage checks narrowly miss the
  95% Wilson interval. Issue #162 explains them: Tiers 0, 1 and 6 show no harness or optimizer
  defect, and Tier 2's shortfall is a `LaplaceContinuous` bias in `SIGMA_PROP` on its sparse
  design (below). No production change follows.
- **Cadence.** Everything here is on demand, the smoke slice included. #133 and #134, which kept it
  out of `just validation`, are closed, as is #162; it stays on demand by choice.
- **Open.** Tier 6 has not been checked against an external tool (nlmixr2 can fit ODE
  Michaelis-Menten models; doing it rigorously is not done). The `lme4` agreement on Tier 0 was
  measured on a `domain: "positive"` fixture and has not been re-run on the current
  `domain: "real"` one. The modest under-scaling of the analytic SE behind part of the coverage gap
  is not investigated further, and a denser-sampling Tier-2-like fixture, the direct test of the
  `SIGMA_PROP` mechanism, is not built. The joint-simultaneous population optimizer has its own arm
  on this ladder ([`validation/joint_simultaneous_step/README.md`](../joint_simultaneous_step/README.md)
  §6).

## Method

For each tier, `crates/mantra-fit/examples/calibration_ladder.rs`:

1. Simulates `--replicates` independent, seeded, bitwise-reproducible keyed-ChaCha8 replicate
   datasets from a known **truth** model (`mantra_engine::simulate_population_stochastic`) and
   exports the exact datasets it fits: to `reports/datasets/<tier>.csv` under
   `--dataset-label full` (the full-scale recipes; the canonical path every comparator reads) and
   to `reports/datasets/<tier>_{label}.csv` otherwise, `smoke` by default, so neither a smoke run
   nor a bare invocation can overwrite the full-scale export.
2. Refits each replicate from a deliberately displaced **initial** model with
   `fit_with_optimizer(Rtr, ...)` at a tightened `objective_tolerance` (1e-9) and
   `max_iterations = 250`, shared by all four tiers, then computes parameter uncertainty with
   `estimate_parameter_uncertainty`.
3. Compares each fitted parameter with its truth: bias, relative bias, 95% interval coverage,
   convergence and boundary diagnostics. Coverage is computed two ways: the naive symmetric Wald
   interval (`|estimate - truth| <= 1.96 * SE`) and the empirical `[0.025, 0.975]` quantile
   interval of 1,000 chart-space draws (seeded per replicate) pushed through the model's exact
   nonlinear chart-to-natural map, which is asymmetric and respects boundaries.
   `verify_calibration_ladder.py` gates on the draw-based interval and falls back to the Wald one
   only for reports that predate the draws.
4. Audits the fitted `LaplaceContinuous` objective against an independent marginal-likelihood
   oracle (`mantra-reference`'s `marginal_likelihood` module): Tier 0's exact closed form, and
   adaptive composite Simpson quadrature (not Gauss-Hermite: an algorithm different from both
   production's Laplace closure and `mantra-engine::variability::GaussHermiteRule`) for Tiers 1, 2
   and 6, univariate for Tier 6's single random effect.

A replicate whose fit errors or whose simulated dataset is short a subject is still emitted
(`status != "success"`), never dropped (AGENTS.md: estimator failures stay in denominators).
`verify_calibration_ladder.py` aggregates bias and coverage over every `status == "success"`
replicate (`qualifying_records()`), not only those flagged `converged`/`uncertainty_qualified`,
and checks coverage with a Wilson score 95% interval on the observed proportion rather than a
rounded point estimate, per spec §7.9. Artifacts follow the spec §7.11 contract (scenario
definition, truth/initial distributions, per-replicate estimates/status/runtime/seed, aggregate
metrics with Monte Carlo uncertainty), and the checked-in numbers are generated from them.

### The Laplace-vs-quadrature oracle

`crates/mantra-reference/src/marginal_likelihood.rs` is limited to models with at most two random
effects, which all four tiers satisfy. The general arbitrary-dimension, multi-endpoint audit of
Laplace-pullback metrics is issue #53 (G3). Tier 0's audit is an exact closed form
(compound-symmetry multivariate normal through the matrix-determinant lemma), since its gate
demands machine precision.

- **Adaptive windows.** The oracle locates each subject's conditional mode by golden-section
  search (the pattern of `reference_fit_shash_golden_section`) and windows its quadrature around a
  finite-difference curvature estimate there (#161). Spreading panels evenly over the prior-scale
  `[-6, 6]` missed posteriors a few hundredths of a prior SD wide.
- **A safe shift.** `log_expectation_of_negated` takes its numerical-stability shift from a
  pre-scan of the domain, not `g(0.0)`, which overflowed `exp()` whenever a subject's mode is far
  from `z = 0` (regression test `marginal_loglik_1d_stays_finite_when_the_mode_is_far_from_zero`,
  both oracles).
- **Plateau tails (#265).** Each axis also probes the mass outside its window and integrates the
  excluded tails with their own panels when that mass is not negligible (relative 1e-9); a
  well-identified subject keeps the single window. Sizing the window from the curvature at the mode
  alone missed the plateau tail of a weakly identified posterior (off by up to 0.66 nats on 3 of 8
  subjects of the `agq_evidence` one-effect fixture). On this ladder the probe never fired on any
  tier at 4 and 20 replicates (instrumented run), so no reported value depends on it. The probe is
  mode-centred and one-dimensional per axis, so a narrow secondary mode off the slice through the
  mode is still not found.

## Design adequacy

`validation/geometric_uncertainty/`'s harness refuses to run below a rule of thumb of **at least
ten subjects per free Omega term**. Applied here:

| Tier | Subjects | Free Omega terms | Subjects/term | Verdict |
|---|---|---|---|---|
| 0 | 40 | 1 (`var(ETA_THETA)`) | 40 | Comfortable; this model needs repeated measures, not time-richness, to separate omega from sigma, and has them |
| 1 | 24 | 3 (2 variances + 1 covariance, estimated although truth's covariance is 0) | 8 | Under the rule, but 12 dense observations/subject compensate: `nlmixr2` shows the same magnitude of omega bias on the same data, so this is an estimator/design property, not a MANTRA quirk |
| 2 | 40 | 3 | 13.3 | Comfortable (raised from 32, 10.7/term) |
| 6 | 8 | 1 (`var(ETA_VMAX)`; `ETA_KA` removed in #113) | 8 | Under the rule (as Tier 1), with the identifiability ridge fixed (Tier 6 below) |

No design here went through a formal design-optimality analysis (#45, #49). The table is a cheap
necessary-condition check, not a sufficiency proof, and the ten-per-term rule is tied to the dense
multi-dose design it was calibrated on: Tier 1 passes despite being nominally under it.

## External validation

R's `lme4` and `nlmixr2` are the external comparators, fitted on the harness's exported datasets,
never on separately simulated data: the harness folds its per-tier run id into the keyed-ChaCha8
stream, so a dataset re-simulated with `mantra simulate` (which uses the model's semantic hash) at
the "same" replicate index is a different dataset. For Tier 0, `lme4::lmer` gives the exact ML
optimum. For Tiers 1/2, `nlmixr2`'s FOCEI estimator is algorithmically comparable to
`LaplaceContinuous` and independently implemented.

- **Tier 0 against `lme4`.** With `objective_tolerance` 1e-9 (the default 1e-4 declared
  `converged: true` at a true gradient norm of about 23), MANTRA matches `lme4`'s exact ML estimate
  to about 1e-4 relative on every one of 20 replicates (mean absolute difference 0.0006 in `THETA`,
  about 1e-7 in `omega²`/`sigma²`). This was measured on the `domain: "positive"` fixture used
  while #111 was open and has not been re-run on the current `domain: "real"` fixture.
- **Tier 1 against `nlmixr2`.** `CL`, `V` and Omega agree with an independent FOCEI fit of the same
  data to within about 1% and 0.0003 absolute on every replicate.
- **Omega-variance bias is the estimator's.** The downward bias in Omega variances (roughly −5% to
  −13% across tiers) is matched by `nlmixr2` on the same Tier 1/2 data (−2% to −8% on Tier 1, −10%
  to −14% on Tier 2's harder terms). This is the documented tendency of Laplace/FOCE-type
  marginal-likelihood approximations to under-estimate between-subject variance on sparse designs
  (Wolfinger 1993; Vonesh 1996), shown here against an independent implementation on identical
  data.
- **The `converged` flag** (#114). The objective-plateau stop in `run_descent`/`bfgs.rs`/`rbfgs.rs`
  requires a bounded gradient (`FitConfig::plateau_gradient_multiplier`), which removes the false
  positive. The false negative (a slow `NaturalGradient` fit at its iteration cap at a correct point)
  is mitigated by `Rtr` being the default, not eliminated: a caller who selects
  `--optimizer natural-gradient` on a slow problem still gets an honest `converged: false`. This is
  why the verifier does not filter on `converged` and does not gate the rate.

## Results

Full scale, `Rtr`, seed 20260910: 500 replicates for Tiers 0/1/2 (a ~1.9 percentage-point 95% CI
half-width on coverage), 30 for Tier 6.

| Tier | Converged | Relative bias (mean absolute) | Coverage (empirical draws) | Laplace vs quadrature |
|---|---|---|---|---|
| 0 | 500/500 | `THETA` 2.75%, `SIGMA_ADD` 5.06%, `omega_variance[ETA_THETA]` 19.9%: all pass | `THETA` 91.8%, `omega_variance[ETA_THETA]` 92.4% miss; `SIGMA_ADD` passes | ~0 at a converged fit (exact closed form) |
| 1 | 500/500 | all pass | `omega_variance[ETA_CL]` 94.8%, `[ETA_V]` 93.4% pass; `omega_covariance[ETA_V,ETA_CL]` 92.8% misses; 5 of 6 pass | |
| 2 | 489/500 | all pass | 92.0% to 94.6%; `CL` 92.8% and `omega_variance[ETA_CL]` 92.0% miss; 6 of 8 pass | |
| 6 | 29/30 | `KA` 2.4%, `V` 1.9%, `VMAX` 11.1%, `KM` 15.3%, `SIGMA_ADD` 17.2%, omega 35.5% (loose guard) | `KA`/`V`/`VMAX`/`KM` 90.0%/86.7%/90.0%/90.0% (reported, not gated) | mean 0.0009 |

![Full-scale (n=500/30) calibration ladder forest plots and Tier 6 failure map](assets/calibration_ladder_full.svg)

![Smoke-scale (n=20/5) calibration ladder forest plots and Tier 6 failure map](assets/calibration_ladder_smoke.svg)

### Empirical draw-based coverage (#132, #134)

The symmetric Wald interval under-covers `omega_*`/`SIGMA_*` parameters near their positive/PSD
boundary, and the shortfall does not shrink toward nominal at n=500: it is a property of the
interval, not of the sample size. `ParameterUncertaintyRequest`'s chart-space draws
(`draws: Option<UncertaintyDrawRequest>`, the mechanism `validation/geometric_uncertainty/`
validates for single-fit dOFV adequacy, 1,000 draws by default) give an interval that is
asymmetric exactly where the boundary skews the sampling distribution. The harness reports both
`covered_95` (Wald) and `covered_95_empirical`. The population Hessian is evaluated once per
replicate either way, and each draw is a cached-Cholesky whiten and an analytic forward map.

| Full scale (n=500 for Tiers 0/1/2, n=30 for Tier 6) | Wald | Empirical draws |
|---|---|---|
| Tier 0 `THETA` / `omega_variance[ETA_THETA]` coverage | 92.0% / 89.8% | 91.8% / 92.4% |
| Tier 1 `omega_variance[ETA_CL]` / `[ETA_V]` coverage | 90.4% / 89.2% | 94.8% / 93.4% (both pass) |
| Tier 2 coverage range over the 8 parameters | 87.8% to 92.6% | 92.0% to 94.6% (6 of 8 pass) |

Point estimates do not depend on the interval (Tier 0 `omega_variance[ETA_THETA]` mean absolute
bias 19.92%), so the bias gates were re-baselined into the `fixed`/`boundary` split above rather
than loosened.

**The remaining gap is not only boundary skew.** Five of the 17 gated Tier 0/1/2 coverage checks
still miss with the draws (Tier 0 `THETA` 91.8%, `omega_variance[ETA_THETA]` 92.4%; Tier 1
`omega_covariance[ETA_V,ETA_CL]` 92.8%; Tier 2 `CL` 92.8%, `omega_variance[ETA_CL]` 92.0%), and
`THETA` and `CL` have no boundary. For these parameters the analytic SE is modestly under-scaled
against the replicate-to-replicate spread: empirical SD over mean reported SE is 1.06 (`THETA`),
1.05 (`CL`) and 1.13 (`omega_variance[ETA_CL]`), inside the `[0.7, 1.4]` band but enough to cost a
few points of coverage whatever the interval's shape, since the draws come from the same
covariance. This looks like a modest optimism of the observed information at a finite-sample
fitted point and is not investigated further. Whether truth is even the finite-sample optimum was
#162's question.

### Is the harness fit at the finite-sample optimum? (#162)

The on-demand tools `crates/mantra-fit/examples/calibration_ladder_optimum_audit.rs`,
`calibration_ladder_design_scaling.rs`, `validation/scripts/audit_calibration_optimum_tier0.py`,
`analyze_calibration_optimum_audit.py` and `analyze_design_scaling.py` read the checked-in
full-scale datasets, never a re-simulated one; the optimum audit re-evaluates each replicate's
objective against the report's `objective` before trusting anything else it computes.

**Is the fitted point a minimum, and is truth's NLL ever below it?** Tier 0's exact closed-form
oracle finds all 500 replicates within `6.3e-5` nats of the true minimum. Continuing each Tier 1/2/6
fit with `Rtr` finds an improvement above 1e-2 nats on 24/500 Tier 1 replicates (max 0.078) and
5/500 Tier 2 replicates (max 2.4), and Tier 6 lands within `1e-7` of its harness objective: too rare
to explain a systemic shortfall of 2 to 8 points. Truth's NLL is below the `Rtr`-continued minimum
on 0/500, 0/500 and 0/30 replicates of Tiers 0, 1 and 6. On Tier 2 it is below on 3/500 (replicates
200, 377, 418, by 50.3, 21.1 and 11.8 nats): the degenerate, `converged: false`, 5-iteration fits
(replicate 200's biases run from −486% to +271%). Refitted from truth, the same three converge to
an objective below truth's (65.807 vs 67.784, 60.076 vs 62.058, 39.941 vs 50.892), so this is a
rare (0.6%) starting-point problem of the single perturbed start, not an unreachable truth.
Multi-start refits of all 500 Tier 2 replicates from truth give 0/500 truth-below-fit at every
design scale, so it does not touch the statistics below, which all start from truth.

**Is truth inside its own 95% likelihood-ratio region at the nominal rate?** `2 (NLL(truth) −
NLL(fit))` should be chi-square with `p` degrees of freedom, so truth should fall outside its 95%
region about 5% of the time.

| Tier | n | truth outside 95% LR region | Verdict |
|---|---|---|---|
| 0 (exact closed-form oracle) | 500 | 6.2% [4.4, 8.7%] | nominal |
| 1 | 500 | 4.6% [3.1, 6.8%] | nominal |
| 2 | 500 | 7.2% [5.3, 9.8%], KS p=5e-5 vs chi-square-8 | **fails** |
| 6 | 30 | 6.7% [1.9, 21%] | underpowered, consistent with nominal |

Tier 1's residual Wald misses are therefore finite-sample noise on a calibrated objective. Tier 2's
truth sits further from the optimum than MLE variability predicts, independently of the interval.

**Does Tier 2's miscalibration shrink as the design grows?** For a scale factor K, every
consecutive group of K replicates of the 500 (Tiers 1/2) or 64 (Tier 6, re-simulated at a larger
count than its checked-in 30) is concatenated, subjects renamed, into one `K * N`-subject dataset
and fitted from truth. The total subjects fitted per scale is `R * N`, so the 1x-16x sweep costs
about five baseline runs.

| Tier | scale | subjects/group | groups | truth outside 95% LR region |
|---|---|---|---|---|
| 1 | 1x-16x | 24-384 | 496-31 | 3.2-6.5%, every Wilson CI contains 5% |
| 2 | 1x-16x | 40-640 | 496-31 | 6.5-16.1%, **never settles near 5%** |
| 6 | 1x-16x | 8-128 | 64-4 | 0-25%, Wilson CIs too wide (as few as 4 groups) to conclude either way |

Tier 1 stays calibrated at every scale. Tier 2 does not converge toward nominal as subjects grow,
which rules out "needs more replicates". Tier 6 is inconclusive: its largest scale has 4 groups.

**Which parameter, and is it bias or noise?** A parameter with finite-sample noise should see its
bias and t-statistic decay as subjects grow. Six of Tier 2's eight parameters do (for example
`omega_variance[ETA_V]`: −3.1% at 40 subjects/group to −0.6% at 640, t from −2.7 to −0.5).
`SIGMA_PROP` does not:

| subjects/group | 40 | 80 | 160 | 320 | 640 |
|---|---|---|---|---|---|
| bias | -7.4% | -5.4% | -4.5% | -4.2% | -3.9% |
| t-statistic | -7.9 | -6.0 | -5.5 | -4.7 | -5.3 |

At 640 subjects/group the bias is still about 4% and five standard errors from zero, levelling
off: a bias of the point estimate, not an SE-scaling problem, and not fixable with subjects. It
matches the documented bias of Laplace/FOCE-type approximations for residual-error variance
components on designs with few observations per subject (Wolfinger 1993; Vonesh 1996), and Tier 2
has the fewest of any tier (3/subject). The sweep varies subjects, not observations per subject,
so it is consistent with that mechanism without proving it.

**Answer.** Tiers 0, 1 and (within this study's power) 6 show no harness or optimizer defect: fits
reach minima and truth falls inside its likelihood region at nominal rates as the design scales.
Tier 2's shortfall is a `LaplaceContinuous` bias in `SIGMA_PROP` on a 3-observation/subject design,
independent of subject count. `LaplaceContinuous` is named to avoid a NONMEM/FOCEI-equivalence
claim; this is expected estimator behaviour for the design, not a defect.

### Rtr as every tier's optimizer, and the CLI default (#152)

Full scale (n=500, seed 20260910), the same harness under both optimizers:

| metric | Tier 0 NG | Tier 0 Rtr | Tier 1 NG | Tier 1 Rtr | Tier 2 NG | Tier 2 Rtr |
|---|---|---|---|---|---|---|
| converged | 498/500 | 500/500 | **52/500** | **500/500** | 478/500 | 489/500 |
| mean runtime/replicate | 2546 ms | 374 ms (6.8x) | 1004 ms | 186 ms (5.4x) | 780 ms | 243 ms (3.2x) |
| mean iterations | 135.7 | 8.8 | 246.4 (near the 250 cap) | 10.8 | 130.6 | 14.6 |
| every bias/coverage metric | — | matches to within ~1 point or less, every parameter (per-parameter table in the #152 issue thread) | | | | |

On these closed-form kernels both optimizers reach the same optimum, so bias and coverage do not
move. What moves is cost and the `converged` diagnostic: `NaturalGradient` leaves Tier 1 at its
250-iteration cap on 90% of replicates at a correct point, and `Rtr` reaches the same point in
about 11 iterations. This is item 4(b) of #152's decision gate. Item 4(a), the matrix-free
`HessianAction`, stays non-default: `validation/optimizer_scaling/README.md`'s crossover (dense
wins for `p_fixed <= 9`) covers every tier here (`p_fixed` 1/3/3, and 4 on Tier 6).

### Tier 6: identifiability, cost and optimizer

Tier 6's `generic_ode` Michaelis-Menten component is the ladder's hardest case.

- **Identifiability (#113).** A single random effect (`ETA_KA` removed; `Ka_i` is a plain fixed
  effect), raising subjects per free Omega term from 2.7 to 8. Sampling windows are placed from
  the truth model's concentration-time profile (100 mg bolus into `Depot`, `Ka=1.0`, `V=5`,
  `Vmax=5.0`, `Km=2.0`): `(0.75, 1.5)` near the typical peak (about 4-6x `Km`, and still about
  2-2.75x `Km` for the fastest plausible eliminator), `(2.5, 4.0)` for the transition, and
  `(5.5, 9.0)` so the typical subject is sub-`Km` for the whole window. No fixed window guarantees
  both regimes for every draw (time-to-sub-`Km` varies about 5x over the plausible `Vmax_i`
  range), an accepted limitation of sparse sampling. The design it replaced (3 free Omega terms, 8
  subjects, windows chosen for plausibility) had a likelihood ridge: across 5 replicates `KA` was
  biased low in every replicate (42-61%), traded against `KM`/`VMAX`. The redesign brought `KA`
  mean absolute bias to 8.9% with no consistent direction under the optimizer of the time.
- **Cost (#112).** A 30-iteration fit takes about 17-45 s after #117, #118, #119 and #124, against
  23+ CPU-minutes before (killed) for 8 subjects.
- **Why `Rtr` (#133).** Under `NaturalGradient` Tier 6 did not converge in 250 iterations and
  coverage of even `KA` and `V` was below nominal. Quadrupling the budget (250 → 1000, a temporary
  local edit) left every estimate within ~1% of its 250-iteration value at 2-7x the runtime (a
  plateaued optimizer, not a slow one), and `--eta-optimizer fisher-scoring` took over 55 minutes
  on 5 replicates that `damped-newton` finishes in about 12 (as #125 found). `TrustRegion` and
  natural-gradient step and `metric_ridge` tuning were not tried. `Rtr` resolves it, on the same
  seed:

| metric | `NaturalGradient` (n=28 of 30 successful) | `Rtr` (n=30) |
|---|---|---|
| converged | 0/28 | 29/30 |
| iterations (mean) | 215.9 (near the 250 cap) | 32.5 (range 22-89) |
| runtime/replicate | tens of sec to ~32 min | 8.4-41.0s |
| `KA` / `V` mean absolute bias | 8.9% / 6.0% | 2.4% / 1.9% |
| `VMAX` / `KM` mean absolute bias | 29.1% / 30.9% | 11.1% / 15.3% |
| `SIGMA_ADD` / omega mean absolute bias | 65.0% / 101.2% | 17.2% / 35.5% |
| `KA` / `V` / `VMAX` / `KM` 95% coverage | 64.3% / 64.3% / n/a / n/a | 90.0% / 86.7% / 90.0% / 90.0% |
| Laplace-vs-quadrature error (mean) | 596.9 (before the oracle fix of #161) | 0.0009 |

No `Rtr` replicate lands on the degenerate `VMAX`/`KM` → 0 collapse `NaturalGradient` produced on
its hardest replicates. The remaining Wald under-coverage (76.7-90.0% across the six parameters)
and the false-convergence rate (2/30, both with `omega_variance[ETA_VMAX]` near the
positive-definite boundary and an under-scaled delta-method SE) are the near-boundary pattern of
Tiers 0-2, not specific to `Rtr`. `Rtr`'s trust-region radius starts from `initial_step.max(1.0)`,
so Tier 6 uses the default `initial_step` like the other tiers.

**The matrix-free `HessianAction` reaches the same result, slower** (#152; a temporary local edit
selecting `Rtr` + `ImplicitAdjoint` for Tier 6, n=5, same seed):

| metric | `OptimizerKind::Rtr` dense (n=30) | `OptimizerKind::Rtr` matrix-free (n=5) |
|---|---|---|
| converged | 29/30 | 5/5 |
| iterations (mean) | 32.5 (range 22-89) | 29.8 (range 23-39) |
| runtime/replicate | 8-42s | 42-95s |
| `KA` / `V` mean absolute bias | 2.4% / 1.9% | 1.8% / 1.2% |
| `VMAX` / `KM` mean absolute bias | 11.1% / 15.3% | 13.8% / 10.9% |
| `SIGMA_ADD` / omega mean absolute bias | 17.2% / 35.5% | 15.6% / 26.2% |
| `KA` / `V` 95% coverage | 90.0% / 86.7% | 80.0% / 80.0% |

Everything but runtime is within the Monte Carlo noise between n=5 and n=30, as expected from two
backends solving one trust-region subproblem. The matrix-free path is 2-5x slower here (6-17x on
`validation/optimizer_scaling`'s ODE-free tiers) because shared `generic_ode` integration dilutes
its overhead, chiefly #152's disclosed two-jet-sweep redundancy (gradient and Hessian-vector setup
each pay for an independent per-subject jet sweep). Tier 6's `p = 4` fixed effects (`KA`, `V`,
`VMAX`, `KM`; plus `q = 1` and `SIGMA_ADD`) is under the `p <= 9` crossover, so this confirms the
default rather than arguing against it.

## Filed issues from this work

| Issue | What | Status |
|---|---|---|
| [#111](https://github.com/jprybylski/mantra/issues/111) (`gen:G0`) | `domain: "real"` fixed effects got an effectively zero gradient in `generic_ode`: the diffsol forward-sensitivity closure hardcoded the log chart's `dp/dtheta = p` | Fixed, with regression tests in `mantra-engine::ode` and `mantra-fit`; Tier 0 uses `domain: "real"` |
| [#112](https://github.com/jprybylski/mantra/issues/112) | Tier 6 `generic_ode` fitting was disproportionately slow (23+ CPU-min for 8 subjects) | Fixed (#117, #118, #119, #124): a 30-iteration fit is ~17-45 s |
| [#113](https://github.com/jprybylski/mantra/issues/113) | Tier 6 fixture under-identified (2.7 subjects/Omega term, KA/Km/Vmax ridge) | Fixed: single random effect, repositioned windows; `KA` mean absolute bias 42-61% → 8.9% |
| [#114](https://github.com/jprybylski/mantra/issues/114) | `converged` unreliable in both directions | Closed: false positive fixed (`FitConfig::plateau_gradient_multiplier`); false negative mitigated by `Rtr` as default (#152) |
| [#132](https://github.com/jprybylski/mantra/issues/132) | Tier 0 (`domain: "real"`) failed every full-scale gate; fits stopped after ~7 iterations | Closed: fixed by the conditional-mode and closure fixes (`d121881`, #143, #154, #155, #157), confirmed at full scale; draw-based coverage resolves its bias gates and 1 of 3 coverage gates; residual in #162 |
| [#133](https://github.com/jprybylski/mantra/issues/133) | Tier 6 fits did not converge in 250 iterations; coverage below nominal even for `KA`/`V` | Closed: `Rtr` (2-6x lower bias, 29/30 converged against 0/28) |
| [#134](https://github.com/jprybylski/mantra/issues/134) | Tier 1/2 full-scale gates had never been validated | Closed: validated; draw-based coverage resolves all bias gates and most coverage gates (Tier 1 5/6, Tier 2 6/8); residual in #162 |
| [#161](https://github.com/jprybylski/mantra/issues/161) | The quadrature oracle was not adaptive (even panels over the prior-scale domain) | Fixed: mode-centred, curvature-sized windows |
| [#162](https://github.com/jprybylski/mantra/issues/162) | Why full-scale coverage still falls 2-8 points short | Closed: no defect on Tiers 0/1/6; Tier 2 is a `SIGMA_PROP` estimator bias on its sparse design |
| (no issue) | `log_expectation_of_negated` overflowed `exp()` for a mode far from `z=0` | Fixed in both oracles, with a regression test |

## Reproduction

All on demand; none of these is part of `just validation`.

```sh
just calibration-ladder-smoke                      # 20 replicates/tier, 5 for Tier 6; smoke-marked outputs
just calibration-ladder                            # full study: 500/500/500/30
just calibration-ladder-optimum-audit              # #162 Steps 1-2; needs `just calibration-ladder` first
just calibration-ladder-design-scaling             # #162 Steps 3-4
just calibration-ladder-joint-simultaneous-smoke   # the joint-simultaneous arm, paired with the smoke run
just calibration-ladder-joint-simultaneous         # the same at full scale (hours)
```

`just calibration-ladder-smoke` runs
`python3 validation/scripts/generate_calibration_ladder_events.py .`, then
`cargo run -q --release -p mantra-fit --example calibration_ladder -- --replicates 20 --tier6-replicates 5 --seed 20260910 --dataset-label smoke --output validation/calibration_ladder/reports/calibration_ladder_smoke.json`,
then `verify_calibration_ladder.py . --mode smoke` and `plot_calibration_ladder.py . --mode smoke`.
The recipes write into [`fixtures/`](fixtures/), [`reports/`](reports/) (including
`reports/datasets/`, the exact per-replicate data fitted) and [`assets/`](assets/). The oracle's
regression test runs in `just check`
(`cargo test -p mantra-reference marginal_loglik_1d_stays_finite_when_the_mode_is_far_from_zero`).

## History

- 2026-09-09 (`3738752b`, #10): ladder added. Tier 0 first ran on a `domain: "positive"` fixture
  while #111 (zero gradient for `domain: "real"` in `generic_ode`) was open; fixed in `4ba16445`.
- 2026-09-10 (`6b39a082`, #113): Tier 6 redesigned to one random effect and repositioned windows.
- 2026-09-11 (`fe3f45e2`): the smoke slice left the every-commit `just validation` pending #133 and
  #134; (`7e02ec58`, #115) `rtr.rs`'s one-way trust-region radius ratchet fixed. #115 reproduced the
  stall on Tiers 1/2; on the redesigned Tier 6, `Rtr` first failed outright on #143.
- 2026-09-13 (`ceda6a63`): after `d121881`, #143, #154, #155 and #157, `NaturalGradient` still failed
  Tier 6 (one replicate went from `fit_error` to a `VMAX`/`KM` → 0 collapse), and Tier 0 at smoke
  scale went from 25-40 of 40 subjects' modes failing (THETA bias 12.7%, Laplace-vs-quadrature mean
  40.3) to none (2.0%, 3.1e-14): #132's symptom.
- 2026-09-13 (`809293da`, `24f4679c`): Tier 6 switched to `Rtr` and its `initial_step` reduction
  to 0.1 dropped; #161's adaptive oracle replaced one that reported a Laplace-vs-quadrature error
  of mean 596.9 (range 33.2-1790.5) on Tier 6. `run_descent` gained the Armijo test `bfgs.rs` and
  `rbfgs.rs` already had; it changed no Tier 6 outcome, left Tiers 0/1 bit-identical and moved
  Tier 2 slightly in no direction (convergence 475/500 → 478/500).
- 2026-09-13 (`d6dcfc49`, #152): `Rtr` for every tier and as the CLI default.
- 2026-09-13 (`7757ece2`, #132, #134): empirical draw-based coverage. The first full-scale run at
  the `NaturalGradient` stage (Tier 0 converged 498/500, `SIGMA_ADD` 5.06% and `omega_variance`
  19.9% failing the then 5% bound, Wald coverage 92.0%/89.8%, against a stale report with 0/500
  and `THETA` 12.8%) is superseded by the tables above.
- 2026-09-13 (`ccdd91ff`, #162; `4d992478`, #114): optimum investigation closed; plateau
  convergence requires a bounded gradient.
- 2026-09-16, 2026-09-17 (`6f3e6b65`, `d9431711`, #21): joint-simultaneous arm; smoke runs got their
  own dataset filename.
- 2026-10-06 (`fdf7d433`, #265): plateau-tail probe in the oracle; no ladder value moved.
- 2026-10-09 (`8efc5e5f`, #273): smoke runs kept out of full-mode evidence (default label `smoke`).
- 2026-10-16 (#174): this page rewritten as the current record. The superseded Results table
  (Tiers 1/2 at smoke scale under `NaturalGradient`, Tier 1 converged 1/20; Tier 6 from the
  28-replicate `NaturalGradient` study with Laplace-vs-quadrature spread 2.2 to 26.0 and the
  `tier6_laplace_failure_map_nondegenerate` gate), the duplicate dense-`Rtr` Tier 6 table and the
  session-by-session Tier 6 narrative are in git history at `8efc5e5f`.
