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

Every number below that a report holds is rendered from that report by
`validation/scripts/render_calibration_ladder.py` (checked by `just check`); a number with no report
behind it carries its provenance next to it.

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
- **Cadence.** Everything here is on demand, the smoke slice included. #133 and #134, which kept it
  out of `just validation`, are closed, as is #162; it stays on demand by choice.
- **Open.** Tier 6 has not been checked against an external tool (nlmixr2 can fit ODE
  Michaelis-Menten models; doing it rigorously is not done). The `lme4` agreement on Tier 0 was
  measured on a `domain: "positive"` fixture and has not been re-run on the current
  `domain: "real"` one. The modest SE-to-spread mismatch behind part of the coverage gap is not
  investigated further, and a denser-sampling Tier-2-like fixture, the direct test of the
  `SIGMA_PROP` mechanism, is not built. **The optimum audit (#162) predates the current harness
  report and needs a rerun** (`just calibration-ladder-optimum-audit`; see the audit's section). The
  joint-simultaneous population optimizer has its own arm on this ladder
  ([`validation/joint_simultaneous_step/README.md`](../joint_simultaneous_step/README.md) §6).

### Full-mode verdict

<!-- cl-verdict:start -->
`verify_calibration_ladder.py --mode full` exits nonzero (status FAILED, 69 of 74 checks pass): every one of the 22 relative-bias gates passes, and 5 of the 17 gated Tier 0/1/2 coverage checks miss the 95% Wilson interval (Tier 0 `THETA` 91.8%; Tier 0 `omega_variance[ETA_THETA]` 92.4%; Tier 1 `omega_covariance[ETA_V,ETA_CL]` 92.8%; Tier 2 `CL` 92.8%; Tier 2 `omega_variance[ETA_CL]` 92.0%).
<!-- cl-verdict:end -->

Issue #162 explains them: Tiers 0, 1 and 6 show no harness or optimizer defect, and Tier 2's
shortfall is a `LaplaceContinuous` bias in `SIGMA_PROP` on its sparse design (below). No production
change follows.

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
  alone missed the plateau tail of a weakly identified posterior; the size of that error on the
  `agq_evidence` one-effect fixture is in [`validation/agq/README.md`](../agq/README.md). A
  well-identified axis keeps its single curvature window (regression test
  `a_well_identified_axis_keeps_the_single_curvature_window`), and the probe moved no ladder value
  (History). The probe is mode-centred and one-dimensional per axis, so a narrow secondary mode off the slice
  through the mode is still not found.

## Design adequacy

`validation/geometric_uncertainty/`'s harness refuses to run below a rule of thumb of **at least
ten subjects per free Omega term**. Applied here:

| Tier | Subjects | Free Omega terms | Subjects/term | Verdict |
|---|---|---|---|---|
| 0 | 40 | 1 (`var(ETA_THETA)`) | 40 | Comfortable; this model needs repeated measures, not time-richness, to separate omega from sigma, and has them |
| 1 | 24 | 3 (2 variances + 1 covariance, estimated although truth's covariance is 0) | 8 | Under the rule, but 12 dense observations/subject compensate: `nlmixr2` shows omega bias of the same sign on the same data (External validation), so this is an estimator/design property, not a MANTRA quirk |
| 2 | 40 | 3 | 13.3 | Comfortable |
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
`LaplaceContinuous` and independently implemented. No `lme4` or `nlmixr2` output is checked in:
the in-repo evidence on this page is rendered from reports, and the original comparisons are
recorded in History.

- **Tier 0 against `lme4`.** With `objective_tolerance` 1e-9 (the default 1e-4 declared
  `converged: true` at a gradient norm far from zero), MANTRA matched `lme4`'s exact ML estimate
  on every replicate of the original comparison (History). The in-repo counterpart is the exact
  closed-form oracle on all the harness datasets:

<!-- cl-tier0-exact:start -->
For all 500 datasets, the `NaturalGradient` fits audited at ccdd91ff were within 6.3e-05 nats of the exact minimum, with estimates within `THETA` 5.3e-03, `SIGMA_ADD` 6.0e-10, `omega_variance[ETA_THETA]` 3.0e-05 of the exact ML estimates; the current `Rtr` harness objectives are between -1.1e-13 and +9.7e-11 nats from the exact minimum (`optimum_audit_tier0_exact.json`).
<!-- cl-tier0-exact:end -->

- **Tier 1 against `nlmixr2`.** `CL`, `V` and Omega agreed with an independent FOCEI fit of the same
  data on every replicate of the original comparison (History).
- **Omega-variance bias is the estimator's.** The harness shows a downward bias in the Omega
  variances in every tier:

<!-- cl-omega-bias:start -->
| Tier | Omega term | Mean signed relative bias (MANTRA) |
|---|---|---:|
| 0 | `omega_variance[ETA_THETA]` | -1.07% |
| 1 | `omega_variance[ETA_CL]` | -2.84% |
| 1 | `omega_variance[ETA_V]` | -4.41% |
| 2 | `omega_variance[ETA_CL]` | -2.26% |
| 2 | `omega_covariance[ETA_V,ETA_CL]` | -1.91% |
| 2 | `omega_variance[ETA_V]` | -3.04% |
| 6 | `omega_variance[ETA_VMAX]` | -4.97% |
<!-- cl-omega-bias:end -->

  `nlmixr2` on the same Tier 1/2 data showed biases of the same sign in the original comparison
  (History). This is the documented tendency of
  Laplace/FOCE-type marginal-likelihood approximations to under-estimate between-subject variance
  on sparse designs (Wolfinger 1993; Vonesh 1996), shown here against an independent
  implementation on identical data.
- **The `converged` flag** (#114). The objective-plateau stop in `run_descent`/`bfgs.rs`/`rbfgs.rs`
  requires a bounded gradient (`FitConfig::plateau_gradient_multiplier`), which removes the false
  positive. The false negative (a slow `NaturalGradient` fit at its iteration cap at a correct point)
  is mitigated by `Rtr` being the default, not eliminated: a caller who selects
  `--optimizer natural-gradient` on a slow problem still gets an honest `converged: false`. This is
  why the verifier does not filter on `converged` and does not gate the rate.

## Results

<!-- cl-scale:start -->
Full scale, `Rtr`, seed 20260910: 500 replicates for Tiers 0/1/2 (a 1.9 percentage-point 95% CI half-width on coverage), 30 for Tier 6.
<!-- cl-scale:end -->

<!-- cl-results:start -->
| Tier | Converged | Relative bias (mean absolute) | Coverage (empirical draws) | Laplace vs quadrature (mean absolute) |
|---|---|---|---|---|
| 0 | 500/500 | `THETA` 2.75%, `SIGMA_ADD` 5.06%, `omega_variance[ETA_THETA]` 19.9%: all 3 within their bound | 91.8% to 95.0%; 1 of 3 pass; miss: `THETA` 91.8%, `omega_variance[ETA_THETA]` 92.4% | 3.3e-13 |
| 1 | 500/500 | `CL` 4.77%, `V` 4.99%, `SIGMA_ADD` 3.71%, `omega_variance[ETA_CL]` 24.7%, `omega_variance[ETA_V]` 23.5%: all 5 within their bound | 92.8% to 96.2%; 5 of 6 pass; miss: `omega_covariance[ETA_V,ETA_CL]` 92.8% | 0.09 |
| 2 | 489/500 | `CL` 4.04%, `V` 4.62%, `Ka` 4.23%, `SIGMA_ADD` 22.0%, `SIGMA_PROP` 17.3%, `omega_variance[ETA_CL]` 22.4%, `omega_covariance[ETA_V,ETA_CL]` 30.2%, `omega_variance[ETA_V]` 21.1%: all 8 within their bound | 92.0% to 95.0%; 6 of 8 pass; miss: `CL` 92.8%, `omega_variance[ETA_CL]` 92.0% | 0.36 |
| 6 | 29/30 | `KA` 2.40%, `V` 1.86%, `VMAX` 11.1%, `KM` 15.3%, `SIGMA_ADD` 17.2%, `omega_variance[ETA_VMAX]` 35.5%: all 6 within their bound | `KA` 90.0%, `V` 86.7%, `VMAX` 90.0%, `KM` 90.0%, `SIGMA_ADD` 90.0%, `omega_variance[ETA_VMAX]` 93.3% (reported, not gated) | 0.00091 |
<!-- cl-results:end -->

![Full-scale calibration ladder forest plots and Tier 6 failure map](assets/calibration_ladder_full.svg)

![Smoke-scale calibration ladder forest plots and Tier 6 failure map](assets/calibration_ladder_smoke.svg)

### Empirical draw-based coverage (#132, #134)

The symmetric Wald interval under-covers `omega_*`/`SIGMA_*` parameters near their positive/PSD
boundary, and the shortfall does not shrink toward nominal at the full replicate count: it is a
property of the interval, not of the sample size. `ParameterUncertaintyRequest`'s chart-space draws
(`draws: Option<UncertaintyDrawRequest>`, the mechanism `validation/geometric_uncertainty/`
validates for single-fit dOFV adequacy, 1,000 draws by default) give an interval that is
asymmetric exactly where the boundary skews the sampling distribution. The harness reports both
`covered_95` (Wald) and `covered_95_empirical`. The population Hessian is evaluated once per
replicate either way, and each draw is a cached-Cholesky whiten and an analytic forward map.

<!-- cl-wald:start -->
| Full scale (n=500 for Tiers 0/1/2) | Wald | Empirical draws |
|---|---|---|
| Tier 0 `THETA` / `omega_variance[ETA_THETA]` coverage | 92.2% / 89.8% | 91.8% / 92.4% |
| Tier 1 `omega_variance[ETA_CL]` / `omega_variance[ETA_V]` coverage | 90.4% / 89.2% | 94.8% / 93.4% (both pass) |
| Tier 2 coverage range over the 8 parameters | 88.2% to 94.4% | 92.0% to 95.0% (6 of 8 pass) |
<!-- cl-wald:end -->

<!-- cl-interval-independence:start -->
Point estimates do not depend on the interval: Tier 0 `omega_variance[ETA_THETA]` has mean absolute bias 19.92% whichever interval is used.
<!-- cl-interval-independence:end -->

The bias gates were therefore re-baselined into the `fixed`/`boundary` split above rather than
loosened.

<!-- cl-gap:start -->
**The remaining gap is not only boundary skew.** 5 of the 17 gated Tier 0/1/2 coverage checks still miss with the draws (Tier 0 `THETA` 91.8%; Tier 0 `omega_variance[ETA_THETA]` 92.4%; Tier 1 `omega_covariance[ETA_V,ETA_CL]` 92.8%; Tier 2 `CL` 92.8%; Tier 2 `omega_variance[ETA_CL]` 92.0%), and `THETA` and `CL` have no boundary. Empirical SD over mean reported SE is 1.06 (Tier 0 `THETA`), 1.03 (Tier 2 `CL`), 1.11 (Tier 2 `omega_variance[ETA_CL]`), inside the [0.7, 1.4] band the verifier gates. A ratio above one means the analytic SE is smaller than the replicate-to-replicate spread, which can cost a few points of coverage whatever the interval's shape, since the draws come from the same covariance.
<!-- cl-gap:end -->

This looks like a modest optimism of the observed information at a finite-sample fitted point and
is not investigated further. Whether truth is even the finite-sample optimum was #162's question.

### Is the harness fit at the finite-sample optimum? (#162)

The on-demand tools `crates/mantra-fit/examples/calibration_ladder_optimum_audit.rs`,
`calibration_ladder_design_scaling.rs`, `validation/scripts/audit_calibration_optimum_tier0.py`,
`analyze_calibration_optimum_audit.py` and `analyze_design_scaling.py` read the checked-in
full-scale datasets, never a re-simulated one; the optimum audit re-evaluates each replicate's
objective against the report's `objective` before trusting anything else it computes.

**What the audit read.** The audit ran at ccdd91ff, against the `NaturalGradient` harness report of
that revision, kept as `reports/calibration_ladder_full_7757ece2.json`. `calibration_ladder_full.json`
has since been regenerated with `Rtr` for every tier (d6dcfc49, e45ab35d), so the audit's
`harness_objective` is the `NaturalGradient` fit's, not the current report's. **The audit needs a
rerun at the current harness report: `just calibration-ladder-optimum-audit`.** Until then the
tables below describe the `NaturalGradient` fits, and the last table of this part recomputes what
it can from the current `Rtr` report. The audit's objective re-evaluation:

<!-- cl-audit-status:start -->
| Tier | Audited | Audit harness objective equal to the NaturalGradient report | Equal to the current report | Objective re-evaluation above tolerance | Largest difference (nats) |
|---|---:|---:|---:|---:|---:|
| 1 | 500 | 500 | 0 | 0 of 500 | 3e-07 |
| 2 | 500 | 500 | 0 | 17 of 500 | 1.1 |
| 6 | 30 | 30 | 30 | 0 of 30 | 1.3e-07 |
<!-- cl-audit-status:end -->

The Tier 2 mismatches above tolerance are already present against the `NaturalGradient` report the
audit read; they are not an effect of the report having moved.

**Is the fitted point a minimum, and is truth's NLL ever below it?**

<!-- cl-minimum:start -->
Tier 0's exact closed-form oracle finds all 500 replicates within 6.3e-05 nats of the true minimum. Continuing each Tier 1/2/6 fit with `Rtr` finds an improvement above 1e-2 nats on 24/500 Tier 1 replicates (max 0.078 nats) and 5/500 Tier 2 replicates (max 2.4 nats), and on Tier 6 at most 1.0e-07 nats. Truth's NLL is below the fit minimum on 0/500 replicates of Tier 0, 0/500 replicates of Tier 1, 0/30 replicates of Tier 6 and 3/500 replicates of Tier 2.
<!-- cl-minimum:end -->

<!-- cl-three-summary:start -->
Truth's NLL is below the `NaturalGradient` fit on 3/500 (0.6%) Tier 2 replicates (200, 377, 418):
<!-- cl-three-summary:end -->

<!-- cl-three:start -->
| Replicate | NaturalGradient fit NLL | Converged, iterations | Relative bias range | NLL at truth | Truth below fit by | Current `Rtr` fit NLL | Converged, iterations |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 118.093 | no, 5 | -486% to +271% | 67.784 | 50.3 | 65.807 | yes, 10 |
| 377 | 83.142 | yes, 124 | -96% to +118% | 62.058 | 21.1 | 60.076 | yes, 13 |
| 418 | 62.721 | no, 24 | -100% to +99% | 50.892 | 11.8 | 39.941 | yes, 14 |
<!-- cl-three:end -->

The `NaturalGradient` fits of these replicates are degenerate (the biases in the table). The
current `Rtr` harness fits all three at an NLL below truth's, so this is a starting-point problem of
the single perturbed start, not an unreachable truth. It does not touch the statistics below, which
start every fit from truth:

<!-- cl-multistart:start -->
In the design-scaling sweep every fit starts from truth, and truth's NLL is below the refit's on 0 of 496 at 1x, 0 of 248 at 2x, 0 of 124 at 4x, 0 of 62 at 8x, 0 of 31 at 16x Tier 2 groups.
<!-- cl-multistart:end -->

**The same questions against the current `Rtr` report**, with the audit's objective at truth and
best audited objective (the lower of the `NaturalGradient` fit and its `Rtr` continuation):

<!-- cl-current:start -->
| Tier | Current fit more than 1e-2 nats above the best audited objective | Truth below the current fit | Mean 2(NLL(truth) - NLL(fit)) | Truth outside the 95% chi-square region |
|---|---|---|---|---|
| 1 | 0 | 0/500 | 6.05 (expected 6) | 23/500 (4.6%) |
| 2 | 3 (max 2.91 nats; replicates 255, 325, 446) | 0/500 | 8.88 (expected 8) | 36/500 (7.2%) |
| 6 | 0 | 0/30 | 6.42 (expected 6) | 2/30 (6.7%) |
<!-- cl-current:end -->

The first column counts replicates where the current fit sits above the best objective the audit
found, so a single `Rtr` fit from the perturbed start is not always at the finite-sample optimum.

**Is truth inside its own 95% likelihood-ratio region at the nominal rate?** `2 (NLL(truth) −
NLL(fit))` should be chi-square with `p` degrees of freedom, so truth should fall outside its 95%
region about 5% of the time (audit, `NaturalGradient` fits continued with `Rtr`):

<!-- cl-lr:start -->
| Tier | n | Truth outside 95% LR region | KS p-value | Verdict |
|---|---:|---|---|---|
| 0 (exact closed-form oracle) | 500 | 6.2% [4.4, 8.7%] | 0.0522 (chi-square with 3 degrees of freedom) | consistent with nominal |
| 1 | 500 | 4.6% [3.1, 6.8%] | 0.297 (chi-square with 6 degrees of freedom) | consistent with nominal |
| 2 | 500 | 7.2% [5.2, 9.8%] | 4.72e-05 (chi-square with 8 degrees of freedom) | above nominal |
| 6 | 30 | 6.7% [1.8, 21.3%] | 0.378 (chi-square with 6 degrees of freedom) | consistent with nominal (underpowered) |
<!-- cl-lr:end -->

Tier 1's residual Wald misses are therefore finite-sample noise on a calibrated objective. Tier 2's
truth sits further from the optimum than MLE variability predicts, independently of the interval.

**Does Tier 2's miscalibration shrink as the design grows?** For a scale factor K, every
consecutive group of K replicates of the base replicates is concatenated, subjects renamed, into one
`K * N`-subject dataset and fitted from truth (Tier 6 re-simulated at a larger base count than its
checked-in harness run). The total subjects fitted per scale is `R * N`, so the sweep costs about
five baseline runs.

<!-- cl-scaling:start -->
| Tier | Scale | Subjects/group | Groups | Truth outside 95% LR region |
|---|---|---|---|---|
| 1 | 1x to 16x | 24 to 384 | 496 to 31 | 3.2% to 6.5%; every Wilson CI contains 5% |
| 2 | 1x to 16x | 40 to 640 | 496 to 31 | 6.5% to 16.1%; Wilson CI excludes 5% at 1x, 2x, 8x; above 5% at every scale |
| 6 | 1x to 16x | 8 to 128 | 64 to 4 | 0.0% to 25.0%; Wilson CI excludes 5% at 2x, 4x |
<!-- cl-scaling:end -->

Tier 1 stays calibrated at every scale. Tier 2 stays above the nominal 5% at every scale with no
trend toward it as subjects grow, which rules out "needs more replicates" (the largest scales have
few groups, so their intervals are wide). Tier 6 has at most a few dozen groups and as few as a
handful, so its fractions are noisy and show no monotone trend in scale; it is inconclusive.

**Which parameter, and is it bias or noise?** A parameter with finite-sample noise should see its
bias and t-statistic decay as subjects grow. `SIGMA_PROP` does not:

<!-- cl-sigma-prop-text:start -->
At the largest scale (640 subjects/group) `SIGMA_PROP` has |t| = 5.3 and bias -3.9%; the next largest is `SIGMA_ADD` at |t| = 2.4. For comparison `omega_variance[ETA_V]` goes from -3.1% (t = -2.7) at 40 subjects/group to -0.6% (t = -0.5) at 640.
<!-- cl-sigma-prop-text:end -->

<!-- cl-sigma-prop:start -->
| Subjects/group | 40 | 80 | 160 | 320 | 640 |
|---|---:|---:|---:|---:|---:|
| bias | -7.4% | -5.4% | -4.5% | -4.2% | -3.9% |
| t-statistic | -7.9 | -6.0 | -5.5 | -4.7 | -5.3 |
<!-- cl-sigma-prop:end -->

The bias levels off rather than decaying: a bias of the point estimate, not an SE-scaling problem,
and not fixable with subjects. It matches the documented bias of Laplace/FOCE-type approximations
for residual-error variance components on designs with few observations per subject (Wolfinger 1993;
Vonesh 1996), and Tier 2 has the fewest of any tier (3/subject). The sweep varies subjects, not
observations per subject, so it is consistent with that mechanism without proving it.

**Answer.** Tiers 0, 1 and (within this study's power) 6 show no harness or optimizer defect: fits
reach minima and truth falls inside its likelihood region at nominal rates as the design scales.
Tier 2's shortfall is a `LaplaceContinuous` bias in `SIGMA_PROP` on a 3-observation/subject design,
independent of subject count. `LaplaceContinuous` is named to avoid a NONMEM/FOCEI-equivalence
claim; this is expected estimator behaviour for the design, not a defect. The audit-derived parts of
this answer are those of the `NaturalGradient` run and wait on the rerun.

### Rtr as every tier's optimizer, and the CLI default (#152)

The same full-scale harness and seed under both optimizers (the `NaturalGradient` run is
`reports/calibration_ladder_full_7757ece2.json`, kept for this comparison):

<!-- cl-ng-rtr:start -->
| Metric | Tier 0 `NaturalGradient` | Tier 0 `Rtr` | Tier 1 `NaturalGradient` | Tier 1 `Rtr` | Tier 2 `NaturalGradient` | Tier 2 `Rtr` |
|---|---|---|---|---|---|---|
| converged | 498/500 | 500/500 | 52/500 | 500/500 | 478/500 | 489/500 |
| mean runtime/replicate | 2546 ms | 184 ms (13.8x faster) | 1004 ms | 178 ms (5.6x faster) | 780 ms | 222 ms (3.5x faster) |
| mean iterations | 135.7 | 8.8 | 246.4 | 10.8 | 130.6 | 14.6 |
<!-- cl-ng-rtr:end -->

<!-- cl-ng-rtr-text:start -->
Across Tiers 0 to 2 the two runs' mean absolute relative bias differs by at most 1.00 percentage points for any parameter, and their empirical-draw coverage by at most 0.8 points. `NaturalGradient` leaves Tier 1 at its 250-iteration cap on 451/500 replicates (90%), `Rtr` at a mean of 10.8 iterations.
<!-- cl-ng-rtr-text:end -->

The runtimes are wall-clock from runs at different revisions (7757ece2 and the current report), so
the ratios are indicative. On these closed-form kernels both optimizers reach the same optimum, so
bias and coverage do not move. What moves is cost and the `converged` diagnostic. This is item 4(b) of #152's decision gate.
Item 4(a), the matrix-free `HessianAction`, stays non-default: the dense/matrix-free crossover
(`validation/laplace_joint_hessian_vector_spike/README.md`; dense wins for few fixed effects) covers
every tier here (`p_fixed` 1/3/3, and 4 on Tier 6).

### Tier 6: identifiability, cost and optimizer

Tier 6's `generic_ode` Michaelis-Menten component is the ladder's hardest case.

- **Identifiability (#113).** A single random effect (`ETA_KA` removed; `Ka_i` is a plain fixed
  effect), giving the subjects per free Omega term in Design adequacy. Sampling windows are placed
  from the truth model's concentration-time profile (100 mg bolus into `Depot`, `Ka=1.0`, `V=5`,
  `Vmax=5.0`, `Km=2.0`): `(0.75, 1.5)` near the typical peak, `(2.5, 4.0)` for the transition, and
  `(5.5, 9.0)` so the typical subject is sub-`Km` for the whole window. No fixed window guarantees
  both regimes for every draw, an accepted limitation of sparse sampling. The design it replaced
  had a likelihood ridge between `KA`, `KM` and `VMAX` (History).
- **Cost (#112).** Per-replicate runtime is in the table below. Before #117, #118, #119 and #124 the
  fit was prohibitive (History).
- **Why `Rtr` (#133).** Under `NaturalGradient` Tier 6 did not converge within the iteration budget
  and coverage of even `KA` and `V` was below nominal (table below). Quadrupling the budget (a
  temporary local edit, History) left every estimate essentially where it was at a multiple of the
  runtime: a plateaued optimizer, not a slow one. `--eta-optimizer fisher-scoring` was far slower
  than `damped-newton` on the same replicates (as #125 found). `TrustRegion` and natural-gradient
  step and `metric_ridge` tuning were not tried. `Rtr` resolves it, on the same seed:

<!-- cl-tier6:start -->
| Metric | `NaturalGradient` (n = 28 of 30 successful) | `Rtr` (n = 30) |
|---|---|---|
| converged | 0/28 | 29/30 |
| iterations (mean, range) | 215.9 (23-250) | 32.5 (22-89) |
| runtime/replicate (mean, range) | 44.5 s (7.7-148.1 s) | 6.3 s (3.4-15.2 s) |
| `KA` / `V` mean absolute bias | 8.9% / 6.0% | 2.4% / 1.9% |
| `VMAX` / `KM` mean absolute bias | 29.1% / 30.9% | 11.1% / 15.3% |
| `SIGMA_ADD` / omega mean absolute bias | 65.0% / 101.2% | 17.2% / 35.5% |
| `KA` / `V` / `VMAX` / `KM` 95% coverage, Wald | 64.3% / 64.3% / 71.4% / 71.4% | 90.0% / 86.7% / 90.0% / 90.0% |
| `KA` / `V` / `VMAX` / `KM` 95% coverage, empirical draws | not reported by that run | 90.0% / 86.7% / 90.0% / 90.0% |
| smallest `VMAX` / `KM` estimate (fraction of truth) | 0.16 / 1.2e-09 | 0.77 / 0.58 |
| Laplace-vs-quadrature error (mean) | 596.9 (before the oracle fix of #161) | 0.0009 |
<!-- cl-tier6:end -->

The smallest-estimate row is the check for the degenerate `VMAX`/`KM` → 0 collapse
`NaturalGradient` produced on its hardest replicates.

<!-- cl-tier6-text:start -->
The `Rtr` fits' Wald coverage ranges from 76.7% to 90.0% across the 6 parameters, and 2/30 fits are false convergences.
<!-- cl-tier6-text:end -->

These are the near-boundary pattern of Tiers 0-2, not specific to `Rtr`. `Rtr`'s trust-region
radius starts from `initial_step.max(1.0)`, so Tier 6 uses the default `initial_step` like the other
tiers.

**The matrix-free `HessianAction` is the same trust-region subproblem solved by another backend**
(#152). A one-off Tier 6 run with it (a temporary local edit, no report; History) matched the dense
run within Monte Carlo noise and was slower per replicate, because shared `generic_ode` integration
dilutes its overhead; #152 discloses a two-jet-sweep redundancy (gradient and Hessian-vector setup
each pay for an independent per-subject jet sweep). The ODE-free slowdown is measured in
[`validation/optimizer_scaling/`](../optimizer_scaling/README.md). Tier 6's fixed-effect count
(`KA`, `V`, `VMAX`, `KM`; plus one random effect and `SIGMA_ADD`) is under the crossover, so the
default stays.

## Filed issues from this work

| Issue | What | Status |
|---|---|---|
| [#111](https://github.com/jprybylski/mantra/issues/111) (`gen:G0`) | `domain: "real"` fixed effects got an effectively zero gradient in `generic_ode`: the diffsol forward-sensitivity closure hardcoded the log chart's `dp/dtheta = p` | Fixed, with regression tests in `mantra-engine::ode` and `mantra-fit`; Tier 0 uses `domain: "real"` |
| [#112](https://github.com/jprybylski/mantra/issues/112) | Tier 6 `generic_ode` fitting was disproportionately slow | Fixed (#117, #118, #119, #124); History |
| [#113](https://github.com/jprybylski/mantra/issues/113) | Tier 6 fixture under-identified (KA/Km/Vmax ridge) | Fixed: single random effect, repositioned windows; History |
| [#114](https://github.com/jprybylski/mantra/issues/114) | `converged` unreliable in both directions | Closed: false positive fixed (`FitConfig::plateau_gradient_multiplier`); false negative mitigated by `Rtr` as default (#152) |
| [#132](https://github.com/jprybylski/mantra/issues/132) | Tier 0 (`domain: "real"`) failed every full-scale gate; fits stopped after a few iterations | Closed: fixed by the conditional-mode and closure fixes (`d121881`, #143, #154, #155, #157), confirmed at full scale; draw-based coverage resolves its bias gates and one of its three coverage gates; residual in #162 |
| [#133](https://github.com/jprybylski/mantra/issues/133) | Tier 6 fits did not converge in the iteration budget; coverage below nominal even for `KA`/`V` | Closed: `Rtr` (table above) |
| [#134](https://github.com/jprybylski/mantra/issues/134) | Tier 1/2 full-scale gates had never been validated | Closed: validated; draw-based coverage resolves all bias gates and most coverage gates; residual in #162 |
| [#161](https://github.com/jprybylski/mantra/issues/161) | The quadrature oracle was not adaptive (even panels over the prior-scale domain) | Fixed: mode-centred, curvature-sized windows |
| [#162](https://github.com/jprybylski/mantra/issues/162) | Why full-scale coverage still falls short of nominal | Closed: no defect on Tiers 0/1/6; Tier 2 is a `SIGMA_PROP` estimator bias on its sparse design; the audit itself awaits a rerun at the current harness report |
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
python3 validation/scripts/render_calibration_ladder.py .   # this page's numbers, from the committed reports
```

`just calibration-ladder-smoke` runs
`python3 validation/scripts/generate_calibration_ladder_events.py .`, then
`cargo run -q --release -p mantra-fit --example calibration_ladder -- --replicates 20 --tier6-replicates 5 --seed 20260910 --dataset-label smoke --output validation/calibration_ladder/reports/calibration_ladder_smoke.json`,
then `verify_calibration_ladder.py . --mode smoke` and `plot_calibration_ladder.py . --mode smoke`.
The recipes write into [`fixtures/`](fixtures/), [`reports/`](reports/) (including
`reports/datasets/`, the exact per-replicate data fitted) and [`assets/`](assets/). The two
revision-named reports (`calibration_ladder_full_7757ece2.json`, `calibration_ladder_full_6b39a082.json`)
are the superseded `NaturalGradient` runs the `Rtr` comparison above reads; no recipe rewrites them. The
oracle's regression test runs in `just check`
(`cargo test -p mantra-reference marginal_loglik_1d_stays_finite_when_the_mode_is_far_from_zero`).

## History

- 2026-09-09 (`3738752b`, #10): ladder added. Tier 0 first ran on a `domain: "positive"` fixture
  while #111 (zero gradient for `domain: "real"` in `generic_ode`) was open; fixed in `4ba16445`.
  The `lme4` and `nlmixr2` comparisons quoted above were made then and at `6b39a082`: Tier 0
  matched `lme4`'s ML estimate to about 1e-4 relative on every replicate of 20, and Tier 1 matched
  `nlmixr2` to about 1% (the external fits are not in the repository).
- 2026-09-10 (`6b39a082`, #113): Tier 6 redesigned to one random effect and repositioned windows.
  The replaced design had 3 free Omega terms over 8 subjects (2.7 subjects/term) and a ridge: over
  5 replicates `KA` was biased low in every replicate (42-61%), traded against `KM`/`VMAX`; after
  the redesign `KA` mean absolute bias was 8.9% under the optimizer of the time. The sampling
  windows were then placed about 4-6x `Km` at the typical peak, with time-to-sub-`Km` varying about
  5x over the plausible `Vmax_i` range. The run at this revision is kept as
  `reports/calibration_ladder_full_6b39a082.json` (its Tier 6 is the `NaturalGradient` column above).
- Tier 6 fit cost (#112, #117, #118, #119, #124): a 30-iteration fit took 23+ CPU-minutes (killed)
  for 8 subjects before, and about 17-45 s after; the current per-replicate runtime is in the Tier 6
  table.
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
- 2026-09-13 (`d6dcfc49`, #152): `Rtr` for every tier and as the CLI default. The Tier 6 `Rtr`
  decision (#133) also retired a quadrupled-budget `NaturalGradient` probe (a temporary local edit:
  every estimate within about 1% of its 250-iteration value at 2-7x the runtime) and a
  `--eta-optimizer fisher-scoring` probe (over 55 minutes on 5 replicates that `damped-newton`
  finishes in about 12); neither left a report. The same entry's matrix-free check: a 5-replicate
  Tier 6 run with `Rtr` + `ImplicitAdjoint` (the matrix-free `HessianAction`; a temporary local edit
  at `ef3b2c18`, no report) converged every replicate within the dense run's Monte Carlo noise and
  ran slower per replicate.
- 2026-09-13 (`7757ece2`, #132, #134): empirical draw-based coverage. The `NaturalGradient`-stage
  full-scale run of Tiers 0 to 2 is kept as `reports/calibration_ladder_full_7757ece2.json`; the run
  it superseded (Tier 0 converged 0/500 and `THETA` bias 12.8%, from a stale report) is
  `reports/calibration_ladder_full_6b39a082.json`.
- 2026-09-13 (`ccdd91ff`, #162; `4d992478`, #114): optimum investigation closed, run against the
  `NaturalGradient` harness report; plateau convergence requires a bounded gradient.
- 2026-09-16, 2026-09-17 (`6f3e6b65`, `d9431711`, #21): joint-simultaneous arm; smoke runs got their
  own dataset filename.
- 2026-10-06 (`fdf7d433`, #265): plateau-tail probe in the oracle; in an instrumented smoke-scale
  run it did not fire on any tier, so no ladder value moved (no report; see git history at
  `fdf7d433`).
- 2026-10-09 (`8efc5e5f`, #273): smoke runs kept out of full-mode evidence (default label `smoke`).
- 2026-10-16 (#174): this page rewritten as the current record, with its numbers rendered from the
  reports. The superseded Results table (Tiers 1/2 at smoke scale under `NaturalGradient`, Tier 1
  converged 1/20; Tier 6 from the 28-replicate `NaturalGradient` study with Laplace-vs-quadrature
  spread 2.2 to 26.0 and the `tier6_laplace_failure_map_nondegenerate` gate), the duplicate
  dense-`Rtr` Tier 6 table and the session-by-session Tier 6 narrative are in git history at
  `8efc5e5f`.
