# Series-backed covariates under occasion-level execution (issue #245)

A time-varying covariate (`WT(t)`, a formulation level) changes a kernel's parameters *inside* an
occasion. The occasion drive reseeds the (occasion, period) pair in force at every covariate
breakpoint as well as at every occasion boundary, integrating to the breakpoint on the outgoing
coefficients and continuing from the same state. State and its derivatives are continuous across a
breakpoint; a covariate value is data, so it adds no derivative slot at any order.

Kernels that read a series (`one_compartment_linear`, `mammillary_linear`, `generic_ode`) execute it
under occasion draws, `iov_lumped` included. The other kernels still reject a series-backed covariate
at binding time (`series_scoped_parameters_for`). The truncated derivative scopes keep their existing
kernel limits (one-compartment and `generic_ode` only).

## Evidence

`crates/mantra-engine/tests/occasion_series_covariates.rs` (runs in `just check`, well under a
second):

- **Independent oracle.** A hand-written piecewise closed form for the IV-bolus one-compartment
  model, `CL(t) = CL x multiplier(cov(t)) x exp(eta + kappa_g)`, with no kernel code involved. Weight
  changes land inside occasions, on a boundary exactly where a dose opens one, and inside the last
  occasion. Values agree on every kernel (to 1e-10 closed form, 1e-6 mammillary, 1e-5 `generic_ode`),
  for `step_forward` and `step_backward`, and for a categorical covariate on the one-compartment and
  mammillary kernels.
- **Derivatives.** Gradient and Hessian over `[eta; kappa per occasion]` against central finite
  differences of the closed form, on all three kernels; the joint pass's fixed-effect gradient
  (`CL`, and the allometric exponent the covariate enters through); `iov_lumped` second and third
  order (the third against differences of the second-order Hessian); a period-level block, where a
  period switch happens with no occasion switch; the Laplace search and, on the one-compartment and
  `generic_ode` kernels, its block-eliminated twin, whose reported conditional NLL equals the closed
  form's at their own modes.
- **Smooth covariates.** `generic_ode` integrates the interpolant continuously and matches an RK4
  oracle that reads it at every stage; it is *not* equal to the closed-form resampling, so the test
  would catch the ODE path degrading to it. Closed-form kernels resample at record times, as without
  occasions.
- **Negative controls.** Two wrong implementations built from the same closed form, one dropping
  every breakpoint after t = 0 and one freezing the covariate at its value on entry to each occasion
  (the behaviour this issue replaces), disagree with every kernel by far more than the tolerance
  (checked on the data, so a control that cannot be told apart from the truth fails the test).
- Against the previous source the new tests fail with `unresolved fixed parameter or covariate WT`.

## Recovery

`crates/mantra-fit/tests/occasion_series_covariate_recovery.rs`, `#[ignore]`d (run with
`just check-heavy`). 40 subjects, a one-compartment IV bolus, a weight that changes at t = 6, 18
and 30 (in the middle of the occasions opened by doses at 0, 12, 24) by an independent log-normal
step, with true values `CL` 4, `theta` 0.75, `SIGMA` 0.15, `Omega` 0.04 and occasion variance 0.09.
The data come from the closed-form solution and a plain xorshift RNG. The exact-weight fit and two
controls on the same observations (the baseline weight only, and the weight change moved to the
next dose, i.e. reseeding at occasion boundaries only) go through
`fit_trust_region_occasion`.

The test asserts that the exact-weight fit converges with `theta` within 0.15 of the truth, `CL`
within 12% and `SIGMA` within 25%, and that each control's residual SD is more than 1.5 times the
exact fit's and its objective more than 100 units worse: the within-occasion swing a control never
sees has nowhere to go but the residual. Their `theta` is *not* reliably worse (the between-subject
baselines also inform it), so none is claimed. The test prints each fit's estimates but writes no
report, so the estimates are not stated here (producer pending).

**Start sensitivity (issue #246, resolved).** The occasion fit used to stop at start-dependent
objectives and report converged (see History). Two causes: its plateau stop had no step-size gate
(it now shares `rtr_plateau_converged` with `fit_rtr`), and the quadratic model omitted the Laplace
log-determinant's curvature, so honest fits crawled along the `CL`-`Omega` valley for thousands of
iterations (a secant correction now supplies it). From the starts `(CL, theta)` = (5.2, 0.3),
(5.2, 0.75), (4.0, 0.3) and (2.8, 0.5) the fit converges on the gradient test to one optimum
(objectives within 0.05, `CL` within 0.05 and `Omega` within 0.005 of the first start's), asserted
by `the_occasion_fit_reaches_the_same_optimum_from_different_starts`.

## Not covered

- `generic_ode`'s directional and adjoint drivers (Stage 2 of issue #60), and the one-compartment
  directed third-order pass beyond what `iov_lumped` exercises.
- A series-backed *categorical* covariate reaching a `dose_values` source stays rejected at binding;
  a numeric series (or a marker) may feed one (below).

## A dose value reading a series (issue #237)

A crossover's bioavailability `F_i = exp(LF_TRT x TRT + b)` reads the per-period formulation `TRT`,
a numeric series. The dose scheduler evaluates each dose's value with the series values in force at
the dose's time: every series record at or before it, which is the rule the kernels apply to a
structural parameter at the same instant (`covariates::apply_due_series_breakpoints`), so a series
record ordered after the dose at the same time still governs it. A parameter that reads a series is
never cached across doses.

`crates/mantra-engine/tests/series_dose_values.rs` (in `just check`) holds it against a hand-written
piecewise closed form for one-compartment first-order absorption (no kernel code), with the second
dose given while the first period's depot and central amounts are still present and `Ka` also
switching with `TRT`:

- values to `1e-10` with `b` a subject-level eta and with `b` an occasion-level kappa (between-
  occasion variability on `F`), with the period-2 series record before and after the dose;
- eta and kappa gradients against central differences of the closed form (relative `1e-6`), and the
  `F` coordinate's second derivative (`d2C/db2 = C` before the second dose, `1e-8`);
- two negative controls built from the same closed form, `F` frozen at the subject's first covariate
  value and `F` read from the covariate before a same-time series record, which disagree with the
  kernel by more than 5%;
- the `initial_state` and likelihood refusals unchanged.

The absorption phase-time cut list, the mammillary complex-dosing split and the transit history,
which evaluate a dose value without the scheduler, refuse such a model by name.

## History

- 02516d5b (2026-09-30): a recovery table printed by the heavy test before issue #246 (exact-weight
  objective 194.1, `CL` 4.26; controls 470.9 and 444.0 with residual SD 0.322 against 0.161),
  hand-copied and left unchanged when 419814d0 moved the exact fit's optimum; superseded by the
  test's assertions above; see the page's history at 419814d0.
- 419814d0 (2026-09-30): before the #246 fix the fit stopped at objective 203 (`CL` 5.07) from a
  `CL` start 30% high against 194 (`CL` 4.26) from the true `CL`, at gradient norms near 0.1 against
  the 1e-3 tolerance; after it, every start reached objective 193.759 (`CL` 4.179, `Omega` 0.0261)
  in 12-25 iterations, as printed by the test once; superseded by the start-agreement assertion;
  see the page's history at 419814d0.
