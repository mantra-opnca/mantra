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
`just check-heavy`, about 30 s in release). 40 subjects, a one-compartment IV bolus, a weight that
changes at t = 6, 18 and 30 (in the middle of the occasions opened by doses at 0, 12, 24) by an
independent log-normal step. The data come from the closed-form solution and a plain xorshift RNG.
Fit through `fit_trust_region_occasion_experimental`:

| fit | converged | objective | CL (4) | theta (0.75) | SIGMA (0.15) | Omega (0.04) | occasion variance (0.09) |
|---|---|---|---|---|---|---|---|
| exact weights | yes | 194.1 | 4.26 | 0.703 | 0.161 | 0.026 | 0.107 |
| baseline weight only (control) | yes | 470.9 | 4.12 | 0.715 | 0.322 | 0.038 | 0.170 |
| change moved to next dose (control) | yes | 444.0 | 4.22 | 0.673 | 0.322 | 0.026 | 0.107 |

Both controls double the residual SD and are worse by 250-280 objective units: the within-occasion
swing they never see has nowhere to go but the residual. Their `theta` is *not* reliably worse (the
between-subject baselines also inform it), so none is claimed.

**Start sensitivity, not caused by this change.** From a `CL` start 30% high the same exact-weight
fit stopped at objective 203 (`CL` 5.07, `Omega` 0.062) and was reported converged, against 194 from a
start at the true `CL`. The `CL`-`Omega` valley is flat enough that the outer optimizer stops short of
it; the fit from the true `CL` therefore starts there, and `theta` and `SIGMA` start well off.

## Not covered

- `generic_ode`'s directional and adjoint drivers (Stage 2 of issue #60), and the one-compartment
  directed third-order pass beyond what `iov_lumped` exercises.
- Execution-time dose resolution (`dose_values`) reading a series is rejected at binding, as before.
