# Curve trajectories: exactness (issue #216)

A FREM trajectory may be a **curve**: an individual parameter that is an explicit function of a
clock and of the trajectory's own fixed and random effects, observed through an output port that
is exactly that parameter (`docs/covariate-trajectories.md`). This page checks that contract on
every commit. It runs the `mantra` binary as a user would
(`validation/scripts/covariate_trajectories_evidence.py --page exactness`), and the tables are
rendered from [`reports/exactness.json`](reports/exactness.json) by
`render_covariate_trajectories.py`, which fails when a statement here no longer holds. The
derivative checks run as cargo tests in `just check`:

- `crates/mantra-engine/tests/frem_trajectory_curve.rs`: response and measurement derivatives of
  orders 1-4 through an exponential-approach curve read by clearance, against the closed form.
- `crates/mantra-information/tests/frem_trajectory_curve_closure.rs`: the single-level Laplace
  closures against central differences.
- `crates/mantra-model/tests/frem_trajectory_compile.rs`: every compile rule.
- `crates/mantra-identifiability/tests/laplace_expected_score.rs`: the operator below.

## The linear curve is the state trajectory it replaces

`q_i(t) = A0 + b0 + (A1 + b1) t`, written as a curve
([`../fixtures/linear_curve.model.json`](../fixtures/linear_curve.model.json)), is the linear state
trajectory of the longitudinal FREM page (`dW/dt = A1 + b1`, `W(0) = A0 + b0`) written out. The
model is linear-Gaussian in `(eta, b)`, so `LaplaceContinuous` is the joint likelihood exactly.
The oracle is that likelihood in NumPy, from the stacked Gaussian of each subject's observed
records. The script holds every subject's term within `1e-10` of the oracle and of the state
version.

<!-- linear:start -->
| subject | oracle (NumPy) | curve | state | curve − oracle | curve − state |
|---|---:|---:|---:|---:|---:|
| s1 | -3.5888248853 | -3.5888248853 | -3.5888248853 | 2.2e-15 | 0.0e+00 |
| s2 | 0.082060603593 | 0.082060603593 | 0.082060603593 | 4.7e-16 | 0.0e+00 |
| s3 | -0.250557823173 | -0.250557823173 | -0.250557823173 | 2.8e-16 | 0.0e+00 |
| s4 | 0 | 0 | 0 | 0.0e+00 | 0.0e+00 |
<!-- linear:end -->

## Every form the macro writes

`mantra model add-trajectory` applied to the recovery study's PK model, which reads weight as data,
with `--replace-covariate-reads`. Each result compiles, and is evaluated on three subjects.

<!-- forms:start -->
| form | the curve `add-trajectory` wrote | objective |
|---|---|---:|
| linear | `W0 * exp(ETA_W0) + WSLOPE * time(h)` | 58.543 |
| exponential | `WINF + (W0 * exp(ETA_W0) - WINF) * exp(-(KW * time(h)))` | 148.124 |
| logistic | `WLO * exp(ETA_W0) + (WHI - WLO * exp(ETA_W0)) / (1.0 + exp(-(KW * (time(h) - TW))))` | 57.0189 |
| emax | `W0 * exp(ETA_W0) + WMAX * (time(h) / T50) ^ HILL / (1.0 + (time(h) / T50) ^ HILL)` | 47.0837 |
| rcs | `W0 * exp(ETA_W0) + WSLOPE * time(h) + WS1 * g1(time(h)) + WS2 * g2(time(h))` (`g_j`: the spline's truncated cubics, written out in the model) | 58.543 |
<!-- forms:end -->

## Refusals

<!-- refusals:start -->
| case | stage | refusal |
|---|---|---|
| a trajectory that is both a state and a curve | compile | validation error: FREM trajectory of WT declares both a `state` and a `curve`; a trajectory is exactly one of a `state` and a `curve` |
| a measurement of a function of the curve | compile | validation error: FREM trajectory of WT: endpoint WT_OBS must predict an output port that is exactly curve W_i (`{"op": "individual", "id": "W_i"}`); a measurement observes the trajectory, not a function of it |
| a curve with nothing to estimate | compile | validation error: FREM trajectory of WT reads no random effect and no population parameter; a trajectory with nothing to estimate is a known function of time |
| a population curve whose every parameter is held | fit | validation error: FREM trajectory of WT has no random effects, and the request holds every population parameter it reads (HILL, T50, W0, WMAX); a trajectory with nothing to estimate is a known function of time |
| an emax curve read before time zero | authoring | operation 0: add_trajectory: an emax trajectory in the event time is not defined before time zero, but its window starts at -24 |
| a spline without knots | authoring | `--form rcs` needs `--knots` |
<!-- refusals:end -->

## What a sparse trajectory identifies, before a fit

A random intercept and slope measured with error has four unknowns behind its measurements'
covariance: two variances, their covariance and the error. With `m` measurement times the
covariance has `m(m+1)/2` entries. This study runs `mantra identifiability` on the trajectory
alone, with twenty subjects per design, and compares three operators:

- `laplace_expected_score_information`, which covers every coordinate together;
- the separately named Omega block;
- the separately named residual block.

The two-times null mixes the residual coordinate with the Omega coordinates, so neither block sees
it alone. Each block calls that design identified.

<!-- identification:start -->
| design | times | nulls, every coordinate | nulls, Omega block | nulls, residual block | null directions (every coordinate) |
|---|---|---:|---:|---:|---:|
| one baseline measurement | 0 | 4 | 2 | 0 | +1.00 A1; +1.00 log_SIGMA_W -1.00 omega_log_cholesky_0_0; +1.00 omega_log_cholesky_1_0; +1.00 omega_log_cholesky_1_1 |
| two times | 0, 10 | 1 | 0 | 0 | +1.00 log_SIGMA_W -0.32 omega_log_cholesky_0_0 +0.48 omega_log_cholesky_1_0 -0.85 omega_log_cholesky_1_1 |
| two times, one repeated | 0, 0, 10 | 0 | 0 | 0 | none |
| three times | 0, 5, 10 | 0 | 0 | 0 | none |
<!-- identification:end -->

## The pathway-overlap check before a fit

A trajectory that declares both a structural and a covariance pathway gets the overlap check a fit
runs, in the identifiability report of any operator. A flat trajectory read linearly is the
textbook null; a random slope separates the pathways.

<!-- overlap:start -->
| trajectory | report state | pathway overlap | relative eigenvalue |
|---|---:|---:|---:|
| flat trajectory | locally_unidentifiable_under_design | null | 5.33e-14 |
| linear trajectory | locally_identified_at_tested_points | separable | 5.55e-01 |
<!-- overlap:end -->
