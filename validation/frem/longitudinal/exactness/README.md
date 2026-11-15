# Longitudinal FREM exactness (issue #212, Stage 2)

A trajectory section of a `frem` declaration (`docs/frem.md`) models a covariate measured with
error over time as a `generic_ode` state with its own random effects. The response reads that
state, and the joint objective is the likelihood of the measurements and the responses together.
These checks hold that objective, its derivatives, its predictions and its refusals to independent
algorithms. Every number below is rendered from `reports/exactness.json`, which `just validation`
regenerates through `mantra-frem`'s `frem_longitudinal_exactness` example
(`validation/scripts/frem_longitudinal_exactness_evidence.py`).
`render_frem_longitudinal.py --page exactness` fails when a statement of this page stops holding.

![Each check's largest error against its tolerance](assets/exactness.svg)

## The joint likelihood against the oracle

The fixture (`fixtures/linear_trajectory.model.json`) is a linear random intercept and slope
trajectory, `q(t) = (A0 + b0) + (A1 + b1) t`. Its measurements carry additive error. Its response
`MU + eta + G q(t)` reads the trajectory through its state, with its own error. Everything is
linear in `(eta, b0, b1)`, so `LaplaceContinuous` is the joint likelihood exactly, and the
conditional mode and inverse Hessian are the posterior mean and covariance.

The oracle (`mantra-reference`'s `frem_trajectory.rs`) forms the density of the stacked vector of
measurements and responses, and the posterior by Goodnight's sweep of the joint covariance. It
takes no Laplace step and factors no Hessian.

The subjects cover:
- irregular times;
- equal values at one time and at several times;
- named missing measurements;
- a subject with measurements only;
- a subject with responses only;
- a subject with nothing observed.

<!-- oracle:start -->
| subject | measurements (observed, missing) | responses | MANTRA term | oracle | term error | mode error | covariance error |
|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | 4, 1 | 3 | -3.588824885 | -3.588824885 | 4.4e-16 | 2.1e-16 | 1.3e-15 |
| s2 | 2, 0 | 0 | 0.08206060359 | 0.08206060359 | 3.3e-16 | 4.7e-16 | 9.8e-16 |
| s3 | 0, 0 | 2 | -0.2505578232 | -0.2505578232 | 1.1e-16 | 2.8e-17 | 4.2e-16 |
| s4 | 0, 1 | 0 | 0 | 0 | 0 | 0 | 1.7e-16 |
<!-- oracle:end -->

## History-conditioned prediction

`mantra frem predict` comes in two modes:
- **retrospective** reads every record;
- **prospective** reads only the records at or before its cutoff, here 4 h.

Both are compared with the oracle's posterior predictive mean and variance of the trajectory and
of the response at three requested times. The variance is a Monte Carlo estimate over 4000 draws
from the Laplace posterior, held to 10%.

<!-- prediction:start -->
| mode | cutoff | requested points | largest mean error | largest variance error (4000 draws) |
|---|---:|---:|---:|---:|
| retrospective |  | 24 | 4.4e-16 | 4.1% |
| prospective | 4 | 24 | 8.9e-16 | 3.7% |

Moving every measurement and response after the cutoff by 30% leaves the prospective report bit-identical: **yes**. The same change moves the retrospective report: **yes**.
<!-- prediction:end -->

## The coupled weight/PK solve and its derivatives

The weight/paracetamol example (`fixtures/weight_pk/`, after Krzyzanski et al. 2019) couples a
weight turnover trajectory to a one-compartment PK model with nine 30-minute infusions. Clearance
and volume are powers of the current weight, so the PK is nonlinear in the trajectory state. The
weight's input and loss rates are the paper's and vary with postnatal age, which the model reads as
a clock from each subject's birth (issue #303); the input switches on at a lag that moves with a
random effect.

- **The solve.** The engine's predictions at the true random effects are compared with
  `validation/scripts/frem_weight_pk.py`, which shares no code with it: weight and concentration
  integrated together by scipy's DOP853 at a relative tolerance of `1e-12`. The FREM package
  declares a smoothing of the switch and is compared with the simulator's smoothed switch; its
  exact-switch twin is compared with the exact switch. Both are held to `1e-6` in weight, where the
  engine's default relative tolerance of `1e-8` accumulates over a week of integration, and to
  `1e-5` in concentration. Weights are asynchronous with the concentration samples, and every
  infusion boundary is a breakpoint.
- **The derivatives.** The dense Laplace closure's gradient over every chart coordinate is
  compared with central differences of the engine's own objective, and its Hessian with central
  differences of the implicit adjoint gradient, at a step of `1e-5`. The adjoint is a separate
  algorithm (one adjoint solve per subject, no population Hessian) and is held to the closure's
  gradient at the point. The two differ by the integrator's error, since the closure's derivatives
  come from a higher-order solve than the adjoint's, and the difference shrinks with the
  integrator's tolerance. The adjoint is differenced rather than the closure itself because one
  closure on this model costs about seven adjoint gradients (issue #333). These derivatives pass through the
  coupled dynamics, the measurement-error parameter and the Laplace term.

<!-- integration:start -->
| check | subjects | records or coordinates | largest error |
|---|---:|---:|---:|
| weight, smoothed switch, against scipy DOP853 (relative) | 8 | 168 | 1.9e-07 |
| concentration, smoothed switch, against scipy DOP853 (relative) | 8 | 168 | 3.7e-07 |
| weight, exact switch, against scipy DOP853 (relative) | 8 | 168 | 2e-07 |
| concentration, exact switch, against scipy DOP853 (relative) | 8 | 168 | 4.1e-07 |
| closure gradient against central differences (relative) | 8 | 21 | 7.3e-06 |
| implicit adjoint gradient against the closure's (relative) | 8 | 21 | 3e-05 |
| closure Hessian against differences of the adjoint gradient (over its largest entry) | 8 | 21 | 3.4e-06 |
<!-- integration:end -->

The model makes two approximations of the paper, which the simulator measures on the same eight
subjects: the switch's declared smoothing, and the printed value of `koutbase` where the paper's
footnote says its code carried `0.0001` times it (the worked example's page, "Simplified").

<!-- simulator:start -->
| the simulator's weight, at the truth | largest difference (kg) | largest difference (relative) |
|---|---:|---:|
| declared smoothing of the switch (6 h) against the exact switch | 0.0015 | 0.00042 |
| `koutbase` 4.82e-11 against 4.82e-07 1/h | 0.065 | 0.02 |

Under either reading every subject's weight dips and regains, as in the paper: its lightest weight is neither its first nor its last, the largest loss from birth is 8.1%, and the last weight is 95% to 101% of the birth weight (95% to 103% under the scaled reading).
<!-- simulator:end -->

## Overlapping pathways

A trajectory may declare both a structural dependence (the response reads the state through
`structural_parameters`) and a covariance-mediated association (free Omega cells with the
response's effects). The fit then checks first that the two can be told apart.

The statistic is the smallest eigenvalue, scaled to unit diagonal, of the efficient expected
score information over the two pathways' coordinates.

- **Flat trajectory** (`fixtures/flat_trajectory.model.json`): the response depends only on
  `eta + G b0`, an exact null, and the fit is refused.
- **Trajectory with a random slope:** separable. Its statistic is a Monte Carlo estimate over
  eight virtual subjects per subject of a four-subject design, so it moves with the seed. The
  null does not move: every virtual subject's score is orthogonal to it.

<!-- overlap:start -->
| trajectory | tested | smallest relative eigenvalue | outcome |
|---|---|---:|---:|
| flat (no time course) | G, omega_log_cholesky_1_0 | 5.3e-14 | null |
| random slope | G, omega_log_cholesky_1_0, omega_log_cholesky_2_0 | 0.55 | separable |

The flat trajectory's fit is refused:

> validation error: pathway_overlap: the structural and covariance pathways of trajectory WT (relative eigenvalue 5.335e-14 over G and omega_log_cholesky_1_0) are not identifiable apart on this design under laplace_expected_score_information at the model's own values (issue #212): some combination of the structural coefficient and the trajectory-response covariance leaves every subject's law unchanged. Hold the structural coefficient or remove the association (`associated_effects`), or give the trajectory a time course the response's records sample
<!-- overlap:end -->

## What a sparse trajectory identifies

The trajectory is fitted alone (measurements only) for four measurement designs, each with twenty
subjects. The expected score information over every coordinate, scaled to unit diagonal, shows
which directions the design cannot see.

With `m` measurement times per subject, the measurements' covariance has `m(m+1)/2` entries,
against four unknowns: the two variances, their covariance and the measurement error.

- **One baseline measurement:** four nulls. The slope's fixed effect and variance and the
  covariance are not informed, and the intercept variance trades against the measurement
  error.
- **Two times:** one null, a combination of the measurement error and the variance components.
- **A repeat or a third time:** identified.

<!-- identification:start -->
| design | times | smallest relative eigenvalue | nulls | null directions |
|---|---|---:|---:|---:|
| one baseline measurement | 0 | 0 | 4 | +1.00 A1; +0.71 log_SIGMA_W -0.71 omega_log_cholesky_0_0; +1.00 omega_log_cholesky_1_0; +1.00 omega_log_cholesky_1_1 |
| two times | 0, 10 | -2.2e-16 | 1 | +0.66 log_SIGMA_W -0.28 omega_log_cholesky_0_0 +0.40 omega_log_cholesky_1_0 -0.57 omega_log_cholesky_1_1 |
| two times, one repeated | 0, 0, 10 | 0.57 | 0 | none |
| three times | 0, 5, 10 | 0.54 | 0 | none |
<!-- identification:end -->

![The smallest relative eigenvalue of each design's information](assets/identification.svg)

## Refusals

What compilation and binding refuse, by name:

<!-- refusals:start -->
| case | stage | refusal |
|---|---|---|
| the response reads a trajectory effect (double counting) | compile | unsupported feature: FREM trajectory of WT: the response reads trajectory effect ETA_B0 directly; the response depends on the trajectory only through its state (`structural`) or through the covariance of the effects (`associated_effects`), so a direct read would count the covariate's effect twice |
| the trajectory reads another state (feedback) | compile | unsupported feature: FREM trajectory of WT: its dynamics read state R; the initial longitudinal scope is a one-way covariate-to-response relationship, and response-to-covariate feedback is not handled by a covariance block (issue #212) |
| a dose enters the trajectory state | compile | unsupported feature: FREM trajectory of WT: a dose route targets trajectory state W; a treatment-driven covariate is not handled by a covariance block (issue #212) |
| the measured covariate is read as known data | compile | unsupported feature: the model reads measured covariate WT as known data (a `covariate` expression); its values are measurements of the trajectory state W, which is what the model reads |
| a measurement outside the declared window | binding | validation error: subject s1 source row 0: a measurement of WT at time 150 lies outside its trajectory's observation window [0, 100] |
<!-- refusals:end -->
