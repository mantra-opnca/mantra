# The exact occasion Laplace closure (issue #293, milestone M1)

Issue #293's population objective sums occasion Laplace terms over segmentations. Its gradient and
Hessian are only as exact as each term's. Until this milestone, the occasion closure obtained the
Laplace log-determinant's gradient by a central finite difference along the mode's sensitivity
(`LogdetGradientCandidate::LinearizedModeCentralFiniteDifference`, issue #257). The occasion fitter
obtained its curvature by a symmetric-rank-one secant.

This study compares that closure with the new exact one, `LogdetGradientCandidate::Exact`
(`mantra-information`'s `occasion_exact_closure.rs`). The exact closure differentiates `0.5 ln det
W` from the observation term's third- and fourth-order derivatives at the subject's global width
(`mantra-engine`'s `occasion_higher_order.rs`). It works in the basis that moves with Omega's and
Pi's charts (`MovingBasis::for_occasion`), where every Pi copy is written by Pi's one set of chart
coordinates.

`just occasion-exact-closure` regenerates it (about 2 s in a release build;
`occasion_exact_closure_evidence`, `plot_occasion_exact_closure.py`, `render_occasion_exact_closure.py`,
`verify_occasion_exact_closure.py`). The fixture is a one-compartment IV model with `CL_i = CL
exp(ETA_CL + KAPPA_CL)`, optionally `V_i = V exp(KAPPA_V)` with a 2x2 Pi. Every dose starts an
occasion, and the data are simulated at the truth from fixed draws.

![The Hessian as Pi's last pivot shrinks, and the size of the exact pass by occasion count](assets/occasion-exact-closure.png)

## 1. Gradient accuracy at a point

Each subject's Laplace gradient is compared with a Richardson-extrapolated central difference of its
Laplace value, with the mode re-solved to `1e-12` at every point. Each entry is the largest relative
error over the subjects and theta coordinates (Omega's and Pi's included).

<!-- accuracy:start -->
| Case | Subjects | Exact closure | Default (linearized-mode finite difference) |
|---|---:|---:|---:|
| one kappa, 2 occasions | 4 | 1.1e-11 | 3.0e-09 |
| one kappa, 4 occasions | 4 | 5.5e-11 | 2.1e-08 |
| two kappas (2x2 Pi), 3 occasions | 4 | 4.9e-11 | 1.1e-07 |
<!-- accuracy:end -->

The default's gradient is already good to `1e-7`, and the exact closure's to about `1e-10`. Both are
read against the same reference. The exact closure's figure is about the reference's own error.

## 2. Gradient accuracy as a covariance goes singular

The same comparison, with Pi's and then Omega's last Cholesky pivot taken from `1e-1` to `1e-6`.

<!-- pivots:start -->
| Block | Last pivot | Exact closure | Default (linearized-mode finite difference) |
|---|---:|---:|---:|
| pi | 1.0e-01 | 1.4e-10 | 1.9e-07 |
| pi | 1.0e-02 | 1.4e-10 | 2.8e-07 |
| pi | 1.0e-03 | 1.6e-10 | 2.7e-07 |
| pi | 1.0e-04 | 1.6e-10 | 2.7e-07 |
| pi | 1.0e-05 | 1.6e-10 | 2.7e-07 |
| pi | 1.0e-06 | 1.6e-10 | 2.7e-07 |
| omega | 1.0e-01 | 4.9e-11 | 2.9e-08 |
| omega | 1.0e-02 | 1.7e-11 | 1.3e-08 |
| omega | 1.0e-03 | 1.7e-11 | 1.3e-08 |
| omega | 1.0e-04 | 1.8e-11 | 1.3e-08 |
| omega | 1.0e-05 | 1.7e-11 | 1.3e-08 |
| omega | 1.0e-06 | 1.7e-11 | 1.3e-08 |
<!-- pivots:end -->

Both gradients hold at every pivot, as `validation/omega_conditioning` found for the occasion
closure's gradient.

## 3. The Hessian as a covariance goes singular

Each closure's Hessian is compared with a central difference (step `1e-5`) of its own gradient:

- the exact closure's full Laplace Hessian;
- the default closure's conditional-term Hessian, the one part of its curvature it computes rather
  than estimates. That closure eliminates the latent vector in the basis that holds Pi's factor
  where it is.

<!-- hessian:start -->
| Block | Last pivot | Exact Laplace Hessian | Default conditional-term Hessian (held factor) |
|---|---:|---:|---:|
| pi | 1.0e-01 | 2.9e-08 | 6.5e-08 |
| pi | 1.0e-03 | 7.1e-07 | 4.3e-08 |
| pi | 1.0e-05 | 7.2e-07 | 4.3e-04 |
| pi | 1.0e-07 | 7.2e-07 | 1.1e+01 |
| pi | 1.0e-09 | 7.2e-07 | 2.4e+00 |
| omega | 1.0e-01 | 1.7e-08 | 1.7e-08 |
| omega | 1.0e-03 | 3.1e-08 | 2.0e-08 |
| omega | 1.0e-05 | 1.0e-08 | 1.0e-08 |
| omega | 1.0e-07 | 1.2e-08 | 1.2e-08 |
| omega | 1.0e-09 | 1.2e-08 | 1.2e-08 |
<!-- hessian:end -->

**Pi.** In the 2x2 Pi, the held-factor Hessian is off by `4e-4` of its scale at a pivot of `1e-5`
and by more than its own size from `1e-7`. This is the strict-lower coordinate of a collapsing row,
which issue #278 found in the single-level closures. The exact closure holds to the difference's own
truncation (`7e-7`) down to `1e-9`.

**Omega.** Omega is 1x1 here: it has no strict-lower coordinate, and neither closure degrades.

## 4. Size of the exact pass

The exact pass runs at the subject's global width, so its carriers grow as the fourth power of the
latent width. It is meant for few occasions: a segmented subject has at most `Kmax + 1`, and the
pass is refused by name past `FULL_CLOSURE_SUBJECT_BYTES_LIMIT`.

<!-- size:start -->
| Occasions | Latent width | Entries of one fourth-order carrier |
|---:|---:|---:|
| 1 | 2 | 91 |
| 2 | 3 | 170 |
| 3 | 4 | 286 |
| 4 | 5 | 448 |
| 5 | 6 | 666 |
| 6 | 7 | 951 |
| 7 | 8 | 1315 |
| 8 | 9 | 1771 |
<!-- size:end -->

The report's `cost` section times one subject's closure each way. Those are machine fields and are
not rendered here. On the machine that made this page, the exact gradient-and-Hessian closure was
cheaper than the default's finite difference up to about seven occasions, and the gradient-only one
at every count measured. The default re-evaluates a latent Hessian at `2 theta_dim` points; the exact
pass is one.

## 5. Fits

Eight subjects are fitted from a misspecified start (`rtr`, warm start with the predictor, gradient
tolerance `1e-5`). One arm uses the secant estimate of the log-determinant curvature with the default
gradient; the other uses the exact candidate.

<!-- fits:start -->
| Occasions | Log-determinant curvature | Objective | Converged | Outer iterations | Objective evaluations | Closure evaluations | Inner Newton iterations |
|---:|---|---:|---|---:|---:|---:|---:|
| 2 | secant | -18.3922785447 | yes | 15 | 16 | 13 | 500 |
| 2 | exact | -18.3922785447 | yes | 9 | 10 | 10 | 328 |
| 4 | secant | -42.4270019145 | yes | 14 | 15 | 14 | 476 |
| 4 | exact | -42.4270019145 | yes | 13 | 14 | 13 | 460 |
<!-- fits:end -->

Both arms reach the same optimum, to `1e-12`. The exact curvature takes fewer outer iterations at
both occasion counts here. This is one cohort per count, not a convergence study.

## What is refused

The exact closure is refused by name on:

- a period block;
- a group tier;
- a held, structured or related Pi;
- a `same` Omega replica;
- a FREM plan;
- residual effects bound below the subject level;
- a hidden Markov endpoint;
- a subject past the byte limit.

On `generic_ode` it is also refused for a switch, event or processed value the model places, a dose
deferred to a model-sourced instant, and transit dosing.

## Gate G1 (decided 2026-12-02)

Gate G1 of issue #293 asked whether `Exact` becomes the occasion fitter's default. The owner decided
it is **opt-in**:

- `mantra fit --occasion-logdet exact` (`LatentStructureSettings::occasion_logdet`) selects it.
- The default stays the linearized-mode finite difference with the secant curvature, so every
  existing occasion fit is byte-identical.
- Issue #293's segmented objective always uses the exact closure.

The default is to be revisited once the segmented study's evidence covers more fixtures.

<!-- evidence-tier: full -->
