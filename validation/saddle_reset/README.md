# Saddle audits and curvature-guided resets (issue #286)

A gradient-based convergence test cannot tell a saddle from a minimum. This study is the evidence for
the opt-in saddle audit (`FitConfig::saddle_audit`, `mantra fit --saddle-policy audit|escape
--saddle-metric unit-reference|information`; the contract is [`docs/saddle-audit.md`](../../docs/saddle-audit.md)).
It covers four things:

- the production controller on analytic objectives with known stationary points;
- the exchange-symmetric saddle of [`uncertainty_failure`](../uncertainty_failure/README.md) S3 under every
  supported optimizer;
- that study's controls;
- a preregistered equal-budget comparison against restart and exploration baselines.

## What was preregistered

These were fixed before the full comparison ran (issue #286, first decision gate).

**Request defaults.**
- One reset.
- The stationarity gate is the plateau bound the fitters already accept.
- The curvature tolerance is `4 delta_f / r^2`.
- The initial radius is one unit-reference length, the minimum radius is `1e-6`, and there are 8 trials, each refusal
  quartering the radius.
- The acceptance ratio is the fit's own `StoppingPolicy` rule.

**Classification.** The witness is classified against the uncertainty reports' stationary reference (issue #297).
`negative_curvature_unconfirmed` keeps the optimizer's verdict when the objective rose along every trial.

**Recovery.** A run counts as a success when it reaches a reference twin:
- its objective is within `1e-6` relative of the population's best independent reference fit;
- its exchanged rates are within `1e-3` relative of a reference at that objective, in either order;
- its individual predictions are within `1e-3` relative of that reference's.

**Strata.**
- Twenty simulated populations of S3's design. Each has a constructed start (the full model at the tied
  model's optimum) and twenty natural starts (the symmetric package start, every structural fixed effect's log jittered
  with SD 0.5). These are fitted with `rtr` and `bfgs`.
- One nonlinear `generic_ode` case, `generate_fixture.py`: Michaelis-Menten elimination with two peripherals that are
  exchangeable as rate pairs. It has a constructed start and ten natural starts, fitted with `rtr`.

**Arms**, all at one budget of 200 iterations:
- **no reset**;
- **audit only**;
- **chart jitter restarts**: the incumbent's structural log coordinates jittered with SD 0.5, refitted with the budget
  left, the best kept;
- **metric-ball exploration**: uniform in the unit-reference ball of radius one over the whole chart, seeded, the best
  kept;
- **curvature escape**: `--saddle-policy escape --saddle-metric unit-reference`;
- **a NONMEM-inspired directional baseline**: after the first exit, a fixed step of one unit-reference length along the
  smallest observed eigenvector, then the fit resumed with no acceptance test, and the resumed fit is the estimate.

Every failure stays in its denominator. Each population and arm runs in its own process, which reports its peak
resident set.

## The production controller on analytic objectives

<!-- analytic:start -->
| Case | Function | Run | Outcome | Resets tried / accepted | Smallest eigenvalue per audit | Final point | Final value |
|---|---|---|---|---:|---|---|---:|
| `strict_saddle` | `x^2 - y^2 + y^4` | escape | `no_negative_curvature_to_tolerance` | 1 / 1 | -2, 2 | (0, 0.707107) | -0.25 |
| `strict_saddle` | `x^2 - y^2 + y^4` | audit | `negative_curvature_remains` | 0 / 0 | -2 | (0, 0) | 0 |
| `strict_saddle` | `x^2 - y^2 + y^4` | escape, observed Hessian replaced by the identity (wrong implementation) | `no_negative_curvature_to_tolerance` | 0 / 0 | 1 | (0, 0) | 0 |
| `positive_quadratic` | `x^2 + 3 y^2` | escape | `no_negative_curvature_to_tolerance` | 0 / 0 | 2 | (0, 0) | 0 |
| `null_direction` | `x^2` | escape | `near_flat` | 0 / 0 | 0 | (0, 0) | 0 |
| `higher_order_saddle` | `x^2 - y^4 + y^6` | escape | `near_flat` | 0 / 0 | 0 | (0, 0) | 0 |
| `repeated_eigenvalue` | `-(x^2 + y^2) + (x^2 + y^2)^2` | escape | `near_flat` | 1 / 1 | -2, 4.441e-16 | (0, 0.707107) | -0.25 |
| `chain` | `sum_i (-i y_i^2 + y_i^4), i = 1, 2, 3` | escape, max_resets 0 | `negative_curvature_remains` | 0 / 0 | -6 | (0, 0, 0) | 0 |
| `chain` | `sum_i (-i y_i^2 + y_i^4), i = 1, 2, 3` | escape, max_resets 1 | `negative_curvature_remains` | 1 / 1 | -6, -4 | (0, 0, 1.22474) | -2.25 |
| `chain` | `sum_i (-i y_i^2 + y_i^4), i = 1, 2, 3` | escape, max_resets 3 | `no_negative_curvature_to_tolerance` | 3 / 3 | -6, -4, -2, 4 | (0.707107, 1, 1.22474) | -3.5 |
| `orthogonal_gradient` | `x^2 - y^2 + y^4` | escape from (0.01, 0), stationarity gate 1 | `no_negative_curvature_to_tolerance` | 1 / 1 | -2, 2 | (0, 0.707107) | -0.25 |
<!-- analytic:end -->

## S3: the saddle every optimizer accepts

<!-- references:start -->
| Fit | Objective | KA | KE | Converged |
|---|---:|---:|---:|---|
| tied model (`K = KA = KE`) | 639.7078685 | 0.3279 | 0.3279 | yes |
| full model from package start (rtr) | 391.4925738 | 1.083 | 0.1025 | yes |
| full model from KA = 1, KE = 0.1 (rtr) | 391.4925738 | 1.083 | 0.1025 | yes |
| full model from KA = 0.1, KE = 1 (rtr) | 391.4925738 | 0.1025 | 1.083 | yes |
| full model from the tied optimum (S3), no audit | 639.7078686 | = K | = K | yes |
<!-- references:end -->

<!-- escapes:start -->
| Optimizer | No audit: objective (iterations) | Escape: objective (iterations) | Converged | Final audit | Accepted step: radius, decrease | Nearest reference | Objective vs reference | Rates vs reference | Predictions vs reference |
|---|---:|---:|---|---|---:|---|---:|---:|---:|
| `rtr` | 639.70787 (1) | 391.4925738 (10) | yes | `no_negative_curvature_to_tolerance` | 1, 94.91 | KA = 0.1, KE = 1 (rtr) | 7.2e-13 | 3.0e-09 | 6.1e-09 |
| `rbfgs` | 639.70787 (1) | 391.492574 (14) | yes | `not_stationary` | 1, 94.91 | KA = 0.1, KE = 1 (rtr) | 6.2e-10 | 5.4e-06 | 1.5e-05 |
| `bfgs` | 639.70787 (1) | 391.4925738 (22) | yes | `no_negative_curvature_to_tolerance` | 1, 94.91 | KA = 0.1, KE = 1 (rtr) | 1.8e-11 | 3.2e-09 | 1.5e-08 |
| `lbfgs` | 639.70787 (1) | 391.4925738 (24) | yes | `no_negative_curvature_to_tolerance` | 1, 94.91 | KA = 0.1, KE = 1 (rtr) | 5.8e-11 | 2.3e-08 | 1.1e-07 |
| `natural-gradient` | 639.70787 (1) | 391.4925738 (185) | yes | `no_negative_curvature_to_tolerance` | 1, 94.91 | KA = 0.1, KE = 1 (rtr) | 4.2e-13 | 1.2e-09 | 4.2e-08 |
| `fisher` | 639.70787 (1) | 391.4925738 (185) | yes | `no_negative_curvature_to_tolerance` | 1, 94.91 | KA = 0.1, KE = 1 (rtr) | 3.9e-13 | 9.8e-10 | 4.0e-08 |
| `euclidean` | 639.70787 (1) | 391.4925738 (200) | **no** | `not_audited` | 1, 94.91 | KA = 0.1, KE = 1 (rtr) | 1.4e-10 | 7.1e-07 | 5.3e-06 |
<!-- escapes:end -->

<!-- arms:start -->
| S3 run | Outcome | What it shows | Resets tried |
|---|---|---|---:|
| `--saddle-metric information` (escape) | `inconclusive` | metric_singular | 0 |
| `--saddle-policy audit` | `negative_curvature_remains` | point unchanged | 0 |
| no request (the off path) | — | byte-identical to a default request, no saddle field | 0 |
| escape on 1 thread and on 4 | — | identical results | — |
<!-- arms:end -->

The curvature the audit reads, against the objective's own second differences along its witness,
evaluated from parameter values with no saddle-audit code:

<!-- curvature:start -->
| Step h | (f(+h) + f(-h) - 2 f(0)) / h^2 | Relative error |
|---:|---:|---:|
| 0.3 | -262.11846 | 0.03 |
| 0.1 | -269.30096 | 0.0034 |
| 0.03 | -270.12793 | 3.0e-04 |
| 0.01 | -270.20073 | 3.4e-05 |
| 0.003 | -270.20902 | 3.0e-06 |
| 0.001 | -270.20974 | 3.4e-07 |
| observed Hessian (the audit) | -270.20984 | — |
<!-- curvature:end -->

## Controls

<!-- controls:start -->
| Control | What it is | Objective (converged), no audit | Outcome | Classification | Smallest eigenvalue | Resets tried / accepted | Point unchanged | Converged, escape |
|---|---|---:|---|---|---:|---:|---|---|
| S0 | positive control: a well-identified model | 18.17806086 (yes) | `no_negative_curvature_to_tolerance` | `no_negative_curvature_to_tolerance` | 45.73 | 0 / 0 | yes | yes |
| S1 | an exact structural null (F from oral data only) | 18.17806072 (yes) | `near_flat` | `near_flat` | -1.821e-06 | 0 / 0 | yes | yes |
| S2 | a collapsing variance (IIV on Ka the data cannot inform) | 17.26239339 (yes) | `no_negative_curvature_to_tolerance` | `no_negative_curvature_to_tolerance` | 1.765e-05 | 0 / 0 | yes | yes |
| S4 | a nearly singular conditional Hessian (stiff target binding, subject s20) | 1654.015893 (no) | `not_audited` | — | — | 0 / 0 | yes | no |
<!-- controls:end -->

## The equal-budget comparison

The reference fits per population: the saddle each constructed start sits at, and the minimum.

<!-- comparison-references:start -->
| Case | Population | Tied optimum (the saddle) | Reference minimum | Reference rates at it |
|---|---:|---:|---:|---|
| s3 | 0 | 609.14098 | 358.1280974 | (0.1075, 1.0574); (1.0574, 0.1075) |
| s3 | 1 | 651.81518 | 369.1176325 | (0.0986, 1.0728); (1.0728, 0.0986) |
| s3 | 2 | 598.63006 | 344.4791594 | (0.1032, 1.1028); (1.1028, 0.1032) |
| s3 | 3 | 589.83126 | 353.3382955 | (0.1076, 1.0694); (1.0694, 0.1076) |
| s3 | 4 | 587.33654 | 314.3914404 | (0.1016, 1.0525); (1.0525, 0.1016) |
| s3 | 5 | 620.3909 | 365.2542396 | (0.103, 1.0369); (1.0369, 0.103) |
| s3 | 6 | 623.66349 | 375.953113 | (0.1067, 1.0808); (1.0808, 0.1067) |
| s3 | 7 | 606.76431 | 294.6953381 | (0.1051, 1.0748); (1.0748, 0.1051) |
| s3 | 8 | 586.92165 | 278.5197978 | (0.1075, 1.0621); (1.0621, 0.1075) |
| s3 | 9 | 605.67829 | 330.2960037 | (0.1068, 1.109); (1.109, 0.1068) |
| s3 | 10 | 623.32959 | 381.069697 | (0.1039, 1.0934); (1.0934, 0.1039) |
| s3 | 11 | 621.92516 | 324.7914923 | (0.099, 1.0372); (1.0372, 0.099) |
| s3 | 12 | 641.49146 | 389.2801571 | (0.1007, 1.0464); (1.0464, 0.1007) |
| s3 | 13 | 637.00911 | 405.7989222 | (0.1035, 1.0911); (1.0911, 0.1035) |
| s3 | 14 | 669.14957 | 398.6423338 | (0.0974, 1.0991); (1.0991, 0.0974) |
| s3 | 15 | 581.15125 | 322.4330945 | (0.1119, 1.0587); (1.0587, 0.1119) |
| s3 | 16 | 560.0823 | 287.4009005 | (0.1063, 1.0367); (1.0367, 0.1063) |
| s3 | 17 | 547.22498 | 296.0012559 | (0.1138, 1.0475); (1.0475, 0.1138) |
| s3 | 18 | 604.44824 | 330.306542 | (0.1094, 1.0536); (1.0536, 0.1094) |
| s3 | 19 | 613.40629 | 356.0751776 | (0.1011, 1.0431); (1.0431, 0.1011) |
| ode | 0 | 531.10781 | 389.224165 | (0.2996, 0.0917, 1.9189, 0.9119); (1.9189, 0.9119, 0.2996, 0.0917) |
<!-- comparison-references:end -->

S3's design, 20 populations:

<!-- comparison-s3:start -->
| Start | Optimizer | Arm | Reached a reference twin | 95% interval (Wilson) | Converged | Negative curvature left | Resets accepted | Mean iterations | Mean objective / gradient / metric evaluations | Mean seconds | Peak RSS (MiB) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| constructed | `rtr` | no reset | 0 / 20 | 0.00-0.16 | 20 | 0 | 0 | 1.0 | 1.0 / 1.0 / 1.0 | 0.010 | 28 |
| constructed | `rtr` | audit only | 0 / 20 | 0.00-0.16 | 20 | 20 | 0 | 1.0 | 3.0 / 6.2 / 1.0 | 0.022 | 29 |
| constructed | `rtr` | chart jitter restarts | 20 / 20 | 0.84-1.00 | 20 | 0 | 0 | 200.0 | 214.8 / 199.3 / 199.3 | 0.576 | 30 |
| constructed | `rtr` | metric-ball exploration | 20 / 20 | 0.84-1.00 | 20 | 0 | 0 | 200.0 | 215.5 / 202.2 / 202.2 | 0.586 | 30 |
| constructed | `rtr` | curvature escape | 20 / 20 | 0.84-1.00 | 20 | 0 | 20 | 10.5 | 16.6 / 21.9 / 11.2 | 0.056 | 29 |
| constructed | `rtr` | NONMEM-inspired directional | 20 / 20 | 0.84-1.00 | 20 | 0 | 0 | 10.5 | 13.6 / 16.4 / 11.2 | 0.050 | 29 |
| constructed | `bfgs` | no reset | 0 / 20 | 0.00-0.16 | 20 | 0 | 0 | 1.0 | 13.4 / 1.0 / 0.0 | 0.013 | 28 |
| constructed | `bfgs` | audit only | 0 / 20 | 0.00-0.16 | 20 | 20 | 0 | 1.0 | 15.4 / 6.4 / 0.0 | 0.023 | 29 |
| constructed | `bfgs` | chart jitter restarts | 20 / 20 | 0.84-1.00 | 19 | 0 | 0 | 200.0 | 735.9 / 200.0 / 0.0 | 0.770 | 30 |
| constructed | `bfgs` | metric-ball exploration | 20 / 20 | 0.84-1.00 | 18 | 0 | 0 | 200.0 | 772.5 / 200.0 / 0.0 | 0.772 | 30 |
| constructed | `bfgs` | curvature escape | 20 / 20 | 0.84-1.00 | 20 | 0 | 20 | 19.2 | 91.8 / 30.2 / 0.0 | 0.108 | 29 |
| constructed | `bfgs` | NONMEM-inspired directional | 20 / 20 | 0.84-1.00 | 20 | 0 | 0 | 19.2 | 89.0 / 24.6 / 0.0 | 0.101 | 29 |
| natural | `rtr` | no reset | 400 / 400 | 0.99-1.00 | 400 | 0 | 0 | 18.4 | 19.5 / 17.5 / 17.5 | 0.051 | 28 |
| natural | `rtr` | audit only | 400 / 400 | 0.99-1.00 | 400 | 0 | 0 | 18.4 | 21.5 / 23.0 / 17.5 | 0.058 | 29 |
| natural | `rtr` | chart jitter restarts | 400 / 400 | 0.99-1.00 | 400 | 0 | 0 | 200.0 | 215.3 / 198.4 / 198.4 | 0.562 | 30 |
| natural | `rtr` | metric-ball exploration | 400 / 400 | 0.99-1.00 | 400 | 0 | 0 | 200.0 | 215.6 / 201.8 / 201.8 | 0.573 | 30 |
| natural | `rtr` | curvature escape | 400 / 400 | 0.99-1.00 | 400 | 0 | 0 | 18.4 | 21.5 / 23.0 / 17.5 | 0.059 | 29 |
| natural | `rtr` | NONMEM-inspired directional | 400 / 400 | 0.99-1.00 | 400 | 0 | 0 | 25.2 | 29.3 / 30.8 / 25.3 | 0.082 | 29 |
| natural | `bfgs` | no reset | 21 / 400 | 0.03-0.08 | 359 | 0 | 0 | 31.4 | 78.0 / 31.4 / 0.0 | 0.116 | 28 |
| natural | `bfgs` | audit only | 21 / 400 | 0.03-0.08 | 359 | 66 | 0 | 31.4 | 79.7 / 34.9 / 0.0 | 0.121 | 29 |
| natural | `bfgs` | chart jitter restarts | 29 / 400 | 0.05-0.10 | 339 | 0 | 0 | 200.0 | 655.9 / 197.5 / 0.0 | 0.938 | 30 |
| natural | `bfgs` | metric-ball exploration | 30 / 400 | 0.05-0.11 | 349 | 0 | 0 | 200.0 | 615.1 / 198.3 / 0.0 | 0.794 | 30 |
| natural | `bfgs` | curvature escape | 21 / 400 | 0.03-0.08 | 306 | 51 | 66 | 31.8 | 82.5 / 35.9 / 0.0 | 0.124 | 29 |
| natural | `bfgs` | NONMEM-inspired directional | 21 / 400 | 0.03-0.08 | 350 | 0 | 0 | 33.6 | 92.4 / 37.0 / 0.0 | 0.137 | 29 |
<!-- comparison-s3:end -->

The nonlinear `generic_ode` case:

<!-- comparison-ode:start -->
| Start | Optimizer | Arm | Reached a reference twin | 95% interval (Wilson) | Converged | Negative curvature left | Resets accepted | Mean iterations | Mean objective / gradient / metric evaluations | Mean seconds | Peak RSS (MiB) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| constructed | `rtr` | no reset | 0 / 1 | 0.00-0.79 | 1 | 0 | 0 | 1.0 | 1.0 / 1.0 / 1.0 | 0.120 | 32 |
| constructed | `rtr` | audit only | 0 / 1 | 0.00-0.79 | 1 | 1 | 0 | 1.0 | 3.0 / 5.0 / 1.0 | 0.314 | 31 |
| constructed | `rtr` | chart jitter restarts | 1 / 1 | 0.21-1.00 | 1 | 0 | 0 | 200.0 | 209.0 / 178.0 / 178.0 | 12.303 | 49 |
| constructed | `rtr` | metric-ball exploration | 1 / 1 | 0.21-1.00 | 1 | 0 | 0 | 200.0 | 210.0 / 191.0 / 191.0 | 10.237 | 33 |
| constructed | `rtr` | curvature escape | 1 / 1 | 0.21-1.00 | 1 | 0 | 1 | 32.0 | 41.0 / 38.0 / 30.0 | 1.881 | 31 |
| constructed | `rtr` | NONMEM-inspired directional | 1 / 1 | 0.21-1.00 | 1 | 0 | 0 | 32.0 | 36.0 / 33.0 / 29.0 | 1.762 | 32 |
| natural | `rtr` | no reset | 10 / 10 | 0.72-1.00 | 10 | 0 | 0 | 41.3 | 42.4 / 37.4 / 37.4 | 2.329 | 32 |
| natural | `rtr` | audit only | 10 / 10 | 0.72-1.00 | 10 | 0 | 0 | 41.3 | 44.4 / 42.7 / 37.4 | 2.691 | 31 |
| natural | `rtr` | chart jitter restarts | 10 / 10 | 0.72-1.00 | 10 | 0 | 0 | 200.0 | 254.5 / 180.6 / 180.6 | 9.991 | 49 |
| natural | `rtr` | metric-ball exploration | 10 / 10 | 0.72-1.00 | 10 | 0 | 0 | 200.0 | 215.7 / 189.0 / 189.0 | 10.188 | 33 |
| natural | `rtr` | curvature escape | 10 / 10 | 0.72-1.00 | 10 | 0 | 0 | 41.3 | 44.4 / 42.7 / 37.4 | 2.128 | 31 |
| natural | `rtr` | NONMEM-inspired directional | 10 / 10 | 0.72-1.00 | 10 | 0 | 0 | 47.0 | 51.1 / 49.4 / 44.1 | 2.514 | 32 |
<!-- comparison-ode:end -->

![The S3 profile along the witness, the traces from the saddle, the analytic chain and the comparison](assets/saddle-reset.png)

### What the comparison found

- **At a saddle, the escape recovers the minimum at a tenth of the cost of a restart.**
  - From every constructed S3 start (20 populations), the fit without the audit stops at the saddle and recovers
    nothing.
  - The escape recovers every one, in about 10 iterations under `rtr` and about 19 under `bfgs`.
  - Jitter and metric-ball restarts recover every one too, but spend the whole 200-iteration budget.
  - The nonlinear ODE case says the same with one population: 32 iterations and about 2 s against 200 iterations
    and 10 to 12 s.
- **The NONMEM-inspired directional step does as well as the escape at an exact saddle.** It takes the same
  smallest eigenvector, and a fixed step of one unit-reference length along it is a decrease there. It is not
  guarded: from a minimum it steps away anyway and costs iterations to come back (natural `rtr` starts, about 25
  iterations against 18). The escape never moves a point whose audit is clear.
- **Natural starts under `rtr` never stopped at a saddle.**
  - Every one of the 400 S3 runs and 10 ODE runs reached a reference twin with no audit at all.
  - The audit found no negative curvature at any of their exits, so the escape changed nothing but the audit's own
    cost, about two objective and five gradient evaluations per fit.
  - The constructed starts are therefore a stratum of their own and say nothing about how often an ordinary fit
    meets a saddle.
- **Natural starts under `bfgs` mostly stop somewhere else, and nothing here fixes that.**
  - `bfgs` steps in the chart's raw coordinates and from most natural starts ends in degenerate regions far above the
    minimum. These are the flats and boundary points `uncertainty_failure` describes, not saddles. About 5% of runs
    reach the minimum.
  - The audit reads negative curvature at 66 of the exits the plain fit called converged. The escape takes a reset at
    each, but none of them then reaches the minimum, and a stop with negative curvature left after the reset is
    reported as not converged.
  - The restart arms reach the minimum a few more times (29 and 30 of 400) at six to eight times the cost. Their
    intervals overlap the plain fit's.
  - What the audit adds there is honesty: a `bfgs` exit at negative curvature is no longer reported as a converged
    minimum.
- **Memory is the same across arms** (about 30 MiB per process; 49 MiB for the ODE case's chart-jitter restarts).

S4 did not converge within 200 iterations, so its audit never ran (`not_audited`); the reliability path it was meant
to exercise is held by `--test saddle_reset` (`an_unreliable_conditional_curvature_makes_the_audit_inconclusive`).

## What was decided from it (second decision gate)

- **No exploration mode.** Metric-ball exploration stays a comparison arm.
- **No HVP/Lanczos path.** The evidence's charts have at most nine coordinates, and the dense audit costs about two
  Hessians there.
- **No intrinsic-Hessian variant.** The additive-chart pullback Hessian found and escaped every saddle here, and #167
  already measured the intrinsic RTR Hessian.
- **The metric defaults to unit-reference.** The information metric reported `metric_singular` at every
  exchange-symmetric saddle, as the issue predicted.

[`docs/saddle-audit.md`](../../docs/saddle-audit.md) records the reasons.

## Independent checks

<!-- checks:start -->
| Independent check (NumPy, closed forms) | Value | Expected |  |
|---|---:|---|---|
| strict_saddle (escape): eigenvalues at the start | 0 | <= 1e-12 | pass |
| strict_saddle (escape): ends at a minimum (0, +-1/sqrt 2) | 0 | <= 1e-9 | pass |
| strict_saddle (escape): final value | -0.25 | -0.25 | pass |
| strict_saddle (audit): eigenvalues at the start | 0 | <= 1e-12 | pass |
| strict_saddle (audit): the point does not move | 0 | 0 | pass |
| strict_saddle (escape, observed Hessian replaced by the identity (wrong implementation)): the point does not move | 0 | 0 | pass |
| positive_quadratic (escape): eigenvalues at the start | 0 | <= 1e-12 | pass |
| positive_quadratic (escape): the point does not move | 0 | 0 | pass |
| null_direction (escape): eigenvalues at the start | 0 | <= 1e-12 | pass |
| null_direction (escape): the point does not move | 0 | 0 | pass |
| higher_order_saddle (escape): eigenvalues at the start | 0 | <= 1e-12 | pass |
| higher_order_saddle (escape): the point does not move | 0 | 0 | pass |
| repeated_eigenvalue (escape): eigenvalues at the start | 0 | <= 1e-12 | pass |
| repeated_eigenvalue (escape): ends on the ring of minima \|x\| = 1/sqrt 2 | 0.707 | 1/sqrt 2 | pass |
| repeated_eigenvalue (escape): final value | -0.25 | -0.25 | pass |
| chain (escape, max_resets 0): eigenvalues at the start | 0 | <= 1e-12 | pass |
| chain (escape, max_resets 0): ends at the stationary point the resets free | 0 | <= 1e-9 | pass |
| chain (escape, max_resets 0): final value | 0 | 0 | pass |
| chain (escape, max_resets 1): eigenvalues at the start | 0 | <= 1e-12 | pass |
| chain (escape, max_resets 1): ends at the stationary point the resets free | 1.78e-15 | <= 1e-9 | pass |
| chain (escape, max_resets 1): final value | -2.25 | -2.25 | pass |
| chain (escape, max_resets 3): eigenvalues at the start | 0 | <= 1e-12 | pass |
| chain (escape, max_resets 3): ends at the stationary point the resets free | 0 | <= 1e-9 | pass |
| chain (escape, max_resets 3): final value | -3.5 | -3.5 | pass |
| orthogonal_gradient (escape from (0.01, 0), stationarity gate 1): eigenvalues at the start | 0 | <= 1e-12 | pass |
| orthogonal_gradient (escape from (0.01, 0), stationarity gate 1): ends at a minimum (0, +-1/sqrt 2) | 0 | <= 1e-9 | pass |
| orthogonal_gradient (escape from (0.01, 0), stationarity gate 1): final value | -0.25 | -0.25 | pass |
| S3: objective-only curvature along the witness, extrapolated to zero step, vs the observed Hessian's | 6.91e-09 | <= 1e-4 | pass |
| S3: the second-difference error shrinks with the step (consistent, not rounding) | [9.250575715213927e-05, 0.0008206320571275683, 0.009102762901989081, 0.08190363919823085, 0.908879499780312, 8.091373896544042] | decreasing over steps >= 0.003 | pass |
| S3: the witness has no component off (log KA, log KE) | 0 | <= 1e-9 | pass |
| S3: the witness is the antisymmetric direction (+-1, -+1)/sqrt 2 | 1.11e-16 | <= 1e-9 | pass |
| S3: the objective falls on both sides of the start along the witness (a saddle) | true | True | pass |
| S3: the independent reference fits agree on the minimum | 1.21e-14 | <= 1e-9 | pass |
| S3: the references include both flip-flop twins (KA and KE exchanged) | [[0.102543, 1.082812], [1.082812, 0.102543], [1.082812, 0.102543]] | both orders | pass |
<!-- checks:end -->

## Reproduce

```sh
just saddle-reset        # smoke tier, README.smoke.md, every commit
just saddle-reset-full   # this page, on demand
```

## Limits

- The constructed starts are saddles by construction. How often an ordinary fit stops at one is the
  natural stratum's question, and it is reported separately, never extrapolated from the constructed one.
- A lower objective under a misspecified model is not better recovery. Success here is recovery of a reference
  fit of the same model, not of the simulation's truth.
- No global optimum is claimed, and a clear audit is not a minimum certificate.

<!-- evidence-tier: full -->
