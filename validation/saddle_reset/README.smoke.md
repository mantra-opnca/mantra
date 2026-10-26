# Saddle audits and curvature-guided resets (issue #286)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just saddle-reset-full`; a smoke run never writes it.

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

<!-- controls:start -->
| Control | What it is | Objective (converged), no audit | Outcome | Classification | Smallest eigenvalue | Resets tried / accepted | Point unchanged | Converged, escape |
|---|---|---:|---|---|---:|---:|---|---|
| S0 | positive control: a well-identified model | 18.17806086 (yes) | `no_negative_curvature_to_tolerance` | `no_negative_curvature_to_tolerance` | 45.73 | 0 / 0 | yes | yes |
| S1 | an exact structural null (F from oral data only) | 18.17806072 (yes) | `near_flat` | `near_flat` | -1.821e-06 | 0 / 0 | yes | yes |
| S2 | a collapsing variance (IIV on Ka the data cannot inform) | 17.26239339 (yes) | `no_negative_curvature_to_tolerance` | `no_negative_curvature_to_tolerance` | 1.765e-05 | 0 / 0 | yes | yes |
<!-- controls:end -->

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

<!-- evidence-tier: smoke -->
