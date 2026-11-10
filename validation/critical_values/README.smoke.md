# Critical values from score and likelihood geometry (issue #195)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just critical-values`; a smoke run never writes it.

<!-- law:start -->
| case | weights | series terms | truncation bound | max error vs Imhof | max z vs Monte Carlo | quantile level error | moment-matched error | unweighted chi-square error / note |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| equal3 | 2.5, 2.5, 2.5 | 1 | 0.0e+00 | 2.2e-16 | 2.2 | 1.9e-16 | 5.6e-16 | 3.9e-01 |
| pair | 1, 0.5 | 41 | 5.6e-14 | 5.7e-14 | 0.9 | 5.6e-14 | 1.3e-02 | 1.1e-01 |
| near_equal | 1, 1, 0.1 | 285 | 9.1e-14 | 9.2e-14 | 1.3 | 9.1e-14 | 9.7e-03 | 1.8e-01 |
| spread_1e9 | 1, 1e-09 | refused |  |  |  |  |  | numerical failure: the weights span a ratio of 1.000e9, which needs more than 5000000 terms of Ruben's series to resolve the distribution to 1e-13 |
<!-- law:end -->

<!-- exact:start -->
| working model | subjects | k | analytic weights | size, chi-square | size, analytic weights | chi-square, same data as estimated | size, estimated weights | size, robust score | bootstrap interval covers the largest weight |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| well specified | 20 | 1 | 1.00 | 0.052 ± 0.005 (n=2000) | 0.052 ± 0.005 (n=2000) | 0.050 ± 0.034 (n=40) | 0.100 ± 0.047 (n=40) | 0.100 ± 0.047 (n=40) | 0.750 ± 0.068 (n=40) |
| well specified | 20 | 2 | 1.00, 1.00 | 0.051 ± 0.005 (n=2000) | 0.051 ± 0.005 (n=2000) | 0.025 ± 0.025 (n=40) | 0.025 ± 0.025 (n=40) | 0.025 ± 0.025 (n=40) | 0.950 ± 0.034 (n=40) |
| well specified | 50 | 1 | 1.00 | 0.049 ± 0.005 (n=2000) | 0.049 ± 0.005 (n=2000) | 0.050 ± 0.034 (n=40) | 0.075 ± 0.042 (n=40) | 0.075 ± 0.042 (n=40) | 0.875 ± 0.052 (n=40) |
| well specified | 50 | 2 | 1.00, 1.00 | 0.046 ± 0.005 (n=2000) | 0.046 ± 0.005 (n=2000) | 0.025 ± 0.025 (n=40) | 0.050 ± 0.034 (n=40) | 0.075 ± 0.042 (n=40) | 0.950 ± 0.034 (n=40) |
| ignores correlation | 20 | 1 | 3.25 | 0.272 ± 0.010 (n=2000) | 0.051 ± 0.005 (n=2000) | 0.200 ± 0.063 (n=40) | 0.025 ± 0.025 (n=40) | 0.025 ± 0.025 (n=40) | 0.750 ± 0.068 (n=40) |
| ignores correlation | 20 | 2 | 3.25, 0.25 | 0.194 ± 0.009 (n=2000) | 0.059 ± 0.005 (n=2000) | 0.275 ± 0.071 (n=40) | 0.075 ± 0.042 (n=40) | 0.025 ± 0.025 (n=40) | 0.825 ± 0.060 (n=40) |
| ignores correlation | 50 | 1 | 3.25 | 0.279 ± 0.010 (n=2000) | 0.050 ± 0.005 (n=2000) | 0.275 ± 0.071 (n=40) | 0.050 ± 0.034 (n=40) | 0.050 ± 0.034 (n=40) | 0.950 ± 0.034 (n=40) |
| ignores correlation | 50 | 2 | 3.25, 0.25 | 0.185 ± 0.009 (n=2000) | 0.053 ± 0.005 (n=2000) | 0.200 ± 0.063 (n=40) | 0.000 ± 0.000 (n=40) | 0.075 ± 0.042 (n=40) | 0.825 ± 0.060 (n=40) |
| overstates correlation | 20 | 1 | 0.53 | 0.006 ± 0.002 (n=2000) | 0.056 ± 0.005 (n=2000) | 0.000 ± 0.000 (n=40) | 0.025 ± 0.025 (n=40) | 0.025 ± 0.025 (n=40) | 0.825 ± 0.060 (n=40) |
| overstates correlation | 20 | 2 | 2.00, 0.53 | 0.111 ± 0.007 (n=2000) | 0.052 ± 0.005 (n=2000) | 0.050 ± 0.034 (n=40) | 0.000 ± 0.000 (n=40) | 0.000 ± 0.000 (n=40) | 0.875 ± 0.052 (n=40) |
| overstates correlation | 50 | 1 | 0.53 | 0.008 ± 0.002 (n=2000) | 0.050 ± 0.005 (n=2000) | 0.000 ± 0.000 (n=40) | 0.050 ± 0.034 (n=40) | 0.050 ± 0.034 (n=40) | 0.875 ± 0.052 (n=40) |
| overstates correlation | 50 | 2 | 2.00, 0.53 | 0.089 ± 0.006 (n=2000) | 0.040 ± 0.004 (n=2000) | 0.175 ± 0.060 (n=40) | 0.050 ± 0.034 (n=40) | 0.025 ± 0.025 (n=40) | 0.900 ± 0.047 (n=40) |
<!-- exact:end -->

<!-- invariance:start -->
| curvature of the reparameterization | statistic, original | statistic, expected information | statistic, observed Hessian |
|---|---:|---:|---:|
| 0 | 2.317112 | 2.317112 | 2.317112 |
| 1 | 2.317112 | 2.317112 | 1.848987 |
| 4 | 2.317112 | 2.317112 | 1.151236 |
<!-- invariance:end -->

<!-- boundary:start -->
| information correlation | orthant weights (w0, w1, w2) | Monte Carlo weights | chi-bar-square critical | Monte Carlo critical | 1/2 : 1/2 mixture critical | chi-square(2) critical |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.250, 0.500, 0.250 | 0.253, 0.497, 0.250 | 4.231 | 4.160 | 5.138 | 5.991 |
| 0.5 | 0.333, 0.500, 0.167 | 0.335, 0.499, 0.166 | 3.820 | 3.724 | 5.138 | 5.991 |
| -0.5 | 0.167, 0.500, 0.333 | 0.164, 0.502, 0.334 | 4.577 | 4.537 | 5.138 | 5.991 |
| 0.9 | 0.428, 0.500, 0.072 | 0.435, 0.497, 0.067 | 3.245 | 3.063 | 5.138 | 5.991 |
<!-- boundary:end -->

<!-- design_k1:start -->
| cell | Rao, observed, chi-square | Rao, observed, weighted | Rao, expected, chi-square | Rao, expected, weighted | robust score | LR, chi-square | LR, weighted (observed) | LR, weighted (expected) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 subjects, rich, omega small | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) |
<!-- design_k1:end -->

<!-- design_k1_qualified:start -->
| cell | Rao, observed, chi-square | Rao, observed, weighted | Rao, expected, chi-square | Rao, expected, weighted | robust score | LR, chi-square | LR, weighted (observed) | LR, weighted (expected) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 subjects, rich, omega small | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) |
<!-- design_k1_qualified:end -->

<!-- design_k2:start -->
| cell | Rao, observed, chi-square | Rao, observed, weighted | Rao, expected, chi-square | Rao, expected, weighted | robust score | LR, chi-square | LR, weighted (observed) | LR, weighted (expected) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 subjects, rich, omega small | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) |
<!-- design_k2:end -->

<!-- design_k2_qualified:start -->
| cell | Rao, observed, chi-square | Rao, observed, weighted | Rao, expected, chi-square | Rao, expected, weighted | robust score | LR, chi-square | LR, weighted (observed) | LR, weighted (expected) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 subjects, rich, omega small | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) | 0.000 ± 0.000 (n=4) |
<!-- design_k2_qualified:end -->

<!-- critical_k1:start -->
| cell | chi-square | benchmark, observed statistic | weighted median [IQR], observed | bootstrap interval covers it | benchmark, expected statistic | weighted median [IQR], expected | bootstrap interval covers it | benchmark, LR statistic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 subjects, rich, omega small | 3.84 | 0.88 [0.13, 1.01] | 3.98 [3.47, 4.55] | 0.000 ± 0.000 (n=4) | 1.10 [0.14, 1.26] | 4.46 [4.06, 5.43] | 0.000 ± 0.000 (n=4) | 0.86 [0.15, 0.98] |
<!-- critical_k1:end -->

<!-- critical_k2:start -->
| cell | chi-square | benchmark, observed statistic | weighted median [IQR], observed | bootstrap interval covers it | benchmark, expected statistic | weighted median [IQR], expected | bootstrap interval covers it | benchmark, LR statistic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 subjects, rich, omega small | 5.99 | 3.31 [2.51, 3.32] | 6.66 [5.74, 7.52] | 0.500 ± 0.250 (n=4) | 3.22 [2.82, 3.25] | 9.25 [8.25, 10.56] | 0.500 ± 0.250 (n=4) | 3.01 [2.34, 3.02] |
<!-- critical_k2:end -->

<!-- denominators:start -->
| cell | replicates | null fit failed | null fit not converged | screen failed | candidate rows evaluated | unqualified | weighted reference withheld | LR fit not converged | LR fit failed | LR fit above the null |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 subjects, rich, omega small | 4 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 0 |
<!-- denominators:end -->

<!-- control:start -->
| pairs compared | pairs not compared | largest relative difference of a statistic |
|---:|---:|---:|
| 8 | 0 | 6.8e-12 |
<!-- control:end -->

<!-- cost:start -->
Measured in the full tier only.
<!-- cost:end -->

<!-- figures:start -->
![law_error](assets/law_error-smoke.png)

![exact_size](assets/exact_size-smoke.png)

![size_k1](assets/size_k1-smoke.png)

![size_k2](assets/size_k2-smoke.png)

![critical_values](assets/critical_values-smoke.png)

![boundary](assets/boundary-smoke.png)
<!-- figures:end -->

<!-- evidence-tier: smoke -->
