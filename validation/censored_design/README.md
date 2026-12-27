# Designs under a limit of quantification (issue #51)

<!-- Rendered by validation/scripts/censored_design.py from its report. Do not edit by hand. -->

One-compartment intravenous bolus with random effects on CL and V and proportional error. The sparse schedule has three samples in 40 subjects, the rich one six in 24. Three designs are compared at each limit: the conventional one, the one a search picks when it does not know the limit (`laplace_expected`), and the one it picks when the limit is declared (`adaptive_gauss_hermite_expected_under_declared_limits`, 9 nodes for each random effect). Each limit was fixed before any search, as the quantile of the conventional design's records. Every design is simulated 200 times on common keys, reported under the limit and refitted.

![Predicted and realized precision of each design](assets/efficiency.png)

## Criterion and denominators

The criterion is the log-determinant of the reported records' expected information, so larger is better. The score shift is how far the mean of the operator's scores moves the estimate it moves most; it is zero where the operator scores the records' own law ([docs/observation-limits.md](../../docs/observation-limits.md)). It is printed with its Monte Carlo error and marked material above a quarter of a standard error and four of those errors. Fits that did not converge stay in the count.

| schedule | aimed below | limit (mg/L) | design | times (h) | expected below | criterion | score shift (SE) | converged | covariance | ran away |
|---|---|---|---|---|---|---|---|---|---|---|
| sparse | 0% | none | conventional | 1.0, 8.0, 20.0 | – | 31.43 | – | 200/200 | 200/200 | 0 |
| sparse | 0% | none | searched | 0.1, 0.6, 24.1 | – | 32.01 | – | 200/200 | 200/200 | 0 |
| sparse | 10% | 0.0416 | conventional | 1.0, 8.0, 20.0 | 11% | 31.07 | 0.50 ± 0.40 | 200/200 | 200/200 | 0 |
| sparse | 10% | 0.0416 | limit ignored | 0.1, 0.6, 24.1 | 17% | 30.83 | 0.40 ± 0.40 | 199/200 | 199/200 | 0 |
| sparse | 10% | 0.0416 | limit declared | 0.3, 2.9, 16.0 | 4% | 31.64 | 0.31 ± 0.40 | 200/200 | 200/200 | 0 |
| sparse | 30% | 0.292 | conventional | 1.0, 8.0, 20.0 | 29% | 29.87 | 0.64 ± 0.40 | 200/200 | 200/200 | 0 |
| sparse | 30% | 0.292 | limit ignored | 0.1, 0.6, 24.1 | 31% | 27.54 | 0.43 ± 0.40 | 120/200 | 120/200 | 1 |
| sparse | 30% | 0.292 | limit declared | 0.2, 2.5, 9.5 | 4% | 31.32 | 0.31 ± 0.40 | 200/200 | 200/200 | 0 |
| sparse | 60% | 1.44 | conventional | 1.0, 8.0, 20.0 | 59% | 23.49 | 1.32 ± 0.40 | 1/200 | 1/200 | 0 |
| sparse | 60% | 1.44 | limit ignored | 0.1, 0.6, 24.1 | 33% | 15.84 | 0.53 ± 0.40 | 57/200 | 57/200 | 4 |
| sparse | 60% | 1.44 | limit declared | 0.1, 3.5, 22.6 | 36% | 27.69 | 0.36 ± 0.40 | 193/200 | 193/200 | 0 |
| rich | 0% | none | conventional | 0.5, 2.0, 6.0, 12.0, 18.0, 24.0 | – | 30.72 | – | 200/200 | 200/200 | 0 |
| rich | 0% | none | searched | 0.1, 0.6, 1.1, 1.6, 2.1, 24.1 | – | 31.18 | – | 200/200 | 200/200 | 0 |
| rich | 10% | 0.0304 | conventional | 0.5, 2.0, 6.0, 12.0, 18.0, 24.0 | 10% | 30.63 | 0.23 ± 0.31 | 200/200 | 200/200 | 0 |
| rich | 10% | 0.0304 | limit ignored | 0.1, 0.6, 1.1, 1.6, 2.1, 24.1 | 7% | 30.60 | 0.40 ± 0.31 | 200/200 | 200/200 | 0 |
| rich | 10% | 0.0304 | limit declared | 0.3, 1.1, 2.5, 4.9, 11.0, 22.5 | 7% | 30.86 | 0.33 ± 0.31 | 200/200 | 200/200 | 0 |
| rich | 30% | 0.221 | conventional | 0.5, 2.0, 6.0, 12.0, 18.0, 24.0 | 29% | 30.21 | 0.38 ± 0.31 | 200/200 | 200/200 | 0 |
| rich | 30% | 0.221 | limit ignored | 0.1, 0.6, 1.1, 1.6, 2.1, 24.1 | 15% | 29.58 | 0.32 ± 0.31 | 200/200 | 200/200 | 0 |
| rich | 30% | 0.221 | limit declared | 0.3, 1.3, 2.9, 4.8, 10.4, 22.4 | 16% | 30.47 | 0.30 ± 0.31 | 200/200 | 200/200 | 0 |
| rich | 60% | 1.61 | conventional | 0.5, 2.0, 6.0, 12.0, 18.0, 24.0 | 60% | 26.68 | 0.56 ± 0.31 | 183/200 | 183/200 | 0 |
| rich | 60% | 1.61 | limit ignored | 0.1, 0.6, 1.1, 1.6, 2.1, 24.1 | 17% | 26.53 | 0.29 ± 0.31 | 194/200 | 194/200 | 1 |
| rich | 60% | 1.61 | limit declared | 0.2, 1.4, 2.8, 5.9, 22.4, 23.5 | 44% | 28.46 | 0.40 ± 0.31 | 198/200 | 198/200 | 0 |

## Precision and coverage

Bias is the mean error of the converged estimates on the log scale and SD their spread, beside the standard error the design's own information predicted. The refits are by `LaplaceContinuous`. Coverage is of the fits' 95% Wald intervals (observed Hessian), over the fits that have one. A binomial standard error at 95% is 1.5 points.

| schedule | aimed below | design | CL: bias | CL: SD | CL: predicted | CL: coverage | V: bias | V: SD | V: predicted | V: coverage | sigma: bias | sigma: SD | sigma: predicted | sigma: coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sparse | 0% | conventional | +0.003 | 0.050 | 0.049 | 94.0% | -0.004 | 0.040 | 0.038 | 93.0% | -0.029 | 0.102 | 0.119 | 94.5% |
| sparse | 0% | searched | +0.003 | 0.050 | 0.048 | 91.5% | -0.004 | 0.036 | 0.036 | 92.0% | -0.039 | 0.107 | 0.117 | 95.0% |
| sparse | 10% | conventional | +0.003 | 0.050 | 0.049 | 94.0% | -0.003 | 0.040 | 0.039 | 94.5% | -0.022 | 0.126 | 0.133 | 93.5% |
| sparse | 10% | limit ignored | +0.123 | 0.053 | 0.059 | 13.6% | -0.017 | 0.036 | 0.036 | 90.5% | -0.001 | 0.112 | 0.119 | 96.5% |
| sparse | 10% | limit declared | +0.005 | 0.051 | 0.048 | 92.0% | -0.006 | 0.039 | 0.036 | 93.0% | -0.039 | 0.113 | 0.119 | 91.0% |
| sparse | 30% | conventional | +0.002 | 0.050 | 0.050 | 93.5% | +0.001 | 0.042 | 0.041 | 93.0% | -0.052 | 0.231 | 0.182 | 91.0% |
| sparse | 30% | limit ignored | -0.100 | 0.132 | 0.195 | 75.0% | -0.011 | 0.039 | 0.040 | 92.5% | -0.093 | 0.127 | 0.116 | 90.8% |
| sparse | 30% | limit declared | +0.007 | 0.051 | 0.049 | 91.0% | -0.006 | 0.039 | 0.037 | 93.0% | -0.038 | 0.110 | 0.120 | 94.0% |
| sparse | 60% | conventional | – | – | 0.123 | 100.0% | – | – | 0.055 | 100.0% | – | – | 0.637 | 100.0% |
| sparse | 60% | limit ignored | -0.203 | 0.307 | 0.957 | 89.5% | +0.000 | 0.045 | 0.043 | 91.2% | -0.096 | 0.129 | 0.254 | 87.7% |
| sparse | 60% | limit declared | +0.000 | 0.065 | 0.064 | 94.3% | -0.002 | 0.043 | 0.041 | 92.7% | +0.082 | 0.414 | 0.311 | 76.7% |
| rich | 0% | conventional | +0.002 | 0.065 | 0.062 | 93.0% | -0.003 | 0.046 | 0.045 | 92.5% | -0.002 | 0.070 | 0.073 | 95.5% |
| rich | 0% | searched | +0.002 | 0.064 | 0.063 | 93.0% | -0.004 | 0.043 | 0.043 | 91.5% | -0.008 | 0.073 | 0.073 | 94.0% |
| rich | 10% | conventional | +0.002 | 0.065 | 0.062 | 93.0% | -0.003 | 0.046 | 0.045 | 91.5% | -0.004 | 0.075 | 0.075 | 94.5% |
| rich | 10% | limit ignored | +0.023 | 0.070 | 0.066 | 83.5% | -0.011 | 0.044 | 0.044 | 91.0% | -0.003 | 0.073 | 0.074 | 95.0% |
| rich | 10% | limit declared | +0.002 | 0.065 | 0.062 | 93.0% | -0.003 | 0.045 | 0.045 | 92.5% | -0.006 | 0.075 | 0.074 | 91.5% |
| rich | 30% | conventional | +0.003 | 0.066 | 0.062 | 93.0% | -0.003 | 0.046 | 0.045 | 94.0% | -0.007 | 0.095 | 0.091 | 94.5% |
| rich | 30% | limit ignored | -0.031 | 0.083 | 0.082 | 88.5% | +0.003 | 0.047 | 0.045 | 92.0% | +0.003 | 0.075 | 0.079 | 94.0% |
| rich | 30% | limit declared | +0.002 | 0.066 | 0.063 | 93.5% | -0.003 | 0.046 | 0.044 | 91.5% | -0.008 | 0.081 | 0.084 | 95.0% |
| rich | 60% | conventional | +0.014 | 0.078 | 0.074 | 94.0% | -0.010 | 0.057 | 0.051 | 90.7% | -0.033 | 0.170 | 0.163 | 88.5% |
| rich | 60% | limit ignored | -0.011 | 0.108 | 0.112 | 94.8% | -0.000 | 0.049 | 0.047 | 93.3% | -0.002 | 0.075 | 0.084 | 94.3% |
| rich | 60% | limit declared | +0.003 | 0.070 | 0.067 | 92.9% | -0.003 | 0.049 | 0.047 | 92.9% | -0.007 | 0.121 | 0.119 | 92.9% |

## The objective's own bias

One data set of 1000 subjects from each sparse design, fitted by `LaplaceContinuous` and by `AdaptiveGaussHermiteContinuous`. With this many subjects the design's error is small, so what is left is the objective's. A subject whose late record is below the limit has a one-sided conditional law, which a Gaussian at its mode fits badly.

| aimed below | design | found below | objective | converged | CL | V | sigma | Var(ETA_CL) | Var(ETA_V) |
|---|---|---|---|---|---|---|---|---|---|
| – | *truth* | – | – | – | 4 | 20 | 0.15 | 0.09 | 0.04 |
| 10% | conventional | 9% | Laplace | yes | 3.94 | 20.1 | 0.147 | 0.0871 | 0.0434 |
| 10% | conventional | 9% | quadrature, 15 nodes | yes | 3.94 | 20.1 | 0.149 | 0.0875 | 0.0432 |
| 10% | conventional | 9% | quadrature, 25 nodes | yes | 3.94 | 20.1 | 0.149 | 0.0875 | 0.0432 |
| 10% | limit ignored | 17% | Laplace | no | 4.62 | 19.8 | 0.155 | 0.146 | 0.038 |
| 10% | limit ignored | 17% | quadrature, 15 nodes | yes | 3.99 | 20.1 | 0.149 | 0.0934 | 0.0419 |
| 10% | limit ignored | 17% | quadrature, 25 nodes | yes | 3.98 | 20.1 | 0.149 | 0.093 | 0.0419 |
| 10% | limit declared | 3% | Laplace | yes | 3.96 | 20.1 | 0.145 | 0.0904 | 0.0422 |
| 10% | limit declared | 3% | quadrature, 15 nodes | yes | 3.95 | 20.1 | 0.149 | 0.0888 | 0.0423 |
| 10% | limit declared | 3% | quadrature, 25 nodes | yes | 3.95 | 20.1 | 0.149 | 0.0887 | 0.0424 |
| 30% | conventional | 29% | Laplace | yes | 3.95 | 20.1 | 0.142 | 0.0871 | 0.0459 |
| 30% | conventional | 29% | quadrature, 15 nodes | yes | 3.95 | 20.1 | 0.141 | 0.0891 | 0.0464 |
| 30% | conventional | 29% | quadrature, 25 nodes | yes | 3.95 | 20.1 | 0.141 | 0.0892 | 0.0465 |
| 30% | limit ignored | 31% | Laplace | yes | 3.87 | 19.9 | 0.144 | 0.434 | 0.0401 |
| 30% | limit ignored | 31% | quadrature, 15 nodes | yes | 4.14 | 20.1 | 0.148 | 0.103 | 0.0429 |
| 30% | limit ignored | 31% | quadrature, 25 nodes | no | 4.01 | 20.1 | 0.148 | 0.0943 | 0.0423 |
| 30% | limit declared | 3% | Laplace | yes | 3.97 | 20.1 | 0.144 | 0.0916 | 0.0424 |
| 30% | limit declared | 3% | quadrature, 15 nodes | yes | 3.95 | 20.1 | 0.15 | 0.0884 | 0.0418 |
| 30% | limit declared | 3% | quadrature, 25 nodes | yes | 3.95 | 20.1 | 0.15 | 0.0884 | 0.0418 |

Run it with `just on-demand censored-design`.

<!-- evidence-tier: full -->
