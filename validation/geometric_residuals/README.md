# Shortest-distance residuals and their likelihood (issue #501)

How near a record is to the whole predicted curve, in time and response together, and what a
likelihood of that distance recovers. The analyses and their limits are described in
[`docs/geometric-residuals.md`](../../docs/geometric-residuals.md). This is research: no default
changes, and nothing here claims the method is better than a conventional residual error.

- [`protocol.json`](protocol.json) fixes the study's curves, designs, scales, seeds, replicates and
  criteria before the full run.
- `geometric_oracle.py` is the independent law: closed-form curves as fine polylines, the exact
  nearest point of every piece, and a plain sum for the normalizer. It shares nothing with the engine.

## What the study decides

**The law stays a research feature.** It met four of its five criteria and failed the one on failed fits,
which was fixed before the run and has not been changed.

- **It is right about its own data.** Fitted to data drawn from it, the law recovers `CL`, `V` and `Ka`
  with little bias at every curve, its intervals cover, and its held-out probabilities are calibrated.
- **It is not reliable on a steep curve.** There a population fit too often stops unconverged or runs out
  of time. Quadrature costs several times as much and did not converge more often.
- **It is not a safe default.** Where the sampling times are wrong it predicts new subjects better than
  a conventional error does, and with rich sampling it estimates `Ka` as well or better. Where the error
  is in the response alone it does worse, most of all for `Ka` on a steep curve. It does not correct a
  lag, though with rich sampling it is hurt less by one.

Fits were stopped at the protocol's time limits on cloud cores about 1.6 times slower than the
development machine, so some of the fits with no result might have finished there. The verdict does not
depend on them: were every one of them converged, four steep cells would still be over the limit.

## Checks on every commit

`just geometric-residuals` holds `mantra` to that oracle. Three wrong laws run beside it, and each
must put the optimum somewhere else.

<!-- law:start -->
| check | measured | outcome |
|---|---|---|
| 64 records: distance, density, moments, probability | distance 2.5e-06, negative log density 4.5e-05, mean 1.9e-07, standard deviation 1.6e-08, probability 1.5e-06 | pass |
| `Ka` least over 210 absorption-phase records | `mantra` 3.0280, oracle 3.0278; wrong laws: normalizer left out 3.094, tangent at the recorded time 2.752, nearest point held in the normalizer 3.299 | pass |
| one random effect, 6 subjects, against a direct integral | 25-node quadrature 9.8e-05 nats, `LaplaceContinuous` 7.8e-02 | pass |
| 3600 simulated responses | uniform under the law, p = 0.76; under a normal law of the vertical residual p = 2e-96; mean score in standard errors: ln Ka -1.4, ln s -0.2 | pass |
<!-- law:end -->

The optimum is read from records on the absorption limb. Spread over the whole profile, leaving out
the normalizer moved `Ka` by only 0.6%, too little to tell the two laws apart.

## What the dispersion is confused with

The expected information of one curve, with no data drawn. A correlation is between the estimates of
`s` and one other quantity, everything else known. A ratio is how much wider the standard error of `s`
becomes when those quantities are estimated too.

<!-- confounding:start -->
| curve | design | with CL | with V | with Ka | with lag | with T | SE ratio, CL, V, Ka unknown | SE ratio, and a lag unknown | SE ratio, and T unknown |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| slow absorption | rich | +0.01 | +0.10 | -0.12 | -0.07 | -0.69 | 1.01 | 1.05 | 1.39 |
| slow absorption | sparse | +0.00 | +0.05 | -0.10 | -0.11 | -0.51 | 1.01 | 1.14 | 1.17 |
| fast absorption | rich | -0.00 | +0.07 | -0.01 | -0.31 | -0.69 | 1.00 | 1.17 | 1.46 |
| fast absorption | sparse | -0.01 | +0.08 | -0.03 | -0.29 | -0.63 | 1.00 | 1.16 | 1.32 |

On a parabola sampled across its bend, the correlation of `s` with the curvature is -0.43 at 0.5, -0.69 at 2, -0.59 at 8.
<!-- confounding:end -->

In the study's population fits, the median correlation of the estimated `s` with each other estimate:

<!-- variances:start -->
| curve | design | with CL | with V | with Ka | with the variance of CL | with the variance of V | with the variance of Ka |
|---|---|---:|---:|---:|---:|---:|---:|
| oral | rich | +0.00 | +0.02 | -0.00 | -0.04 | -0.05 | -0.08 |
| oral | sparse | -0.02 | +0.08 | +0.05 | -0.11 | -0.01 | -0.20 |
| steep | rich | -0.01 | +0.02 | -0.02 | -0.03 | -0.00 | -0.10 |
| steep | sparse | -0.04 | -0.01 | +0.29 | -0.11 | -0.13 | -0.07 |
| plateau | rich | +0.01 | +0.00 | -0.03 | -0.10 | -0.01 | -0.07 |
| plateau | sparse | -0.00 | +0.03 | -0.02 | -0.27 | -0.03 | -0.29 |
<!-- variances:end -->

## What the declared numbers decide

The data's law keeps the study's scales and interval. The fit declares something else, and the table is
where its expected likelihood is then least.

<!-- sensitivity:start -->
| declared instead | generating Ka | CL | V | Ka | s |
|---|---:|---:|---:|---:|---:|
| interval from the first record | 1.2 | +1.0% | -2.6% | -9.7% | +15.5% |
| interval to 48 h | 1.2 | -0.0% | +0.0% | +0.0% | +0.1% |
| T halved | 1.2 | +0.4% | -0.5% | -3.4% | +35.7% |
| T doubled | 1.2 | -0.1% | -0.0% | +1.2% | -20.1% |
| interval from the first record | 5 | +4.1% | -6.2% | -48.5% | +56.4% |
| interval to 48 h | 5 | -0.0% | +0.0% | +0.1% | +0.1% |
| T halved | 5 | +0.7% | -0.2% | -14.7% | +38.8% |
| T doubled | 5 | -0.9% | -0.1% | +33.5% | -24.7% |
<!-- sensitivity:end -->

## The study

Every dataset is drawn from closed forms by the script, never by the engine, and every analysis of a
cell reads the same dataset.

<!-- provenance:start -->
Run at `a99957d6`, 100 replicates of each curve cell and 40 of each population cell, 113 minutes. The quadrature arm has 10 of each rich population cell.
<!-- provenance:end -->

<!-- criteria:start -->
| criterion | measured | outcome |
|---|---|---|
| failures. In each rich cell at most 5% of the geometric fits fail or do not converge. | largest share 30% (population/steep/combined) | **fail** |
| recovery. Fitted to its own data in a rich design, the geometric law has a mean log error within 0.05 for CL and V and 0.10 for Ka, in both tiers and at every truth. | largest mean log error -0.035 (population/steep/Ka) | pass |
| coverage. Over the same cells pooled by tier, its nominal 95% intervals for CL, V and Ka cover between 88% and 99%. | curve 94% of 897, population 91% of 282 | pass |
| calibration. Over the same cells of the curve tier, held-out probability transforms at the estimates have a mean within 0.03 of 0.5 and a variance within 0.01 of 1/12. | oral mean 0.494, variance 0.0868, steep mean 0.495, variance 0.0859, plateau mean 0.499, variance 0.0870 | pass |
| discrimination. At the steep truth in the rich population design, each of the additive and geometric laws has the better mean held-out log score than the other on its own data. | additive data -0.258, combined data -0.128, geometric data +0.523, timing data +0.810, lag data +0.525 | pass |
<!-- criteria:end -->

<!-- figure:start -->
![Root mean squared log error of the absorption rate by fitted law, for each curve and each way the data were made](assets/study.png)
<!-- figure:end -->

A law with no mark had no converged fit there. The lag moves `Ka` under every law, because no analysis
estimates one.

### Population fits, rich design

Bias is the mean log error of the converged fits, RMSE its root mean square. The likelihood is fitted
twice: as `LaplaceContinuous`, which the criteria read, and on fewer datasets by adaptive quadrature
(three nodes a random effect, the prior-floored grid). Where a subject's nearest point is about to jump
from one limb of the curve to the other, its conditional Hessian is nearly singular and the Laplace
term falls without a matching gain in likelihood; quadrature has no such term.

<!-- population:start -->
| curve | data from | fitted | converged of asked | CL bias | V bias | Ka bias | CL RMSE | V RMSE | Ka RMSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| oral | additive | additive | 40 of 40 | -0.001 | +0.015 | -0.005 | 0.046 | 0.057 | 0.078 |
| oral | additive | combined | 40 of 40 | -0.001 | +0.015 | -0.006 | 0.045 | 0.057 | 0.079 |
| oral | additive | geometric | 40 of 40 | -0.002 | +0.012 | +0.000 | 0.045 | 0.056 | 0.085 |
| oral | additive | geometric, by quadrature | 10 of 10 | +0.008 | +0.003 | -0.021 | 0.045 | 0.058 | 0.083 |
| oral | combined | additive | 40 of 40 | +0.002 | -0.004 | -0.018 | 0.043 | 0.059 | 0.108 |
| oral | combined | combined | 40 of 40 | -0.004 | +0.003 | -0.011 | 0.041 | 0.052 | 0.101 |
| oral | combined | geometric | 40 of 40 | -0.003 | -0.014 | +0.019 | 0.042 | 0.061 | 0.120 |
| oral | combined | geometric, by quadrature | 9 of 10 | +0.019 | -0.025 | +0.004 | 0.042 | 0.068 | 0.086 |
| oral | geometric | additive | 40 of 40 | +0.012 | -0.020 | -0.070 | 0.070 | 0.061 | 0.120 |
| oral | geometric | combined | 40 of 40 | +0.013 | -0.010 | -0.046 | 0.073 | 0.070 | 0.128 |
| oral | geometric | geometric | 40 of 40 | +0.003 | -0.016 | +0.010 | 0.067 | 0.055 | 0.079 |
| oral | geometric | geometric, by quadrature | 10 of 10 | +0.022 | -0.029 | +0.014 | 0.069 | 0.063 | 0.071 |
| oral | timing | additive | 40 of 40 | -0.003 | +0.007 | -0.005 | 0.055 | 0.039 | 0.091 |
| oral | timing | combined | 40 of 40 | -0.003 | +0.009 | +0.001 | 0.055 | 0.039 | 0.098 |
| oral | timing | geometric | 40 of 40 | -0.006 | +0.009 | +0.030 | 0.054 | 0.036 | 0.074 |
| oral | timing | geometric, by quadrature | 10 of 10 | -0.013 | +0.010 | +0.037 | 0.069 | 0.033 | 0.049 |
| oral | lag | additive | 40 of 40 | +0.023 | -0.494 | -1.084 | 0.057 | 0.524 | 1.097 |
| oral | lag | combined | 40 of 40 | +0.023 | -0.462 | -1.057 | 0.057 | 0.482 | 1.066 |
| oral | lag | geometric | 40 of 40 | -0.012 | -0.151 | -0.539 | 0.060 | 0.171 | 0.547 |
| oral | lag | geometric, by quadrature | 6 of 10 | -0.034 | -0.140 | -0.514 | 0.038 | 0.147 | 0.518 |
| steep | additive | additive | 40 of 40 | +0.017 | +0.004 | +0.004 | 0.067 | 0.045 | 0.054 |
| steep | additive | combined | 40 of 40 | +0.017 | +0.004 | +0.004 | 0.067 | 0.045 | 0.054 |
| steep | additive | geometric | 33 of 40 | +0.017 | +0.004 | +0.114 | 0.067 | 0.048 | 0.140 |
| steep | additive | geometric, by quadrature | 5 of 10 | -0.009 | -0.012 | +0.117 | 0.057 | 0.048 | 0.148 |
| steep | combined | additive | 40 of 40 | +0.002 | +0.025 | +0.008 | 0.052 | 0.046 | 0.076 |
| steep | combined | combined | 40 of 40 | +0.001 | +0.025 | +0.013 | 0.052 | 0.045 | 0.077 |
| steep | combined | geometric | 28 of 40 | +0.001 | -0.006 | +0.291 | 0.054 | 0.039 | 0.389 |
| steep | combined | geometric, by quadrature | 3 of 10 | +0.060 | +0.010 | +0.170 | 0.065 | 0.036 | 0.176 |
| steep | geometric | additive | 40 of 40 | +0.001 | +0.016 | -0.383 | 0.057 | 0.047 | 0.419 |
| steep | geometric | combined | 40 of 40 | +0.042 | +0.101 | +0.081 | 0.068 | 0.110 | 0.177 |
| steep | geometric | geometric | 30 of 40 | -0.007 | -0.002 | -0.035 | 0.051 | 0.042 | 0.123 |
| steep | geometric | geometric, by quadrature | 4 of 10 | +0.010 | -0.005 | -0.057 | 0.041 | 0.029 | 0.117 |
| steep | timing | additive | 40 of 40 | +0.003 | +0.005 | -0.050 | 0.046 | 0.052 | 0.168 |
| steep | timing | combined | 39 of 40 | +0.029 | +0.050 | +0.180 | 0.063 | 0.085 | 0.314 |
| steep | timing | geometric | 35 of 40 | -0.006 | +0.013 | +0.116 | 0.050 | 0.050 | 0.149 |
| steep | timing | geometric, by quadrature | 8 of 10 | -0.019 | +0.020 | +0.166 | 0.044 | 0.041 | 0.195 |
| steep | lag | additive | 40 of 40 | +0.046 | -0.256 | -1.406 | 0.068 | 0.262 | 1.407 |
| steep | lag | combined | 40 of 40 | +0.066 | -0.128 | -1.365 | 0.092 | 0.177 | 1.368 |
| steep | lag | geometric | 39 of 40 | -0.039 | -0.057 | -0.567 | 0.059 | 0.071 | 0.574 |
| steep | lag | geometric, by quadrature | 10 of 10 | -0.036 | -0.061 | -0.554 | 0.077 | 0.081 | 0.559 |
| plateau | additive | additive | 40 of 40 | -0.012 | -0.016 | +0.005 | 0.059 | 0.042 | 0.069 |
| plateau | additive | combined | 40 of 40 | -0.012 | -0.016 | +0.005 | 0.059 | 0.042 | 0.069 |
| plateau | additive | geometric | 39 of 40 | -0.012 | -0.016 | +0.002 | 0.059 | 0.042 | 0.075 |
| plateau | additive | geometric, by quadrature | 10 of 10 | -0.037 | -0.014 | +0.013 | 0.072 | 0.048 | 0.068 |
| plateau | combined | additive | 40 of 40 | -0.004 | -0.009 | -0.029 | 0.101 | 0.047 | 0.078 |
| plateau | combined | combined | 39 of 40 | -0.008 | -0.005 | -0.017 | 0.100 | 0.045 | 0.076 |
| plateau | combined | geometric | 40 of 40 | +0.018 | -0.020 | -0.086 | 0.108 | 0.053 | 0.121 |
| plateau | combined | geometric, by quadrature | 9 of 10 | +0.002 | -0.020 | -0.067 | 0.087 | 0.043 | 0.131 |
| plateau | geometric | additive | 40 of 40 | -0.001 | +0.002 | -0.065 | 0.067 | 0.043 | 0.095 |
| plateau | geometric | combined | 40 of 40 | -0.001 | +0.002 | -0.065 | 0.067 | 0.043 | 0.095 |
| plateau | geometric | geometric | 40 of 40 | -0.016 | +0.002 | -0.012 | 0.058 | 0.043 | 0.074 |
| plateau | geometric | geometric, by quadrature | 10 of 10 | -0.033 | -0.005 | -0.014 | 0.058 | 0.051 | 0.068 |
| plateau | timing | additive | 40 of 40 | -0.000 | -0.005 | -0.016 | 0.064 | 0.042 | 0.072 |
| plateau | timing | combined | 40 of 40 | -0.000 | -0.005 | -0.016 | 0.064 | 0.042 | 0.072 |
| plateau | timing | geometric | 40 of 40 | -0.006 | -0.006 | +0.009 | 0.054 | 0.043 | 0.070 |
| plateau | timing | geometric, by quadrature | 10 of 10 | +0.015 | +0.004 | -0.029 | 0.073 | 0.037 | 0.093 |
| plateau | lag | additive | 40 of 40 | +0.145 | -0.080 | -0.555 | 0.160 | 0.089 | 0.557 |
| plateau | lag | combined | 40 of 40 | +0.145 | -0.080 | -0.555 | 0.160 | 0.089 | 0.557 |
| plateau | lag | geometric | 38 of 40 | +0.063 | -0.044 | -0.357 | 0.090 | 0.058 | 0.362 |
| plateau | lag | geometric, by quadrature | 10 of 10 | +0.082 | -0.052 | -0.353 | 0.099 | 0.074 | 0.357 |
<!-- population:end -->

### Population fits, sparse design

<!-- population-sparse:start -->
| curve | data from | fitted | converged of asked | CL bias | V bias | Ka bias | CL RMSE | V RMSE | Ka RMSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| oral | additive | additive | 40 of 40 | +0.005 | +0.008 | +0.018 | 0.053 | 0.058 | 0.086 |
| oral | additive | combined | 40 of 40 | +0.005 | +0.009 | +0.019 | 0.053 | 0.058 | 0.085 |
| oral | additive | geometric | 40 of 40 | -0.002 | +0.037 | +0.098 | 0.052 | 0.069 | 0.144 |
| oral | combined | additive | 40 of 40 | -0.004 | -0.025 | -0.007 | 0.055 | 0.063 | 0.099 |
| oral | combined | combined | 40 of 40 | -0.005 | -0.009 | +0.001 | 0.057 | 0.052 | 0.083 |
| oral | combined | geometric | 40 of 40 | -0.009 | +0.008 | +0.080 | 0.056 | 0.054 | 0.129 |
| oral | geometric | additive | 40 of 40 | +0.019 | -0.085 | -0.233 | 0.058 | 0.111 | 0.284 |
| oral | geometric | combined | 38 of 40 | +0.008 | -0.014 | -0.137 | 0.054 | 0.089 | 0.200 |
| oral | geometric | geometric | 40 of 40 | -0.004 | +0.005 | +0.010 | 0.055 | 0.059 | 0.178 |
| oral | timing | additive | 40 of 40 | +0.006 | -0.002 | -0.045 | 0.049 | 0.037 | 0.107 |
| oral | timing | combined | 40 of 40 | +0.005 | +0.011 | -0.039 | 0.049 | 0.047 | 0.104 |
| oral | timing | geometric | 40 of 40 | -0.002 | +0.033 | +0.053 | 0.049 | 0.054 | 0.116 |
| oral | lag | additive | 40 of 40 | +0.007 | -0.579 | -1.144 | 0.044 | 0.582 | 1.147 |
| oral | lag | combined | 35 of 40 | +0.045 | -0.449 | -1.104 | 0.068 | 0.487 | 1.118 |
| oral | lag | geometric | 35 of 40 | +0.013 | -0.487 | -0.940 | 0.056 | 0.520 | 0.959 |
| steep | additive | additive | 40 of 40 | +0.011 | -0.006 | -0.025 | 0.062 | 0.043 | 0.106 |
| steep | additive | combined | 39 of 40 | +0.012 | -0.007 | -0.046 | 0.061 | 0.041 | 0.108 |
| steep | additive | geometric | 26 of 40 | -0.009 | -0.013 | +0.308 | 0.058 | 0.037 | 0.490 |
| steep | combined | additive | 32 of 40 | +0.016 | -0.007 | -0.052 | 0.064 | 0.042 | 0.144 |
| steep | combined | combined | 20 of 40 | +0.010 | +0.003 | -0.129 | 0.052 | 0.038 | 0.190 |
| steep | combined | geometric | 20 of 40 | +0.002 | -0.014 | +0.186 | 0.056 | 0.041 | 0.383 |
| steep | geometric | additive | 40 of 40 | +0.031 | +0.001 | -0.560 | 0.060 | 0.045 | 0.578 |
| steep | geometric | combined | 26 of 40 | +0.026 | +0.017 | -0.568 | 0.058 | 0.043 | 0.586 |
| steep | geometric | geometric | 36 of 40 | +0.003 | +0.001 | -0.060 | 0.054 | 0.043 | 0.186 |
| steep | timing | additive | 40 of 40 | -0.004 | +0.008 | -0.084 | 0.049 | 0.035 | 0.131 |
| steep | timing | combined | 35 of 40 | -0.006 | +0.010 | -0.108 | 0.052 | 0.036 | 0.137 |
| steep | timing | geometric | 40 of 40 | -0.009 | +0.004 | +0.006 | 0.049 | 0.034 | 0.099 |
| steep | lag | additive | 40 of 40 | -0.003 | -0.054 | -0.947 | 0.044 | 0.074 | 0.953 |
| steep | lag | combined | 40 of 40 | -0.004 | -0.052 | -0.947 | 0.044 | 0.074 | 0.953 |
| steep | lag | geometric | 40 of 40 | -0.017 | -0.039 | -0.757 | 0.048 | 0.061 | 0.766 |
| plateau | additive | additive | 40 of 40 | -0.011 | +0.010 | -0.008 | 0.059 | 0.041 | 0.064 |
| plateau | additive | combined | 40 of 40 | -0.012 | +0.010 | -0.006 | 0.060 | 0.041 | 0.063 |
| plateau | additive | geometric | 40 of 40 | -0.010 | +0.006 | -0.011 | 0.061 | 0.041 | 0.072 |
| plateau | combined | additive | 40 of 40 | +0.005 | -0.011 | +0.006 | 0.086 | 0.059 | 0.103 |
| plateau | combined | combined | 40 of 40 | -0.004 | -0.009 | +0.014 | 0.082 | 0.058 | 0.096 |
| plateau | combined | geometric | 39 of 40 | +0.011 | -0.020 | -0.001 | 0.085 | 0.062 | 0.110 |
| plateau | geometric | additive | 40 of 40 | +0.014 | -0.008 | -0.081 | 0.071 | 0.040 | 0.119 |
| plateau | geometric | combined | 40 of 40 | +0.014 | -0.008 | -0.081 | 0.071 | 0.040 | 0.119 |
| plateau | geometric | geometric | 39 of 40 | +0.002 | -0.005 | -0.028 | 0.059 | 0.041 | 0.085 |
| plateau | timing | additive | 40 of 40 | -0.006 | +0.009 | -0.010 | 0.053 | 0.037 | 0.078 |
| plateau | timing | combined | 40 of 40 | -0.006 | +0.009 | -0.010 | 0.053 | 0.037 | 0.078 |
| plateau | timing | geometric | 40 of 40 | -0.008 | +0.008 | -0.005 | 0.048 | 0.036 | 0.083 |
| plateau | lag | additive | 40 of 40 | +0.095 | -0.052 | -0.466 | 0.114 | 0.069 | 0.467 |
| plateau | lag | combined | 40 of 40 | +0.096 | -0.052 | -0.470 | 0.114 | 0.070 | 0.471 |
| plateau | lag | geometric | 40 of 40 | +0.025 | -0.019 | -0.245 | 0.071 | 0.049 | 0.251 |
<!-- population-sparse:end -->

### One curve, rich design

<!-- curve:start -->
| curve | data from | fitted | converged of asked | CL bias | V bias | Ka bias | CL RMSE | V RMSE | Ka RMSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| oral | additive | additive | 100 of 100 | +0.004 | -0.010 | -0.012 | 0.032 | 0.037 | 0.059 |
| oral | additive | combined | 100 of 100 | +0.004 | -0.010 | -0.012 | 0.032 | 0.038 | 0.060 |
| oral | additive | geometric | 100 of 100 | +0.004 | -0.010 | -0.009 | 0.032 | 0.039 | 0.068 |
| oral | additive | minimum distance | 100 of 100 | +0.004 | -0.014 | -0.000 | 0.032 | 0.040 | 0.065 |
| oral | combined | additive | 100 of 100 | -0.002 | -0.005 | -0.005 | 0.025 | 0.055 | 0.082 |
| oral | combined | combined | 100 of 100 | -0.001 | -0.006 | -0.006 | 0.021 | 0.047 | 0.070 |
| oral | combined | geometric | 100 of 100 | -0.003 | -0.006 | +0.025 | 0.022 | 0.056 | 0.108 |
| oral | combined | minimum distance | 100 of 100 | -0.003 | -0.011 | +0.046 | 0.023 | 0.055 | 0.110 |
| oral | geometric | additive | 100 of 100 | +0.011 | -0.014 | -0.097 | 0.032 | 0.048 | 0.143 |
| oral | geometric | combined | 100 of 100 | +0.011 | -0.014 | -0.097 | 0.032 | 0.048 | 0.143 |
| oral | geometric | geometric | 100 of 100 | +0.001 | +0.001 | +0.002 | 0.028 | 0.034 | 0.086 |
| oral | geometric | minimum distance | 100 of 100 | -0.000 | -0.004 | +0.022 | 0.028 | 0.033 | 0.084 |
| oral | timing | additive | 100 of 100 | -0.001 | +0.003 | -0.015 | 0.020 | 0.032 | 0.087 |
| oral | timing | combined | 100 of 100 | -0.001 | +0.003 | -0.015 | 0.020 | 0.032 | 0.087 |
| oral | timing | geometric | 100 of 100 | -0.006 | +0.009 | +0.035 | 0.019 | 0.022 | 0.062 |
| oral | timing | minimum distance | 100 of 100 | -0.006 | +0.007 | +0.039 | 0.019 | 0.021 | 0.064 |
| oral | lag | additive | 100 of 100 | +0.044 | -0.551 | -1.122 | 0.049 | 0.557 | 1.126 |
| oral | lag | combined | 100 of 100 | +0.044 | -0.555 | -1.126 | 0.049 | 0.561 | 1.129 |
| oral | lag | geometric | 100 of 100 | +0.010 | -0.167 | -0.538 | 0.028 | 0.178 | 0.545 |
| oral | lag | minimum distance | 100 of 100 | +0.006 | -0.159 | -0.497 | 0.027 | 0.170 | 0.504 |
| steep | additive | additive | 100 of 100 | -0.002 | -0.002 | -0.006 | 0.026 | 0.013 | 0.041 |
| steep | additive | combined | 100 of 100 | -0.002 | -0.002 | -0.006 | 0.026 | 0.013 | 0.041 |
| steep | additive | geometric | 100 of 100 | -0.006 | -0.002 | +0.094 | 0.028 | 0.014 | 0.129 |
| steep | additive | minimum distance | 100 of 100 | -0.001 | -0.009 | +0.055 | 0.027 | 0.016 | 0.110 |
| steep | combined | additive | 100 of 100 | +0.002 | -0.004 | -0.016 | 0.031 | 0.030 | 0.084 |
| steep | combined | combined | 100 of 100 | +0.003 | -0.005 | -0.017 | 0.025 | 0.026 | 0.071 |
| steep | combined | geometric | 98 of 100 | +0.002 | -0.040 | +0.368 | 0.030 | 0.055 | 0.563 |
| steep | combined | minimum distance | 100 of 100 | +0.015 | -0.057 | +0.292 | 0.033 | 0.070 | 0.484 |
| steep | geometric | additive | 100 of 100 | +0.025 | -0.007 | -0.486 | 0.041 | 0.047 | 0.531 |
| steep | geometric | combined | 100 of 100 | +0.074 | +0.129 | +0.204 | 0.083 | 0.138 | 0.364 |
| steep | geometric | geometric | 100 of 100 | -0.000 | -0.002 | +0.004 | 0.028 | 0.017 | 0.154 |
| steep | geometric | minimum distance | 100 of 100 | +0.008 | -0.013 | -0.055 | 0.029 | 0.022 | 0.175 |
| steep | timing | additive | 100 of 100 | +0.006 | -0.003 | -0.139 | 0.022 | 0.030 | 0.252 |
| steep | timing | combined | 100 of 100 | +0.056 | +0.092 | +0.427 | 0.061 | 0.095 | 0.474 |
| steep | timing | geometric | 98 of 100 | -0.008 | +0.008 | +0.147 | 0.014 | 0.012 | 0.171 |
| steep | timing | minimum distance | 100 of 100 | -0.004 | +0.004 | +0.112 | 0.012 | 0.010 | 0.140 |
| steep | lag | additive | 100 of 100 | +0.063 | -0.266 | -1.409 | 0.069 | 0.268 | 1.409 |
| steep | lag | combined | 100 of 100 | +0.090 | -0.159 | -1.379 | 0.102 | 0.215 | 1.382 |
| steep | lag | geometric | 99 of 100 | -0.033 | -0.055 | -0.541 | 0.043 | 0.058 | 0.546 |
| steep | lag | minimum distance | 100 of 100 | -0.026 | -0.073 | -0.611 | 0.037 | 0.076 | 0.615 |
| plateau | additive | additive | 100 of 100 | -0.004 | +0.002 | +0.005 | 0.052 | 0.014 | 0.033 |
| plateau | additive | combined | 100 of 100 | -0.005 | +0.002 | +0.005 | 0.052 | 0.014 | 0.034 |
| plateau | additive | geometric | 99 of 100 | -0.002 | +0.001 | -0.003 | 0.052 | 0.014 | 0.040 |
| plateau | additive | minimum distance | 100 of 100 | -0.002 | +0.001 | +0.011 | 0.052 | 0.014 | 0.042 |
| plateau | combined | additive | 100 of 100 | -0.010 | -0.003 | -0.007 | 0.122 | 0.039 | 0.070 |
| plateau | combined | combined | 100 of 100 | -0.007 | -0.003 | -0.008 | 0.115 | 0.038 | 0.061 |
| plateau | combined | geometric | 100 of 100 | +0.012 | -0.011 | -0.071 | 0.124 | 0.044 | 0.126 |
| plateau | combined | minimum distance | 100 of 100 | +0.009 | -0.011 | +0.003 | 0.122 | 0.043 | 0.103 |
| plateau | geometric | additive | 100 of 100 | +0.012 | -0.007 | -0.061 | 0.066 | 0.019 | 0.089 |
| plateau | geometric | combined | 100 of 100 | +0.012 | -0.007 | -0.061 | 0.066 | 0.019 | 0.089 |
| plateau | geometric | geometric | 100 of 100 | -0.003 | -0.001 | -0.001 | 0.064 | 0.015 | 0.052 |
| plateau | geometric | minimum distance | 100 of 100 | -0.005 | -0.001 | +0.023 | 0.064 | 0.015 | 0.056 |
| plateau | timing | additive | 100 of 100 | -0.002 | -0.000 | -0.012 | 0.039 | 0.012 | 0.052 |
| plateau | timing | combined | 100 of 100 | -0.002 | -0.000 | -0.012 | 0.039 | 0.012 | 0.052 |
| plateau | timing | geometric | 100 of 100 | -0.009 | +0.002 | +0.018 | 0.036 | 0.010 | 0.041 |
| plateau | timing | minimum distance | 100 of 100 | -0.010 | +0.002 | +0.027 | 0.036 | 0.010 | 0.046 |
| plateau | lag | additive | 100 of 100 | +0.160 | -0.075 | -0.551 | 0.166 | 0.077 | 0.551 |
| plateau | lag | combined | 100 of 100 | +0.160 | -0.075 | -0.551 | 0.166 | 0.077 | 0.551 |
| plateau | lag | geometric | 100 of 100 | +0.066 | -0.031 | -0.344 | 0.083 | 0.035 | 0.346 |
| plateau | lag | minimum distance | 100 of 100 | +0.060 | -0.029 | -0.311 | 0.079 | 0.032 | 0.314 |
<!-- curve:end -->

### One curve, sparse design

<!-- curve-sparse:start -->
| curve | data from | fitted | converged of asked | CL bias | V bias | Ka bias | CL RMSE | V RMSE | Ka RMSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| oral | additive | additive | 100 of 100 | +0.007 | -0.002 | -0.001 | 0.042 | 0.042 | 0.082 |
| oral | additive | combined | 100 of 100 | +0.006 | -0.001 | -0.000 | 0.042 | 0.042 | 0.082 |
| oral | additive | geometric | 100 of 100 | +0.008 | -0.006 | -0.017 | 0.042 | 0.047 | 0.103 |
| oral | additive | minimum distance | 100 of 100 | +0.004 | +0.009 | +0.050 | 0.042 | 0.043 | 0.110 |
| oral | combined | additive | 100 of 100 | -0.002 | -0.003 | +0.008 | 0.030 | 0.091 | 0.146 |
| oral | combined | combined | 100 of 100 | -0.002 | -0.006 | +0.004 | 0.030 | 0.092 | 0.146 |
| oral | combined | geometric | 100 of 100 | -0.003 | -0.019 | +0.035 | 0.029 | 0.187 | 0.304 |
| oral | combined | minimum distance | 99 of 100 | -0.010 | +0.039 | +0.238 | 0.032 | 0.078 | 0.274 |
| oral | geometric | additive | 100 of 100 | +0.015 | -0.147 | -0.297 | 0.052 | 0.258 | 0.474 |
| oral | geometric | combined | 100 of 100 | +0.022 | -0.027 | -0.107 | 0.061 | 0.147 | 0.306 |
| oral | geometric | geometric | 100 of 100 | +0.001 | -0.044 | -0.048 | 0.052 | 0.153 | 0.312 |
| oral | geometric | minimum distance | 94 of 100 | -0.008 | +0.006 | +0.100 | 0.050 | 0.073 | 0.245 |
| oral | timing | additive | 100 of 100 | +0.002 | -0.028 | -0.082 | 0.022 | 0.074 | 0.194 |
| oral | timing | combined | 100 of 100 | +0.006 | +0.010 | -0.006 | 0.026 | 0.063 | 0.155 |
| oral | timing | geometric | 100 of 100 | -0.005 | +0.006 | +0.031 | 0.021 | 0.044 | 0.146 |
| oral | timing | minimum distance | 100 of 100 | -0.006 | +0.010 | +0.052 | 0.022 | 0.044 | 0.152 |
| oral | lag | additive | 100 of 100 | +0.006 | -0.617 | -1.168 | 0.026 | 0.618 | 1.168 |
| oral | lag | combined | 100 of 100 | +0.051 | -0.558 | -1.182 | 0.065 | 0.560 | 1.183 |
| oral | lag | geometric | 100 of 100 | +0.014 | -0.655 | -1.112 | 0.030 | 0.657 | 1.113 |
| oral | lag | minimum distance | 0 of 100 |  |  |  |  |  |  |
| steep | additive | additive | 100 of 100 | -0.003 | +0.000 | +0.186 | 0.039 | 0.030 | 1.082 |
| steep | additive | combined | 100 of 100 | -0.003 | +0.001 | +0.086 | 0.039 | 0.030 | 0.390 |
| steep | additive | geometric | 89 of 100 | -0.009 | +0.000 | +0.187 | 0.039 | 0.028 | 0.254 |
| steep | additive | minimum distance | 97 of 100 | +0.003 | -0.019 | +0.017 | 0.037 | 0.033 | 0.137 |
| steep | combined | additive | 100 of 100 | +0.001 | -0.002 | +0.204 | 0.033 | 0.046 | 0.982 |
| steep | combined | combined | 100 of 100 | +0.001 | -0.002 | +0.190 | 0.033 | 0.045 | 0.920 |
| steep | combined | geometric | 96 of 100 | +0.002 | -0.044 | +0.388 | 0.033 | 0.063 | 0.554 |
| steep | combined | minimum distance | 95 of 100 | +0.019 | -0.068 | +0.068 | 0.039 | 0.081 | 0.232 |
| steep | geometric | additive | 100 of 100 | +0.030 | +0.019 | -0.567 | 0.051 | 0.039 | 0.621 |
| steep | geometric | combined | 100 of 100 | +0.043 | +0.046 | -0.407 | 0.065 | 0.066 | 0.455 |
| steep | geometric | geometric | 100 of 100 | +0.001 | +0.001 | -0.020 | 0.040 | 0.029 | 0.265 |
| steep | geometric | minimum distance | 100 of 100 | +0.015 | -0.018 | -0.203 | 0.041 | 0.034 | 0.261 |
| steep | timing | additive | 100 of 100 | +0.006 | +0.007 | -0.095 | 0.023 | 0.022 | 0.151 |
| steep | timing | combined | 100 of 100 | +0.006 | +0.009 | -0.081 | 0.024 | 0.023 | 0.132 |
| steep | timing | geometric | 99 of 100 | +0.000 | +0.002 | +0.044 | 0.022 | 0.020 | 0.114 |
| steep | timing | minimum distance | 100 of 100 | +0.006 | -0.009 | -0.048 | 0.023 | 0.020 | 0.095 |
| steep | lag | additive | 100 of 100 | -0.006 | -0.032 | -0.909 | 0.038 | 0.045 | 0.911 |
| steep | lag | combined | 100 of 100 | -0.006 | -0.032 | -0.909 | 0.038 | 0.044 | 0.911 |
| steep | lag | geometric | 100 of 100 | -0.008 | -0.029 | -0.887 | 0.039 | 0.043 | 0.890 |
| steep | lag | minimum distance | 100 of 100 | -0.007 | -0.034 | -0.875 | 0.039 | 0.046 | 0.877 |
| plateau | additive | additive | 100 of 100 | +0.009 | -0.001 | +0.001 | 0.065 | 0.022 | 0.055 |
| plateau | additive | combined | 100 of 100 | +0.009 | -0.001 | +0.000 | 0.065 | 0.022 | 0.055 |
| plateau | additive | geometric | 100 of 100 | +0.010 | -0.001 | +0.002 | 0.070 | 0.025 | 0.077 |
| plateau | additive | minimum distance | 100 of 100 | +0.013 | -0.003 | +0.001 | 0.070 | 0.025 | 0.077 |
| plateau | combined | additive | 100 of 100 | -0.004 | -0.002 | -0.002 | 0.135 | 0.049 | 0.107 |
| plateau | combined | combined | 100 of 100 | -0.005 | -0.002 | -0.001 | 0.134 | 0.048 | 0.097 |
| plateau | combined | geometric | 100 of 100 | +0.012 | -0.010 | -0.021 | 0.133 | 0.053 | 0.173 |
| plateau | combined | minimum distance | 100 of 100 | +0.030 | -0.020 | -0.030 | 0.132 | 0.056 | 0.168 |
| plateau | geometric | additive | 100 of 100 | +0.017 | -0.012 | -0.074 | 0.078 | 0.033 | 0.152 |
| plateau | geometric | combined | 100 of 100 | +0.017 | -0.012 | -0.074 | 0.078 | 0.033 | 0.152 |
| plateau | geometric | geometric | 100 of 100 | -0.007 | +0.000 | +0.010 | 0.069 | 0.025 | 0.096 |
| plateau | geometric | minimum distance | 100 of 100 | -0.003 | -0.002 | +0.007 | 0.068 | 0.025 | 0.095 |
| plateau | timing | additive | 100 of 100 | +0.005 | -0.002 | -0.025 | 0.046 | 0.018 | 0.089 |
| plateau | timing | combined | 100 of 100 | +0.005 | -0.002 | -0.025 | 0.046 | 0.018 | 0.089 |
| plateau | timing | geometric | 100 of 100 | -0.002 | +0.001 | +0.002 | 0.037 | 0.012 | 0.050 |
| plateau | timing | minimum distance | 100 of 100 | -0.001 | +0.000 | +0.001 | 0.037 | 0.012 | 0.050 |
| plateau | lag | additive | 100 of 100 | +0.090 | -0.053 | -0.468 | 0.107 | 0.058 | 0.470 |
| plateau | lag | combined | 100 of 100 | +0.090 | -0.053 | -0.468 | 0.107 | 0.058 | 0.470 |
| plateau | lag | geometric | 100 of 100 | +0.008 | -0.011 | -0.224 | 0.069 | 0.027 | 0.235 |
| plateau | lag | minimum distance | 100 of 100 | +0.012 | -0.013 | -0.221 | 0.068 | 0.028 | 0.232 |
<!-- curve-sparse:end -->

### Held-out scores

The geometric law's gain in held-out log density per record, in nats, every population model scored by
the same quadrature. Above zero it predicts new
subjects better than the other law. The minimum-distance curve has no density and is not here.

<!-- scores:start -->
| tier | design | curve | data from | over additive | over combined |
|---|---|---|---|---:|---:|
| curve | rich | oral | additive | -0.270 ± 0.007 | -0.268 ± 0.007 |
| curve | sparse | oral | additive | -0.159 ± 0.008 | -0.151 ± 0.008 |
| curve | rich | oral | combined | -0.251 ± 0.007 | -0.468 ± 0.012 |
| curve | sparse | oral | combined | -0.206 ± 0.019 | -0.488 ± 0.035 |
| curve | rich | oral | geometric | +0.303 ± 0.010 | +0.303 ± 0.010 |
| curve | sparse | oral | geometric | +0.384 ± 0.035 | +0.383 ± 0.033 |
| curve | rich | oral | timing | +0.479 ± 0.010 | +0.479 ± 0.010 |
| curve | sparse | oral | timing | +0.559 ± 0.036 | +0.464 ± 0.026 |
| curve | rich | oral | lag | +0.176 ± 0.005 | +0.176 ± 0.005 |
| curve | sparse | oral | lag | +0.164 ± 0.010 | +0.182 ± 0.022 |
| curve | rich | steep | additive | -0.346 ± 0.005 | -0.338 ± 0.006 |
| curve | sparse | steep | additive | -0.142 ± 0.009 | -0.134 ± 0.007 |
| curve | rich | steep | combined | -0.220 ± 0.008 | -0.472 ± 0.011 |
| curve | sparse | steep | combined | +0.008 ± 0.018 | -0.343 ± 0.021 |
| curve | rich | steep | geometric | +0.734 ± 0.015 | +0.613 ± 0.016 |
| curve | sparse | steep | geometric | +1.145 ± 0.173 | +0.700 ± 0.157 |
| curve | rich | steep | timing | +1.178 ± 0.025 | +1.005 ± 0.023 |
| curve | sparse | steep | timing | +0.602 ± 0.100 | +0.342 ± 0.070 |
| curve | rich | steep | lag | +0.660 ± 0.007 | +0.697 ± 0.009 |
| curve | sparse | steep | lag | -0.197 ± 0.009 | -0.191 ± 0.009 |
| curve | rich | plateau | additive | -0.261 ± 0.006 | -0.257 ± 0.007 |
| curve | sparse | plateau | additive | -0.185 ± 0.008 | -0.160 ± 0.012 |
| curve | rich | plateau | combined | -0.395 ± 0.005 | -0.563 ± 0.011 |
| curve | sparse | plateau | combined | -0.231 ± 0.006 | -0.293 ± 0.011 |
| curve | rich | plateau | geometric | +0.259 ± 0.009 | +0.259 ± 0.009 |
| curve | sparse | plateau | geometric | +0.389 ± 0.038 | +0.391 ± 0.039 |
| curve | rich | plateau | timing | +0.421 ± 0.008 | +0.421 ± 0.008 |
| curve | sparse | plateau | timing | +0.537 ± 0.037 | +0.539 ± 0.037 |
| curve | rich | plateau | lag | +0.137 ± 0.005 | +0.137 ± 0.005 |
| curve | sparse | plateau | lag | +0.229 ± 0.010 | +0.229 ± 0.010 |
| population | rich | oral | additive | -0.204 ± 0.006 | -0.203 ± 0.006 |
| population | sparse | oral | additive | -0.048 ± 0.006 | -0.046 ± 0.006 |
| population | rich | oral | combined | -0.147 ± 0.006 | -0.313 ± 0.007 |
| population | sparse | oral | combined | +0.041 ± 0.009 | -0.049 ± 0.008 |
| population | rich | oral | geometric | +0.246 ± 0.008 | +0.248 ± 0.008 |
| population | sparse | oral | geometric | +0.106 ± 0.013 | +0.092 ± 0.013 |
| population | rich | oral | timing | +0.368 ± 0.007 | +0.374 ± 0.008 |
| population | sparse | oral | timing | +0.117 ± 0.016 | +0.042 ± 0.013 |
| population | rich | oral | lag | +0.163 ± 0.005 | +0.163 ± 0.005 |
| population | sparse | oral | lag | +0.069 ± 0.007 | +0.029 ± 0.010 |
| population | rich | steep | additive | -0.258 ± 0.006 | -0.257 ± 0.006 |
| population | sparse | steep | additive | -0.039 ± 0.005 | -0.036 ± 0.005 |
| population | rich | steep | combined | -0.128 ± 0.011 | -0.344 ± 0.012 |
| population | sparse | steep | combined | +0.026 ± 0.006 | -0.122 ± 0.018 |
| population | rich | steep | geometric | +0.523 ± 0.015 | +0.410 ± 0.009 |
| population | sparse | steep | geometric | +0.215 ± 0.030 | +0.218 ± 0.038 |
| population | rich | steep | timing | +0.810 ± 0.021 | +0.769 ± 0.021 |
| population | sparse | steep | timing | +0.039 ± 0.013 | +0.078 ± 0.027 |
| population | rich | steep | lag | +0.525 ± 0.007 | +0.534 ± 0.006 |
| population | sparse | steep | lag | -0.012 ± 0.007 | -0.015 ± 0.007 |
| population | rich | plateau | additive | -0.198 ± 0.008 | -0.197 ± 0.008 |
| population | sparse | plateau | additive | -0.034 ± 0.012 | -0.028 ± 0.012 |
| population | rich | plateau | combined | -0.315 ± 0.005 | -0.483 ± 0.008 |
| population | sparse | plateau | combined | -0.117 ± 0.007 | -0.132 ± 0.011 |
| population | rich | plateau | geometric | +0.213 ± 0.010 | +0.213 ± 0.010 |
| population | sparse | plateau | geometric | +0.105 ± 0.011 | +0.108 ± 0.012 |
| population | rich | plateau | timing | +0.297 ± 0.006 | +0.297 ± 0.006 |
| population | sparse | plateau | timing | +0.112 ± 0.016 | +0.112 ± 0.016 |
| population | rich | plateau | lag | +0.135 ± 0.005 | +0.135 ± 0.005 |
| population | sparse | plateau | lag | +0.057 ± 0.007 | +0.057 ± 0.007 |
<!-- scores:end -->

### Failures

<!-- failures:start -->
Of 15750 fits, 15 gave no result and 288 did not converge.

- 13 of geometric: no result within 300 s
- 2 of geometric, by quadrature: no result within 1200 s
<!-- failures:end -->

## What it costs

<!-- cost:start -->
| fitted | one evaluation, s | fit, s | iterations | outcome |
|---|---:|---:|---:|---|
| additive | 0.02 | 0.2 | 12 | converged |
| combined | 0.02 | 0.3 | 18 | converged |
| geometric | 2.58 | 96.8 | 26 | converged |
| geometric, by quadrature | 6.12 | 485.2 | 24 | not converged |

One dataset (population tier, steep truth, geometric data, rich design), one thread. A record's normalizer takes 284 nearest-point searches at the median and 396 at most over its 240 records.
<!-- cost:end -->

<!-- evidence-tier: full -->
