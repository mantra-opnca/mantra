# Shortest-distance residuals and their likelihood (issue #501)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just geometric-residuals-study`; a smoke run never writes it.

<!-- law:start -->
| check | measured | outcome |
|---|---|---|
| 64 records: distance, density, moments, probability | distance 2.5e-06, negative log density 4.5e-05, mean 1.9e-07, standard deviation 1.6e-08, probability 1.5e-06 | pass |
| `Ka` least over 210 absorption-phase records | `mantra` 3.0280, oracle 3.0278; wrong laws: normalizer left out 3.094, tangent at the recorded time 2.752, nearest point held in the normalizer 3.299 | pass |
| one random effect, 6 subjects, against a direct integral | 25-node quadrature 9.8e-05 nats, `LaplaceContinuous` 7.8e-02 | pass |
| 3600 simulated responses | uniform under the law, p = 0.76; under a normal law of the vertical residual p = 2e-96; mean score in standard errors: ln Ka -1.4, ln s -0.2 | pass |
<!-- law:end -->

<!-- confounding:start -->
| curve | design | with CL | with V | with Ka | with lag | with T | SE ratio, CL, V, Ka unknown | SE ratio, and a lag unknown | SE ratio, and T unknown |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| slow absorption | rich | +0.01 | +0.10 | -0.12 | -0.07 | -0.69 | 1.01 | 1.05 | 1.39 |
| slow absorption | sparse | +0.00 | +0.05 | -0.10 | -0.11 | -0.51 | 1.01 | 1.14 | 1.17 |
| fast absorption | rich | -0.00 | +0.07 | -0.01 | -0.31 | -0.69 | 1.00 | 1.17 | 1.46 |
| fast absorption | sparse | -0.01 | +0.08 | -0.03 | -0.29 | -0.63 | 1.00 | 1.16 | 1.32 |

On a parabola sampled across its bend, the correlation of `s` with the curvature is -0.43 at 0.5, -0.69 at 2, -0.59 at 8.
<!-- confounding:end -->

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

<!-- cost:start -->
| fitted | one evaluation, s | fit, s | iterations | outcome |
|---|---:|---:|---:|---|
| additive | 0.01 | 0.1 | 12 | converged |
| combined | 0.01 | 0.1 | 10 | converged |
| geometric | 1.39 | 50.6 | 21 | converged |
| geometric, by quadrature | 3.38 | 291.7 | 29 | converged |

One dataset (population tier, steep truth, geometric data, rich design), one thread. A record's normalizer takes 284 nearest-point searches at the median and 396 at most over its 240 records.
<!-- cost:end -->

<!-- provenance:start -->
Run at `a99957d6`, 1 replicates of each curve cell and 1 of each population cell, 17 minutes. The quadrature arm has 1 of each rich population cell.
<!-- provenance:end -->

<!-- criteria:start -->
| criterion | measured | outcome |
|---|---|---|
| failures. In each rich cell at most 5% of the geometric fits fail or do not converge. | largest share 100% (population/steep/combined) | **fail** |
| recovery. Fitted to its own data in a rich design, the geometric law has a mean log error within 0.05 for CL and V and 0.10 for Ka, in both tiers and at every truth. | largest mean log error +inf (population/steep/CL) | **fail** |
| coverage. Over the same cells pooled by tier, its nominal 95% intervals for CL, V and Ka cover between 88% and 99%. | curve 100% of 9, population 100% of 6 | **fail** |
| calibration. Over the same cells of the curve tier, held-out probability transforms at the estimates have a mean within 0.03 of 0.5 and a variance within 0.01 of 1/12. | oral mean 0.484, variance 0.0889, steep mean 0.502, variance 0.0723, plateau mean 0.485, variance 0.0910 | **fail** |
| discrimination. At the steep truth in the rich population design, each of the additive and geometric laws has the better mean held-out log score than the other on its own data. | additive data -0.280, combined data , geometric data , timing data +0.747, lag data +0.584 | **fail** |
<!-- criteria:end -->

<!-- figure:start -->
![Root mean squared log error of the absorption rate by fitted law, for each curve and each way the data were made](assets/study-smoke.png)
<!-- figure:end -->

<!-- population:start -->
| curve | data from | fitted | converged of asked | CL bias | V bias | Ka bias | CL RMSE | V RMSE | Ka RMSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| oral | additive | additive | 1 of 1 | +0.106 | +0.031 | -0.017 | 0.106 | 0.031 | 0.017 |
| oral | additive | combined | 1 of 1 | +0.106 | +0.031 | -0.017 | 0.106 | 0.031 | 0.017 |
| oral | additive | geometric | 1 of 1 | +0.106 | +0.028 | -0.015 | 0.106 | 0.028 | 0.015 |
| oral | additive | geometric, by quadrature | 1 of 1 | +0.106 | +0.028 | -0.014 | 0.106 | 0.028 | 0.014 |
| oral | combined | additive | 1 of 1 | +0.070 | -0.079 | -0.005 | 0.070 | 0.079 | 0.005 |
| oral | combined | combined | 1 of 1 | +0.058 | -0.044 | +0.037 | 0.058 | 0.044 | 0.037 |
| oral | combined | geometric | 1 of 1 | +0.063 | -0.078 | +0.027 | 0.063 | 0.078 | 0.027 |
| oral | combined | geometric, by quadrature | 1 of 1 | +0.063 | -0.079 | +0.027 | 0.063 | 0.079 | 0.027 |
| oral | geometric | additive | 1 of 1 | +0.025 | +0.026 | -0.120 | 0.025 | 0.026 | 0.120 |
| oral | geometric | combined | 1 of 1 | +0.025 | +0.026 | -0.120 | 0.025 | 0.026 | 0.120 |
| oral | geometric | geometric | 1 of 1 | +0.003 | +0.048 | -0.020 | 0.003 | 0.048 | 0.020 |
| oral | geometric | geometric, by quadrature | 1 of 1 | +0.003 | +0.048 | -0.019 | 0.003 | 0.048 | 0.019 |
| oral | timing | additive | 1 of 1 | +0.018 | +0.030 | +0.135 | 0.018 | 0.030 | 0.135 |
| oral | timing | combined | 1 of 1 | +0.018 | +0.030 | +0.135 | 0.018 | 0.030 | 0.135 |
| oral | timing | geometric | 1 of 1 | +0.018 | +0.012 | +0.119 | 0.018 | 0.012 | 0.119 |
| oral | timing | geometric, by quadrature | 1 of 1 | +0.018 | +0.012 | +0.119 | 0.018 | 0.012 | 0.119 |
| oral | lag | additive | 1 of 1 | -0.052 | -0.575 | -1.061 | 0.052 | 0.575 | 1.061 |
| oral | lag | combined | 1 of 1 | -0.057 | -0.500 | -0.980 | 0.057 | 0.500 | 0.980 |
| oral | lag | geometric | 1 of 1 | -0.103 | -0.222 | -0.490 | 0.103 | 0.222 | 0.490 |
| oral | lag | geometric, by quadrature | 1 of 1 | -0.103 | -0.222 | -0.489 | 0.103 | 0.222 | 0.489 |
| steep | additive | additive | 1 of 1 | +0.006 | -0.006 | -0.041 | 0.006 | 0.006 | 0.041 |
| steep | additive | combined | 1 of 1 | +0.006 | -0.006 | -0.041 | 0.006 | 0.006 | 0.041 |
| steep | additive | geometric | 1 of 1 | +0.004 | -0.009 | +0.059 | 0.004 | 0.009 | 0.059 |
| steep | additive | geometric, by quadrature | 1 of 1 | +0.004 | -0.010 | +0.074 | 0.004 | 0.010 | 0.074 |
| steep | combined | additive | 1 of 1 | +0.039 | -0.021 | -0.031 | 0.039 | 0.021 | 0.031 |
| steep | combined | combined | 1 of 1 | +0.034 | -0.023 | -0.032 | 0.034 | 0.023 | 0.032 |
| steep | combined | geometric | 0 of 1 |  |  |  |  |  |  |
| steep | combined | geometric, by quadrature | 0 of 1 |  |  |  |  |  |  |
| steep | geometric | additive | 0 of 1 |  |  |  |  |  |  |
| steep | geometric | combined | 1 of 1 | +0.143 | +0.074 | +0.194 | 0.143 | 0.074 | 0.194 |
| steep | geometric | geometric | 0 of 1 |  |  |  |  |  |  |
| steep | geometric | geometric, by quadrature | 0 of 1 |  |  |  |  |  |  |
| steep | timing | additive | 1 of 1 | +0.062 | +0.032 | -0.061 | 0.062 | 0.032 | 0.061 |
| steep | timing | combined | 1 of 1 | +0.062 | +0.032 | -0.061 | 0.062 | 0.032 | 0.061 |
| steep | timing | geometric | 1 of 1 | +0.052 | +0.044 | +0.173 | 0.052 | 0.044 | 0.173 |
| steep | timing | geometric, by quadrature | 0 of 1 |  |  |  |  |  |  |
| steep | lag | additive | 1 of 1 | +0.031 | -0.242 | -1.426 | 0.031 | 0.242 | 1.426 |
| steep | lag | combined | 1 of 1 | +0.025 | -0.239 | -1.442 | 0.025 | 0.239 | 1.442 |
| steep | lag | geometric | 1 of 1 | -0.074 | -0.053 | -0.589 | 0.074 | 0.053 | 0.589 |
| steep | lag | geometric, by quadrature | 1 of 1 | -0.075 | -0.053 | -0.584 | 0.075 | 0.053 | 0.584 |
| plateau | additive | additive | 1 of 1 | +0.000 | +0.039 | +0.064 | 0.000 | 0.039 | 0.064 |
| plateau | additive | combined | 1 of 1 | +0.001 | +0.038 | +0.064 | 0.001 | 0.038 | 0.064 |
| plateau | additive | geometric | 1 of 1 | -0.003 | +0.038 | +0.062 | 0.003 | 0.038 | 0.062 |
| plateau | additive | geometric, by quadrature | 1 of 1 | -0.003 | +0.038 | +0.062 | 0.003 | 0.038 | 0.062 |
| plateau | combined | additive | 1 of 1 | -0.100 | -0.042 | -0.003 | 0.100 | 0.042 | 0.003 |
| plateau | combined | combined | 1 of 1 | -0.092 | -0.036 | +0.024 | 0.092 | 0.036 | 0.024 |
| plateau | combined | geometric | 1 of 1 | -0.066 | -0.062 | -0.098 | 0.066 | 0.062 | 0.098 |
| plateau | combined | geometric, by quadrature | 1 of 1 | -0.065 | -0.062 | -0.097 | 0.065 | 0.062 | 0.097 |
| plateau | geometric | additive | 1 of 1 | -0.083 | -0.043 | +0.047 | 0.083 | 0.043 | 0.047 |
| plateau | geometric | combined | 1 of 1 | -0.083 | -0.043 | +0.047 | 0.083 | 0.043 | 0.047 |
| plateau | geometric | geometric | 1 of 1 | -0.081 | -0.049 | +0.078 | 0.081 | 0.049 | 0.078 |
| plateau | geometric | geometric, by quadrature | 1 of 1 | -0.081 | -0.049 | +0.078 | 0.081 | 0.049 | 0.078 |
| plateau | timing | additive | 1 of 1 | -0.015 | -0.023 | -0.071 | 0.015 | 0.023 | 0.071 |
| plateau | timing | combined | 1 of 1 | -0.015 | -0.023 | -0.071 | 0.015 | 0.023 | 0.071 |
| plateau | timing | geometric | 1 of 1 | +0.013 | -0.033 | -0.081 | 0.013 | 0.033 | 0.081 |
| plateau | timing | geometric, by quadrature | 1 of 1 | +0.013 | -0.033 | -0.081 | 0.013 | 0.033 | 0.081 |
| plateau | lag | additive | 1 of 1 | +0.107 | -0.115 | -0.475 | 0.107 | 0.115 | 0.475 |
| plateau | lag | combined | 1 of 1 | +0.107 | -0.115 | -0.475 | 0.107 | 0.115 | 0.475 |
| plateau | lag | geometric | 1 of 1 | +0.057 | -0.082 | -0.264 | 0.057 | 0.082 | 0.264 |
| plateau | lag | geometric, by quadrature | 1 of 1 | +0.058 | -0.082 | -0.264 | 0.058 | 0.082 | 0.264 |
<!-- population:end -->

<!-- population-sparse:start -->
| curve | data from | fitted | converged of asked | CL bias | V bias | Ka bias | CL RMSE | V RMSE | Ka RMSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| oral | additive | additive | 1 of 1 | -0.152 | -0.042 | +0.016 | 0.152 | 0.042 | 0.016 |
| oral | additive | combined | 1 of 1 | -0.152 | -0.042 | +0.016 | 0.152 | 0.042 | 0.016 |
| oral | additive | geometric | 1 of 1 | -0.156 | -0.021 | +0.053 | 0.156 | 0.021 | 0.053 |
| oral | combined | additive | 1 of 1 | +0.053 | +0.001 | +0.143 | 0.053 | 0.001 | 0.143 |
| oral | combined | combined | 1 of 1 | +0.054 | -0.003 | +0.135 | 0.054 | 0.003 | 0.135 |
| oral | combined | geometric | 1 of 1 | +0.051 | +0.002 | +0.168 | 0.051 | 0.002 | 0.168 |
| oral | geometric | additive | 1 of 1 | -0.013 | +0.056 | +0.022 | 0.013 | 0.056 | 0.022 |
| oral | geometric | combined | 1 of 1 | -0.011 | +0.059 | +0.018 | 0.011 | 0.059 | 0.018 |
| oral | geometric | geometric | 1 of 1 | -0.029 | +0.106 | +0.225 | 0.029 | 0.106 | 0.225 |
| oral | timing | additive | 1 of 1 | -0.077 | +0.002 | +0.038 | 0.077 | 0.002 | 0.038 |
| oral | timing | combined | 1 of 1 | -0.083 | +0.024 | +0.052 | 0.083 | 0.024 | 0.052 |
| oral | timing | geometric | 1 of 1 | -0.086 | +0.032 | +0.122 | 0.086 | 0.032 | 0.122 |
| oral | lag | additive | 1 of 1 | -0.058 | -0.602 | -1.125 | 0.058 | 0.602 | 1.125 |
| oral | lag | combined | 1 of 1 | -0.053 | -0.641 | -1.170 | 0.053 | 0.641 | 1.170 |
| oral | lag | geometric | 1 of 1 | -0.091 | -0.283 | -0.661 | 0.091 | 0.283 | 0.661 |
| steep | additive | additive | 1 of 1 | -0.023 | -0.036 | -0.018 | 0.023 | 0.036 | 0.018 |
| steep | additive | combined | 1 of 1 | -0.023 | -0.036 | -0.018 | 0.023 | 0.036 | 0.018 |
| steep | additive | geometric | 0 of 1 |  |  |  |  |  |  |
| steep | combined | additive | 0 of 1 |  |  |  |  |  |  |
| steep | combined | combined | 0 of 1 |  |  |  |  |  |  |
| steep | combined | geometric | 0 of 1 |  |  |  |  |  |  |
| steep | geometric | additive | 1 of 1 | +0.058 | -0.021 | -0.413 | 0.058 | 0.021 | 0.413 |
| steep | geometric | combined | 0 of 1 |  |  |  |  |  |  |
| steep | geometric | geometric | 1 of 1 | +0.043 | -0.028 | -0.136 | 0.043 | 0.028 | 0.136 |
| steep | timing | additive | 1 of 1 | +0.101 | -0.006 | +0.091 | 0.101 | 0.006 | 0.091 |
| steep | timing | combined | 1 of 1 | +0.101 | -0.005 | +0.017 | 0.101 | 0.005 | 0.017 |
| steep | timing | geometric | 1 of 1 | +0.097 | -0.012 | +0.141 | 0.097 | 0.012 | 0.141 |
| steep | lag | additive | 1 of 1 | -0.056 | -0.092 | -0.954 | 0.056 | 0.092 | 0.954 |
| steep | lag | combined | 1 of 1 | -0.056 | -0.092 | -0.954 | 0.056 | 0.092 | 0.954 |
| steep | lag | geometric | 1 of 1 | -0.070 | -0.079 | -0.767 | 0.070 | 0.079 | 0.767 |
| plateau | additive | additive | 1 of 1 | +0.067 | -0.012 | -0.094 | 0.067 | 0.012 | 0.094 |
| plateau | additive | combined | 1 of 1 | +0.067 | -0.012 | -0.094 | 0.067 | 0.012 | 0.094 |
| plateau | additive | geometric | 0 of 1 |  |  |  |  |  |  |
| plateau | combined | additive | 1 of 1 | -0.040 | +0.018 | -0.007 | 0.040 | 0.018 | 0.007 |
| plateau | combined | combined | 1 of 1 | -0.047 | +0.016 | +0.001 | 0.047 | 0.016 | 0.001 |
| plateau | combined | geometric | 1 of 1 | -0.043 | +0.013 | +0.016 | 0.043 | 0.013 | 0.016 |
| plateau | geometric | additive | 1 of 1 | +0.010 | +0.054 | -0.148 | 0.010 | 0.054 | 0.148 |
| plateau | geometric | combined | 1 of 1 | +0.010 | +0.054 | -0.148 | 0.010 | 0.054 | 0.148 |
| plateau | geometric | geometric | 1 of 1 | +0.044 | +0.045 | -0.133 | 0.044 | 0.045 | 0.133 |
| plateau | timing | additive | 1 of 1 | +0.058 | +0.034 | -0.128 | 0.058 | 0.034 | 0.128 |
| plateau | timing | combined | 1 of 1 | +0.058 | +0.034 | -0.128 | 0.058 | 0.034 | 0.128 |
| plateau | timing | geometric | 1 of 1 | +0.045 | +0.038 | -0.105 | 0.045 | 0.038 | 0.105 |
| plateau | lag | additive | 1 of 1 | +0.247 | -0.050 | -0.402 | 0.247 | 0.050 | 0.402 |
| plateau | lag | combined | 1 of 1 | +0.247 | -0.050 | -0.402 | 0.247 | 0.050 | 0.402 |
| plateau | lag | geometric | 1 of 1 | +0.194 | -0.017 | -0.159 | 0.194 | 0.017 | 0.159 |
<!-- population-sparse:end -->

<!-- curve:start -->
| curve | data from | fitted | converged of asked | CL bias | V bias | Ka bias | CL RMSE | V RMSE | Ka RMSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| oral | additive | additive | 1 of 1 | +0.009 | +0.002 | +0.013 | 0.009 | 0.002 | 0.013 |
| oral | additive | combined | 1 of 1 | +0.010 | -0.003 | +0.003 | 0.010 | 0.003 | 0.003 |
| oral | additive | geometric | 1 of 1 | +0.006 | +0.011 | +0.050 | 0.006 | 0.011 | 0.050 |
| oral | additive | minimum distance | 1 of 1 | +0.006 | +0.007 | +0.059 | 0.006 | 0.007 | 0.059 |
| oral | combined | additive | 1 of 1 | -0.029 | +0.080 | +0.178 | 0.029 | 0.080 | 0.178 |
| oral | combined | combined | 1 of 1 | -0.015 | +0.028 | +0.078 | 0.015 | 0.028 | 0.078 |
| oral | combined | geometric | 1 of 1 | -0.026 | +0.082 | +0.188 | 0.026 | 0.082 | 0.188 |
| oral | combined | minimum distance | 1 of 1 | -0.025 | +0.075 | +0.193 | 0.025 | 0.075 | 0.193 |
| oral | geometric | additive | 1 of 1 | -0.003 | -0.070 | -0.266 | 0.003 | 0.070 | 0.266 |
| oral | geometric | combined | 1 of 1 | -0.003 | -0.070 | -0.266 | 0.003 | 0.070 | 0.266 |
| oral | geometric | geometric | 1 of 1 | -0.025 | -0.018 | -0.072 | 0.025 | 0.018 | 0.072 |
| oral | geometric | minimum distance | 1 of 1 | -0.027 | -0.020 | -0.049 | 0.027 | 0.020 | 0.049 |
| oral | timing | additive | 1 of 1 | -0.015 | -0.002 | -0.012 | 0.015 | 0.002 | 0.012 |
| oral | timing | combined | 1 of 1 | -0.015 | -0.002 | -0.012 | 0.015 | 0.002 | 0.012 |
| oral | timing | geometric | 1 of 1 | -0.021 | +0.009 | +0.047 | 0.021 | 0.009 | 0.047 |
| oral | timing | minimum distance | 1 of 1 | -0.021 | +0.007 | +0.051 | 0.021 | 0.007 | 0.051 |
| oral | lag | additive | 1 of 1 | +0.071 | -0.574 | -1.147 | 0.071 | 0.574 | 1.147 |
| oral | lag | combined | 1 of 1 | +0.071 | -0.574 | -1.147 | 0.071 | 0.574 | 1.147 |
| oral | lag | geometric | 1 of 1 | +0.040 | -0.177 | -0.538 | 0.040 | 0.177 | 0.538 |
| oral | lag | minimum distance | 1 of 1 | +0.035 | -0.168 | -0.492 | 0.035 | 0.168 | 0.492 |
| steep | additive | additive | 1 of 1 | +0.050 | -0.007 | -0.009 | 0.050 | 0.007 | 0.009 |
| steep | additive | combined | 1 of 1 | +0.050 | -0.007 | -0.009 | 0.050 | 0.007 | 0.009 |
| steep | additive | geometric | 1 of 1 | +0.052 | -0.010 | -0.010 | 0.052 | 0.010 | 0.010 |
| steep | additive | minimum distance | 1 of 1 | +0.056 | -0.014 | -0.015 | 0.056 | 0.014 | 0.015 |
| steep | combined | additive | 1 of 1 | +0.020 | -0.037 | -0.091 | 0.020 | 0.037 | 0.091 |
| steep | combined | combined | 1 of 1 | +0.002 | -0.013 | +0.010 | 0.002 | 0.013 | 0.010 |
| steep | combined | geometric | 1 of 1 | +0.015 | -0.069 | +0.398 | 0.015 | 0.069 | 0.398 |
| steep | combined | minimum distance | 1 of 1 | +0.032 | -0.094 | +0.235 | 0.032 | 0.094 | 0.235 |
| steep | geometric | additive | 1 of 1 | +0.042 | -0.004 | -0.636 | 0.042 | 0.004 | 0.636 |
| steep | geometric | combined | 1 of 1 | +0.100 | +0.145 | -0.125 | 0.100 | 0.145 | 0.125 |
| steep | geometric | geometric | 1 of 1 | +0.012 | -0.008 | -0.147 | 0.012 | 0.008 | 0.147 |
| steep | geometric | minimum distance | 1 of 1 | +0.022 | -0.023 | -0.222 | 0.022 | 0.023 | 0.222 |
| steep | timing | additive | 1 of 1 | +0.003 | +0.005 | -0.110 | 0.003 | 0.005 | 0.110 |
| steep | timing | combined | 1 of 1 | +0.074 | +0.089 | +0.545 | 0.074 | 0.089 | 0.545 |
| steep | timing | geometric | 1 of 1 | -0.002 | +0.004 | +0.113 | 0.002 | 0.004 | 0.113 |
| steep | timing | minimum distance | 1 of 1 | +0.002 | +0.000 | +0.087 | 0.002 | 0.000 | 0.087 |
| steep | lag | additive | 1 of 1 | +0.080 | -0.280 | -1.432 | 0.080 | 0.280 | 1.432 |
| steep | lag | combined | 1 of 1 | +0.158 | -0.065 | -1.421 | 0.158 | 0.065 | 1.421 |
| steep | lag | geometric | 1 of 1 | -0.009 | -0.072 | -0.605 | 0.009 | 0.072 | 0.605 |
| steep | lag | minimum distance | 1 of 1 | -0.001 | -0.095 | -0.680 | 0.001 | 0.095 | 0.680 |
| plateau | additive | additive | 1 of 1 | -0.057 | +0.010 | -0.003 | 0.057 | 0.010 | 0.003 |
| plateau | additive | combined | 1 of 1 | -0.051 | +0.008 | -0.007 | 0.051 | 0.008 | 0.007 |
| plateau | additive | geometric | 1 of 1 | -0.069 | +0.015 | +0.022 | 0.069 | 0.015 | 0.022 |
| plateau | additive | minimum distance | 1 of 1 | -0.070 | +0.015 | +0.033 | 0.070 | 0.015 | 0.033 |
| plateau | combined | additive | 1 of 1 | -0.139 | +0.084 | +0.157 | 0.139 | 0.084 | 0.157 |
| plateau | combined | combined | 1 of 1 | -0.040 | +0.055 | +0.071 | 0.040 | 0.055 | 0.071 |
| plateau | combined | geometric | 1 of 1 | -0.146 | +0.086 | +0.143 | 0.146 | 0.086 | 0.143 |
| plateau | combined | minimum distance | 1 of 1 | -0.142 | +0.084 | +0.204 | 0.142 | 0.084 | 0.204 |
| plateau | geometric | additive | 1 of 1 | -0.023 | -0.010 | -0.066 | 0.023 | 0.010 | 0.066 |
| plateau | geometric | combined | 1 of 1 | -0.023 | -0.010 | -0.066 | 0.023 | 0.010 | 0.066 |
| plateau | geometric | geometric | 1 of 1 | -0.033 | -0.006 | -0.026 | 0.033 | 0.006 | 0.026 |
| plateau | geometric | minimum distance | 1 of 1 | -0.035 | -0.006 | -0.003 | 0.035 | 0.006 | 0.003 |
| plateau | timing | additive | 1 of 1 | -0.014 | +0.010 | +0.017 | 0.014 | 0.010 | 0.017 |
| plateau | timing | combined | 1 of 1 | -0.014 | +0.010 | +0.017 | 0.014 | 0.010 | 0.017 |
| plateau | timing | geometric | 1 of 1 | -0.024 | +0.013 | +0.058 | 0.024 | 0.013 | 0.058 |
| plateau | timing | minimum distance | 1 of 1 | -0.024 | +0.013 | +0.068 | 0.024 | 0.013 | 0.068 |
| plateau | lag | additive | 1 of 1 | +0.172 | -0.062 | -0.533 | 0.172 | 0.062 | 0.533 |
| plateau | lag | combined | 1 of 1 | +0.172 | -0.062 | -0.533 | 0.172 | 0.062 | 0.533 |
| plateau | lag | geometric | 1 of 1 | +0.079 | -0.018 | -0.326 | 0.079 | 0.018 | 0.326 |
| plateau | lag | minimum distance | 1 of 1 | +0.073 | -0.016 | -0.294 | 0.073 | 0.016 | 0.294 |
<!-- curve:end -->

<!-- curve-sparse:start -->
| curve | data from | fitted | converged of asked | CL bias | V bias | Ka bias | CL RMSE | V RMSE | Ka RMSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| oral | additive | additive | 1 of 1 | -0.076 | +0.020 | +0.065 | 0.076 | 0.020 | 0.065 |
| oral | additive | combined | 1 of 1 | -0.076 | +0.020 | +0.065 | 0.076 | 0.020 | 0.065 |
| oral | additive | geometric | 1 of 1 | -0.075 | +0.017 | +0.049 | 0.075 | 0.017 | 0.049 |
| oral | additive | minimum distance | 1 of 1 | -0.077 | +0.022 | +0.076 | 0.077 | 0.022 | 0.076 |
| oral | combined | additive | 1 of 1 | +0.008 | +0.120 | +0.147 | 0.008 | 0.120 | 0.147 |
| oral | combined | combined | 1 of 1 | +0.001 | +0.132 | +0.159 | 0.001 | 0.132 | 0.159 |
| oral | combined | geometric | 1 of 1 | +0.006 | +0.139 | +0.252 | 0.006 | 0.139 | 0.252 |
| oral | combined | minimum distance | 1 of 1 | +0.001 | +0.146 | +0.445 | 0.001 | 0.146 | 0.445 |
| oral | geometric | additive | 1 of 1 | +0.020 | -0.248 | -0.575 | 0.020 | 0.248 | 0.575 |
| oral | geometric | combined | 1 of 1 | +0.022 | -0.169 | -0.461 | 0.022 | 0.169 | 0.461 |
| oral | geometric | geometric | 1 of 1 | +0.014 | -0.187 | -0.470 | 0.014 | 0.187 | 0.470 |
| oral | geometric | minimum distance | 1 of 1 | +0.013 | -0.186 | -0.464 | 0.013 | 0.186 | 0.464 |
| oral | timing | additive | 1 of 1 | +0.011 | +0.012 | +0.013 | 0.011 | 0.012 | 0.013 |
| oral | timing | combined | 1 of 1 | +0.012 | +0.046 | +0.080 | 0.012 | 0.046 | 0.080 |
| oral | timing | geometric | 1 of 1 | +0.005 | +0.034 | +0.110 | 0.005 | 0.034 | 0.110 |
| oral | timing | minimum distance | 1 of 1 | +0.004 | +0.038 | +0.139 | 0.004 | 0.038 | 0.139 |
| oral | lag | additive | 1 of 1 | +0.012 | -0.599 | -1.181 | 0.012 | 0.599 | 1.181 |
| oral | lag | combined | 1 of 1 | +0.037 | -0.566 | -1.189 | 0.037 | 0.566 | 1.189 |
| oral | lag | geometric | 1 of 1 | +0.020 | -0.642 | -1.129 | 0.020 | 0.642 | 1.129 |
| oral | lag | minimum distance | 0 of 1 |  |  |  |  |  |  |
| steep | additive | additive | 1 of 1 | +0.035 | -0.023 | -0.075 | 0.035 | 0.023 | 0.075 |
| steep | additive | combined | 1 of 1 | +0.035 | -0.024 | -0.076 | 0.035 | 0.024 | 0.076 |
| steep | additive | geometric | 1 of 1 | +0.030 | -0.020 | +0.054 | 0.030 | 0.020 | 0.054 |
| steep | additive | minimum distance | 1 of 1 | +0.040 | -0.038 | -0.080 | 0.040 | 0.038 | 0.080 |
| steep | combined | additive | 1 of 1 | +0.070 | -0.053 | -0.213 | 0.070 | 0.053 | 0.213 |
| steep | combined | combined | 1 of 1 | +0.068 | -0.037 | -0.144 | 0.068 | 0.037 | 0.144 |
| steep | combined | geometric | 1 of 1 | +0.052 | -0.117 | +0.349 | 0.052 | 0.117 | 0.349 |
| steep | combined | minimum distance | 1 of 1 | +0.070 | -0.140 | +0.021 | 0.070 | 0.140 | 0.021 |
| steep | geometric | additive | 1 of 1 | +0.007 | +0.073 | -0.235 | 0.007 | 0.073 | 0.235 |
| steep | geometric | combined | 1 of 1 | +0.011 | +0.077 | -0.192 | 0.011 | 0.077 | 0.192 |
| steep | geometric | geometric | 1 of 1 | -0.015 | +0.048 | +0.368 | 0.015 | 0.048 | 0.368 |
| steep | geometric | minimum distance | 1 of 1 | +0.003 | +0.023 | +0.035 | 0.003 | 0.023 | 0.035 |
| steep | timing | additive | 1 of 1 | +0.002 | +0.002 | +0.021 | 0.002 | 0.002 | 0.021 |
| steep | timing | combined | 1 of 1 | +0.002 | +0.002 | +0.021 | 0.002 | 0.002 | 0.021 |
| steep | timing | geometric | 1 of 1 | -0.004 | +0.010 | +0.146 | 0.004 | 0.010 | 0.146 |
| steep | timing | minimum distance | 1 of 1 | +0.004 | -0.006 | +0.023 | 0.004 | 0.006 | 0.023 |
| steep | lag | additive | 1 of 1 | +0.039 | -0.038 | -0.892 | 0.039 | 0.038 | 0.892 |
| steep | lag | combined | 1 of 1 | +0.039 | -0.038 | -0.892 | 0.039 | 0.038 | 0.892 |
| steep | lag | geometric | 1 of 1 | +0.038 | -0.035 | -0.882 | 0.038 | 0.035 | 0.882 |
| steep | lag | minimum distance | 1 of 1 | +0.039 | -0.040 | -0.873 | 0.039 | 0.040 | 0.873 |
| plateau | additive | additive | 1 of 1 | -0.041 | +0.017 | -0.017 | 0.041 | 0.017 | 0.017 |
| plateau | additive | combined | 1 of 1 | -0.050 | +0.025 | +0.035 | 0.050 | 0.025 | 0.035 |
| plateau | additive | geometric | 1 of 1 | +0.012 | -0.008 | -0.140 | 0.012 | 0.008 | 0.140 |
| plateau | additive | minimum distance | 1 of 1 | +0.015 | -0.010 | -0.140 | 0.015 | 0.010 | 0.140 |
| plateau | combined | additive | 1 of 1 | +0.132 | +0.020 | +0.093 | 0.132 | 0.020 | 0.093 |
| plateau | combined | combined | 1 of 1 | +0.138 | +0.004 | +0.009 | 0.138 | 0.004 | 0.009 |
| plateau | combined | geometric | 1 of 1 | +0.089 | +0.044 | +0.248 | 0.089 | 0.044 | 0.248 |
| plateau | combined | minimum distance | 1 of 1 | +0.112 | +0.030 | +0.218 | 0.112 | 0.030 | 0.218 |
| plateau | geometric | additive | 1 of 1 | +0.095 | -0.004 | -0.126 | 0.095 | 0.004 | 0.126 |
| plateau | geometric | combined | 1 of 1 | +0.095 | -0.004 | -0.126 | 0.095 | 0.004 | 0.126 |
| plateau | geometric | geometric | 1 of 1 | +0.009 | +0.038 | +0.157 | 0.009 | 0.038 | 0.157 |
| plateau | geometric | minimum distance | 1 of 1 | +0.015 | +0.035 | +0.153 | 0.015 | 0.035 | 0.153 |
| plateau | timing | additive | 1 of 1 | +0.007 | -0.016 | -0.110 | 0.007 | 0.016 | 0.110 |
| plateau | timing | combined | 1 of 1 | +0.007 | -0.016 | -0.110 | 0.007 | 0.016 | 0.110 |
| plateau | timing | geometric | 1 of 1 | -0.018 | -0.005 | -0.038 | 0.018 | 0.005 | 0.038 |
| plateau | timing | minimum distance | 1 of 1 | -0.015 | -0.006 | -0.039 | 0.015 | 0.006 | 0.039 |
| plateau | lag | additive | 1 of 1 | +0.099 | -0.036 | -0.437 | 0.099 | 0.036 | 0.437 |
| plateau | lag | combined | 1 of 1 | +0.099 | -0.036 | -0.437 | 0.099 | 0.036 | 0.437 |
| plateau | lag | geometric | 1 of 1 | +0.004 | +0.012 | -0.148 | 0.004 | 0.012 | 0.148 |
| plateau | lag | minimum distance | 1 of 1 | +0.009 | +0.010 | -0.146 | 0.009 | 0.010 | 0.146 |
<!-- curve-sparse:end -->

<!-- variances:start -->
| curve | design | with CL | with V | with Ka | with the variance of CL | with the variance of V | with the variance of Ka |
|---|---|---:|---:|---:|---:|---:|---:|
| oral | rich | +0.01 | +0.01 | -0.02 | -0.02 | -0.06 | -0.02 |
| oral | sparse | -0.02 | +0.14 | +0.12 | -0.10 | -0.21 | -0.28 |
| plateau | rich | -0.01 | +0.01 | -0.01 | -0.11 | +0.02 | -0.14 |
| plateau | sparse | -0.11 | +0.05 | +0.00 | -0.22 | +0.07 | -0.22 |
<!-- variances:end -->

<!-- scores:start -->
| tier | design | curve | data from | over additive | over combined |
|---|---|---|---|---:|---:|
| curve | rich | oral | additive | -0.286 | -0.276 |
| curve | sparse | oral | additive | -0.146 | -0.146 |
| curve | rich | oral | combined | -0.042 | -0.318 |
| curve | sparse | oral | combined | -0.205 | -0.476 |
| curve | rich | oral | geometric | +0.367 | +0.367 |
| curve | sparse | oral | geometric | +0.162 | +0.052 |
| curve | rich | oral | timing | +0.633 | +0.633 |
| curve | sparse | oral | timing | +0.273 | +0.164 |
| curve | rich | oral | lag | +0.210 | +0.210 |
| curve | sparse | oral | lag | +0.182 | +0.184 |
| curve | rich | steep | additive | -0.406 | -0.406 |
| curve | sparse | steep | additive | -0.101 | -0.109 |
| curve | rich | steep | combined | -0.162 | -0.421 |
| curve | sparse | steep | combined | +0.133 | -0.166 |
| curve | rich | steep | geometric | +0.688 | +0.627 |
| curve | sparse | steep | geometric | +1.419 | +0.837 |
| curve | rich | steep | timing | +1.158 | +0.978 |
| curve | sparse | steep | timing | +0.047 | +0.029 |
| curve | rich | steep | lag | +0.738 | +0.839 |
| curve | sparse | steep | lag | -0.188 | -0.188 |
| curve | rich | plateau | additive | -0.232 | -0.222 |
| curve | sparse | plateau | additive | -0.316 | -0.404 |
| curve | rich | plateau | combined | -0.458 | -0.735 |
| curve | sparse | plateau | combined | -0.284 | -0.420 |
| curve | rich | plateau | geometric | +0.290 | +0.290 |
| curve | sparse | plateau | geometric | +0.566 | +0.566 |
| curve | rich | plateau | timing | +0.365 | +0.365 |
| curve | sparse | plateau | timing | +0.532 | +0.532 |
| curve | rich | plateau | lag | +0.143 | +0.143 |
| curve | sparse | plateau | lag | +0.246 | +0.246 |
| population | rich | oral | additive | -0.201 | -0.201 |
| population | sparse | oral | additive | -0.062 | -0.062 |
| population | rich | oral | combined | -0.157 | -0.441 |
| population | sparse | oral | combined | +0.155 | +0.061 |
| population | rich | oral | geometric | +0.326 | +0.326 |
| population | sparse | oral | geometric | +0.129 | +0.133 |
| population | rich | oral | timing | +0.397 | +0.397 |
| population | sparse | oral | timing | +0.029 | +0.031 |
| population | rich | oral | lag | +0.180 | +0.179 |
| population | sparse | oral | lag | +0.075 | +0.068 |
| population | rich | steep | additive | -0.280 | -0.277 |
| population | sparse | steep | additive |  |  |
| population | rich | steep | combined |  |  |
| population | sparse | steep | combined |  |  |
| population | rich | steep | geometric |  |  |
| population | sparse | steep | geometric | +0.310 |  |
| population | rich | steep | timing | +0.747 | +0.747 |
| population | sparse | steep | timing | -0.004 | -0.022 |
| population | rich | steep | lag | +0.584 | +0.586 |
| population | sparse | steep | lag | +0.016 | +0.016 |
| population | rich | plateau | additive | -0.163 | -0.162 |
| population | sparse | plateau | additive |  |  |
| population | rich | plateau | combined | -0.331 | -0.490 |
| population | sparse | plateau | combined | -0.140 | -0.144 |
| population | rich | plateau | geometric | +0.145 | +0.145 |
| population | sparse | plateau | geometric | +0.102 | +0.102 |
| population | rich | plateau | timing | +0.351 | +0.351 |
| population | sparse | plateau | timing | +0.116 | +0.116 |
| population | rich | plateau | lag | +0.150 | +0.150 |
| population | sparse | plateau | lag | +0.050 | +0.050 |
<!-- scores:end -->

<!-- failures:start -->
Of 225 fits, 2 gave no result and 11 did not converge.

- 2 of geometric: no result within 300 s
<!-- failures:end -->

<!-- evidence-tier: smoke -->
