# Where the Laplace information can stand for the exact one (issue #53)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just laplace-information-study`; a smoke run never writes it.

<!-- outcome:start -->
| cell | regime | observed information at the fit | expected information at the truth | observed, deciding factor | expected, factor |
|---|---|---|---|---:|---:|
| linear | control: linear Gaussian | **supported** | **supported** | 1.000 | 1.000 |
| rich | 8 records, 2 effects | **supported** | **supported** | 1.013 | 1.007 |
| sparse1 | 1 record, 1 effect with a large variance | **unsupported** | **degraded** | 8.616 | 1.150 |
| blq60 | 6 records, about 60% below the limit | **unsupported** | **degraded** | 2.056 | 1.147 |
| two_endpoints | parent and metabolite, 3 times, 2 effects | **supported** | **supported** | 1.062 | 1.044 |
| iov2 | 2 occasions of 3 records, 3 effects | **supported** | **supported** | 1.024 | 1.022 |
<!-- outcome:end -->

<!-- figure:start -->
![information](assets/information-smoke.png)
<!-- figure:end -->

<!-- observed:start -->
| cell | records below the limit | converged fits | outcomes at the fit | largest factor, median (range) | smallest relative eigenvalue | largest relative eigenvalue | weakest direction turned by (degrees) | exact maximum, one step away (SEs) | class at the truth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 0% | 2/2 | 2 compared | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 0.0 (0.0 to 0.0) | 0.00 (0.00 to 0.00) | supported |
| rich | 0% | 2/2 | 2 compared | 1.011 (1.008 to 1.013) | 0.990 (0.987 to 0.992) | 1.005 (1.004 to 1.006) | 0.8 (0.5 to 1.0) | 0.05 (0.05 to 0.05) | supported |
| sparse1 | 0% | 2/2 | 2 compared | 6.800 (4.985 to 8.616) | 0.970 (0.956 to 0.984) | 6.800 (4.985 to 8.616) | 39.5 (35.1 to 44.0) | 0.40 (0.39 to 0.41) | inconclusive |
| blq60 | 62% | 2/2 | 2 compared | 1.861 (1.666 to 2.056) | 0.722 (0.486 to 0.958) | 1.370 (1.073 to 1.666) | 5.6 (0.0 to 11.3) | 0.20 (0.04 to 0.36) | unsupported |
| two_endpoints | 0% | 2/2 | 2 compared | 1.056 (1.050 to 1.062) | 0.961 (0.942 to 0.981) | 1.039 (1.028 to 1.050) | 1.2 (0.5 to 1.8) | 0.25 (0.23 to 0.27) | supported |
| iov2 | 0% | 2/2 | 2 compared | 1.021 (1.018 to 1.024) | 0.987 (0.984 to 0.990) | 1.021 (1.018 to 1.024) | 0.2 (0.2 to 0.2) | 0.21 (0.21 to 0.22) | supported |
<!-- observed:end -->

<!-- consequences:start -->
![consequences](assets/consequences-smoke.png)

| cell | coordinate | Laplace SE over exact SE, median (range) | implied bias in SEs (95% half width) | fitter's metric at the truth, its SE over the exact one (95% half width) |
|---|---|---:|---:|---:|
| linear | `R` | 1.000 (1.000 to 1.000) | -0.000 (0.000) | 0.85 (0.11) |
| linear | `log_SIGMA` | 1.000 (1.000 to 1.000) | -0.000 (0.000) | 1.00 (0.25) |
| linear | `omega_log_cholesky_0_0` | 1.000 (1.000 to 1.000) | +0.000 (0.000) | 0.82 (0.12) |
| rich | `log_CL` | 1.000 (1.000 to 1.000) | +0.018 (0.021) | 0.95 (0.23) |
| rich | `log_V` | 1.000 (1.000 to 1.000) | -0.015 (0.010) | 0.85 (0.10) |
| rich | `log_SIGMA` | 1.000 (0.999 to 1.000) | -0.048 (0.009) | 1.13 (0.17) |
| rich | `omega_log_cholesky_0_0` | 1.002 (1.002 to 1.002) | -0.032 (0.028) | 0.97 (0.30) |
| rich | `omega_log_cholesky_1_0` | 1.002 (1.001 to 1.002) | +0.012 (0.018) | 0.84 (0.12) |
| rich | `omega_log_cholesky_1_1` | 1.001 (1.001 to 1.002) | -0.015 (0.016) | 0.75 (0.08) |
| sparse1 | `log_CL` | 0.985 (0.978 to 0.992) | +0.267 (0.049) | 0.89 (0.19) |
| sparse1 | `log_V` | 0.930 (0.930 to 0.931) | -0.536 (0.127) | 0.69 (0.07) |
| sparse1 | `log_SIGMA` | 0.557 (0.530 to 0.584) | -0.918 (0.186) | 0.57 (0.07) |
| sparse1 | `omega_log_cholesky_0_0` | 0.889 (0.882 to 0.895) | +0.152 (0.113) | 0.66 (0.16) |
| blq60 | `log_CL` | 0.931 (0.862 to 1.000) | +0.096 (0.036) | 0.51 (0.09) |
| blq60 | `log_V` | 0.988 (0.985 to 0.990) | -0.121 (0.142) | 0.84 (0.08) |
| blq60 | `log_SIGMA` | 1.001 (0.986 to 1.015) | -0.060 (0.080) | 0.47 (0.19) |
| blq60 | `omega_log_cholesky_0_0` | 0.996 (0.973 to 1.019) | +0.276 (0.160) | 0.32 (0.06) |
| blq60 | `omega_log_cholesky_1_0` | 0.903 (0.824 to 0.983) | -0.259 (0.165) | 0.42 (0.11) |
| blq60 | `omega_log_cholesky_1_1` | 1.147 (0.860 to 1.434) | +0.146 (0.165) | 0.54 (0.13) |
| two_endpoints | `log_K` | 1.000 (1.000 to 1.000) | +0.003 (0.037) | 0.98 (0.10) |
| two_endpoints | `log_KM` | 0.998 (0.998 to 0.999) | -0.078 (0.164) | 0.95 (0.15) |
| two_endpoints | `log_SIGMA_P` | 0.998 (0.997 to 0.998) | -0.149 (0.079) | 0.99 (0.25) |
| two_endpoints | `log_SIGMA_M` | 1.012 (1.006 to 1.018) | +0.074 (0.099) | 1.11 (0.20) |
| two_endpoints | `omega_log_cholesky_0_0` | 1.001 (1.001 to 1.001) | -0.045 (0.052) | 0.84 (0.04) |
| two_endpoints | `omega_log_cholesky_1_0` | 1.001 (1.000 to 1.001) | -0.020 (0.081) | 0.85 (0.11) |
| two_endpoints | `omega_log_cholesky_1_1` | 0.992 (0.978 to 1.005) | -0.375 (0.137) | 0.85 (0.26) |
| iov2 | `log_CL` | 1.000 (1.000 to 1.000) | +0.000 (0.049) | 0.79 (0.09) |
| iov2 | `log_V` | 0.999 (0.999 to 0.999) | -0.081 (0.043) | 0.97 (0.14) |
| iov2 | `log_SIGMA` | 0.995 (0.995 to 0.996) | -0.214 (0.035) | 0.97 (0.09) |
| iov2 | `omega_log_cholesky_0_0` | 0.995 (0.992 to 0.999) | -0.092 (0.026) | 0.60 (0.09) |
| iov2 | `pi_log_cholesky_0_0` | 0.996 (0.994 to 0.999) | -0.022 (0.064) | 1.26 (0.51) |
<!-- consequences:end -->

<!-- expected:start -->
| cell | smallest relative eigenvalue (SE) | largest relative eigenvalue (SE) | fitter's metric, smallest (SE) | fitter's metric, largest (SE) | natural-gradient angle (degrees) | decrease kept |
|---|---:|---:|---:|---:|---:|---:|
| linear | 1.000 (0.000) | 1.000 (0.000) | 0.969 (0.069) | 1.849 (0.409) | 0.0 (0.0 to 0.0) | 1.000 (1.000 to 1.000) |
| rich | 0.993 (0.001) | 1.006 (0.001) | 0.524 (0.142) | 2.171 (0.543) | 1.0 (0.8 to 1.2) | 1.000 (1.000 to 1.000) |
| sparse1 | 0.890 (0.021) | 1.150 (0.028) | 0.775 (0.135) | 4.158 (0.368) | 16.7 (13.1 to 20.2) | 0.956 (0.938 to 0.974) |
| blq60 | 0.872 (0.016) | 1.083 (0.055) | 1.029 (0.164) | 12.842 (2.471) | 6.4 (5.8 to 7.0) | 0.994 (0.993 to 0.995) |
| two_endpoints | 0.986 (0.004) | 1.044 (0.009) | 0.651 (0.106) | 2.267 (0.317) | 6.0 (4.5 to 7.4) | 0.994 (0.992 to 0.997) |
| iov2 | 0.978 (0.002) | 1.021 (0.006) | 0.446 (0.222) | 3.080 (0.517) | 4.1 (3.4 to 4.7) | 0.997 (0.997 to 0.998) |
<!-- expected:end -->

<!-- endpoints:start -->
| part | share of the whole, exact | share of the whole, Laplace |
|---|---:|---:|
| parent records alone | 0.430 (0.429 to 0.431) | 0.432 (0.431 to 0.432) |
| metabolite records alone | 0.660 (0.643 to 0.676) | 0.659 (0.636 to 0.683) |
| whole less both (never divided) | -0.089 (-0.107 to -0.072) | -0.090 (-0.110 to -0.071) |
<!-- endpoints:end -->

<!-- prediction:start -->
![prediction](assets/prediction-smoke.png)

| cell | fits | median predicted gain | median factor | correlation within the cell | fits with a subject under the curvature flag (0.3) |
|---|---:|---:|---:|---:|---:|
| rich | 2 | 0.0219 | 1.013 |  | 0/2 |
| sparse1 | 2 | 0.0771 | 8.616 |  | 0/2 |
| blq60 | 2 | 0.0150 | 2.056 |  | 0/2 |
| two_endpoints | 2 | 0.0498 | 1.062 |  | 0/2 |
<!-- prediction:end -->

<!-- controls:start -->
| cell | conditional-only Hessian told apart | farther than Laplace's | its factor where positive definite | not positive definite | two oracles, largest z | command's section, largest difference | exact score's mean, largest t | oracle's own resolution, largest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 2/2 | 2/2 | 1.103 (1.087 to 1.119) | 0 |  | 1.1e-15 | 3.3 | 7.8e-16 |
| rich | 2/2 | 2/2 | 1.232 (1.220 to 1.245) | 0 | 1.4 | 3.7e-05 | 3.0 | 1.3e-04 |
| sparse1 | 2/2 | 2/2 |  | 2 |  |  | 5.2 | 5.7e-03 |
| blq60 | 2/2 | 2/2 |  | 2 | 2.3 | 2.7e-05 | 1.0 | 7.6e-05 |
| two_endpoints | 2/2 | 2/2 | 1.807 (1.632 to 1.983) | 0 | 1.8 | 3.3e-04 | 2.1 | 8.0e-04 |
| iov2 | 2/2 | 2/2 |  | 2 | 1.5 |  | 4.2 | 3.3e-03 |
<!-- controls:end -->

<!-- evidence-tier: smoke -->
