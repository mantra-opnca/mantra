# Where the Laplace information can stand for the exact one (issue #53)

`LaplaceContinuous` integrates the random effects out with one Gaussian term per subject. Its
Hessian is what MANTRA reports standard errors from, and an expected information built on it is
what it steps in and designs with. This study asks how far those matrices are from the ones of the
exact marginal likelihood, and where they stop being a usable stand-in: under sparse sampling,
records below a limit, two endpoints that share effects, and occasion effects.

<!-- stamp:start -->
Computed at `779ec83cac`. Each cell: 100 data sets of 100 subjects, and 8000 simulated subjects for the expected information.
<!-- stamp:end -->

## Outcome

<!-- outcome:start -->
| cell | regime | observed information at the fit | expected information at the truth | observed, deciding factor | expected, factor |
|---|---|---|---|---:|---:|
| linear | control: linear Gaussian | **supported** | **supported** | 1.000 | 1.000 |
| rich | 8 records, 2 effects | **supported** | **supported** | 1.013 | 1.008 |
| sparse2 | 2 records, 1 effect | **degraded** | **supported** | 1.239 | 1.045 |
| sparse1 | 1 record, 1 effect with a large variance | **inconclusive** | **degraded** |  | 1.153 |
| saturated | 2 records, 2 effects (as many effects as records) | **unsupported** | **degraded** | no Laplace information | 1.117 |
| blq10 | 6 records, about 10% below the limit | **degraded** | **supported** | 1.102 | 1.012 |
| blq30 | 6 records, about 30% below the limit | **unsupported** | **supported** | 2.395 | 1.038 |
| blq60 | 6 records, about 60% below the limit | **unsupported** | **supported** | 2.419 | 1.089 |
| two_endpoints | parent and metabolite, 3 times, 2 effects | **supported** | **supported** | 1.094 | 1.032 |
| iov2 | 2 occasions of 3 records, 3 effects | **supported** | **supported** | 1.018 | 1.015 |
| iov3 | 3 occasions of 3 records, 4 effects | **supported** | **supported** | 1.016 | 1.017 |
<!-- outcome:end -->

The Laplace **expected** information at the truth is within 10% of the exact one in every cell
except the two where the effects outnumber what each subject's records can pin down: one record
with a large variance (`sparse1`, 1.15) and as many effects as records (`saturated`, 1.12). Even
there, the natural-gradient step it gives keeps more than 90% of the exact step's predicted
decrease.

The **observed** information at a fit is a matter of the data set, and its tail is what decides.
It stays supported with eight records a subject, with two endpoints, and with two or three
occasions. It degrades with two records a subject and with 10% of records below the limit, and it
fails with 30% or 60% below the limit: the median data set's factor there is 1.17 and 1.82, but
one data set in ten is off by about 2.4 or more in some direction. With as many effects as records the
Laplace Hessian has a different inertia from the exact one in 9 fits of 100. With one record a
subject the cell is inconclusive (10 fits did not converge and 11 references did not resolve),
and the 79 it could compare have a median factor of 3.4.

**The fitter's expected-information metric is the farthest of the three.** At 60% below the limit
it claims 11 times the exact information in one direction, and its standard errors are 0.40 to
0.56 of the exact ones for five of the six coordinates. That metric weights a censored record as if
its value had been reported. The structured fitters report uncertainty from it by default, and the
single-level fitters do when `ExpectedBlockProductInformation` is requested. Since this study, such
a report names its censored records (`censored_records_counted_as_reported`) and is not qualified.
A request that declares the limits (issue #51, `docs/observation-limits.md`) reads a censoring-aware one.

<!-- figure:start -->
![information](assets/information.png)
<!-- figure:end -->

## What is compared

Every matrix below is an information of a **named law** at a **named point** in one chart: logged
structural and residual parameters (the control's slope is on its own scale) and the log-Cholesky
factor of each covariance, with the random effects integrated out.

- **The exact marginal** comes from `mantra-reference`'s `marginal_information.rs`, which shares no
  algorithm with production: each subject's integrand is written a second time, in closed form and
  in second-order jets, and integrated by a dense Gauss-Hermite rule at its own mode, with the
  error read by doubling the nodes. With four effects (three occasions) it is integrated by
  importance sampling instead, under two keys, whose mean is the reference and whose disagreement
  is its resolution.
- **Observed information**: the second derivative of `-ln L` at the realized records, at the point
  a `LaplaceContinuous` fit of those records reports.
- **Expected information**: the mean outer product of the subjects' scores at the truth, over
  subjects simulated once and scored by both sides, so the comparison is paired.
- **The factor** of two informations is the largest ratio between them in any direction of the
  parameter space: the largest of the relative eigenvalues and of their reciprocals. It does not
  depend on the chart's units, and it bounds the ratio of two variances of any scalar function of
  the parameters.

[`PROTOCOL.md`](PROTOCOL.md) states the classes and how a cell gets one; `protocol.json` holds the
cells, seeds and limits, and was frozen from a pilot on other seeds before the full run.

## Observed information at the fits

<!-- observed:start -->
| cell | records below the limit | converged fits | outcomes at the fit | largest factor, median (range) | smallest relative eigenvalue | largest relative eigenvalue | weakest direction turned by (degrees) | exact maximum, one step away (SEs) | class at the truth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 0% | 100/100 | 100 compared | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 0.0 (0.0 to 0.0) | 0.00 (0.00 to 0.00) | supported |
| rich | 0% | 100/100 | 100 compared | 1.011 (1.009 to 1.014) | 0.989 (0.986 to 0.991) | 1.005 (1.004 to 1.008) | 0.5 (0.2 to 1.6) | 0.08 (0.06 to 0.09) | supported |
| sparse2 | 0% | 100/100 | 100 compared | 1.101 (1.029 to 12.941) | 0.911 (0.604 to 0.993) | 1.037 (1.029 to 12.941) | 5.8 (1.9 to 61.5) | 0.38 (0.23 to 1.02) | degraded |
| sparse1 | 0% | 90/100 | 79 compared, 10 fit not converged, 11 reference unresolved | 3.375 (1.094 to 99.227) | 0.961 (0.059 to 0.993) | 3.250 (1.048 to 99.227) | 21.2 (0.5 to 75.9) | 0.79 (0.21 to 3.08) | unsupported |
| saturated | 0% | 95/100 | 82 compared, 9 different inertia, 5 fit not converged, 1 reference singular, 3 reference unresolved | 1.486 (1.141 to 44.796) | 0.758 (0.164 to 0.987) | 1.203 (1.052 to 44.796) | 4.0 (0.0 to 38.5) | 0.60 (0.22 to 1.83) | inconclusive |
| blq10 | 9% | 100/100 | 100 compared | 1.039 (1.015 to 1.841) | 0.970 (0.736 to 0.992) | 1.014 (1.006 to 1.841) | 0.8 (0.2 to 27.3) | 0.12 (0.08 to 0.18) | supported |
| blq30 | 30% | 100/100 | 100 compared | 1.171 (1.031 to 8.520) | 0.925 (0.403 to 0.987) | 1.089 (1.003 to 8.520) | 10.1 (0.3 to 86.5) | 0.22 (0.04 to 0.61) | unsupported |
| blq60 | 62% | 100/100 | 98 compared, 2 different inertia | 1.816 (1.090 to 4.331) | 0.943 (0.358 to 0.986) | 1.809 (1.090 to 4.331) | 7.9 (0.0 to 89.1) | 0.36 (0.10 to 1.05) | unsupported |
| two_endpoints | 0% | 100/100 | 100 compared | 1.063 (1.033 to 1.592) | 0.949 (0.854 to 0.990) | 1.037 (1.025 to 1.592) | 1.5 (0.1 to 3.0) | 0.50 (0.37 to 0.70) | degraded |
| iov2 | 0% | 100/100 | 100 compared | 1.017 (1.015 to 1.019) | 0.987 (0.981 to 0.991) | 1.017 (1.015 to 1.018) | 0.1 (0.1 to 0.4) | 0.29 (0.24 to 0.33) | supported |
| iov3 | 0% | 100/100 | 100 compared | 1.016 (1.014 to 1.021) | 0.987 (0.981 to 0.991) | 1.016 (1.014 to 1.021) | 0.2 (0.1 to 0.3) | 0.33 (0.26 to 0.38) | supported |
<!-- observed:end -->

The relative eigenvalues bracket one in almost every fit. Where the factor is large it is large in
the direction the exact information has least of: at 30% and 60% below the limit that direction
turns by up to 86 to 89 degrees between the two matrices. "Exact maximum, one step away" is the
exact Newton step from the Laplace estimate, in exact standard errors. It is under a tenth of one with
rich sampling and about a third with occasion effects, and it reaches 0.8 with one record a
subject. So the Laplace estimate itself moves before its information does.

The class at the truth is the same comparison at the simulating parameters rather than at the
fit. It agrees with the class at the fit except in the two cells whose reference or fits failed
most often, in `blq10` (degraded at the fit, supported at the truth) and in `two_endpoints`
(the other way round).

## What the difference costs

<!-- consequences:start -->
![consequences](assets/consequences.png)

| cell | coordinate | Laplace SE over exact SE, median (range) | implied bias in SEs (95% half width) | fitter's metric at the truth, its SE over the exact one (95% half width) |
|---|---|---:|---:|---:|
| linear | `R` | 1.000 (1.000 to 1.000) | -0.000 (0.000) | 0.99 (0.02) |
| linear | `log_SIGMA` | 1.000 (1.000 to 1.000) | -0.000 (0.000) | 1.03 (0.03) |
| linear | `omega_log_cholesky_0_0` | 1.000 (1.000 to 1.000) | +0.000 (0.000) | 0.99 (0.04) |
| rich | `log_CL` | 1.000 (1.000 to 1.000) | +0.025 (0.004) | 0.99 (0.02) |
| rich | `log_V` | 1.000 (1.000 to 1.000) | -0.013 (0.003) | 1.00 (0.02) |
| rich | `log_SIGMA` | 0.999 (0.999 to 1.000) | -0.081 (0.003) | 1.07 (0.02) |
| rich | `omega_log_cholesky_0_0` | 1.002 (1.001 to 1.003) | -0.062 (0.004) | 0.97 (0.04) |
| rich | `omega_log_cholesky_1_0` | 1.002 (1.000 to 1.003) | +0.037 (0.005) | 1.00 (0.03) |
| rich | `omega_log_cholesky_1_1` | 1.001 (0.999 to 1.002) | -0.022 (0.003) | 1.00 (0.04) |
| sparse2 | `log_CL` | 0.999 (0.998 to 1.017) | +0.117 (0.020) | 0.97 (0.01) |
| sparse2 | `log_V` | 1.003 (0.967 to 1.044) | -0.064 (0.011) | 0.94 (0.01) |
| sparse2 | `log_SIGMA` | 1.027 (0.739 to 1.212) | -0.099 (0.013) | 1.04 (0.03) |
| sparse2 | `omega_log_cholesky_0_0` | 1.011 (0.534 to 1.145) | -0.412 (0.019) | 0.94 (0.04) |
| sparse1 | `log_CL` | 0.989 (0.774 to 1.444) | +0.325 (0.019) | 0.95 (0.02) |
| sparse1 | `log_V` | 0.978 (0.429 to 2.232) | -0.474 (0.091) | 0.94 (0.03) |
| sparse1 | `log_SIGMA` | 0.671 (0.256 to 3.992) | -1.064 (0.095) | 1.01 (0.07) |
| sparse1 | `omega_log_cholesky_0_0` | 0.896 (0.370 to 2.298) | +0.015 (0.040) | 0.87 (0.03) |
| saturated | `log_CL` | 1.004 (0.981 to 1.153) | +0.095 (0.025) | 0.96 (0.02) |
| saturated | `log_V` | 0.998 (0.966 to 1.120) | -0.026 (0.013) | 0.96 (0.02) |
| saturated | `log_SIGMA` | 1.048 (0.397 to 2.405) | -0.035 (0.040) | 0.81 (0.07) |
| saturated | `omega_log_cholesky_0_0` | 1.024 (0.586 to 2.038) | -0.425 (0.032) | 0.84 (0.03) |
| saturated | `omega_log_cholesky_1_0` | 0.999 (0.871 to 1.358) | +0.196 (0.023) | 0.89 (0.03) |
| saturated | `omega_log_cholesky_1_1` | 1.006 (0.343 to 2.210) | +0.058 (0.038) | 0.67 (0.04) |
| blq10 | `log_CL` | 0.999 (0.998 to 1.000) | +0.033 (0.008) | 1.00 (0.02) |
| blq10 | `log_V` | 1.000 (0.994 to 1.005) | -0.013 (0.006) | 0.99 (0.02) |
| blq10 | `log_SIGMA` | 1.003 (0.956 to 1.027) | -0.048 (0.009) | 0.97 (0.02) |
| blq10 | `omega_log_cholesky_0_0` | 1.005 (0.968 to 1.050) | -0.135 (0.007) | 1.00 (0.03) |
| blq10 | `omega_log_cholesky_1_0` | 1.005 (0.936 to 1.052) | +0.060 (0.010) | 0.97 (0.03) |
| blq10 | `omega_log_cholesky_1_1` | 1.001 (0.944 to 1.030) | -0.034 (0.008) | 0.94 (0.04) |
| blq30 | `log_CL` | 0.999 (0.961 to 1.035) | -0.036 (0.018) | 0.92 (0.01) |
| blq30 | `log_V` | 0.998 (0.987 to 1.019) | +0.026 (0.014) | 0.94 (0.02) |
| blq30 | `log_SIGMA` | 1.002 (0.878 to 1.144) | +0.092 (0.023) | 0.85 (0.02) |
| blq30 | `omega_log_cholesky_0_0` | 0.991 (0.548 to 1.412) | -0.188 (0.036) | 0.86 (0.03) |
| blq30 | `omega_log_cholesky_1_0` | 1.009 (0.836 to 1.101) | -0.007 (0.028) | 0.89 (0.02) |
| blq30 | `omega_log_cholesky_1_1` | 0.993 (0.870 to 1.047) | -0.019 (0.019) | 0.85 (0.03) |
| blq60 | `log_CL` | 0.903 (0.729 to 1.377) | -0.016 (0.019) | 0.48 (0.01) |
| blq60 | `log_V` | 0.978 (0.933 to 1.106) | -0.080 (0.022) | 0.87 (0.02) |
| blq60 | `log_SIGMA` | 0.945 (0.845 to 1.057) | -0.104 (0.024) | 0.52 (0.01) |
| blq60 | `omega_log_cholesky_0_0` | 0.835 (0.683 to 1.499) | +0.359 (0.039) | 0.40 (0.02) |
| blq60 | `omega_log_cholesky_1_0` | 0.883 (0.639 to 1.124) | -0.382 (0.035) | 0.44 (0.02) |
| blq60 | `omega_log_cholesky_1_1` | 0.922 (0.602 to 1.074) | +0.176 (0.033) | 0.56 (0.03) |
| two_endpoints | `log_K` | 1.000 (1.000 to 1.000) | +0.011 (0.012) | 0.99 (0.02) |
| two_endpoints | `log_KM` | 0.999 (0.998 to 1.004) | +0.090 (0.024) | 0.96 (0.01) |
| two_endpoints | `log_SIGMA_P` | 0.997 (0.994 to 0.999) | -0.208 (0.011) | 1.08 (0.03) |
| two_endpoints | `log_SIGMA_M` | 1.017 (0.942 to 1.043) | +0.082 (0.015) | 1.07 (0.03) |
| two_endpoints | `omega_log_cholesky_0_0` | 1.001 (1.000 to 1.002) | -0.014 (0.013) | 0.98 (0.04) |
| two_endpoints | `omega_log_cholesky_1_0` | 1.002 (1.000 to 1.018) | -0.026 (0.019) | 0.96 (0.03) |
| two_endpoints | `omega_log_cholesky_1_1` | 0.996 (0.802 to 1.041) | -0.527 (0.025) | 0.92 (0.04) |
| iov2 | `log_CL` | 1.000 (1.000 to 1.000) | +0.019 (0.009) | 1.00 (0.02) |
| iov2 | `log_V` | 0.999 (0.999 to 1.000) | -0.115 (0.008) | 0.96 (0.02) |
| iov2 | `log_SIGMA` | 0.996 (0.995 to 0.999) | -0.300 (0.008) | 1.07 (0.02) |
| iov2 | `omega_log_cholesky_0_0` | 1.001 (0.997 to 1.002) | -0.033 (0.009) | 0.98 (0.04) |
| iov2 | `pi_log_cholesky_0_0` | 1.001 (0.998 to 1.004) | -0.137 (0.008) | 1.00 (0.04) |
| iov3 | `log_CL` | 1.000 (1.000 to 1.000) | +0.030 (0.009) | 0.99 (0.01) |
| iov3 | `log_V` | 1.001 (0.992 to 1.005) | -0.119 (0.016) | 0.96 (0.01) |
| iov3 | `log_SIGMA` | 0.997 (0.995 to 0.999) | -0.348 (0.009) | 1.07 (0.02) |
| iov3 | `omega_log_cholesky_0_0` | 1.002 (1.000 to 1.003) | -0.036 (0.010) | 0.97 (0.04) |
| iov3 | `pi_log_cholesky_0_0` | 1.002 (1.001 to 1.005) | -0.172 (0.012) | 0.96 (0.03) |
<!-- consequences:end -->

Left: each coordinate's Laplace standard error over the exact one, both read at the Laplace fit.
The medians are within 0.89 to 1.05 except the residual SD with one record a subject (0.67) and
the effects' covariance at 60% below the limit (0.84 to 0.92). The ranges are wide wherever the
factor is: in a single data set the standard error of a variance can be off by a factor of two in
either direction.

Right: the bias the Laplace score's mean implies for each estimate at the truth, in standard
errors of one data set of the cell's size (100 subjects). It is the first-order bias of the
Laplace estimating equation, $I^{-1}E[s_{\mathrm{Laplace}}]$, where the exact score has mean
zero. **It is often a larger matter than the error of the standard errors**: about -1.1 SE for
the residual SD with one record a subject, -0.5 for the variance of the effect on the metabolite's
rate with two endpoints, -0.4 for the variance with two records a subject, and -0.3 to -0.35 for
the residual SD with occasion effects. It grows as the square root of the number of subjects, so a larger study makes it worse
in standard errors while the information's factor stays put.

## Expected information, the fitter's metric and the direction it gives

<!-- expected:start -->
| cell | smallest relative eigenvalue (SE) | largest relative eigenvalue (SE) | fitter's metric, smallest (SE) | fitter's metric, largest (SE) | natural-gradient angle (degrees) | decrease kept |
|---|---:|---:|---:|---:|---:|---:|
| linear | 1.000 (0.000) | 1.000 (0.000) | 0.930 (0.028) | 1.032 (0.028) | 0.0 (0.0 to 0.0) | 1.000 (1.000 to 1.000) |
| rich | 0.992 (0.000) | 1.006 (0.000) | 0.829 (0.020) | 1.153 (0.039) | 2.6 (1.0 to 7.8) | 0.999 (0.991 to 1.000) |
| sparse2 | 0.982 (0.001) | 1.045 (0.002) | 0.660 (0.020) | 1.391 (0.026) | 11.4 (0.8 to 34.9) | 0.980 (0.820 to 1.000) |
| sparse1 | 0.962 (0.059) | 1.153 (0.062) | 0.543 (0.029) | 1.572 (0.041) | 23.8 (3.4 to 88.5) | 0.915 (0.026 to 0.998) |
| saturated | 0.932 (0.005) | 1.117 (0.010) | 0.481 (0.016) | 3.618 (0.238) | 13.2 (5.4 to 28.9) | 0.974 (0.875 to 0.995) |
| blq10 | 0.991 (0.001) | 1.012 (0.003) | 0.859 (0.033) | 1.303 (0.041) | 4.3 (1.0 to 18.5) | 0.997 (0.949 to 1.000) |
| blq30 | 0.985 (0.003) | 1.038 (0.018) | 0.864 (0.029) | 1.910 (0.051) | 6.1 (1.0 to 18.8) | 0.994 (0.946 to 1.000) |
| blq60 | 0.918 (0.003) | 1.052 (0.008) | 0.993 (0.029) | 10.796 (0.435) | 10.8 (3.6 to 30.2) | 0.982 (0.865 to 0.998) |
| two_endpoints | 0.991 (0.000) | 1.032 (0.001) | 0.785 (0.020) | 1.346 (0.042) | 11.9 (4.7 to 23.4) | 0.979 (0.918 to 0.997) |
| iov2 | 0.985 (0.000) | 1.013 (0.000) | 0.703 (0.014) | 1.344 (0.025) | 8.1 (3.1 to 32.0) | 0.990 (0.848 to 0.999) |
| iov3 | 0.984 (0.001) | 1.015 (0.000) | 0.731 (0.014) | 1.315 (0.025) | 8.9 (2.5 to 25.0) | 0.988 (0.907 to 0.999) |
<!-- expected:end -->

The first two columns are the Laplace expected information against the exact one, at the truth,
from the same 8000 simulated subjects, with a delete-one-batch jackknife error. The natural-gradient
columns compare the step each side's information takes from the same gradient: its angle and the
share of the exact step's predicted decrease it keeps.

The fitter's metric is the one `mantra fit` steps in and the structured uncertainty reports invert.
In the linear control it is exact but for the residual and covariance cross block it leaves out,
which by itself spans 0.96 to 1.04, consistent with the 0.93 to 1.03 seen (Monte Carlo error 0.03).
Elsewhere it spans about 0.5 to 1.6 in information without censoring, and 3.6 with as many effects
as records. With censoring its largest eigenvalue grows with the share below the limit (1.3, 1.9,
10.8): the metric gives every censored record a reported value's information.

## Two endpoints

<!-- endpoints:start -->
| part | share of the whole, exact | share of the whole, Laplace |
|---|---:|---:|
| parent records alone | 0.427 (0.424 to 0.432) | 0.429 (0.425 to 0.434) |
| metabolite records alone | 0.610 (0.559 to 0.670) | 0.611 (-0.341 to 0.685) |
| whole less both (never divided) | -0.038 (-0.097 to 0.014) | -0.041 (-0.107 to 0.930) |
<!-- endpoints:end -->

Each part's share is the trace of its information in the whole's metric, over the dimension. A
part's share is its own and the remainder is reported whole, never divided between the endpoints.
The parent's records alone carry about 0.43 of the whole, the metabolite's 0.61, and the two
overlap a little (the remainder is -0.04). Laplace reproduces the exact shares to the second
decimal in the median data set; in one data set its metabolite share is -0.34.

## Does the per-subject prediction warn?

`mantra laplace-adequacy` predicts each subject's log-marginal error from the next term of the
Laplace expansion, with no second integral. If that prediction tracked the factor, a user could
skip the comparison where it is small.

<!-- prediction:start -->
![prediction](assets/prediction.png)

| cell | fits | median predicted gain | median factor | correlation within the cell | fits with a subject under the curvature flag (0.3) |
|---|---:|---:|---:|---:|---:|
| rich | 100 | 0.0218 | 1.011 | 0.28 | 0/100 |
| sparse2 | 100 | 0.0357 | 1.102 | -0.08 | 1/100 |
| sparse1 | 79 | 0.0516 | 3.375 | 0.78 | 11/79 |
| saturated | 82 | 0.0350 | 1.492 | 0.48 | 1/82 |
| blq10 | 100 | 0.0421 | 1.039 | 0.10 | 0/100 |
| blq30 | 100 | 0.0522 | 1.180 | 0.58 | 0/100 |
| blq60 | 98 | 0.0289 | 1.821 | 0.30 | 0/98 |
| two_endpoints | 100 | 0.0512 | 1.063 | -0.15 | 0/100 |

Spearman correlation between the cells' median predicted gain and median factor: 0.26.
<!-- prediction:end -->

Not reliably. Across cells the median predicted gain and the median factor have a rank correlation
of 0.26. Within a cell the correlation ranges from -0.15 (two endpoints) to 0.78 (one record a
subject). The prediction misses censoring almost entirely: the 60% cell has the second-lowest
median predicted gain and the second-largest median factor. The curvature flag (0.3) fires in 11
of 79 fits with one record a subject and almost never elsewhere. Read the information section
itself (`--information`) when the information matters; the prediction speaks to the objective's
value, which is what it was built for.

## Controls

<!-- controls:start -->
| cell | conditional-only Hessian told apart | farther than Laplace's | its factor where positive definite | not positive definite | two oracles, largest z | command's section, largest difference | exact score's mean, largest t | oracle's own resolution, largest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 100/100 | 100/100 | 1.101 (1.059 to 1.180) | 0 |  | 4.4e-16 | 1.6 | 2.9e-15 |
| rich | 100/100 | 100/100 | 1.315 (1.168 to 1.683) | 0 | 3.4 | 3.0e-05 | 1.3 | 3.2e-04 |
| sparse2 | 100/100 | 100/100 | 1.641 (1.370 to 12.837) | 3 |  | 5.8e-04 | 1.5 | 7.5e-03 |
| sparse1 | 79/79 | 79/79 | 2.250 (1.796 to 10.580) | 54 |  |  | 2.9 | 2.7e-02 |
| saturated | 82/82 | 82/82 |  | 82 | 1.9 |  | 1.9 | 2.8e-02 |
| blq10 | 100/100 | 99/100 | 1.584 (1.324 to 3.835) | 0 | 2.6 | 7.4e-05 | 1.8 | 6.0e-04 |
| blq30 | 100/100 | 98/100 | 3.599 (1.895 to 808.458) | 17 | 1.9 | 6.9e-06 | 2.6 | 3.4e-03 |
| blq60 | 98/98 | 98/98 |  | 98 | 2.2 | 6.4e-04 | 2.2 | 5.2e-03 |
| two_endpoints | 100/100 | 100/100 | 1.912 (1.427 to 8.311) | 3 | 1.9 | 3.0e-04 | 1.6 | 6.3e-03 |
| iov2 | 100/100 | 100/100 | 4.903 (2.225 to 2122.474) | 39 | 1.3 |  | 1.0 | 2.4e-03 |
| iov3 | 100/100 | 100/100 | 1.840 (1.450 to 3.676) | 0 |  |  | 1.3 | 1.9e-02 |
<!-- controls:end -->

- **The linear control is exact**: its factors are one to rounding, observed and expected, so what
  the other cells show is the approximation and not the harness.
- **The conditional-only Hessian is told apart.** It leaves out the curvature of the
  log-determinant term, the plausible wrong implementation.
- **Two oracles.** Quadrature and importance sampling agree within Monte Carlo error at the first
  fit of every cell with two or three effects.
- **The command.** `mantra laplace-adequacy --information` (`docs/agq.md`, "The information
  section") gives the oracle's relative eigenvalues at the first fit of each single-level cell. An
  empty entry is a fit at which the section itself reports that it cannot compare.

## Limits of this study

- Closed-form one-compartment, parent-metabolite and linear models with normal effects; one
  magnitude of residual error. The regimes are what is varied, not the model library.
- Censored cells audit the likelihood of the records as they were censored. An expected
  information that averages over the censoring **at the design stage** is issue #51's
  (`docs/observation-limits.md`).
- The section of `laplace-adequacy` covers single-level plans; the occasion cells are audited here
  through the library's exact occasion closure, not through a command.
- A classification of these cells is not a certificate for a model near one of them. The command
  is the way to ask about a given model and data set.

## Reproducing

```sh
just laplace-information-smoke             # six cells, in `just validation`
just on-demand laplace-information-study   # the recorded study, on a clean tree
```

<!-- evidence-tier: full -->
