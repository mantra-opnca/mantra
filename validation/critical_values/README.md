# Critical values from score and likelihood geometry (issue #195)



Can a hypothesis-specific critical value be computed from a fitted null alone, without repeated
simulation and refitting? This page is a research spike: it derives and prototypes a weighted
chi-square reference for the nuisance-adjusted score statistic of `mantra screen-covariates` (issue
#85), measures it against the first-order chi-square and against an offline simulation benchmark, and
surveys the boundary and higher-order cases without building them. A negative result is a result, and
nothing here claims calibrated inference or an exact finite-sample threshold. The tables below are
rendered from `reports/oracle.json` and `reports/study.json`; `verify_critical_values.py` holds each
sentence that quotes them.

## 1. What is derived and what is built

**Inputs, kept apart.** The compiled model plan is the candidate package at the fitted null (every
coefficient at zero, so its model is the null's). The data binding is the events. The hypothesis and
analysis request is `mantra.covariate-screening-request`: the tested coefficients, the declared
information, the gate, and now `gate.reference`. The runtime policy is the thread count. The null
fit is the caller's, converged (`NullFit`); nothing here fits an alternative.

**The statistic.** With tested coordinates $\psi$ (dimension $k$), every other free chart coordinate
$\lambda$ (fixed effects, residual parameters, Omega's log-Cholesky coordinates) and a declared
information $I$ (the exact observed `LaplaceContinuous` Hessian, or the Laplace expected score outer
product over virtual subjects), the efficient score and information are

$$
u = s_\psi - B s_\lambda,\quad B = I_{\psi\lambda} I_{\lambda\lambda}^{-1},\quad
I_{\mathrm{eff}} = I_{\psi\psi} - B I_{\lambda\psi},\quad T = u^\top I_{\mathrm{eff}}^{-1} u .
$$

**The weighted reference.** Each subject's efficient score is $u_i = s_{i,\psi} - B s_{i,\lambda}$
with the same $B$, so the covariance of the adjusted scores, estimated by
$V = \sum_i u_i u_i^\top$ (uncentered: the nuisance scores of a fitted null sum to zero and the
tested ones have mean zero under the null), is the covariance of the correspondingly adjusted scores
and not an independently chosen Schur complement of a variance. When $u \sim N(0, V)$ and the
statistic divides by $I_{\mathrm{eff}}$ instead of $V$,

$$
T \overset{a}{\sim} \sum_{j=1}^{k} \rho_j Z_j^2,\qquad
\rho = \mathrm{eig}\left(I_{\mathrm{eff}}^{-1/2} V I_{\mathrm{eff}}^{-1/2}\right),
$$

which is the Kent (1982) curvature-versus-score-variability reference. Its distribution function is
computed deterministically by Ruben's expansion in central chi-squares
(`mantra_model::weighted_chi_square`; Farebrother's form), whose coefficients are nonnegative and sum
to one, so the truncation has a rigorous absolute bound (about $10^{-13}$) and no oscillatory integral
to bound. The weights come from `mantra-information`'s `score_calibration.rs`, on the one nuisance
projection `efficient_information.rs` already provides. At first order the same weights calibrate the
likelihood-ratio statistic of the same hypothesis, $T_{\mathrm{LR}} = u^\top I_{\mathrm{eff}}^{-1} u + o_p(1)$;
how far each statistic is from them at a finite sample is what section 4 measures, not what the
derivation asserts. The weights are estimated, so an optional seeded subject bootstrap of the efficient
scores reports their spread and the spread of the critical value (no refit of anything).

**What it does not do.** A sandwich fixes the scale of the statistic's variability. It does not
recentre a score whose expectation at the scientific null is not zero because the approximate
objective's limiting target has shifted (Laplace-induced bias; Ogden 2017), it does not repair a
finite-sample departure from the first-order law, and it needs an unconverged null fit to be excluded
by the caller. Every report states that, and the study separates the three errors where it can:
finite-sample error and weight-estimation error in the exact fixture (no approximation, no
optimizer), approximation error in the nonlinear grid (the offline benchmark), optimization error by
the null fits' convergence and the nuisance stationarity each report carries.

**What each operation needs.**

| operation | null fit | alternative fit | conditional-mode solves | deterministic integration | stochastic draws |
|---|---|---|---|---|---|
| Rao, observed Hessian, chi-square | yes | no | at the null (one pass) | no | no |
| Rao, Laplace expected, chi-square | yes | no | per virtual subject | no | virtual subjects, declared seed |
| robust score, chi-square | yes | no | at the null | no | no |
| weighted reference | yes | no | none beyond its statistic | series (closed form of the law) | optional subject bootstrap, no solves |
| likelihood ratio, chi-square or weighted | yes | yes | in the alternative fit | series, if weighted | no |
| offline simulation benchmark | per replicate | per replicate | per replicate | no | datasets |

## 2. The law (RQ1): the weighted chi-square against independent references

Ruben's series in Rust against Imhof's inversion integral by 25-digit mpmath quadrature (a different
algorithm and language), a 4,000,000-draw NumPy Monte Carlo, and the two approximations a modeller
would otherwise reach for: a scaled chi-square matched on two moments and the unweighted chi-square.

<!-- law:start -->
| case | weights | series terms | truncation bound | max error vs Imhof | max z vs Monte Carlo | quantile level error | moment-matched error | unweighted chi-square error / note |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| one | 3 | 1 | 0.0e+00 | 5.8e-16 | 2.7 | 6.5e-16 | 4.1e-15 | 2.6e-01 |
| equal3 | 2.5, 2.5, 2.5 | 1 | 0.0e+00 | 2.2e-16 | 1.6 | 1.9e-16 | 5.6e-16 | 3.9e-01 |
| pair | 1, 0.5 | 41 | 5.6e-14 | 5.7e-14 | 1.1 | 5.6e-14 | 1.3e-02 | 1.1e-01 |
| triple | 2, 1, 0.25 | 210 | 9.5e-14 | 9.6e-14 | 2.4 | 9.6e-14 | 2.7e-02 | 3.7e-02 |
| near_equal | 1, 1, 0.1 | 285 | 9.1e-14 | 9.2e-14 | 2.7 | 9.1e-14 | 9.7e-03 | 1.8e-01 |
| spread_100 | 1, 0.01 | 2757 | 9.9e-14 | 1.0e-13 | 0.9 | 9.9e-14 | 1.6e-03 | 3.0e-01 |
| five | 1, 0.8, 0.6, 0.4, 0.2 | 130 | 8.4e-14 | 9.4e-14 | 0.9 | 9.2e-14 | 1.2e-02 | 3.0e-01 |
| spread_1e9 | 1, 1e-09 | refused |  |  |  |  |  | numerical failure: the weights span a ratio of 1.000e9, which needs more than 5000000 terms of Ruben's series to resolve the distribution to 1e-13 |
<!-- law:end -->

The production law agrees with Imhof to $10^{-13}$ wherever it answers, so deterministic evaluation
needs neither a stochastic moment estimate nor a moment-matching shortcut, whose error is of order
$10^{-2}$ and of the unweighted chi-square of order $10^{-1}$. A spread of weights beyond about
$10^{5}$ is refused by name, with the number of terms it would need, and never truncated quietly.

<!-- figures:start -->
![law_error](assets/law_error.png)

![exact_size](assets/exact_size.png)

![size_k1](assets/size_k1.png)

![size_k2](assets/size_k2.png)

![critical_values](assets/critical_values.png)

![boundary](assets/boundary.png)

![cost](assets/cost.png)
<!-- figures:end -->

## 3. Exact linear-Gaussian fixture (RQ1, RQ3): where there is no approximation

Four observations per subject on a random-intercept linear model, the tested coefficients the
subject-level slope terms, the nuisance an intercept and a time slope. The score statistic of a
working covariance is an exact quadratic form in a Gaussian vector, so the weighted law with the
analytic weights is its exact law, and any departure of a rate from 0.05 is Monte Carlo error. Three
working covariances are fitted to data from the same truth: the truth (the information equality
holds), one that ignores the within-subject correlation, and one that overstates it. "Estimated
weights" re-draw data (300 replicates per row), fit the nuisance by generalized least squares and
read the weights and their bootstrap from the operator itself (the Rust example `critical_values_oracle`
driven by the oracle script).

<!-- exact:start -->
| working model | subjects | k | analytic weights | size, chi-square | size, analytic weights | chi-square, same data as estimated | size, estimated weights | size, robust score | bootstrap interval covers the largest weight |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| well specified | 20 | 1 | 1.00 | 0.051 ± 0.002 (n=20000) | 0.051 ± 0.002 (n=20000) | 0.050 ± 0.013 (n=300) | 0.043 ± 0.012 (n=300) | 0.043 ± 0.012 (n=300) | 0.790 ± 0.024 (n=300) |
| well specified | 20 | 2 | 1.00, 1.00 | 0.050 ± 0.002 (n=20000) | 0.050 ± 0.002 (n=20000) | 0.033 ± 0.010 (n=300) | 0.027 ± 0.009 (n=300) | 0.027 ± 0.009 (n=300) | 0.977 ± 0.009 (n=300) |
| well specified | 50 | 1 | 1.00 | 0.047 ± 0.001 (n=20000) | 0.047 ± 0.001 (n=20000) | 0.043 ± 0.012 (n=300) | 0.037 ± 0.011 (n=300) | 0.037 ± 0.011 (n=300) | 0.903 ± 0.017 (n=300) |
| well specified | 50 | 2 | 1.00, 1.00 | 0.049 ± 0.002 (n=20000) | 0.049 ± 0.002 (n=20000) | 0.030 ± 0.010 (n=300) | 0.023 ± 0.009 (n=300) | 0.030 ± 0.010 (n=300) | 0.967 ± 0.010 (n=300) |
| well specified | 100 | 1 | 1.00 | 0.053 ± 0.002 (n=20000) | 0.053 ± 0.002 (n=20000) | 0.037 ± 0.011 (n=300) | 0.027 ± 0.009 (n=300) | 0.027 ± 0.009 (n=300) | 0.923 ± 0.015 (n=300) |
| well specified | 100 | 2 | 1.00, 1.00 | 0.048 ± 0.002 (n=20000) | 0.048 ± 0.002 (n=20000) | 0.057 ± 0.013 (n=300) | 0.050 ± 0.013 (n=300) | 0.053 ± 0.013 (n=300) | 0.953 ± 0.012 (n=300) |
| ignores correlation | 20 | 1 | 3.25 | 0.274 ± 0.003 (n=20000) | 0.050 ± 0.002 (n=20000) | 0.307 ± 0.027 (n=300) | 0.053 ± 0.013 (n=300) | 0.053 ± 0.013 (n=300) | 0.810 ± 0.023 (n=300) |
| ignores correlation | 20 | 2 | 3.25, 0.25 | 0.183 ± 0.003 (n=20000) | 0.049 ± 0.002 (n=20000) | 0.220 ± 0.024 (n=300) | 0.040 ± 0.011 (n=300) | 0.047 ± 0.012 (n=300) | 0.833 ± 0.022 (n=300) |
| ignores correlation | 50 | 1 | 3.25 | 0.277 ± 0.003 (n=20000) | 0.052 ± 0.002 (n=20000) | 0.250 ± 0.025 (n=300) | 0.030 ± 0.010 (n=300) | 0.030 ± 0.010 (n=300) | 0.890 ± 0.018 (n=300) |
| ignores correlation | 50 | 2 | 3.25, 0.25 | 0.186 ± 0.003 (n=20000) | 0.051 ± 0.002 (n=20000) | 0.163 ± 0.021 (n=300) | 0.037 ± 0.011 (n=300) | 0.050 ± 0.013 (n=300) | 0.867 ± 0.020 (n=300) |
| ignores correlation | 100 | 1 | 3.25 | 0.281 ± 0.003 (n=20000) | 0.050 ± 0.002 (n=20000) | 0.260 ± 0.025 (n=300) | 0.030 ± 0.010 (n=300) | 0.030 ± 0.010 (n=300) | 0.897 ± 0.018 (n=300) |
| ignores correlation | 100 | 2 | 3.25, 0.25 | 0.184 ± 0.003 (n=20000) | 0.050 ± 0.002 (n=20000) | 0.200 ± 0.023 (n=300) | 0.043 ± 0.012 (n=300) | 0.043 ± 0.012 (n=300) | 0.913 ± 0.016 (n=300) |
| overstates correlation | 20 | 1 | 0.53 | 0.007 ± 0.001 (n=20000) | 0.052 ± 0.002 (n=20000) | 0.017 ± 0.007 (n=300) | 0.050 ± 0.013 (n=300) | 0.050 ± 0.013 (n=300) | 0.770 ± 0.024 (n=300) |
| overstates correlation | 20 | 2 | 2.00, 0.53 | 0.103 ± 0.002 (n=20000) | 0.050 ± 0.002 (n=20000) | 0.113 ± 0.018 (n=300) | 0.033 ± 0.010 (n=300) | 0.027 ± 0.009 (n=300) | 0.877 ± 0.019 (n=300) |
| overstates correlation | 50 | 1 | 0.53 | 0.008 ± 0.001 (n=20000) | 0.051 ± 0.002 (n=20000) | 0.003 ± 0.003 (n=300) | 0.030 ± 0.010 (n=300) | 0.030 ± 0.010 (n=300) | 0.860 ± 0.020 (n=300) |
| overstates correlation | 50 | 2 | 2.00, 0.53 | 0.101 ± 0.002 (n=20000) | 0.049 ± 0.002 (n=20000) | 0.123 ± 0.019 (n=300) | 0.040 ± 0.011 (n=300) | 0.037 ± 0.011 (n=300) | 0.907 ± 0.017 (n=300) |
| overstates correlation | 100 | 1 | 0.53 | 0.007 ± 0.001 (n=20000) | 0.050 ± 0.002 (n=20000) | 0.000 ± 0.000 (n=300) | 0.027 ± 0.009 (n=300) | 0.027 ± 0.009 (n=300) | 0.937 ± 0.014 (n=300) |
| overstates correlation | 100 | 2 | 2.00, 0.53 | 0.104 ± 0.002 (n=20000) | 0.050 ± 0.002 (n=20000) | 0.107 ± 0.018 (n=300) | 0.057 ± 0.013 (n=300) | 0.060 ± 0.014 (n=300) | 0.910 ± 0.017 (n=300) |
<!-- exact:end -->

When the information equality holds the weights are one and the chi-square is the exact law; when it
does not, the chi-square's size is wrong by a factor of five to seven in one direction or the other at every sample
size (it does not go away with more subjects, because it is not a finite-sample error), and the
weighted reference with the analytic weights is exact. With estimated weights it is within Monte Carlo
error of nominal or a little conservative at 20 subjects. The percentile bootstrap interval of the
largest weight under-covers at 20 subjects for one tested coordinate, which is what a bootstrap of a
sum of heavy-tailed squares does at small $n$.

**Reparameterization.** The statistic is a function of the score and the information, so under a smooth
reparameterization of the tested coordinate $\psi = \phi + c\phi^2$ (at $\phi = 0$: the score unchanged,
the Jacobian one, the second derivative $2c$) the expected-information statistic is unchanged and the
observed-Hessian one is not: its tested entry gains $s_\psi \cdot 2c$, because the tested coordinate's
score is not zero at the null. A nuisance reparameterization leaves both unchanged, since the nuisance
score is zero there; the nonlinear fixtures confirm it with clearance written on its log chart.

<!-- invariance:start -->
| curvature of the reparameterization | statistic, original | statistic, expected information | statistic, observed Hessian |
|---|---:|---:|---:|
| 0 | 2.317112 | 2.317112 | 2.317112 |
| 1 | 2.317112 | 2.317112 | 1.848987 |
| 4 | 2.317112 | 2.317112 | 1.151236 |
<!-- invariance:end -->

## 4. Size study on bounded nonlinear mixed-effects fixtures (RQ2)

Populations are simulated with NumPy (a one-compartment IV bolus; nothing of the engine generates data)
under the null of no covariate effect: clearance and volume lognormal, a combined error, the covariate
weight lognormal. The null is fitted with `mantra fit` (the default `Rtr`) and the weight effect on
clearance is screened as a linear term on the log chart (1 degree of freedom) and a three-knot
restricted cubic spline (2 degrees of freedom), each read two ways (the exact observed Hessian, the
Laplace expected information's score outer product) against the chi-square and against the weighted
reference, with the robust statistic beside them, and fitted (`confirm`) for the likelihood ratio, read
against the chi-square and against the same weights. The grid is predeclared: subjects {20, 50, 100}
x sampling {3, 7 observations} x clearance variance {0.04, 0.36} (the nonlinearity axis), 500 replicates
per cell, so a rate near 0.05 has a Monte Carlo standard error of about 0.01.

**Denominators.** Every replicate and candidate is counted. A null fit that did not converge, a screen
that failed, a candidate whose observed Hessian at the null is not positive definite, a weighted
reference withheld and a likelihood-ratio fit that failed or did not converge are all kept in their
cells; the rates below use the rows that have the statistic and the second table of each pair restricts
them to the rows the screen would have decided.

<!-- denominators:start -->
| cell | replicates | null fit failed | null fit not converged | screen failed | candidate rows evaluated | unqualified | weighted reference withheld | LR fit not converged | LR fit failed | LR fit above the null |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 subjects, sparse, omega small | 500 | 0 | 0 | 0 | 928 | 267 | 4 | 0 | 0 | 0 |
| 20 subjects, sparse, omega large | 500 | 0 | 5 | 0 | 992 | 22 | 10 | 1 | 0 | 0 |
| 20 subjects, rich, omega small | 500 | 0 | 0 | 0 | 992 | 66 | 4 | 0 | 0 | 0 |
| 20 subjects, rich, omega large | 500 | 0 | 0 | 0 | 1000 | 1 | 1 | 0 | 0 | 0 |
| 50 subjects, sparse, omega small | 500 | 0 | 1 | 0 | 952 | 92 | 0 | 0 | 0 | 0 |
| 50 subjects, sparse, omega large | 500 | 0 | 3 | 0 | 992 | 0 | 0 | 0 | 0 | 0 |
| 50 subjects, rich, omega small | 500 | 0 | 0 | 0 | 1000 | 4 | 0 | 0 | 0 | 1 |
| 50 subjects, rich, omega large | 500 | 0 | 0 | 0 | 1000 | 0 | 0 | 0 | 0 | 0 |
| 100 subjects, sparse, omega small | 500 | 0 | 0 | 0 | 956 | 24 | 0 | 0 | 0 | 1 |
| 100 subjects, sparse, omega large | 500 | 0 | 1 | 0 | 992 | 0 | 0 | 0 | 0 | 1 |
| 100 subjects, rich, omega small | 500 | 0 | 0 | 0 | 1000 | 0 | 0 | 0 | 0 | 0 |
| 100 subjects, rich, omega large | 500 | 0 | 0 | 0 | 1000 | 0 | 0 | 0 | 0 | 0 |
<!-- denominators:end -->

### 4a. Rejection rates at 0.05, one tested coefficient

<!-- design_k1:start -->
| cell | Rao, observed, chi-square | Rao, observed, weighted | Rao, expected, chi-square | Rao, expected, weighted | robust score | LR, chi-square | LR, weighted (observed) | LR, weighted (expected) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 subjects, sparse, omega small | 0.110 ± 0.015 (n=464) | 0.075 ± 0.012 (n=464) | 0.050 ± 0.010 (n=464) | 0.026 ± 0.007 (n=464) | 0.075 ± 0.012 (n=464) | 0.048 ± 0.012 (n=332) | 0.012 ± 0.006 (n=332) | 0.033 ± 0.010 (n=332) |
| 20 subjects, sparse, omega large | 0.122 ± 0.015 (n=493) | 0.101 ± 0.014 (n=493) | 0.069 ± 0.011 (n=496) | 0.052 ± 0.010 (n=496) | 0.107 ± 0.014 (n=496) | 0.091 ± 0.013 (n=486) | 0.019 ± 0.006 (n=486) | 0.058 ± 0.011 (n=486) |
| 20 subjects, rich, omega small | 0.121 ± 0.015 (n=495) | 0.105 ± 0.014 (n=495) | 0.075 ± 0.012 (n=496) | 0.052 ± 0.010 (n=496) | 0.107 ± 0.014 (n=496) | 0.075 ± 0.012 (n=464) | 0.024 ± 0.007 (n=464) | 0.071 ± 0.012 (n=464) |
| 20 subjects, rich, omega large | 0.110 ± 0.014 (n=500) | 0.076 ± 0.012 (n=500) | 0.054 ± 0.010 (n=500) | 0.040 ± 0.009 (n=500) | 0.076 ± 0.012 (n=500) | 0.074 ± 0.012 (n=500) | 0.018 ± 0.006 (n=500) | 0.054 ± 0.010 (n=500) |
| 50 subjects, sparse, omega small | 0.095 ± 0.013 (n=476) | 0.080 ± 0.012 (n=476) | 0.067 ± 0.011 (n=476) | 0.067 ± 0.011 (n=476) | 0.080 ± 0.012 (n=476) | 0.074 ± 0.013 (n=430) | 0.072 ± 0.012 (n=430) | 0.077 ± 0.013 (n=430) |
| 50 subjects, sparse, omega large | 0.075 ± 0.012 (n=496) | 0.060 ± 0.011 (n=496) | 0.058 ± 0.011 (n=496) | 0.042 ± 0.009 (n=496) | 0.060 ± 0.011 (n=496) | 0.060 ± 0.011 (n=496) | 0.044 ± 0.009 (n=496) | 0.052 ± 0.010 (n=496) |
| 50 subjects, rich, omega small | 0.066 ± 0.011 (n=500) | 0.064 ± 0.011 (n=500) | 0.048 ± 0.010 (n=500) | 0.036 ± 0.008 (n=500) | 0.064 ± 0.011 (n=500) | 0.056 ± 0.010 (n=497) | 0.044 ± 0.009 (n=497) | 0.046 ± 0.009 (n=497) |
| 50 subjects, rich, omega large | 0.052 ± 0.010 (n=500) | 0.060 ± 0.011 (n=500) | 0.044 ± 0.009 (n=500) | 0.034 ± 0.008 (n=500) | 0.060 ± 0.011 (n=500) | 0.046 ± 0.009 (n=500) | 0.034 ± 0.008 (n=500) | 0.040 ± 0.009 (n=500) |
| 100 subjects, sparse, omega small | 0.050 ± 0.010 (n=478) | 0.050 ± 0.010 (n=478) | 0.042 ± 0.009 (n=478) | 0.044 ± 0.009 (n=478) | 0.050 ± 0.010 (n=478) | 0.049 ± 0.010 (n=465) | 0.041 ± 0.009 (n=465) | 0.049 ± 0.010 (n=465) |
| 100 subjects, sparse, omega large | 0.071 ± 0.011 (n=496) | 0.067 ± 0.011 (n=496) | 0.060 ± 0.011 (n=496) | 0.060 ± 0.011 (n=496) | 0.067 ± 0.011 (n=496) | 0.065 ± 0.011 (n=495) | 0.059 ± 0.011 (n=495) | 0.061 ± 0.011 (n=495) |
| 100 subjects, rich, omega small | 0.050 ± 0.010 (n=500) | 0.050 ± 0.010 (n=500) | 0.044 ± 0.009 (n=500) | 0.038 ± 0.009 (n=500) | 0.050 ± 0.010 (n=500) | 0.048 ± 0.010 (n=500) | 0.042 ± 0.009 (n=500) | 0.042 ± 0.009 (n=500) |
| 100 subjects, rich, omega large | 0.058 ± 0.010 (n=500) | 0.054 ± 0.010 (n=500) | 0.054 ± 0.010 (n=500) | 0.044 ± 0.009 (n=500) | 0.054 ± 0.010 (n=500) | 0.054 ± 0.010 (n=500) | 0.044 ± 0.009 (n=500) | 0.048 ± 0.010 (n=500) |
<!-- design_k1:end -->

Rows the screen would have decided (both evaluations qualified):

<!-- design_k1_qualified:start -->
| cell | Rao, observed, chi-square | Rao, observed, weighted | Rao, expected, chi-square | Rao, expected, weighted | robust score | LR, chi-square | LR, weighted (observed) | LR, weighted (expected) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 subjects, sparse, omega small | 0.105 ± 0.017 (n=332) | 0.066 ± 0.014 (n=332) | 0.048 ± 0.012 (n=332) | 0.027 ± 0.009 (n=332) | 0.066 ± 0.014 (n=332) | 0.048 ± 0.012 (n=332) | 0.012 ± 0.006 (n=332) | 0.033 ± 0.010 (n=332) |
| 20 subjects, sparse, omega large | 0.123 ± 0.015 (n=487) | 0.103 ± 0.014 (n=487) | 0.064 ± 0.011 (n=487) | 0.047 ± 0.010 (n=487) | 0.103 ± 0.014 (n=487) | 0.091 ± 0.013 (n=486) | 0.019 ± 0.006 (n=486) | 0.058 ± 0.011 (n=486) |
| 20 subjects, rich, omega small | 0.119 ± 0.015 (n=464) | 0.099 ± 0.014 (n=464) | 0.067 ± 0.012 (n=464) | 0.050 ± 0.010 (n=464) | 0.099 ± 0.014 (n=464) | 0.075 ± 0.012 (n=464) | 0.024 ± 0.007 (n=464) | 0.071 ± 0.012 (n=464) |
| 20 subjects, rich, omega large | 0.110 ± 0.014 (n=500) | 0.076 ± 0.012 (n=500) | 0.054 ± 0.010 (n=500) | 0.040 ± 0.009 (n=500) | 0.076 ± 0.012 (n=500) | 0.074 ± 0.012 (n=500) | 0.018 ± 0.006 (n=500) | 0.054 ± 0.010 (n=500) |
| 50 subjects, sparse, omega small | 0.100 ± 0.014 (n=430) | 0.084 ± 0.013 (n=430) | 0.070 ± 0.012 (n=430) | 0.074 ± 0.013 (n=430) | 0.084 ± 0.013 (n=430) | 0.074 ± 0.013 (n=430) | 0.072 ± 0.012 (n=430) | 0.077 ± 0.013 (n=430) |
| 50 subjects, sparse, omega large | 0.075 ± 0.012 (n=496) | 0.060 ± 0.011 (n=496) | 0.058 ± 0.011 (n=496) | 0.042 ± 0.009 (n=496) | 0.060 ± 0.011 (n=496) | 0.060 ± 0.011 (n=496) | 0.044 ± 0.009 (n=496) | 0.052 ± 0.010 (n=496) |
| 50 subjects, rich, omega small | 0.066 ± 0.011 (n=498) | 0.064 ± 0.011 (n=498) | 0.048 ± 0.010 (n=498) | 0.036 ± 0.008 (n=498) | 0.064 ± 0.011 (n=498) | 0.056 ± 0.010 (n=497) | 0.044 ± 0.009 (n=497) | 0.046 ± 0.009 (n=497) |
| 50 subjects, rich, omega large | 0.052 ± 0.010 (n=500) | 0.060 ± 0.011 (n=500) | 0.044 ± 0.009 (n=500) | 0.034 ± 0.008 (n=500) | 0.060 ± 0.011 (n=500) | 0.046 ± 0.009 (n=500) | 0.034 ± 0.008 (n=500) | 0.040 ± 0.009 (n=500) |
| 100 subjects, sparse, omega small | 0.052 ± 0.010 (n=466) | 0.052 ± 0.010 (n=466) | 0.043 ± 0.009 (n=466) | 0.045 ± 0.010 (n=466) | 0.052 ± 0.010 (n=466) | 0.049 ± 0.010 (n=465) | 0.041 ± 0.009 (n=465) | 0.049 ± 0.010 (n=465) |
| 100 subjects, sparse, omega large | 0.071 ± 0.011 (n=496) | 0.067 ± 0.011 (n=496) | 0.060 ± 0.011 (n=496) | 0.060 ± 0.011 (n=496) | 0.067 ± 0.011 (n=496) | 0.065 ± 0.011 (n=495) | 0.059 ± 0.011 (n=495) | 0.061 ± 0.011 (n=495) |
| 100 subjects, rich, omega small | 0.050 ± 0.010 (n=500) | 0.050 ± 0.010 (n=500) | 0.044 ± 0.009 (n=500) | 0.038 ± 0.009 (n=500) | 0.050 ± 0.010 (n=500) | 0.048 ± 0.010 (n=500) | 0.042 ± 0.009 (n=500) | 0.042 ± 0.009 (n=500) |
| 100 subjects, rich, omega large | 0.058 ± 0.010 (n=500) | 0.054 ± 0.010 (n=500) | 0.054 ± 0.010 (n=500) | 0.044 ± 0.009 (n=500) | 0.054 ± 0.010 (n=500) | 0.054 ± 0.010 (n=500) | 0.044 ± 0.009 (n=500) | 0.048 ± 0.010 (n=500) |
<!-- design_k1_qualified:end -->

### 4b. Rejection rates at 0.05, two tested coefficients (the spline)

<!-- design_k2:start -->
| cell | Rao, observed, chi-square | Rao, observed, weighted | Rao, expected, chi-square | Rao, expected, weighted | robust score | LR, chi-square | LR, weighted (observed) | LR, weighted (expected) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 subjects, sparse, omega small | 0.187 ± 0.018 (n=460) | 0.135 ± 0.016 (n=460) | 0.069 ± 0.012 (n=464) | 0.028 ± 0.008 (n=464) | 0.110 ± 0.015 (n=464) | 0.082 ± 0.015 (n=329) | 0.006 ± 0.004 (n=329) | 0.046 ± 0.012 (n=329) |
| 20 subjects, sparse, omega large | 0.184 ± 0.018 (n=489) | 0.119 ± 0.015 (n=489) | 0.071 ± 0.011 (n=496) | 0.028 ± 0.007 (n=496) | 0.095 ± 0.013 (n=496) | 0.087 ± 0.013 (n=483) | 0.010 ± 0.005 (n=483) | 0.043 ± 0.009 (n=483) |
| 20 subjects, rich, omega small | 0.197 ± 0.018 (n=493) | 0.120 ± 0.015 (n=493) | 0.065 ± 0.011 (n=496) | 0.028 ± 0.007 (n=496) | 0.103 ± 0.014 (n=496) | 0.084 ± 0.013 (n=462) | 0.002 ± 0.002 (n=462) | 0.054 ± 0.011 (n=462) |
| 20 subjects, rich, omega large | 0.188 ± 0.018 (n=499) | 0.114 ± 0.014 (n=499) | 0.072 ± 0.012 (n=500) | 0.024 ± 0.007 (n=500) | 0.080 ± 0.012 (n=500) | 0.082 ± 0.012 (n=499) | 0.008 ± 0.004 (n=499) | 0.050 ± 0.010 (n=499) |
| 50 subjects, sparse, omega small | 0.109 ± 0.014 (n=476) | 0.088 ± 0.013 (n=476) | 0.057 ± 0.011 (n=476) | 0.029 ± 0.008 (n=476) | 0.065 ± 0.011 (n=476) | 0.060 ± 0.011 (n=430) | 0.040 ± 0.009 (n=430) | 0.047 ± 0.010 (n=430) |
| 50 subjects, sparse, omega large | 0.103 ± 0.014 (n=496) | 0.075 ± 0.012 (n=496) | 0.065 ± 0.011 (n=496) | 0.042 ± 0.009 (n=496) | 0.071 ± 0.011 (n=496) | 0.067 ± 0.011 (n=496) | 0.046 ± 0.009 (n=496) | 0.048 ± 0.010 (n=496) |
| 50 subjects, rich, omega small | 0.110 ± 0.014 (n=500) | 0.062 ± 0.011 (n=500) | 0.044 ± 0.009 (n=500) | 0.022 ± 0.007 (n=500) | 0.044 ± 0.009 (n=500) | 0.056 ± 0.010 (n=498) | 0.024 ± 0.007 (n=498) | 0.030 ± 0.008 (n=498) |
| 50 subjects, rich, omega large | 0.086 ± 0.013 (n=500) | 0.070 ± 0.011 (n=500) | 0.054 ± 0.010 (n=500) | 0.034 ± 0.008 (n=500) | 0.066 ± 0.011 (n=500) | 0.058 ± 0.010 (n=500) | 0.036 ± 0.008 (n=500) | 0.046 ± 0.009 (n=500) |
| 100 subjects, sparse, omega small | 0.090 ± 0.013 (n=478) | 0.077 ± 0.012 (n=478) | 0.061 ± 0.011 (n=478) | 0.050 ± 0.010 (n=478) | 0.067 ± 0.011 (n=478) | 0.073 ± 0.012 (n=466) | 0.047 ± 0.010 (n=466) | 0.052 ± 0.010 (n=466) |
| 100 subjects, sparse, omega large | 0.079 ± 0.012 (n=496) | 0.067 ± 0.011 (n=496) | 0.054 ± 0.010 (n=496) | 0.038 ± 0.009 (n=496) | 0.060 ± 0.011 (n=496) | 0.054 ± 0.010 (n=496) | 0.050 ± 0.010 (n=496) | 0.048 ± 0.010 (n=496) |
| 100 subjects, rich, omega small | 0.064 ± 0.011 (n=500) | 0.058 ± 0.010 (n=500) | 0.044 ± 0.009 (n=500) | 0.042 ± 0.009 (n=500) | 0.050 ± 0.010 (n=500) | 0.052 ± 0.010 (n=500) | 0.046 ± 0.009 (n=500) | 0.048 ± 0.010 (n=500) |
| 100 subjects, rich, omega large | 0.056 ± 0.010 (n=500) | 0.048 ± 0.010 (n=500) | 0.040 ± 0.009 (n=500) | 0.028 ± 0.007 (n=500) | 0.052 ± 0.010 (n=500) | 0.040 ± 0.009 (n=500) | 0.026 ± 0.007 (n=500) | 0.038 ± 0.009 (n=500) |
<!-- design_k2:end -->

Rows the screen would have decided:

<!-- design_k2_qualified:start -->
| cell | Rao, observed, chi-square | Rao, observed, weighted | Rao, expected, chi-square | Rao, expected, weighted | robust score | LR, chi-square | LR, weighted (observed) | LR, weighted (expected) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 subjects, sparse, omega small | 0.176 ± 0.021 (n=329) | 0.125 ± 0.018 (n=329) | 0.052 ± 0.012 (n=329) | 0.012 ± 0.006 (n=329) | 0.106 ± 0.017 (n=329) | 0.082 ± 0.015 (n=329) | 0.006 ± 0.004 (n=329) | 0.046 ± 0.012 (n=329) |
| 20 subjects, sparse, omega large | 0.186 ± 0.018 (n=483) | 0.120 ± 0.015 (n=483) | 0.060 ± 0.011 (n=483) | 0.017 ± 0.006 (n=483) | 0.083 ± 0.013 (n=483) | 0.087 ± 0.013 (n=483) | 0.010 ± 0.005 (n=483) | 0.043 ± 0.009 (n=483) |
| 20 subjects, rich, omega small | 0.193 ± 0.018 (n=462) | 0.121 ± 0.015 (n=462) | 0.058 ± 0.011 (n=462) | 0.026 ± 0.007 (n=462) | 0.100 ± 0.014 (n=462) | 0.084 ± 0.013 (n=462) | 0.002 ± 0.002 (n=462) | 0.054 ± 0.011 (n=462) |
| 20 subjects, rich, omega large | 0.188 ± 0.018 (n=499) | 0.114 ± 0.014 (n=499) | 0.070 ± 0.011 (n=499) | 0.024 ± 0.007 (n=499) | 0.078 ± 0.012 (n=499) | 0.082 ± 0.012 (n=499) | 0.008 ± 0.004 (n=499) | 0.050 ± 0.010 (n=499) |
| 50 subjects, sparse, omega small | 0.107 ± 0.015 (n=430) | 0.088 ± 0.014 (n=430) | 0.056 ± 0.011 (n=430) | 0.028 ± 0.008 (n=430) | 0.063 ± 0.012 (n=430) | 0.060 ± 0.011 (n=430) | 0.040 ± 0.009 (n=430) | 0.047 ± 0.010 (n=430) |
| 50 subjects, sparse, omega large | 0.103 ± 0.014 (n=496) | 0.075 ± 0.012 (n=496) | 0.065 ± 0.011 (n=496) | 0.042 ± 0.009 (n=496) | 0.071 ± 0.011 (n=496) | 0.067 ± 0.011 (n=496) | 0.046 ± 0.009 (n=496) | 0.048 ± 0.010 (n=496) |
| 50 subjects, rich, omega small | 0.110 ± 0.014 (n=498) | 0.062 ± 0.011 (n=498) | 0.044 ± 0.009 (n=498) | 0.022 ± 0.007 (n=498) | 0.044 ± 0.009 (n=498) | 0.056 ± 0.010 (n=498) | 0.024 ± 0.007 (n=498) | 0.030 ± 0.008 (n=498) |
| 50 subjects, rich, omega large | 0.086 ± 0.013 (n=500) | 0.070 ± 0.011 (n=500) | 0.054 ± 0.010 (n=500) | 0.034 ± 0.008 (n=500) | 0.066 ± 0.011 (n=500) | 0.058 ± 0.010 (n=500) | 0.036 ± 0.008 (n=500) | 0.046 ± 0.009 (n=500) |
| 100 subjects, sparse, omega small | 0.090 ± 0.013 (n=466) | 0.077 ± 0.012 (n=466) | 0.060 ± 0.011 (n=466) | 0.052 ± 0.010 (n=466) | 0.067 ± 0.012 (n=466) | 0.073 ± 0.012 (n=466) | 0.047 ± 0.010 (n=466) | 0.052 ± 0.010 (n=466) |
| 100 subjects, sparse, omega large | 0.079 ± 0.012 (n=496) | 0.067 ± 0.011 (n=496) | 0.054 ± 0.010 (n=496) | 0.038 ± 0.009 (n=496) | 0.060 ± 0.011 (n=496) | 0.054 ± 0.010 (n=496) | 0.050 ± 0.010 (n=496) | 0.048 ± 0.010 (n=496) |
| 100 subjects, rich, omega small | 0.064 ± 0.011 (n=500) | 0.058 ± 0.010 (n=500) | 0.044 ± 0.009 (n=500) | 0.042 ± 0.009 (n=500) | 0.050 ± 0.010 (n=500) | 0.052 ± 0.010 (n=500) | 0.046 ± 0.009 (n=500) | 0.048 ± 0.010 (n=500) |
| 100 subjects, rich, omega large | 0.056 ± 0.010 (n=500) | 0.048 ± 0.010 (n=500) | 0.040 ± 0.009 (n=500) | 0.028 ± 0.007 (n=500) | 0.052 ± 0.010 (n=500) | 0.040 ± 0.009 (n=500) | 0.026 ± 0.007 (n=500) | 0.038 ± 0.009 (n=500) |
<!-- design_k2_qualified:end -->

**What the table says.**

- The observed-Hessian Rao statistic against the chi-square is liberal with few subjects (about 0.11-0.12
  for one coefficient and 0.18-0.20 for two at 20 subjects), as #85 found, and is within about 0.065 of nominal only at
  100 subjects with rich sampling.
- The weighted reference lowers that size in every 20-subject cell but does not remove it: for two
  coefficients at 20 subjects it is still above 0.11. The reason is in the next table: the observed-Hessian
  statistic's offline 95% quantile is far above anything a rescaling of a chi-square gives, so what
  is wrong with it at small $n$ is its tail, not its scale.
- The Laplace expected statistic against the chi-square is closer to nominal (0.05-0.08 at 20
  subjects), and weighting it is conservative at 20 subjects with two coefficients (0.02-0.03), because
  a variance estimated from 20 subjects' efficient scores is itself noisy and skewed.
- The likelihood-ratio statistic against the chi-square is 0.048-0.091 at 20 subjects (one coefficient)
  and 0.082-0.087 (two); against the weights of the Laplace expected information it is 0.033-0.071 and
  0.043-0.054, which is the one place the weighted reference gives a clear finite-sample improvement.
  Against the observed-Hessian weights it is conservative (0.002-0.024), so the weights are not
  transferable between informations.
- From 100 subjects with rich sampling every reference is within about two standard errors of 0.05 and
  they cannot be told apart.

### 4c. Critical values against the offline simulation benchmark

For each cell the benchmark is the empirical 95% quantile of the statistic over the cell's 500
replicates (a simulation answer, kept only as a comparator; brackets are a bootstrap over replicates).
The weighted reference is a per-dataset critical value, so its median and inter-quartile range across
replicates are shown. "Covers it" is how often a replicate's own bootstrap interval of its critical
value contains the benchmark.

<!-- critical_k1:start -->
| cell | chi-square | benchmark, observed statistic | weighted median [IQR], observed | bootstrap interval covers it | benchmark, expected statistic | weighted median [IQR], expected | bootstrap interval covers it | benchmark, LR statistic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 subjects, sparse, omega small | 3.84 | 5.82 [4.89, 8.76] | 3.87 [2.98, 4.99] | 0.662 ± 0.022 (n=464) | 3.83 [3.26, 4.90] | 3.93 [3.04, 5.11] | 0.922 ± 0.012 (n=464) | 3.82 [3.38, 5.50] |
| 20 subjects, sparse, omega large | 3.84 | 6.87 [6.01, 8.12] | 3.71 [2.87, 4.75] | 0.481 ± 0.023 (n=493) | 4.35 [3.77, 4.96] | 3.68 [2.88, 4.90] | 0.855 ± 0.016 (n=496) | 4.54 [4.19, 5.36] |
| 20 subjects, rich, omega small | 3.84 | 7.79 [5.52, 9.81] | 3.90 [3.00, 5.01] | 0.426 ± 0.022 (n=495) | 4.38 [3.98, 5.27] | 3.98 [2.97, 5.20] | 0.861 ± 0.016 (n=496) | 4.89 [3.84, 5.99] |
| 20 subjects, rich, omega large | 3.84 | 7.43 [5.39, 9.24] | 3.80 [2.96, 5.03] | 0.422 ± 0.022 (n=500) | 4.33 [3.45, 4.80] | 3.82 [2.94, 5.16] | 0.870 ± 0.015 (n=500) | 4.78 [3.86, 5.47] |
| 50 subjects, sparse, omega small | 3.84 | 5.39 [4.40, 5.80] | 3.87 [3.25, 4.49] | 0.704 ± 0.021 (n=476) | 4.51 [3.63, 4.80] | 3.89 [3.28, 4.60] | 0.897 ± 0.014 (n=476) | 4.63 [3.75, 5.10] |
| 50 subjects, sparse, omega large | 3.84 | 4.75 [3.95, 6.08] | 3.79 [3.21, 4.56] | 0.808 ± 0.018 (n=496) | 3.98 [3.42, 4.49] | 3.90 [3.26, 4.70] | 0.921 ± 0.012 (n=496) | 4.15 [3.58, 5.20] |
| 50 subjects, rich, omega small | 3.84 | 4.60 [3.62, 5.57] | 3.88 [3.27, 4.58] | 0.866 ± 0.015 (n=500) | 3.78 [2.99, 4.45] | 3.94 [3.31, 4.68] | 0.976 ± 0.007 (n=500) | 4.04 [3.38, 4.73] |
| 50 subjects, rich, omega large | 3.84 | 3.95 [3.35, 5.11] | 3.85 [3.19, 4.58] | 0.940 ± 0.011 (n=500) | 3.71 [3.03, 4.24] | 3.93 [3.28, 4.72] | 0.964 ± 0.008 (n=500) | 3.53 [3.03, 4.45] |
| 100 subjects, sparse, omega small | 3.84 | 3.79 [3.43, 4.48] | 3.77 [3.32, 4.25] | 0.958 ± 0.009 (n=478) | 3.65 [3.06, 4.19] | 3.85 [3.37, 4.39] | 0.969 ± 0.008 (n=478) | 3.68 [3.25, 4.23] |
| 100 subjects, sparse, omega large | 3.84 | 4.68 [3.72, 5.06] | 3.77 [3.38, 4.34] | 0.802 ± 0.018 (n=496) | 4.23 [3.49, 4.62] | 3.82 [3.38, 4.38] | 0.915 ± 0.013 (n=496) | 4.37 [3.46, 4.68] |
| 100 subjects, rich, omega small | 3.84 | 3.73 [3.34, 4.55] | 3.80 [3.39, 4.34] | 0.972 ± 0.007 (n=500) | 3.69 [2.98, 4.15] | 3.89 [3.38, 4.34] | 0.982 ± 0.006 (n=500) | 3.54 [3.03, 4.26] |
| 100 subjects, rich, omega large | 3.84 | 4.40 [3.00, 4.93] | 3.83 [3.38, 4.28] | 0.870 ± 0.015 (n=500) | 4.03 [2.99, 4.36] | 3.83 [3.36, 4.39] | 0.936 ± 0.011 (n=500) | 4.12 [2.88, 4.58] |
<!-- critical_k1:end -->

<!-- critical_k2:start -->
| cell | chi-square | benchmark, observed statistic | weighted median [IQR], observed | bootstrap interval covers it | benchmark, expected statistic | weighted median [IQR], expected | bootstrap interval covers it | benchmark, LR statistic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 subjects, sparse, omega small | 5.99 | 15.45 [13.11, 24.84] | 6.47 [5.02, 8.35] | 0.289 ± 0.021 (n=460) | 6.85 [5.83, 7.49] | 6.16 [5.00, 8.12] | 0.920 ± 0.013 (n=464) | 6.88 [6.07, 7.76] |
| 20 subjects, sparse, omega large | 5.99 | 14.78 [12.27, 26.46] | 6.27 [4.93, 8.29] | 0.305 ± 0.021 (n=489) | 6.94 [5.87, 8.48] | 6.13 [4.80, 8.10] | 0.875 ± 0.015 (n=496) | 7.14 [6.60, 9.06] |
| 20 subjects, rich, omega small | 5.99 | 14.23 [11.19, 21.78] | 6.44 [4.90, 8.64] | 0.367 ± 0.022 (n=493) | 6.41 [5.58, 7.50] | 6.39 [5.12, 8.39] | 0.923 ± 0.012 (n=496) | 6.96 [6.30, 8.45] |
| 20 subjects, rich, omega large | 5.99 | 16.37 [11.29, 23.68] | 6.40 [4.85, 8.49] | 0.259 ± 0.020 (n=499) | 6.65 [5.80, 7.12] | 6.25 [4.89, 8.40] | 0.912 ± 0.013 (n=500) | 7.41 [6.18, 8.44] |
| 50 subjects, sparse, omega small | 5.99 | 7.96 [7.09, 9.29] | 6.06 [5.09, 7.28] | 0.786 ± 0.019 (n=476) | 6.40 [5.44, 6.73] | 6.05 [5.13, 7.54] | 0.937 ± 0.011 (n=476) | 6.36 [5.75, 7.26] |
| 50 subjects, sparse, omega large | 5.99 | 8.23 [7.04, 9.71] | 6.00 [4.99, 7.38] | 0.710 ± 0.020 (n=496) | 6.36 [5.57, 7.51] | 6.12 [5.04, 7.46] | 0.911 ± 0.013 (n=496) | 6.56 [5.74, 7.51] |
| 50 subjects, rich, omega small | 5.99 | 7.48 [6.74, 8.15] | 6.12 [5.12, 7.41] | 0.826 ± 0.017 (n=500) | 5.77 [5.19, 6.26] | 6.16 [5.14, 7.46] | 0.980 ± 0.006 (n=500) | 6.11 [5.61, 6.52] |
| 50 subjects, rich, omega large | 5.99 | 7.59 [6.63, 8.73] | 6.06 [5.16, 7.40] | 0.816 ± 0.017 (n=500) | 6.20 [5.12, 7.11] | 6.12 [5.12, 7.53] | 0.950 ± 0.010 (n=500) | 6.24 [5.43, 7.36] |
| 100 subjects, sparse, omega small | 5.99 | 7.31 [6.52, 8.01] | 5.92 [5.27, 6.80] | 0.812 ± 0.018 (n=478) | 6.51 [5.78, 7.19] | 6.03 [5.25, 7.09] | 0.895 ± 0.014 (n=478) | 6.57 [5.99, 7.21] |
| 100 subjects, sparse, omega large | 5.99 | 6.70 [6.25, 7.31] | 5.90 [5.21, 6.88] | 0.907 ± 0.013 (n=496) | 6.21 [5.36, 6.39] | 5.99 [5.23, 7.07] | 0.940 ± 0.011 (n=496) | 6.08 [5.68, 6.64] |
| 100 subjects, rich, omega small | 5.99 | 6.78 [5.52, 7.21] | 5.94 [5.25, 6.77] | 0.890 ± 0.014 (n=500) | 5.80 [4.77, 6.38] | 5.97 [5.28, 6.92] | 0.968 ± 0.008 (n=500) | 6.15 [5.12, 7.10] |
| 100 subjects, rich, omega large | 5.99 | 6.32 [5.33, 7.72] | 5.92 [5.16, 6.82] | 0.918 ± 0.012 (n=500) | 5.21 [4.78, 6.46] | 5.99 [5.21, 6.90] | 0.986 ± 0.005 (n=500) | 5.77 [4.76, 6.92] |
<!-- critical_k2:end -->

The weighted critical value is within about 25% of the benchmark of the Laplace expected
and likelihood-ratio statistics at 50 subjects and more, and far from the observed-Hessian benchmark
at 20 subjects (a factor of 1.5 to 2.6 above it), where its bootstrap interval covers the benchmark
in under 0.7 of the replicates and under half in most cells. The interval is an interval for the scale the weights estimate;
it cannot cover a tail they do not describe.

### 4d. Parameterization control

The same data fitted with clearance on its log chart (`CL_i = exp(LCL + ETA_CL)`, `LCL` a real fixed
effect) and screened again: the nuisance reparameterization leaves every statistic unchanged to
rounding, as the derivation says.

<!-- control:start -->
| pairs compared | pairs not compared | largest relative difference of a statistic |
|---:|---:|---:|
| 40 | 0 | 6.0e-12 |
<!-- control:end -->

### 4e. Cost

One thread, one dataset (median of five), the model above. The weighted reference reads what the
statistic already computed; its bootstrap resamples scores and solves nothing.

<!-- cost:start -->
| command | median seconds | median peak MB | runs |
|---|---:|---:|---:|
| null fit | 0.167 | 22.7 | 5 of 5 |
| screen observed chi square | 0.072 | 24.7 | 5 of 5 |
| screen observed weighted bootstrap | 0.085 | 24.8 | 5 of 5 |
| screen expected chi square | 0.402 | 37.7 | 5 of 5 |
| screen expected weighted bootstrap | 0.383 | 37.2 | 5 of 5 |
| screen observed and fit every candidate | 0.363 | 27.8 | 5 of 5 |
<!-- cost:end -->

A screen needs the null fit and no alternative fit; the weighted reference adds under 20% to it (the verify script's bound; timing varies between runs).
Fitting every candidate (the conventional control) is several times the screen on this model, and
the offline benchmark is hundreds of fits per cell.

## 5. Boundary and higher-order survey (RQ5; not built)

**Variance components on the boundary.** For one variance component the likelihood-ratio limit is the
half-half mixture $\tfrac12\chi^2_0 + \tfrac12\chi^2_1$ (critical value 2.71 at 0.05, not the chi-square's
3.84). For two diagonal variance components the mixture weights are the orthant probabilities of the
cone's Gaussian: with information correlation $r$ they are $\tfrac14 \pm \arcsin(r)/2\pi$ at the
extremes and one half in the middle, so they depend on the information. The table compares them with a
Monte Carlo cone projection (nonnegative least squares) and with the "50:50" mixture that is not
universal.

<!-- boundary:start -->
| information correlation | orthant weights (w0, w1, w2) | Monte Carlo weights | chi-bar-square critical | Monte Carlo critical | 1/2 : 1/2 mixture critical | chi-square(2) critical |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.250, 0.500, 0.250 | 0.251, 0.498, 0.250 | 4.231 | 4.203 | 5.138 | 5.991 |
| 0.5 | 0.333, 0.500, 0.167 | 0.333, 0.500, 0.167 | 3.820 | 3.838 | 5.138 | 5.991 |
| -0.5 | 0.167, 0.500, 0.333 | 0.167, 0.499, 0.334 | 4.577 | 4.580 | 5.138 | 5.991 |
| 0.9 | 0.428, 0.500, 0.072 | 0.429, 0.499, 0.072 | 3.245 | 3.235 | 5.138 | 5.991 |
<!-- boundary:end -->

Deterministic weights exist for one and two components; three and more need orthant probabilities
of a $q$-variate Gaussian (inexpensive Gaussian cone integration, not a closed form), and a
null with a variance at zero makes Omega's log-Cholesky coordinate undefined, so MANTRA has no point
at which to evaluate a boundary statistic today. Singular information, and parameters unidentified
under the null (a covariance with an unidentified correlation when a variance is zero), need their own
derivations (Baey, Cournede and Kuhn 2019) and are an explicit unsupported result here.

**Higher-order corrections.**

| method | what it requires | what MANTRA has | verdict |
|---|---|---|---|
| Bartlett correction of the LR statistic | the null expectation of $T_{\mathrm{LR}}$ to order $1/n$: third and fourth cumulants of the *marginal* score and mixed derivatives | conditional third- and fourth-order jets; no marginal cumulants, and the Laplace objective is not a likelihood whose cumulants those are | not available; needs marginal derivative machinery |
| Skovgaard / modified signed root (scalar $\psi$) | observed information, the expected information of the sample and its mixed score covariances, for the exact marginal likelihood | observed Laplace Hessian; the expected score covariances by Monte Carlo (declared draws) | possible for one tested coefficient, stochastic, and valid only for the exact marginal law (Guolo, Brazzale and Salvan 2006), not for a Laplace objective's shifted target |
| saddlepoint of a weighted chi-square | a cumulant generating function | exact for the quadratic form in section 2 (no gain: Ruben's series is already exact) | not needed |
| change the statistic (signed root, profile) vs change its threshold | different objects | only thresholds are prototyped here | stated, not built |

None of these distinguishes asymptotic calibration from finite-sample improvement without the offline
benchmark, which is why none is built.

## 6. Recommendation

- **Supported, opt-in:** `gate.reference: weighted_chi_square` for the information statistic of
  `mantra screen-covariates`, with the Laplace expected information, when the question is the scale of
  the statistic's variability and the design has at least 50 subjects. In that region it is
  indistinguishable from the chi-square in this study, which is itself a result: there is nothing to
  correct. It costs a few percent and no extra fit, and the report states what it does not repair.
- **Not supported as a default:** below about 50 subjects the weighted reference does not repair the
  observed-Hessian statistic (the problem is a tail, not a scale), conservatively over-corrects the
  expected statistic for two coefficients, and its bootstrap interval under-covers. The chi-square
  default stays. A threshold for the likelihood-ratio statistic needs the alternative fit for the
  statistic itself; the weights of the expected information improve its size at 20 subjects here, and
  the weights of the observed Hessian do not, so they are not interchangeable.
- **Further research:** a tail correction for the observed-Hessian statistic at small $n$ (a hypothesis, not
  shown here: a heavy right tail from an observed Hessian that is nearly singular at the null, which
  the unqualified rows of the denominator table are the visible part of), a small-sample reference for the robust statistic (a Hotelling-type
  scale), and the marginal derivative machinery that a Bartlett or Skovgaard correction needs.
- **No implementation:** boundary references (no point to evaluate; section 5) and higher-order
  corrections.

Defaults are unchanged until the owner decides this.

## Reproduction

```text
just critical-values          # on demand, about fifteen minutes, the full tier (this page)
just critical-values-smoke    # every commit: the smaller oracle and four replicates (README.smoke.md)
```

Prior art: Kent (1982), Davies (1980), Baey, Cournede and Kuhn (2019), Guolo, Brazzale and Salvan
(2006), Ogden (2017), Wahlby, Jonsson and Karlsson (2001).

<!-- evidence-tier: full -->
