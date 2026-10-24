# FREM recovery and the fixed-effect identity (issue #212)

A FREM model scores a subject's baseline covariates jointly with its responses through one joint
Gaussian block (`docs/frem.md`). This page is the simulation evidence for the baseline stage:
- parameter recovery through the workflow a user runs;
- the identity with a conventional fixed-effect model on complete data;
- the support matrix of the CLI;
- runtime and memory.

The exactness evidence (the joint likelihood against an independent oracle, the mutants, units,
derivatives) is [`exactness/README.md`](exactness/README.md).

`validation/scripts/frem_evidence.py` simulates every population with numpy from a known joint
model. The PK is a closed-form one-compartment oral model with combined error, and nothing of the
engine generates data. Each replicate then runs the workflow:
1. `mantra frem construct` from `fixtures/base.model.json` and `fixtures/construction.request.json`
   (weight log-transformed at 70 kg, age untransformed at 40 years, both associated with CL and V);
2. `mantra fit` (the default `Rtr`, with its default observed-Hessian uncertainty);
3. `mantra frem report`.

The truth is:
- `CL = 4`, `V = 20`, `Ka = 1.2`;
- standard deviations 0.3, 0.25 and 0.4 for the CL, V and Ka effects, 0.2 for log weight and 10
  years for age;
- correlations: CL with weight 0.6, V with weight 0.5, CL with age -0.3, weight with age 0.3,
  CL with V 0.2;
- covariate means 0.05 (log weight) and 3 years (age).

The estimands are:
- the fixed effects and the covariate means;
- the joint block's covariate cells;
- the mutually adjusted coefficients `B_all` and the remaining variances `V_all` (`B[ETA_CL,WT]`
  is per unit of log weight).

## Scenarios and tolerances

| scenario | sampling | covariate missingness | verdict |
|---|---|---|---|
| `rich_mcar` | 7 samples, 0.5 to 24 h | each covariate 20% missing completely at random | judged |
| `sparse_mcar` | 3 samples (1, 6, 24 h) | as above | judged |
| `rich_mar` | rich | age missing more often for low weights (logistic in log weight), weight always recorded: ignorable | judged |
| `rich_complete` | rich | none; the fixed-effect control is fitted too | judged |
| `stress_mnar` | rich | weight missing more often where it is high: not ignorable | reported only |
| `stress_skewed_age` | rich, 20% MCAR | age drawn from a shifted gamma with the Gaussian's mean and variance, so the joint model is misspecified | reported only |

The tolerances were declared before the run, in the script (`TOLERANCES`):
- a location estimand's relative bias within 10%, or its bias within two Monte Carlo standard
  errors;
- a variance's relative bias within 25%, or within two Monte Carlo standard errors;
- the delta-method 95% interval covering in 88% to 99% of replicates;
- at most 5% of fits failing.

A failed or unconverged fit stays in the counts. Every fit runs to at most 300 iterations. The
first full run used the CLI's default of 30, which stopped 19 of the 100 sparse fits short of
their optimum (one at a gradient norm of 8); those fits were no estimates, and that run is not
the one reported here. The stress cases show what FREM does not
promise: it protects against MNAR or a misspecified joint distribution no more than any
likelihood method does.

<!-- verdicts:start -->
Tolerances missed: sparse_mcar CL, sparse_mcar V, sparse_mcar B[ETA_V,WT], sparse_mcar V[ETA_CL], rich_complete B[ETA_V,WT].
<!-- verdicts:end -->

What the misses are:

- **`sparse_mcar`.** With three samples per subject, the Wald intervals of the fixed effects and of
  the variance-derived quantities undercover. Each estimand is unbiased within its tolerance; the
  delta-method standard errors are smaller than the replicates' spread, by about a quarter for
  `V[ETA_CL]` and `B[ETA_V,WT]`. That is the usual small-information behaviour of a Wald interval,
  and the report names it rather than widens it. The unconverged sparse fits are the design's:
  each is a subject whose conditional Hessian is nearly singular, named by the #271 audit, and the
  counts table sets them beside the base model without covariates fitted to the same replicates.
- **`rich_complete`'s `B[ETA_V,WT]`** covered in 84 of 100 replicates. A follow-up at 300
  replicates, run after the miss and labelled post hoc below, shows a mild undercoverage, not
  Monte Carlo noise: 90.7% for `B[ETA_V,WT]` and 91.3% for `V[ETA_CL]`, each about three Monte
  Carlo standard errors (1.3 points) below 95%, with relative bias under 3.5%. The delta-method
  standard error of a ratio of covariance entries at 100 subjects is smaller than the replicates'
  spread; the follow-up changes no verdict of the main run, and draw quantiles from `mantra
  uncertainty` are the report's alternative where a Wald interval is not trusted.

<!-- follow_up:start -->
Post hoc: `rich_complete` at 300 replicates (the first 100 are the main run's), revision `01ba1c810b96`, 0 failed, 0 unconverged.

| estimand | truth | relative bias | 95% coverage | replicates |
|---|---:|---:|---:|---:|
| CL | 4 | 0.004 | 0.943 | 300 |
| V | 20 | 0.000 | 0.957 | 300 |
| B[ETA_CL,WT] | 1.137 | -0.004 | 0.927 | 300 |
| B[ETA_CL,AGE] | -0.01582 | 0.002 | 0.950 | 300 |
| B[ETA_V,WT] | 0.6868 | 0.028 | 0.907 | 300 |
| V[ETA_CL] | 0.03481 | -0.032 | 0.913 | 300 |
<!-- follow_up:end -->

<!-- counts:start -->
| scenario | replicates | failed | unconverged | base model unconverged | stress |
|---|---:|---:|---:|---:|---:|
| rich_mcar | 100 | 0 | 0 | 0 |  |
| sparse_mcar | 100 | 0 | 9 | 27 |  |
| rich_mar | 100 | 0 | 0 | 0 |  |
| rich_complete | 100 | 0 | 0 | 0 |  |
| stress_mnar | 100 | 0 | 0 | 0 | yes |
| stress_skewed_age | 100 | 0 | 0 | 0 | yes |
<!-- counts:end -->

## Recovery

<!-- recovery:start -->
| scenario | estimand | truth | mean | relative bias | RMSE | 95% coverage | verdict |
|---|---|---:|---:|---:|---:|---:|---:|
| rich_mcar | CL | 4 | 4.002 | 0.000 | 0.117 | 0.99 | ok |
| rich_mcar | V | 20 | 20.04 | 0.002 | 0.63 | 0.91 | ok |
| rich_mcar | Ka | 1.2 | 1.199 | -0.000 | 0.054 |  | ok |
| rich_mcar | MU_WT | 0.05 | 0.05198 | 0.040 | 0.0229 |  | ok |
| rich_mcar | MU_AGE | 3 | 2.972 | -0.009 | 0.986 |  | ok |
| rich_mcar | B[ETA_CL,WT] | 1.137 | 1.135 | -0.002 | 0.121 | 0.94 | ok |
| rich_mcar | B[ETA_CL,AGE] | -0.01582 | -0.01561 | 0.013 | 0.00244 | 0.93 | ok |
| rich_mcar | B[ETA_V,WT] | 0.6868 | 0.6851 | -0.002 | 0.136 | 0.94 | ok |
| rich_mcar | B[ETA_V,AGE] | -0.004121 | -0.004049 | 0.018 | 0.00285 |  | ok |
| rich_mcar | frem_covariance[Z_WT,ETA_CL] | 0.036 | 0.03475 | -0.035 | 0.00741 |  | ok |
| rich_mcar | V[ETA_CL] | 0.03481 | 0.03271 | -0.061 | 0.00671 | 0.88 | ok |
| rich_mcar | V[ETA_V] | 0.04533 | 0.04377 | -0.034 | 0.00773 |  | ok |
| rich_mcar | omega_variance[ETA_CL] | 0.09 | 0.08681 | -0.035 | 0.0126 |  | ok |
| rich_mcar | omega_variance[ETA_V] | 0.0625 | 0.06168 | -0.013 | 0.0097 |  | ok |
| rich_mcar | frem_variance[Z_WT] | 0.04 | 0.03823 | -0.044 | 0.00601 |  | ok |
| rich_mcar | frem_variance[Z_AGE] | 100 | 96.27 | -0.037 | 14.8 |  | ok |
| sparse_mcar | CL | 4 | 4 | 0.000 | 0.12 | 0.86 | MISSED |
| sparse_mcar | V | 20 | 19.88 | -0.006 | 0.749 | 0.85 | MISSED |
| sparse_mcar | Ka | 1.2 | 1.182 | -0.015 | 0.0868 |  | ok |
| sparse_mcar | MU_WT | 0.05 | 0.04935 | -0.013 | 0.0211 |  | ok |
| sparse_mcar | MU_AGE | 3 | 2.941 | -0.020 | 0.959 |  | ok |
| sparse_mcar | B[ETA_CL,WT] | 1.137 | 1.168 | 0.027 | 0.113 | 0.93 | ok |
| sparse_mcar | B[ETA_CL,AGE] | -0.01582 | -0.016 | -0.011 | 0.00233 | 0.92 | ok |
| sparse_mcar | B[ETA_V,WT] | 0.6868 | 0.6695 | -0.025 | 0.185 | 0.83 | MISSED |
| sparse_mcar | B[ETA_V,AGE] | -0.004121 | -0.003469 | 0.158 | 0.00364 |  | ok |
| sparse_mcar | frem_covariance[Z_WT,ETA_CL] | 0.036 | 0.036 | -0.000 | 0.00654 |  | ok |
| sparse_mcar | V[ETA_CL] | 0.03481 | 0.0307 | -0.118 | 0.01 | 0.77 | MISSED |
| sparse_mcar | V[ETA_V] | 0.04533 | 0.04188 | -0.076 | 0.0128 |  | ok |
| sparse_mcar | omega_variance[ETA_CL] | 0.09 | 0.08766 | -0.026 | 0.0142 |  | ok |
| sparse_mcar | omega_variance[ETA_V] | 0.0625 | 0.05991 | -0.041 | 0.0147 |  | ok |
| sparse_mcar | frem_variance[Z_WT] | 0.04 | 0.03914 | -0.022 | 0.00534 |  | ok |
| sparse_mcar | frem_variance[Z_AGE] | 100 | 99.56 | -0.004 | 14.5 |  | ok |
| rich_mar | CL | 4 | 3.995 | -0.001 | 0.127 | 0.95 | ok |
| rich_mar | V | 20 | 20 | 0.000 | 0.572 | 0.94 | ok |
| rich_mar | Ka | 1.2 | 1.205 | 0.004 | 0.0515 |  | ok |
| rich_mar | MU_WT | 0.05 | 0.04891 | -0.022 | 0.0193 |  | ok |
| rich_mar | MU_AGE | 3 | 2.907 | -0.031 | 1.18 |  | ok |
| rich_mar | B[ETA_CL,WT] | 1.137 | 1.144 | 0.006 | 0.104 | 0.98 | ok |
| rich_mar | B[ETA_CL,AGE] | -0.01582 | -0.0157 | 0.008 | 0.00179 | 0.98 | ok |
| rich_mar | B[ETA_V,WT] | 0.6868 | 0.7069 | 0.029 | 0.115 | 0.97 | ok |
| rich_mar | B[ETA_V,AGE] | -0.004121 | -0.004473 | -0.085 | 0.00298 |  | ok |
| rich_mar | frem_covariance[Z_WT,ETA_CL] | 0.036 | 0.0368 | 0.022 | 0.00696 |  | ok |
| rich_mar | V[ETA_CL] | 0.03481 | 0.03411 | -0.020 | 0.00537 | 0.92 | ok |
| rich_mar | V[ETA_V] | 0.04533 | 0.04296 | -0.052 | 0.00947 |  | ok |
| rich_mar | omega_variance[ETA_CL] | 0.09 | 0.09052 | 0.006 | 0.0115 |  | ok |
| rich_mar | omega_variance[ETA_V] | 0.0625 | 0.06253 | 0.001 | 0.0119 |  | ok |
| rich_mar | frem_variance[Z_WT] | 0.04 | 0.04023 | 0.006 | 0.00612 |  | ok |
| rich_mar | frem_variance[Z_AGE] | 100 | 98.46 | -0.015 | 15.7 |  | ok |
| rich_complete | CL | 4 | 4.023 | 0.006 | 0.121 | 0.95 | ok |
| rich_complete | V | 20 | 20.02 | 0.001 | 0.486 | 0.97 | ok |
| rich_complete | Ka | 1.2 | 1.199 | -0.001 | 0.0469 |  | ok |
| rich_complete | MU_WT | 0.05 | 0.05173 | 0.035 | 0.0181 |  | ok |
| rich_complete | MU_AGE | 3 | 2.968 | -0.011 | 0.95 |  | ok |
| rich_complete | B[ETA_CL,WT] | 1.137 | 1.138 | 0.000 | 0.109 | 0.93 | ok |
| rich_complete | B[ETA_CL,AGE] | -0.01582 | -0.01589 | -0.004 | 0.00228 | 0.92 | ok |
| rich_complete | B[ETA_V,WT] | 0.6868 | 0.7142 | 0.040 | 0.159 | 0.84 | MISSED |
| rich_complete | B[ETA_V,AGE] | -0.004121 | -0.004433 | -0.076 | 0.00254 |  | ok |
| rich_complete | frem_covariance[Z_WT,ETA_CL] | 0.036 | 0.03561 | -0.011 | 0.00689 |  | ok |
| rich_complete | V[ETA_CL] | 0.03481 | 0.03342 | -0.040 | 0.00548 | 0.90 | ok |
| rich_complete | V[ETA_V] | 0.04533 | 0.04463 | -0.015 | 0.00702 |  | ok |
| rich_complete | omega_variance[ETA_CL] | 0.09 | 0.08858 | -0.016 | 0.0131 |  | ok |
| rich_complete | omega_variance[ETA_V] | 0.0625 | 0.06451 | 0.032 | 0.0125 |  | ok |
| rich_complete | frem_variance[Z_WT] | 0.04 | 0.03949 | -0.013 | 0.00546 |  | ok |
| rich_complete | frem_variance[Z_AGE] | 100 | 97.32 | -0.027 | 14.3 |  | ok |
| stress_mnar | CL | 4 | 3.999 | -0.000 | 0.118 | 0.95 |  |
| stress_mnar | V | 20 | 19.96 | -0.002 | 0.53 | 0.94 |  |
| stress_mnar | Ka | 1.2 | 1.206 | 0.005 | 0.0542 |  |  |
| stress_mnar | MU_WT | 0.05 | 0.02788 | -0.442 | 0.0301 |  |  |
| stress_mnar | MU_AGE | 3 | 2.975 | -0.008 | 1.02 |  |  |
| stress_mnar | B[ETA_CL,WT] | 1.137 | 1.191 | 0.047 | 0.135 | 0.93 |  |
| stress_mnar | B[ETA_CL,AGE] | -0.01582 | -0.01545 | 0.024 | 0.00239 | 0.94 |  |
| stress_mnar | B[ETA_V,WT] | 0.6868 | 0.7236 | 0.054 | 0.139 | 0.92 |  |
| stress_mnar | B[ETA_V,AGE] | -0.004121 | -0.00408 | 0.010 | 0.00245 |  |  |
| stress_mnar | frem_covariance[Z_WT,ETA_CL] | 0.036 | 0.03384 | -0.060 | 0.0061 |  |  |
| stress_mnar | V[ETA_CL] | 0.03481 | 0.03531 | 0.014 | 0.0062 | 0.92 |  |
| stress_mnar | V[ETA_V] | 0.04533 | 0.04328 | -0.045 | 0.00811 |  |  |
| stress_mnar | omega_variance[ETA_CL] | 0.09 | 0.08985 | -0.002 | 0.0126 |  |  |
| stress_mnar | omega_variance[ETA_V] | 0.0625 | 0.06141 | -0.017 | 0.00903 |  |  |
| stress_mnar | frem_variance[Z_WT] | 0.04 | 0.03554 | -0.111 | 0.0071 |  |  |
| stress_mnar | frem_variance[Z_AGE] | 100 | 98.32 | -0.017 | 14.8 |  |  |
| stress_skewed_age | CL | 4 | 4.01 | 0.002 | 0.115 | 0.96 |  |
| stress_skewed_age | V | 20 | 20.1 | 0.005 | 0.533 | 0.93 |  |
| stress_skewed_age | Ka | 1.2 | 1.2 | -0.000 | 0.0517 |  |  |
| stress_skewed_age | MU_WT | 0.05 | 0.05259 | 0.052 | 0.0225 |  |  |
| stress_skewed_age | MU_AGE | 3 | 2.958 | -0.014 | 0.355 |  |  |
| stress_skewed_age | B[ETA_CL,WT] | 1.137 | 1.112 | -0.022 | 0.125 | 0.91 |  |
| stress_skewed_age | B[ETA_CL,AGE] | -0.01582 | -0.01499 | 0.053 | 0.00292 | 0.90 |  |
| stress_skewed_age | B[ETA_V,WT] | 0.6868 | 0.6712 | -0.023 | 0.127 | 0.96 |  |
| stress_skewed_age | B[ETA_V,AGE] | -0.004121 | -0.003862 | 0.063 | 0.00264 |  |  |
| stress_skewed_age | frem_covariance[Z_WT,ETA_CL] | 0.036 | 0.03706 | 0.029 | 0.00833 |  |  |
| stress_skewed_age | V[ETA_CL] | 0.03481 | 0.03553 | 0.020 | 0.007 | 0.94 |  |
| stress_skewed_age | V[ETA_V] | 0.04533 | 0.04263 | -0.060 | 0.00832 |  |  |
| stress_skewed_age | omega_variance[ETA_CL] | 0.09 | 0.09022 | 0.002 | 0.0136 |  |  |
| stress_skewed_age | omega_variance[ETA_V] | 0.0625 | 0.06067 | -0.029 | 0.00993 |  |  |
| stress_skewed_age | frem_variance[Z_WT] | 0.04 | 0.04078 | 0.020 | 0.00687 |  |  |
| stress_skewed_age | frem_variance[Z_AGE] | 100 | 96.75 | -0.032 | 8.81 |  |  |
<!-- recovery:end -->

<!-- figures:start -->
![Relative bias per estimand](assets/recovery_bias.png)

![Coverage of the 95% intervals](assets/recovery_coverage.png)

![One replicate's CL contrasts](assets/forest.png)

| contrast | CL ratio | 95% interval |
|---|---:|---:|
| WT 54.89 (alone) | 0.822 | 0.776 to 0.871 |
| WT 99.85 (alone) | 1.331 | 1.224 to 1.448 |
| AGE 27.9 (alone) | 1.091 | 1.018 to 1.169 |
| AGE 61.21 (alone) | 0.858 | 0.760 to 0.968 |
| WT 54.89 (adjusted) | 0.769 | 0.729 to 0.811 |
| WT 99.85 (adjusted) | 1.467 | 1.357 to 1.586 |
| AGE 27.9 (adjusted) | 1.196 | 1.136 to 1.259 |
| AGE 61.21 (adjusted) | 0.731 | 0.668 to 0.799 |
<!-- figures:end -->

## The fixed-effect identity on complete data

With every covariate observed, FREM's likelihood factorizes: `p(y, c) = p(c) p(y | c)`. The
response factor is a conventional model, `CL = CL' exp(b_WT z_WT + b_AGE z_AGE + eta)` with
`eta ~ N(0, V)`, and the reparameterization between the two is one to one. Laplace is invariant to
translating the latent. So FREM's `B_all` and `V_all` must be that model's fitted `b` and IIV, and
FREM's objective must be the control's plus the covariate density at its own maximum (the sample
moments of the recorded coordinates, with the log-Jacobian of the recorded weights). The control
is fitted on the same data with the same response structure.

<!-- ffem:start -->
| scenario | control fits converged | largest \|b - B_all\| | largest \|omega - V_all\| | largest \|FREM - (FFEM + covariate density)\| |
|---|---:|---:|---:|---:|
| rich_complete | 100 of 100 | 3.8e-06 | 5.4e-08 | 5.8e-06 |
<!-- ffem:end -->

## Support matrix

Every command was run once on a FREM model. A command not taught the joint objective refuses the
model by name; none runs the response model alone.

<!-- support:start -->
| command | outcome |
|---|---|
| `evaluate-population` | runs |
| `fit` | runs |
| `information --kind population_observed_hessian` | runs |
| `information` | refused by name |
| `simulate` | refused by name |
| `diagnostics` | refused by name |
| `geometry` | refused by name |
| `laplace-adequacy` | refused by name |
| `decode` | refused by name |
| `classify` | refused by name |
| `inspect-occasions` | refused by name |
| `fit-occasion` | refused by name |
| `fit-group` | refused by name |
| `fit-group-occasion` | refused by name |
| `metrics` | refused by name |
| `outputs` | refused by name |
| `design` | refused by name |
| `design-sampling` | refused by name |
| `explore-sensitivity` | refused by name |
| `identifiability --request` | refused by name |
| `screen-models --request` | refused by name |
| `inspect-model` | runs |
| `frem simulate --experiment joint` | runs |
<!-- support:end -->

## Runtime and memory

The wall time and peak resident memory of `mantra fit` are recorded on the FREM package and on
the base model, for the same data.

<!-- runtime:start -->
| scenario | FREM fit (s, median) | base fit (s, median) | FREM peak RSS (MB) | base peak RSS (MB) |
|---|---:|---:|---:|---:|
| rich_mcar | 2.34 | 1.19 | 37 | 30 |
| sparse_mcar | 1.83 | 1.65 | 36 | 29 |
| rich_mar | 1.62 | 0.982 | 38 | 31 |
| rich_complete | 1.95 | 1.13 | 37 | 30 |
| stress_mnar | 2.17 | 1.28 | 37 | 30 |
| stress_skewed_age | 2.13 | 1.21 | 37 | 30 |
<!-- runtime:end -->

## What is not here

- **The Pharmpy comparison** is `just frem-pharmpy`, on demand
  ([`pharmpy/README.md`](pharmpy/README.md)).
- **No small-residual construction is used.** The issue asks for its limit to be tested only
  where a NONMEM-style construction (covariates as observations with a small fixed residual
  error) is used. MANTRA scores the covariates exactly, and the Pharmpy comparison feeds MANTRA's
  fitted joint block to Pharmpy's post-processing, so no such construction enters any number
  here.

<!-- evidence-tier: full -->
