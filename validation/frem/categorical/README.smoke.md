# Categorical FREM covariates: recovery against naive controls (issue #302)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just frem-categorical-recovery`; a smoke run never writes it.

<!-- recovery:start -->
| model | estimand | truth | mean | relative bias | RMSE | 95% coverage | verdict |
|---|---|---:|---:|---:|---:|---:|---:|
| general location | shift[ETA_CL,B] | 0.25 | 0.316 | 0.264 | 0.0869 | 0.50 |  |
| general location | shift[ETA_V,B] | 0 | 0.02234 |  | 0.0226 | 1.00 |  |
| general location | shift[Z_WT,B] | -0.1 | -0.06833 | 0.317 | 0.0692 | 0.50 |  |
| general location | adjusted[ETA_CL,B\|WT] | 0.34 | 0.3849 | 0.132 | 0.0453 | 1.00 |  |
| general location | shift[ETA_CL,A] | -0.2 | -0.1459 | 0.270 | 0.0657 | 1.00 |  |
| general location | shift[ETA_V,A] | 0.15 | 0.1604 | 0.070 | 0.0455 | 1.00 |  |
| general location | shift[Z_WT,A] | -0.15 | -0.1132 | 0.245 | 0.0892 | 0.50 |  |
| general location | adjusted[ETA_CL,A\|WT] | -0.065 | -0.03278 | 0.496 | 0.0566 | 1.00 |  |
| general location | shift[ETA_CL,O] | 0.4 | 0.4897 | 0.224 | 0.108 | 1.00 |  |
| general location | shift[ETA_V,O] | -0.1 | -0.06919 | 0.308 | 0.0539 | 1.00 |  |
| general location | shift[Z_WT,O] | 0.05 | 0.09949 | 0.990 | 0.0495 | 1.00 |  |
| general location | adjusted[ETA_CL,O\|WT] | 0.355 | 0.3938 | 0.109 | 0.0683 | 1.00 |  |
| general location | probability[W] | 0.5 | 0.5213 | 0.043 | 0.0242 | 1.00 |  |
| general location | probability[B] | 0.3 | 0.2999 | -0.000 | 0.0183 | 1.00 |  |
| general location | probability[A] | 0.15 | 0.1266 | -0.156 | 0.0297 | 1.00 |  |
| general location | probability[O] | 0.05 | 0.05213 | 0.043 | 0.0117 | 1.00 |  |
| general location | coefficient[ETA_CL,WT] | 0.9 | 0.9645 | 0.072 | 0.0808 | 1.00 |  |
| Gaussian dummies | adjusted[ETA_CL,B\|WT] | 0.34 | 0.3794 | 0.116 | 0.0404 | 1.00 |  |
| Gaussian dummies | adjusted[ETA_CL,A\|WT] | -0.065 | -0.03014 | 0.536 | 0.0617 | 1.00 |  |
| Gaussian dummies | adjusted[ETA_CL,O\|WT] | 0.355 | 0.3968 | 0.118 | 0.0743 | 1.00 |  |
| per-dummy thresholds | shift[ETA_CL,B] | 0.25 | 0.2999 | 0.199 | 0.0697 | 0.50 |  |
| per-dummy thresholds | shift[ETA_CL,A] | -0.2 | -0.2877 | -0.438 | 0.0903 | 1.00 |  |
| per-dummy thresholds | shift[ETA_CL,O] | 0.4 | 0.4044 | 0.011 | 0.0973 | 1.00 |  |
| threshold model | threshold[1] | -0.5 | -0.5548 | -0.110 | 0.0749 | 1.00 |  |
| threshold model | threshold[2] | 0.8 | 0.7414 | -0.073 | 0.0759 | 1.00 |  |
| threshold model | probability[mild] | 0.339 | 0.3227 | -0.048 | 0.0195 | 1.00 |  |
| threshold model | probability[moderate] | 0.4078 | 0.4086 | 0.002 | 0.00809 | 1.00 |  |
| threshold model | probability[severe] | 0.2532 | 0.2687 | 0.061 | 0.0243 | 1.00 |  |
| threshold model | contrast[ETA_CL,moderate] | 0.1783 | 0.1758 | -0.014 | 0.00674 | 1.00 |  |
| threshold model | contrast[ETA_CL,severe] | 0.3503 | 0.3478 | -0.007 | 0.0146 | 1.00 |  |
<!-- recovery:end -->

<!-- counts:start -->
| model | replicates | refused (sparse cell) | failed | unconverged |
|---|---:|---:|---:|---:|
| general location | 2 | 0 | 0 | 0 |
| Gaussian dummies | 2 | 0 | 0 | 0 |
| per-dummy thresholds | 2 | 0 | 0 | 0 |
| threshold model | 2 | 0 | 0 | 0 |
<!-- counts:end -->

<!-- impossible:start -->
| model | mean probability of two levels at once | replicates |
|---|---:|---:|
| general location | 0 (its cells are the only outcomes) |  |
| Gaussian dummies (rounded at one half) | 0.0316 | 2 |
| per-dummy thresholds (independent marginals) | 0.0551 | 2 |
<!-- impossible:end -->

<!-- draws:start -->
| level | probability | mean drawn proportion (every subject) | binomial 95% coverage |
|---|---:|---:|---:|
| W | 0.5 | 0.51 | 1.00 |
| B | 0.3 | 0.316 | 1.00 |
| A | 0.15 | 0.118 | 0.50 |
| O | 0.05 | 0.056 | 1.00 |
<!-- draws:end -->

<!-- figures:start -->
![Level contrasts and impossible mass](assets/recovery-smoke.png)
<!-- figures:end -->

<!-- evidence-tier: smoke -->
