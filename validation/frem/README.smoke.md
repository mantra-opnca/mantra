# FREM recovery and the fixed-effect identity (issue #212)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just frem-recovery`; a smoke run never writes it.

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

<!-- recovery:start -->
| scenario | estimand | truth | mean | relative bias | RMSE | 95% coverage | verdict |
|---|---|---:|---:|---:|---:|---:|---:|
| rich_mcar | CL | 4 | 4.003 | 0.001 | 0.0863 | 1.00 |  |
| rich_mcar | V | 20 | 20.35 | 0.017 | 0.505 | 1.00 |  |
| rich_mcar | Ka | 1.2 | 1.202 | 0.002 | 0.0286 |  |  |
| rich_mcar | MU_WT | 0.05 | 0.04645 | -0.071 | 0.0197 |  |  |
| rich_mcar | MU_AGE | 3 | 2.648 | -0.117 | 0.725 |  |  |
| rich_mcar | B[ETA_CL,WT] | 1.137 | 1.025 | -0.099 | 0.201 | 0.67 |  |
| rich_mcar | B[ETA_CL,AGE] | -0.01582 | -0.01513 | 0.044 | 0.00434 | 0.67 |  |
| rich_mcar | B[ETA_V,WT] | 0.6868 | 0.6169 | -0.102 | 0.175 | 1.00 |  |
| rich_mcar | B[ETA_V,AGE] | -0.004121 | -0.006035 | -0.465 | 0.00428 |  |  |
| rich_mcar | frem_covariance[Z_WT,ETA_CL] | 0.036 | 0.02861 | -0.205 | 0.00949 |  |  |
| rich_mcar | V[ETA_CL] | 0.03481 | 0.02729 | -0.216 | 0.00853 | 0.67 |  |
| rich_mcar | V[ETA_V] | 0.04533 | 0.04093 | -0.097 | 0.0078 |  |  |
| rich_mcar | omega_variance[ETA_CL] | 0.09 | 0.07072 | -0.214 | 0.0284 |  |  |
| rich_mcar | omega_variance[ETA_V] | 0.0625 | 0.05467 | -0.125 | 0.00887 |  |  |
| rich_mcar | frem_variance[Z_WT] | 0.04 | 0.0339 | -0.152 | 0.00618 |  |  |
| rich_mcar | frem_variance[Z_AGE] | 100 | 84.64 | -0.154 | 18.8 |  |  |
| rich_complete | CL | 4 | 3.947 | -0.013 | 0.0535 | 1.00 |  |
| rich_complete | V | 20 | 19.62 | -0.019 | 0.41 | 1.00 |  |
| rich_complete | Ka | 1.2 | 1.226 | 0.021 | 0.0548 |  |  |
| rich_complete | MU_WT | 0.05 | 0.03174 | -0.365 | 0.0311 |  |  |
| rich_complete | MU_AGE | 3 | 3.273 | 0.091 | 0.642 |  |  |
| rich_complete | B[ETA_CL,WT] | 1.137 | 1.249 | 0.098 | 0.138 | 1.00 |  |
| rich_complete | B[ETA_CL,AGE] | -0.01582 | -0.01642 | -0.038 | 0.00184 | 1.00 |  |
| rich_complete | B[ETA_V,WT] | 0.6868 | 0.6975 | 0.016 | 0.181 | 1.00 |  |
| rich_complete | B[ETA_V,AGE] | -0.004121 | -0.003577 | 0.132 | 0.00257 |  |  |
| rich_complete | frem_covariance[Z_WT,ETA_CL] | 0.036 | 0.03923 | 0.090 | 0.00451 |  |  |
| rich_complete | V[ETA_CL] | 0.03481 | 0.0317 | -0.089 | 0.00481 | 1.00 |  |
| rich_complete | V[ETA_V] | 0.04533 | 0.0467 | 0.030 | 0.00253 |  |  |
| rich_complete | omega_variance[ETA_CL] | 0.09 | 0.0974 | 0.082 | 0.0121 |  |  |
| rich_complete | omega_variance[ETA_V] | 0.0625 | 0.06622 | 0.060 | 0.012 |  |  |
| rich_complete | frem_variance[Z_WT] | 0.04 | 0.03734 | -0.067 | 0.00573 |  |  |
| rich_complete | frem_variance[Z_AGE] | 100 | 93.85 | -0.062 | 9.33 |  |  |
<!-- recovery:end -->

<!-- counts:start -->
| scenario | replicates | failed | unconverged | base model unconverged | stress |
|---|---:|---:|---:|---:|---:|
| rich_mcar | 3 | 0 | 0 | 0 |  |
| rich_complete | 3 | 0 | 0 | 0 |  |
<!-- counts:end -->

<!-- ffem:start -->
| scenario | control fits converged | largest \|b - B_all\| | largest \|omega - V_all\| | largest \|FREM - (FFEM + covariate density)\| |
|---|---:|---:|---:|---:|
| rich_complete | 3 of 3 | 2.4e-07 | 8.2e-09 | 2e-07 |
<!-- ffem:end -->

<!-- runtime:start -->
| scenario | FREM fit (s, median) | base fit (s, median) | FREM peak RSS (MB) | base peak RSS (MB) |
|---|---:|---:|---:|---:|
| rich_mcar | 0.944 | 0.362 | 35 | 28 |
| rich_complete | 0.861 | 0.355 | 35 | 28 |
<!-- runtime:end -->

<!-- figures:start -->
![Relative bias per estimand](assets/recovery_bias-smoke.png)

![Coverage of the 95% intervals](assets/recovery_coverage-smoke.png)

![One replicate's CL contrasts](assets/forest-smoke.png)

| contrast | CL ratio | 95% interval |
|---|---:|---:|
| WT 50.34 (alone) | 0.763 | 0.693 to 0.839 |
| WT 97.06 (alone) | 1.308 | 1.190 to 1.437 |
| AGE 29.27 (alone) | 1.075 | 0.997 to 1.159 |
| AGE 58.55 (alone) | 0.883 | 0.774 to 1.006 |
| WT 50.34 (adjusted) | 0.688 | 0.632 to 0.748 |
| WT 97.06 (adjusted) | 1.449 | 1.334 to 1.575 |
| AGE 29.27 (adjusted) | 1.185 | 1.122 to 1.251 |
| AGE 58.55 (adjusted) | 0.746 | 0.679 to 0.819 |
<!-- figures:end -->

<!-- evidence-tier: smoke -->
