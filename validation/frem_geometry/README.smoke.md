# FREM association geometry and observed-data information (issue #213)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just frem-geometry-study`; a smoke run never writes it.

<!-- counts:start -->
| cell | design | joint covariance | covariate mask | residual SD | planned | outcomes | converged | Laplace Hessian positive definite | exact information positive definite | near-singular joint covariance | stress |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rich_complete | rich | moderate | none | 0.15 | 2 | 2 ok | 2 | 2 | 2 | 0 |  |
| sparse_masked | sparse | moderate | fixed | 0.15 | 2 | 2 ok | 2 | 2 | 2 | 0 |  |
<!-- counts:end -->

<!-- association:start -->
| cell | summary (nats) | truth | mean estimate | median estimate | empirical SD | mean delta-method SE | covered, Laplace | covered, Laplace, log scale | covered, exact | covered, exact, log scale |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rich_complete | A[WT] | 0.3571 | 0.4295 | 0.4295 | 0.038 | 0.129 | 2/2 | 2/2 | 2/2 | 2/2 |
| rich_complete | A[AGE] | 0.0492 | 0.0332 | 0.0332 | 0.044 | 0.033 | 1/2 | 2/2 | 1/2 | 2/2 |
| rich_complete | A[WT+AGE] | 0.6758 | 0.6653 | 0.6653 | 0.006 | 0.152 | 2/2 | 2/2 | 2/2 | 2/2 |
| rich_complete | A[AGE\|WT] | 0.3187 | 0.2358 | 0.2358 | 0.044 | 0.104 | 2/2 | 2/2 | 2/2 | 2/2 |
| rich_complete | A[WT\|AGE] | 0.6266 | 0.6321 | 0.6321 | 0.050 | 0.147 | 2/2 | 2/2 | 2/2 | 2/2 |
| sparse_masked | A[WT] | 0.3571 | 0.4842 | 0.4842 | 0.262 | 0.205 | 2/2 | 2/2 | 2/2 | 2/2 |
| sparse_masked | A[AGE] | 0.0492 | 0.0356 | 0.0356 | 0.050 | 0.039 | 1/2 | 2/2 | 1/2 | 2/2 |
| sparse_masked | A[WT+AGE] | 0.6758 | 0.7164 | 0.7164 | 0.341 | 0.326 | 2/2 | 2/2 | 2/2 | 2/2 |
| sparse_masked | A[AGE\|WT] | 0.3187 | 0.2323 | 0.2323 | 0.079 | 0.216 | 2/2 | 2/2 | 2/2 | 2/2 |
| sparse_masked | A[WT\|AGE] | 0.6266 | 0.6808 | 0.6808 | 0.291 | 0.322 | 2/2 | 2/2 | 2/2 | 2/2 |
<!-- association:end -->

<!-- conditional:start -->
| cell | quantity | truth | mean estimate | empirical SD | mean delta-method SE | covered, Laplace | covered, exact |
|---|---|---:|---:|---:|---:|---:|---:|
| rich_complete | B[ETA_CL,WT\|WT+AGE] | 1.137 | 1.21 | 0.284 | 0.146 | 2/2 | 2/2 |
| rich_complete | B[ETA_CL,AGE\|WT+AGE] | -0.01582 | -0.01343 | 0.000137 | 0.00322 | 2/2 | 2/2 |
| rich_complete | B[ETA_V,WT\|WT+AGE] | 0.6868 | 0.6045 | 0.269 | 0.188 | 2/2 | 2/2 |
| rich_complete | B[ETA_V,AGE\|WT+AGE] | -0.004121 | -0.002509 | 0.00921 | 0.00416 | 1/2 | 1/2 |
| rich_complete | V[ETA_CL\|WT+AGE] | 0.03481 | 0.0288 | 0.00101 | 0.00716 | 2/2 | 2/2 |
| rich_complete | V[ETA_V\|WT+AGE] | 0.04533 | 0.04838 | 0.0054 | 0.012 | 2/2 | 2/2 |
| rich_complete | R2[ETA_CL\|WT+AGE] | 0.6132 | 0.6619 | 0.041 | 0.0916 | 2/2 | 2/2 |
| rich_complete | R2[ETA_V\|WT+AGE] | 0.2747 | 0.2611 | 0.161 | 0.118 | 2/2 | 2/2 |
| sparse_masked | B[ETA_CL,WT\|WT+AGE] | 1.137 | 1.221 | 0.0943 | 0.231 | 2/2 | 2/2 |
| sparse_masked | B[ETA_CL,AGE\|WT+AGE] | -0.01582 | -0.0131 | 0.00137 | 0.00569 | 2/2 | 2/2 |
| sparse_masked | B[ETA_V,WT\|WT+AGE] | 0.6868 | 0.7366 | 0.0134 | 0.243 | 2/2 | 2/2 |
| sparse_masked | B[ETA_V,AGE\|WT+AGE] | -0.004121 | -0.005719 | 0.00509 | 0.00627 | 2/2 | 2/2 |
| sparse_masked | V[ETA_CL\|WT+AGE] | 0.03481 | 0.04055 | 0.00747 | 0.0146 | 2/2 | 2/2 |
| sparse_masked | V[ETA_V\|WT+AGE] | 0.04533 | 0.03902 | 0.00242 | 0.0137 | 2/2 | 2/2 |
| sparse_masked | R2[ETA_CL\|WT+AGE] | 0.6132 | 0.5499 | 0.121 | 0.154 | 2/2 | 2/2 |
| sparse_masked | R2[ETA_V\|WT+AGE] | 0.2747 | 0.2948 | 0.00341 | 0.173 | 2/2 | 2/2 |
<!-- conditional:end -->

<!-- laplace:start -->
| cell | Laplace objective less exact, nats: median (range) | Hessian against exact information, relative Frobenius: median (range) | estimate to the exact maximum, exact SEs: median (range) | SE ratio Laplace over exact, all quantities and replicates | SE ratio, range of the medians |
|---|---:|---:|---:|---:|---:|
| rich_complete | 0.638 (0.598 to 0.678) | 1.37e-03 (9.27e-04 to 1.82e-03) | 0.0546 (0.0511 to 0.0581) | 0.998 to 1.002 | 0.998 to 1.002 |
| sparse_masked | 1.06 (0.98 to 1.15) | 3.40e-03 (2.70e-03 to 4.10e-03) | 0.201 (0.199 to 0.203) | 0.975 to 1.002 | 0.977 to 1.002 |
<!-- laplace:end -->

<!-- expected:start -->
| cell | replicates | score outer product against mean observed information, relative Frobenius | mean Laplace Hessian against it, at the truth | empirical SD over asymptotic SD, chart coordinates |
|---|---:|---:|---:|---:|
| rich_complete | 2 | 0.304 | 1.66e-03 | 0.37 to 2.28 |
| sparse_masked | 2 | 0.219 | 3.48e-03 | 0.08 to 2.03 |
<!-- expected:end -->

<!-- louis:start -->
| cell | setting | estimates | entries inside their 95% t interval | largest distance (SEs) | relative Frobenius error: median (range) | mean relative diagonal error, median | positive definite | worst R-hat | smallest ESS | failed proposals | seconds, median |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rich_complete | `default`: 4 chains, 500 draws | 1/1 | 205/225 | 8.4 | 3.95e-03 (3.95e-03 to 3.95e-03) | +2.04e-03 | 1/1 | 1.056 | 139 | 0 | 2.4 |
| sparse_masked | `default`: 4 chains, 500 draws | 1/1 | 213/225 | 5.1 | 1.56e-02 (1.56e-02 to 1.56e-02) | +1.23e-02 | 1/1 | 1.046 | 118 | 0 | 2.0 |
<!-- louis:end -->

<!-- log_score:start -->
| cell | subset | A(S) at the truth | promised: median fitted A(S) | realized on fresh subjects, fitted law, median | realized, true law, mean | promised less realized, median | promised less realized, mean |
|---|---|---:|---:|---:|---:|---:|---:|
| rich_complete | WT | 0.3571 | 0.4295 | 0.2902 | 0.3647 | +0.1393 | +0.139 |
| rich_complete | AGE | 0.0492 | 0.0332 | 0.0200 | 0.0496 | +0.0132 | +0.0132 |
| rich_complete | WT+AGE | 0.6758 | 0.6653 | 0.5389 | 0.6921 | +0.1264 | +0.126 |
| sparse_masked | WT | 0.3571 | 0.4842 | 0.1577 | 0.3569 | +0.3264 | +0.326 |
| sparse_masked | AGE | 0.0492 | 0.0356 | 0.0175 | 0.0480 | +0.0181 | +0.0181 |
| sparse_masked | WT+AGE | 0.6758 | 0.7164 | 0.4739 | 0.6770 | +0.2426 | +0.243 |
<!-- log_score:end -->

<!-- redundancy:start -->
| joint covariance | A(WT) | A(AGE) | sum of the two | A(WT+AGE) | A(AGE given WT) | CL fraction explained, sum of the two | CL fraction explained, pair |
|---|---:|---:|---:|---:|---:|---:|---:|
| moderate | 0.3571 | 0.0492 | 0.4063 | 0.6758 | 0.3187 | 0.450 | 0.613 |
<!-- redundancy:end -->

<!-- invariance:start -->
| cell | variant | what it is | largest change of an A (nats) | A(WT+AGE) | both fits converged |
|---|---|---|---:|---:|---:|
| rich_complete | recorded units (g, months) | same model | 4.00e-15 | 0.660992 | yes |
| rich_complete | references (85 kg, 55 a) | same model | 2.22e-15 | 0.660992 | yes |
| rich_complete | weight untransformed | another model | 6.52e-02 | 0.595803 | yes |
| rich_complete | stopped at 3 iterations | another estimate | 4.69e-01 | 0.191648 | no |
| rich_complete | relative ridge on the joint covariance | another matrix | 1.11e-01 | 0.549742 |  |
| rich_complete | covariate block truncated to rank one | another matrix | 1.75e+00 |  |  |
<!-- invariance:end -->

<!-- numerics:start -->
| cell | association against the oracle, largest | node doubling: objective (nats), largest | node doubling: information over its scale, largest | subjects the quadrature refused, converged fits (unconverged fits) | smallest 1 - rho^2 | fit seconds, median | audit seconds, median |
|---|---:|---:|---:|---:|---:|---:|---:|
| rich_complete | 8.9e-16 | 2.5e-05 | 2.0e-05 | 0 (0) | 0.263 | 0.19 | 2.7 |
| sparse_masked | 4.4e-16 | 8.0e-04 | 7.8e-04 | 0 (0) | 0.151 | 0.16 | 1.8 |
<!-- numerics:end -->

<!-- figures:start -->
![Each subset's association across the cells](assets/association-smoke.png)

![Coverage of the 95% intervals](assets/coverage-smoke.png)

![Laplace standard errors and estimates against the exact likelihood](assets/laplace-smoke.png)

![Marginal summaries against the pair](assets/redundancy-smoke.png)

![Promised and realized log predictive density gain](assets/log_score-smoke.png)

![Production Louis information against the exact one](assets/louis-smoke.png)
<!-- figures:end -->

<!-- evidence-tier: smoke -->
