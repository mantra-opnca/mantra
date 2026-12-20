# Aggregate contributions derived from an individual model (issue #207)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just aggregate-integration-study`; a smoke run never writes it.

<!-- gates:start -->
| part | gate | value | limit | result |
|---|---|---:|---:|---:|
| accuracy | gauss_hermite_9: largest relative mean error |  | 1e-06 | not run |
| accuracy | gauss_hermite_9: largest relative variance error |  | 1e-05 | not run |
| accuracy | gauss_hermite_5: largest relative mean error | 4.69e-08 | 0.0001 | pass |
| accuracy | rqmc_4096: largest true error over its audited standard error |  | 5 | not run |
| hierarchy | centred rule of 9 nodes: error of a study's objective (nats) |  | 1e-05 | not run |
| window | window: relative mean error | 7.1e-12 | 1e-06 | pass |
| window | window: relative variance error | 3.49e-10 | 1e-05 | pass |
| window | unspecified overlap of two records is refused by name | yes | yes | pass |
| threads | 1, 2 and 8 threads give the same bytes | yes | yes | pass |
| estimation | base, aggregate: failed or unconverged share | 0 | 0.1 | pass |
| estimation | base, aggregate: E0 bias | 0.166 | 0.05 or 2.0 standard errors | **fail** |
| estimation | base, aggregate: E0 RMSE over the plug-in's | 0.964 | 1.1 | pass |
| estimation | base, aggregate: ED50 bias | 0.302 | 0.05 or 2.0 standard errors | **fail** |
| estimation | base, aggregate: ED50 RMSE over the plug-in's | 2.17 | 1.1 | **fail** |
| estimation | base, aggregate: EMAX bias | 0.0141 | 0.05 or 2.0 standard errors | pass |
| estimation | base, aggregate: EMAX RMSE over the plug-in's | 3 | 1.1 | **fail** |
| estimation | base, aggregate: THETA_WT bias | -0.0524 | 0.05 or 2.0 standard errors | **fail** |
| estimation | base, aggregate: THETA_WT RMSE over the plug-in's | 0.118 | 1.1 | pass |
| estimation | base, mixed: failed or unconverged share | 0 | 0.1 | pass |
| estimation | base, mixed: E0 bias | 0.15 | 0.05 or 2.0 standard errors | **fail** |
| estimation | base, mixed: ED50 bias | 0.408 | 0.05 or 2.0 standard errors | **fail** |
| estimation | base, mixed: EMAX bias | 0.0563 | 0.05 or 2.0 standard errors | **fail** |
| estimation | base, mixed: THETA_WT bias | 0.715 | 0.05 or 2.0 standard errors | **fail** |
<!-- gates:end -->

<!-- accuracy:start -->
Relative error of each arm's integrated mean and individual variance against the numpy reference (the largest over the cell's arms), with the audit's own estimate of the mean's error beside it.

| cell | method | individuals evaluated | mean error | variance error | audited mean error | variance ratio | seconds | failure |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| base | `plug_in` | 1 | 3.24e-02 | 7.42e-01 |  |  | 0.02 |  |
| base | `taylor_first` | 1 | 3.24e-02 | 8.55e-02 |  |  | 0.02 |  |
| base | `taylor_second` | 1 | 8.88e-04 | 5.34e-02 |  |  | 0.02 |  |
| base | `gauss_hermite_5` | 125 | 4.69e-08 | 1.78e-06 | 4.69e-08 |  | 0.17 |  |
| base | `rqmc_256` | 256 | 3.65e-04 | 1.21e-02 | 1.10e-03 |  | 0.16 |  |
| base | `control_variate_256` | 257 | 3.14e-04 | 3.05e-03 | 4.10e-04 | 201 | 0.17 |  |
<!-- accuracy:end -->

<!-- hierarchy:start -->
One study of two arms: the nested objective against trapezoid rules over the study's and each arm's effect.

| shared rule | nodes | objective | reference | error (nats) | failure |
|---|---:|---:|---:|---:|---:|
| centred | 5 | 6.24677729 | 6.24675765 | 1.96e-05 |  |
| prior_centred | 5 | 6.26067293 | 6.24675765 | 1.39e-02 |  |
<!-- hierarchy:end -->

<!-- window:start -->
An arm observed over times [3.0, 4.0, 5.0, 6.0] with weights [0.2, 0.4, 0.3, 0.1], reported at the nominal visit 4.0.

| moments | relative mean error | relative variance error |
|---|---:|---:|
| window, against the reference | 7.10e-12 | 3.49e-10 |
| fixed nominal visit, taken for the window | 5.14e-02 | 4.47e-01 |

Two records of one arm with no `repeated` declared: refused (`Error: validation error: arm 'A': it has several records and declares no `repeated`; whether they summarize the same individuals decides their covariance and is never assumed`).
<!-- window:end -->

<!-- threads:start -->
One evaluation of a mixed data set under 1, 2 and 8 threads: the same bytes.
<!-- threads:end -->

<!-- estimation:start -->
Errors are on each parameter's chart (the logarithm for `E0`, `EMAX` and `ED50`, the value for `THETA_WT`); a failed or unconverged fit stays in its count. `individual` is `mantra fit` on every individual's record, the benchmark.

| scenario | data | method | parameter | runs | failed | not converged | bias | RMSE | coverage | median seconds |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| base | aggregate | `gauss_hermite` | E0 | 1 | 0 | 0 | +0.166 | 0.166 | 1.00 | 44.0 |
| base | aggregate | `gauss_hermite` | ED50 | 1 | 0 | 0 | +0.302 | 0.302 | 1.00 | 44.0 |
| base | aggregate | `gauss_hermite` | EMAX | 1 | 0 | 0 | +0.014 | 0.014 | 1.00 | 44.0 |
| base | aggregate | `gauss_hermite` | THETA_WT | 1 | 0 | 0 | -0.052 | 0.052 | 1.00 | 44.0 |
| base | aggregate | `plug_in` | E0 | 1 | 0 | 0 | +0.172 | 0.172 | 1.00 | 5.4 |
| base | aggregate | `plug_in` | ED50 | 1 | 0 | 0 | +0.139 | 0.139 | 1.00 | 5.4 |
| base | aggregate | `plug_in` | EMAX | 1 | 0 | 0 | -0.005 | 0.005 | 1.00 | 5.4 |
| base | aggregate | `plug_in` | THETA_WT | 1 | 0 | 0 | -0.443 | 0.443 | 1.00 | 5.4 |
| base | individual | `mantra_fit` | E0 | 1 | 0 | 1 | +0.156 | 0.156 | 1.00 | 1.9 |
| base | individual | `mantra_fit` | ED50 | 1 | 0 | 1 | +0.356 | 0.356 | 1.00 | 1.9 |
| base | individual | `mantra_fit` | EMAX | 1 | 0 | 1 | +0.033 | 0.033 | 1.00 | 1.9 |
| base | individual | `mantra_fit` | THETA_WT | 1 | 0 | 1 | +0.162 | 0.162 | 1.00 | 1.9 |
| base | mixed | `gauss_hermite` | E0 | 1 | 0 | 0 | +0.150 | 0.150 | 1.00 | 45.3 |
| base | mixed | `gauss_hermite` | ED50 | 1 | 0 | 0 | +0.408 | 0.408 | 1.00 | 45.3 |
| base | mixed | `gauss_hermite` | EMAX | 1 | 0 | 0 | +0.056 | 0.056 | 1.00 | 45.3 |
| base | mixed | `gauss_hermite` | THETA_WT | 1 | 0 | 0 | +0.715 | 0.715 | 1.00 | 45.3 |
<!-- estimation:end -->

<!-- figures:start -->
![Integration error of each method by the individuals it evaluates](assets/accuracy-smoke.png)

![Estimation error by data and method](assets/estimation-smoke.png)
<!-- figures:end -->

<!-- evidence-tier: smoke -->
