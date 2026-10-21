# Population screening campaign (issue #50)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just population-screening-full`; a smoke run never writes it.

<!-- rates:start -->
| Scenario | Subjects x samples | Policy | Preferred | Plausible alternatives | Indeterminate | Recovery | False certainty | Mean leader margin | Mean leader separation |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_1cmt | 12 x 4 | geometric v2 (main) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | — | — |
| iv_truth_1cmt | 12 x 4 | objective only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0.508 ± 0.24 | — |
| iv_truth_1cmt | 12 x 4 | rank only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_2cmt | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_2cmt | 12 x 4 | geometric v2 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_2cmt | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 23.4 ± 4.3 | — |
| iv_truth_2cmt | 12 x 4 | rank only | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | — | — |
| residual_truth_proportional | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0% (0/2, ±33) | 25.9 ± 26 | 30.2 ± 30 |
| residual_truth_proportional | 12 x 4 | geometric v2 (main) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 51.6 ± 0.22 | 32.8 ± 28 |
| residual_truth_proportional | 12 x 4 | objective only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0.000982 ± 0.00098 | — |
| residual_truth_proportional | 12 x 4 | rank only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_truth_no_ka | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_truth_no_ka | 12 x 4 | geometric v2 (main) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_truth_no_ka | 12 x 4 | objective only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0.338 ± 0.32 | — |
| iiv_truth_no_ka | 12 x 4 | rank only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| tiny_peripheral_sparse | 12 x 4 | geometric v1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | — | — |
| tiny_peripheral_sparse | 12 x 4 | geometric v2 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| tiny_peripheral_sparse | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| tiny_peripheral_sparse | 12 x 4 | rank only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | — | — |
<!-- rates:end -->

<!-- limits:start -->
The smoke tier runs two replicates per cell: its rates have no operating-characteristic meaning and are not held to the preregistered limits (`PROTOCOL.md`).
<!-- limits:end -->

<!-- counts:start -->
| Scenario | Subjects x samples | Planned | Generated | Evaluable | Failed | Truth fitted | Truth converged | Truth uncertainty qualified | Mean arms moving | Failures by class |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| iv_truth_1cmt | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 50% (1/2, ±41) | 0 | — |
| iv_truth_2cmt | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 1 | — |
| residual_truth_proportional | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | 0 | — |
| iiv_truth_no_ka | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | 0 | — |
| tiny_peripheral_sparse | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0.5 | — |
<!-- counts:end -->

<!-- arms:start -->
| Scenario | Subjects x samples | Policy | Fold arms | Fold arms with an unconverged refit | Moved: multistart | Moved: subject fold | Moved: residual stratum | Moved: leave one proposal out | Moved: time window thinning | Reported, not counted: unconverged refit | Reported, not counted: leader absent |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | geometric v1 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| iv_truth_1cmt | 12 x 4 | geometric v2 (main) | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| iv_truth_2cmt | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| iv_truth_2cmt | 12 x 4 | geometric v2 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| residual_truth_proportional | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| residual_truth_proportional | 12 x 4 | geometric v2 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iiv_truth_no_ka | 12 x 4 | geometric v1 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| iiv_truth_no_ka | 12 x 4 | geometric v2 (main) | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 2 |
| tiny_peripheral_sparse | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| tiny_peripheral_sparse | 12 x 4 | geometric v2 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
<!-- arms:end -->

<!-- ladder:start -->
The fit-budget ladder is on-demand evidence (`just population-screening-budget-ladder`); no report is checked in.
<!-- ladder:end -->

<!-- truth_gates:start -->
| Scenario | Subjects x samples | Truth passes every gate | Truth locally identified | Truth uncertainty qualified | Gates the truth failed (replicates) | Truth metric outcomes |
|---|---|---:|---:|---:|---|---|
| iv_truth_1cmt | 12 x 4 | 50% (1/2, ±41) | 100% (2/2, ±33) | 50% (1/2, ±41) | uncertainty_qualified 1 | PositiveDefinite 2 |
| iv_truth_2cmt | 12 x 4 | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | expected_information_full_rank 1, metric_qualifies 2, uncertainty_qualified 2 | RegularizedRankDeficient 2 |
| residual_truth_proportional | 12 x 4 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | — | PositiveDefinite 2 |
| iiv_truth_no_ka | 12 x 4 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | — | PositiveDefinite 2 |
| tiny_peripheral_sparse | 12 x 4 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | expected_information_full_rank 2, metric_qualifies 1, uncertainty_qualified 2 | PositiveDefinite 1, RegularizedRankDeficient 1 |
<!-- truth_gates:end -->

<!-- recovery:start -->
| Scenario | Subjects x samples | Parameter | Truth | Estimates | Bias | RMSE | Empirical SD | Mean reported SD | 95% coverage |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | CL | 4 | 2 | 0.255 | 0.308 | 0.246 | 0.329 | 100% (2/2, ±33) |
| iv_truth_1cmt | 12 x 4 | V | 20 | 2 | -1.15 | 1.37 | 1.06 | 1.99 | 100% (2/2, ±33) |
| iv_truth_2cmt | 12 x 4 | CL | 1 | 2 | -0.0239 | 0.132 | 0.184 | 0.0769 | 50% (1/2, ±41) |
| iv_truth_2cmt | 12 x 4 | V | 10 | 2 | 0.468 | 0.501 | 0.253 | 1.1 | 100% (2/2, ±33) |
| residual_truth_proportional | 12 x 4 | CL | 4 | 2 | -0.237 | 0.402 | 0.46 | 0.421 | 100% (2/2, ±33) |
| residual_truth_proportional | 12 x 4 | V | 20 | 2 | -1.24 | 1.41 | 0.928 | 1.81 | 100% (2/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | CL | 4 | 2 | 0.0548 | 0.424 | 0.594 | 0.404 | 100% (2/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | V | 20 | 2 | -0.244 | 3.54 | 5 | 2.12 | 100% (2/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | CL | 4 | 2 | -1.02 | 1.66 | 1.86 | 0.778 | 50% (1/2, ±41) |
| tiny_peripheral_sparse | 12 x 4 | V | 20 | 2 | 4.02 | 4.07 | 0.902 | 1.63 | 0% (0/2, ±33) |
<!-- recovery:end -->

<!-- parameters:start -->
| Scenario | Subjects x samples | Parameter | Truth | Estimates | Bias ± SE | RMSE | Empirical SD | Mean reported SD | Mean 95% interval width | 95% coverage | Collapsed or uninformed |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | `CL` | 4 | 2 | 0.255 ± 0.17 | 0.308 | 0.246 | 0.329 | 1.29 | 100% (2/2, ±33) | — |
| iv_truth_1cmt | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.00382 ± 0.0032 | 0.00497 | 0.00449 | 0.00964 | 0.0378 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iv_truth_1cmt | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | 0.0705 ± 0.03 | 0.0767 | 0.0428 | 0.0396 | 0.155 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iv_truth_1cmt | 12 x 4 | `V` | 20 | 2 | -1.15 ± 0.75 | 1.37 | 1.06 | 1.99 | 7.81 | 100% (2/2, ±33) | — |
| iv_truth_1cmt | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.0234 ± 0.034 | 0.0413 | 0.0482 | 0.0287 | 0.112 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iv_truth_1cmt | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | -0.0336 ± 0.024 | 0.0411 | 0.0336 | 0.0292 | 0.114 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iv_truth_1cmt | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | 0.0146 ± 0.036 | 0.0386 | 0.0505 | 0.0526 | 0.206 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iv_truth_2cmt | 12 x 4 | `CL` | 1 | 2 | -0.0239 ± 0.13 | 0.132 | 0.184 | 0.0769 | 0.301 | 50% (1/2, ±41) | — |
| iv_truth_2cmt | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.05 ± 2.8e-06 | 0.05 | 3.95e-06 | 0.00277 | 0.0108 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iv_truth_2cmt | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | -0.0207 ± 0.017 | 0.0271 | 0.0247 | 0.0113 | 0.0445 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iv_truth_2cmt | 12 x 4 | `V` | 10 | 2 | 0.468 ± 0.18 | 0.501 | 0.253 | 1.1 | 4.32 | 100% (2/2, ±33) | — |
| iv_truth_2cmt | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 2 | -0.00571 ± 0.00032 | 0.00572 | 0.00045 | 0.0223 | 0.0872 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iv_truth_2cmt | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | -0.0274 ± 0.036 | 0.0451 | 0.0507 | 0.0269 | 0.105 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iv_truth_2cmt | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | 3.6e-05 ± 0.0044 | 0.00445 | 0.00629 | 0.041 | 0.161 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| residual_truth_proportional | 12 x 4 | `CL` | 4 | 2 | -0.237 ± 0.32 | 0.402 | 0.46 | 0.421 | 1.65 | 100% (2/2, ±33) | — |
| residual_truth_proportional | 12 x 4 | `SIGMA_PROP` | 0.15 | 2 | -0.0373 ± 0.0028 | 0.0375 | 0.00401 | 0.0161 | 0.0631 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| residual_truth_proportional | 12 x 4 | `V` | 20 | 2 | -1.24 ± 0.66 | 1.41 | 0.928 | 1.81 | 7.08 | 100% (2/2, ±33) | — |
| residual_truth_proportional | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.0424 ± 0.033 | 0.0539 | 0.0469 | 0.0394 | 0.154 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| residual_truth_proportional | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | 0.0554 ± 0.0075 | 0.0559 | 0.0107 | 0.0616 | 0.242 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| residual_truth_proportional | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | 0.0145 ± 0.029 | 0.0326 | 0.0414 | 0.0467 | 0.183 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | `CL` | 4 | 2 | 0.0548 ± 0.42 | 0.424 | 0.594 | 0.404 | 1.58 | 100% (2/2, ±33) | — |
| iiv_truth_no_ka | 12 x 4 | `Ka` | 1.2 | 2 | 0.0792 ± 0.21 | 0.224 | 0.297 | 0.125 | 0.489 | 50% (1/2, ±41) | — |
| iiv_truth_no_ka | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.0119 ± 0.00096 | 0.012 | 0.00135 | 0.00827 | 0.0324 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | 0.0414 ± 0.059 | 0.0724 | 0.0841 | 0.038 | 0.149 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | `V` | 20 | 2 | -0.244 ± 3.5 | 3.54 | 5 | 2.12 | 8.29 | 100% (2/2, ±33) | — |
| iiv_truth_no_ka | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.0254 ± 0.0017 | 0.0255 | 0.00234 | 0.0265 | 0.104 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | 0.00698 ± 0.07 | 0.0704 | 0.0991 | 0.044 | 0.173 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | -0.0236 ± 0.0037 | 0.0239 | 0.00523 | 0.036 | 0.141 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | `CL` | 4 | 2 | -1.02 ± 1.3 | 1.66 | 1.86 | 0.778 | 3.05 | 50% (1/2, ±41) | — |
| tiny_peripheral_sparse | 12 x 4 | `Q` | 0.05 | 2 | 1.13 ± 1.2 | 1.63 | 1.66 | 0.464 | 1.82 | 0% (0/2, ±33) | — |
| tiny_peripheral_sparse | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.000933 ± 0.0048 | 0.00493 | 0.00685 | 0.00799 | 0.0313 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | -0.0773 ± 0.023 | 0.0805 | 0.0321 | 0.0198 | 0.0778 | 50% (1/2, ±41) | 50% (1/2, ±41) |
| tiny_peripheral_sparse | 12 x 4 | `V` | 20 | 2 | 4.02 ± 0.64 | 4.07 | 0.902 | 1.63 | 6.39 | 0% (0/2, ±33) | — |
| tiny_peripheral_sparse | 12 x 4 | `VP` | 2 | 2 | 4.05e+09 ± 4e+09 | 5.72e+09 | 5.72e+09 | 4.05e+12 | 1.59e+13 | 100% (2/2, ±33) | — |
| tiny_peripheral_sparse | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.00762 ± 0.0038 | 0.00852 | 0.00539 | 0.0315 | 0.124 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | 0.133 ± 0.1 | 0.167 | 0.142 | 0.24 | 0.942 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | -0.0358 ± 0.0072 | 0.0365 | 0.0102 | 0.0229 | 0.0897 | 50% (1/2, ±41) | 0% (0/2, ±33) |
<!-- parameters:end -->

<!-- parameters_conditional:start -->
| Scenario | Subjects x samples | Parameter | Truth | Estimates | Bias ± SE | RMSE | Empirical SD | Mean reported SD | Mean 95% interval width | 95% coverage |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | `CL` | 4 | 1 | 0.429 | 0.429 | — | 0.386 | 1.51 | 100% (1/1, ±40) |
| iv_truth_1cmt | 12 x 4 | `SIGMA_ADD` | 0.05 | 1 | -0.007 | 0.007 | — | 0.00928 | 0.0364 | 100% (1/1, ±40) |
| iv_truth_1cmt | 12 x 4 | `SIGMA_PROP` | 0.1 | 1 | 0.0403 | 0.0403 | — | 0.0457 | 0.179 | 100% (1/1, ±40) |
| iv_truth_1cmt | 12 x 4 | `V` | 20 | 1 | -0.399 | 0.399 | — | 2.27 | 8.89 | 100% (1/1, ±40) |
| iv_truth_1cmt | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 1 | 0.0107 | 0.0107 | — | 0.0359 | 0.141 | 100% (1/1, ±40) |
| iv_truth_1cmt | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 1 | -0.00983 | 0.00983 | — | 0.0375 | 0.147 | 100% (1/1, ±40) |
| iv_truth_1cmt | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 1 | 0.0503 | 0.0503 | — | 0.0658 | 0.258 | 100% (1/1, ±40) |
| iv_truth_2cmt | 12 x 4 | `CL` | 1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 12 x 4 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 12 x 4 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 12 x 4 | `V` | 10 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| residual_truth_proportional | 12 x 4 | `CL` | 4 | 2 | -0.237 ± 0.32 | 0.402 | 0.46 | 0.421 | 1.65 | 100% (2/2, ±33) |
| residual_truth_proportional | 12 x 4 | `SIGMA_PROP` | 0.15 | 2 | -0.0373 ± 0.0028 | 0.0375 | 0.00401 | 0.0161 | 0.0631 | 0% (0/2, ±33) |
| residual_truth_proportional | 12 x 4 | `V` | 20 | 2 | -1.24 ± 0.66 | 1.41 | 0.928 | 1.81 | 7.08 | 100% (2/2, ±33) |
| residual_truth_proportional | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.0424 ± 0.033 | 0.0539 | 0.0469 | 0.0394 | 0.154 | 100% (2/2, ±33) |
| residual_truth_proportional | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | 0.0554 ± 0.0075 | 0.0559 | 0.0107 | 0.0616 | 0.242 | 100% (2/2, ±33) |
| residual_truth_proportional | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | 0.0145 ± 0.029 | 0.0326 | 0.0414 | 0.0467 | 0.183 | 100% (2/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | `CL` | 4 | 2 | 0.0548 ± 0.42 | 0.424 | 0.594 | 0.404 | 1.58 | 100% (2/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | `Ka` | 1.2 | 2 | 0.0792 ± 0.21 | 0.224 | 0.297 | 0.125 | 0.489 | 50% (1/2, ±41) |
| iiv_truth_no_ka | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.0119 ± 0.00096 | 0.012 | 0.00135 | 0.00827 | 0.0324 | 100% (2/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | 0.0414 ± 0.059 | 0.0724 | 0.0841 | 0.038 | 0.149 | 50% (1/2, ±41) |
| iiv_truth_no_ka | 12 x 4 | `V` | 20 | 2 | -0.244 ± 3.5 | 3.54 | 5 | 2.12 | 8.29 | 100% (2/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.0254 ± 0.0017 | 0.0255 | 0.00234 | 0.0265 | 0.104 | 100% (2/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | 0.00698 ± 0.07 | 0.0704 | 0.0991 | 0.044 | 0.173 | 50% (1/2, ±41) |
| iiv_truth_no_ka | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | -0.0236 ± 0.0037 | 0.0239 | 0.00523 | 0.036 | 0.141 | 100% (2/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | `CL` | 4 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 4 | `Q` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 4 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 4 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 4 | `V` | 20 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 4 | `VP` | 2 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
<!-- parameters_conditional:end -->

<!-- held_out:start -->
| Scenario | Subjects x samples | Truth candidate, mean held-out objective | Leader, mean held-out objective |
|---|---|---:|---:|
| iv_truth_1cmt | 12 x 4 | 102.36 ± 27 | 129.79 |
| iv_truth_2cmt | 12 x 4 | 51.345 ± 0.27 | — |
| residual_truth_proportional | 12 x 4 | 6.0753 ± 17 | 6.0753 ± 17 |
| iiv_truth_no_ka | 12 x 4 | 29.442 ± 30 | 29.442 ± 30 |
| tiny_peripheral_sparse | 12 x 4 | -4.063 ± 8 | — |
<!-- held_out:end -->

<!-- predictive:start -->
| Scenario | Subjects x samples | Truth NPDE mean ± SE | Truth NPDE variance ± SE | Leader NPDE mean ± SE | Leader NPDE variance ± SE | Leader held-out not worse than truth | Held-out best is the truth |
|---|---|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | -0.0661 ± 0.018 | 1.02 ± 0.07 | -0.0837 | 0.952 | 50% (1/2, ±41) | 50% (1/2, ±41) |
| iv_truth_2cmt | 12 x 4 | 0.00209 ± 0.057 | 1.11 ± 0.12 | — | — | 0% (0/2, ±33) | 100% (2/2, ±33) |
| residual_truth_proportional | 12 x 4 | -0.0394 ± 0.075 | 0.999 ± 0.018 | -0.0394 ± 0.075 | 0.999 ± 0.018 | 100% (2/2, ±33) | 50% (1/2, ±41) |
| iiv_truth_no_ka | 12 x 4 | -0.00276 ± 0.042 | 1.03 ± 0.09 | -0.00276 ± 0.042 | 1.03 ± 0.09 | 100% (2/2, ±33) | 50% (1/2, ±41) |
| tiny_peripheral_sparse | 12 x 4 | -0.0172 ± 0.012 | 0.982 ± 0.072 | — | — | 0% (0/2, ±33) | 0% (0/2, ±33) |
<!-- predictive:end -->

<!-- proposals:start -->
| Scenario | Subjects x samples | Policy | Per axis: TP/FP/FN (replicates) | False inclusion | Overfit | Underfit | Preferred holds the held-out best | Duplicate derivations / tuples |
|---|---|---|---|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | geometric v1 | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_1cmt | 12 x 4 | geometric v2 (main) | disposition 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_1cmt | 12 x 4 | objective only | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_1cmt | 12 x 4 | rank only | disposition 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iv_truth_2cmt | 12 x 4 | geometric v1 | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_2cmt | 12 x 4 | geometric v2 (main) | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_2cmt | 12 x 4 | objective only | disposition 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iv_truth_2cmt | 12 x 4 | rank only | disposition 0/1/1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0/4 |
| residual_truth_proportional | 12 x 4 | geometric v1 | residual 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/6 |
| residual_truth_proportional | 12 x 4 | geometric v2 (main) | residual 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/6 |
| residual_truth_proportional | 12 x 4 | objective only | residual 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/6 |
| residual_truth_proportional | 12 x 4 | rank only | residual 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/6 |
| iiv_truth_no_ka | 12 x 4 | geometric v1 | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iiv_truth_no_ka | 12 x 4 | geometric v2 (main) | iiv 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iiv_truth_no_ka | 12 x 4 | objective only | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iiv_truth_no_ka | 12 x 4 | rank only | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | geometric v1 | disposition 0/1/1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | geometric v2 (main) | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | objective only | disposition 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | rank only | disposition 0/2/2 | 100% (2/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | 0/4 |
<!-- proposals:end -->

<!-- intended_use:start -->
| Scenario | Summary | Time (h) | Dose (mg) | Route | Envelope factor | Truth value (mg/L) |
|---|---|---:|---:|---|---:|---:|
| iv_truth_1cmt | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| iv_truth_2cmt | typical concentration | 24 | 100 | iv | 1.1 | 1.301 |
| residual_truth_proportional | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| iiv_truth_no_ka | typical concentration | 24 | 100 | extravascular | 1.1 | 0.04938 |
| tiny_peripheral_sparse | typical concentration | 24 | 100 | iv | 1.1 | 0.04381 |

| Scenario | Subjects x samples | Truth fits | Truth fit bias ± SE (mg/L) | RMSE (mg/L) |
|---|---|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | 2 | -0.0176 ± 0.0011 | 0.0176 |
| iv_truth_2cmt | 12 x 4 | 2 | 0.0408 ± 0.24 | 0.241 |
| residual_truth_proportional | 12 x 4 | 2 | 0.00426 ± 0.013 | 0.0132 |
| iiv_truth_no_ka | 12 x 4 | 2 | -0.00687 ± 0.0065 | 0.00945 |
| tiny_peripheral_sparse | 12 x 4 | 2 | 0.023 ± 0.015 | 0.0272 |

| Scenario | Subjects x samples | Policy | Replicates with a retained set | Spread ratio (max/min) ± SE | Truth within the retained envelope | Retained set is one candidate |
|---|---|---|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | geometric v1 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| iv_truth_1cmt | 12 x 4 | geometric v2 (main) | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| iv_truth_1cmt | 12 x 4 | objective only | 2 | 1.28 ± 0.026 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| iv_truth_1cmt | 12 x 4 | rank only | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iv_truth_2cmt | 12 x 4 | geometric v1 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iv_truth_2cmt | 12 x 4 | geometric v2 (main) | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iv_truth_2cmt | 12 x 4 | objective only | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iv_truth_2cmt | 12 x 4 | rank only | 2 | 1.04 ± 0.038 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| residual_truth_proportional | 12 x 4 | geometric v1 | 2 | 1 ± 0.00015 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| residual_truth_proportional | 12 x 4 | geometric v2 (main) | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| residual_truth_proportional | 12 x 4 | objective only | 2 | 1 ± 0.00015 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| residual_truth_proportional | 12 x 4 | rank only | 2 | 1.16 ± 0.099 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | geometric v1 | 2 | 1 ± 0 | 50% (1/2, ±41) | 100% (2/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | geometric v2 (main) | 2 | 1 ± 0 | 50% (1/2, ±41) | 100% (2/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | objective only | 2 | 1.03 ± 0.025 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | rank only | 2 | 1.03 ± 0.025 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | geometric v1 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| tiny_peripheral_sparse | 12 x 4 | geometric v2 (main) | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| tiny_peripheral_sparse | 12 x 4 | objective only | 2 | 1.08 ± 0.082 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | rank only | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
<!-- intended_use:end -->

<!-- evidence-tier: smoke -->
