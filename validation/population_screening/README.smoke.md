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
| absorption_truth_transit | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| absorption_truth_transit | 12 x 4 | geometric v2 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| absorption_truth_transit | 12 x 4 | objective only | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | — | — |
| absorption_truth_transit | 12 x 4 | rank only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v1 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | — | — |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v2 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| weak_iiv_ka_near_boundary | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| weak_iiv_ka_near_boundary | 12 x 4 | rank only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 4.71 ± 0.5 | 0.67 ± 0.33 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v2 (main) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 4.71 ± 0.5 | 0.67 ± 0.33 |
| iiv_v_vs_proportional_sparse | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 4.71 ± 0.5 | — |
| iiv_v_vs_proportional_sparse | 12 x 4 | rank only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| deep_peripheral_extrapolation | 12 x 4 | geometric v1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | — | — |
| deep_peripheral_extrapolation | 12 x 4 | geometric v2 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| deep_peripheral_extrapolation | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| deep_peripheral_extrapolation | 12 x 4 | rank only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | — | — |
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
| absorption_truth_transit | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0 | — |
| weak_iiv_ka_near_boundary | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 1 | — |
| iiv_v_vs_proportional_sparse | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | 2.5 | — |
| deep_peripheral_extrapolation | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 50% (1/2, ±41) | 0.5 | — |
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
| iiv_truth_no_ka | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| iiv_truth_no_ka | 12 x 4 | geometric v2 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| tiny_peripheral_sparse | 12 x 4 | geometric v1 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 2 |
| tiny_peripheral_sparse | 12 x 4 | geometric v2 (main) | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| absorption_truth_transit | 12 x 4 | geometric v1 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| absorption_truth_transit | 12 x 4 | geometric v2 (main) | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v2 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v2 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| deep_peripheral_extrapolation | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| deep_peripheral_extrapolation | 12 x 4 | geometric v2 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
<!-- arms:end -->

<!-- ladder:start -->
The fit-budget ladder is on-demand evidence (`just population-screening-budget-ladder`); no report is checked in.
<!-- ladder:end -->

<!-- design_check:start -->
Design-check report at `59b3a048`; a variance class is declared where the joint standard error of the effect's log standard deviation is at least 0.3.

| Scenario | Subjects x samples | Rule | Effect | Fixed-effect FIM state | Smallest relative eigenvalue | Omega block: SE of log SD | Joint observed Hessian: SE of log SD | Class declared | Follows the rule |
|---|---|---|---|---|---:|---:|---:|---|---|
| absorption_truth_transit | 12 x 3 | none | — | locally identified at tested points | 0.0052 | — | — | no | yes |
| absorption_truth_transit | 12 x 6 | none | — | locally identified at tested points | 0.071 | — | — | no | yes |
| absorption_truth_transit | 24 x 3 | none | — | locally identified at tested points | 0.0052 | — | — | no | yes |
| absorption_truth_transit | 24 x 6 | none | — | locally identified at tested points | 0.071 | — | — | no | yes |
| absorption_truth_transit | 48 x 6 | none | — | locally identified at tested points | 0.071 | — | — | no | yes |
| weak_iiv_ka_near_boundary | 12 x 3 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.0015 | 5.2 | 0.83 | yes | yes |
| weak_iiv_ka_near_boundary | 12 x 6 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.028 | 0.95 | 0.76 | yes | yes |
| weak_iiv_ka_near_boundary | 24 x 3 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.0015 | 3.1 | 1.1 | yes | yes |
| weak_iiv_ka_near_boundary | 24 x 6 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.028 | 0.65 | 0.67 | yes | yes |
| weak_iiv_ka_near_boundary | 48 x 6 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.028 | 0.45 | 0.44 | yes | yes |
| iiv_v_vs_proportional_sparse | 12 x 3 | variance log sd se | `ETA_V` | locally identified at tested points | 0.016 | 0.38 | 0.46 | yes | yes |
| iiv_v_vs_proportional_sparse | 12 x 6 | variance log sd se | `ETA_V` | locally identified at tested points | 0.015 | 0.31 | 0.37 | yes | yes |
| iiv_v_vs_proportional_sparse | 24 x 3 | variance log sd se | `ETA_V` | locally identified at tested points | 0.016 | 0.27 | 0.32 | yes | yes |
| iiv_v_vs_proportional_sparse | 24 x 6 | variance log sd se | `ETA_V` | locally identified at tested points | 0.015 | 0.22 | 0.24 | no | yes |
| iiv_v_vs_proportional_sparse | 48 x 6 | variance log sd se | `ETA_V` | locally identified at tested points | 0.015 | 0.16 | 0.16 | no | yes |
| deep_peripheral_extrapolation | 12 x 3 | fixed effect direction | — | locally unidentifiable under design | -1.8e-19 | — | — | yes | yes |
| deep_peripheral_extrapolation | 12 x 6 | fixed effect direction | — | weakly informed under design | 1.6e-09 | — | — | yes | yes |
| deep_peripheral_extrapolation | 24 x 3 | fixed effect direction | — | locally unidentifiable under design | 4.6e-19 | — | — | yes | yes |
| deep_peripheral_extrapolation | 24 x 6 | fixed effect direction | — | weakly informed under design | 1.6e-09 | — | — | yes | yes |
| deep_peripheral_extrapolation | 48 x 6 | fixed effect direction | — | weakly informed under design | 1.6e-09 | — | — | yes | yes |
<!-- design_check:end -->

<!-- external:start -->
The external-comparison report (`just population-screening-external`) is not checked in.
<!-- external:end -->

<!-- truth_gates:start -->
| Scenario | Subjects x samples | Truth passes every gate | Truth locally identified | Truth uncertainty qualified | Gates the truth failed (replicates) | Truth metric outcomes |
|---|---|---:|---:|---:|---|---|
| iv_truth_1cmt | 12 x 4 | 50% (1/2, ±41) | 100% (2/2, ±33) | 50% (1/2, ±41) | uncertainty_qualified 1 | PositiveDefinite 2 |
| iv_truth_2cmt | 12 x 4 | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | expected_information_full_rank 1, metric_qualifies 2, uncertainty_qualified 2 | RegularizedRankDeficient 2 |
| residual_truth_proportional | 12 x 4 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | — | PositiveDefinite 2 |
| iiv_truth_no_ka | 12 x 4 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | — | PositiveDefinite 2 |
| tiny_peripheral_sparse | 12 x 4 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | expected_information_full_rank 2, metric_qualifies 2, uncertainty_qualified 2 | RegularizedRankDeficient 2 |
| absorption_truth_transit | 12 x 4 | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | converged 1, metric_qualifies 2, no_flagged_laplace_block 1, uncertainty_qualified 2 | RegularizedIndefinite 1, RegularizedRankDeficient 1 |
| weak_iiv_ka_near_boundary | 12 x 4 | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | metric_qualifies 1, uncertainty_qualified 2 | PositiveDefinite 1, RegularizedRankDeficient 1 |
| iiv_v_vs_proportional_sparse | 12 x 4 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | — | PositiveDefinite 2 |
| deep_peripheral_extrapolation | 12 x 4 | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | expected_information_full_rank 2, metric_qualifies 1, uncertainty_qualified 1 | PositiveDefinite 1, RegularizedRankDeficient 1 |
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
| tiny_peripheral_sparse | 12 x 4 | CL | 4 | 2 | -1.02 | 1.66 | 1.86 | 0.777 | 50% (1/2, ±41) |
| tiny_peripheral_sparse | 12 x 4 | V | 20 | 2 | 4.02 | 4.07 | 0.902 | 1.63 | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | CL | 4 | 2 | -0.252 | 0.617 | 0.797 | 0.118 | 50% (1/2, ±41) |
| absorption_truth_transit | 12 x 4 | V | 20 | 2 | 4.21 | 4.48 | 2.17 | 1.6 | 50% (1/2, ±41) |
| weak_iiv_ka_near_boundary | 12 x 4 | CL | 4 | 2 | -0.0469 | 0.327 | 0.458 | 0.418 | 100% (2/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | V | 20 | 2 | -1.8 | 1.81 | 0.0589 | 2.3 | 100% (2/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | CL | 4 | 2 | 0.0545 | 0.571 | 0.804 | 0.274 | 50% (1/2, ±41) |
| iiv_v_vs_proportional_sparse | 12 x 4 | V | 20 | 2 | -0.543 | 1.62 | 2.16 | 1.05 | 50% (1/2, ±41) |
| deep_peripheral_extrapolation | 12 x 4 | CL | 4 | 2 | 0.0821 | 0.335 | 0.459 | 0.924 | 100% (2/2, ±33) |
| deep_peripheral_extrapolation | 12 x 4 | V | 20 | 2 | -1.53 | 2.19 | 2.21 | 1.49 | 50% (1/2, ±41) |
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
| iv_truth_2cmt | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.05 ± 2.7e-06 | 0.05 | 3.75e-06 | 0.00263 | 0.0103 | 0% (0/2, ±33) | 100% (2/2, ±33) |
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
| tiny_peripheral_sparse | 12 x 4 | `CL` | 4 | 2 | -1.02 ± 1.3 | 1.66 | 1.86 | 0.777 | 3.05 | 50% (1/2, ±41) | — |
| tiny_peripheral_sparse | 12 x 4 | `Q` | 0.05 | 2 | 1.13 ± 1.2 | 1.63 | 1.66 | 0.463 | 1.81 | 0% (0/2, ±33) | — |
| tiny_peripheral_sparse | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.000932 ± 0.0048 | 0.00493 | 0.00685 | 0.00797 | 0.0313 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | -0.0773 ± 0.023 | 0.0805 | 0.0321 | 0.0196 | 0.0768 | 50% (1/2, ±41) | 50% (1/2, ±41) |
| tiny_peripheral_sparse | 12 x 4 | `V` | 20 | 2 | 4.02 ± 0.64 | 4.07 | 0.902 | 1.63 | 6.38 | 0% (0/2, ±33) | — |
| tiny_peripheral_sparse | 12 x 4 | `VP` | 2 | 2 | 7.07e+14 ± 7.1e+14 | 1e+15 | 1e+15 | 7.07e+17 | 2.77e+18 | 100% (2/2, ±33) | — |
| tiny_peripheral_sparse | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.00762 ± 0.0038 | 0.00852 | 0.00539 | 0.0315 | 0.124 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | 0.133 ± 0.1 | 0.167 | 0.142 | 0.241 | 0.943 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | -0.0358 ± 0.0072 | 0.0365 | 0.0102 | 0.0229 | 0.0897 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | `CL` | 4 | 2 | -0.252 ± 0.56 | 0.617 | 0.797 | 0.118 | 0.464 | 50% (1/2, ±41) | — |
| absorption_truth_transit | 12 x 4 | `KTR` | 1.5 | 2 | -0.165 ± 0.28 | 0.329 | 0.403 | 0.108 | 0.423 | 50% (1/2, ±41) | — |
| absorption_truth_transit | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.000742 ± 0.00019 | 0.000765 | 0.000263 | 0.00534 | 0.0209 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | -0.0584 ± 0.042 | 0.0717 | 0.0588 | 2.74e-05 | 0.000107 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| absorption_truth_transit | 12 x 4 | `V` | 20 | 2 | 4.21 ± 1.5 | 4.48 | 2.17 | 1.6 | 6.28 | 50% (1/2, ±41) | — |
| absorption_truth_transit | 12 x 4 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 2 | 0.0352 ± 0.022 | 0.0413 | 0.0304 | 0.0123 | 0.0482 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 2 | -0.0178 ± 0.026 | 0.0317 | 0.0371 | 0.0314 | 0.123 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.0466 ± 0.086 | 0.0974 | 0.121 | 0.0134 | 0.0524 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | 0.00121 ± 0.068 | 0.0685 | 0.0968 | 0.00746 | 0.0292 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | `omega_variance[ETA_KA]` | 0.16 | 2 | 0.0186 ± 0.018 | 0.0261 | 0.0258 | 0.0489 | 0.192 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | 0.0787 ± 0.032 | 0.0848 | 0.0447 | 0.0523 | 0.205 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | `CL` | 4 | 2 | -0.0469 ± 0.32 | 0.327 | 0.458 | 0.418 | 1.64 | 100% (2/2, ±33) | — |
| weak_iiv_ka_near_boundary | 12 x 4 | `Ka` | 1.2 | 2 | 0.0282 ± 0.076 | 0.0808 | 0.107 | 0.158 | 0.62 | 100% (2/2, ±33) | — |
| weak_iiv_ka_near_boundary | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.00499 ± 0.014 | 0.0152 | 0.0202 | 0.0124 | 0.0486 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | -0.0165 ± 0.036 | 0.0393 | 0.0505 | 0.0687 | 0.269 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | `V` | 20 | 2 | -1.8 ± 0.042 | 1.81 | 0.0589 | 2.3 | 9.02 | 100% (2/2, ±33) | — |
| weak_iiv_ka_near_boundary | 12 x 4 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 2 | 0.00221 ± 0.038 | 0.0385 | 0.0544 | 0.0464 | 0.182 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 2 | 0.00127 ± 0.009 | 0.00906 | 0.0127 | 0.0307 | 0.12 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.00123 ± 0.016 | 0.0161 | 0.0227 | 0.0439 | 0.172 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | 0.0198 ± 0.0042 | 0.0203 | 0.00593 | 0.0543 | 0.213 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | `omega_variance[ETA_KA]` | 0.01 | 2 | 0.00468 ± 0.001 | 0.00478 | 0.00142 | 0.0302 | 0.118 | 100% (2/2, ±33) | 50% (1/2, ±41) |
| weak_iiv_ka_near_boundary | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | -0.032 ± 0.011 | 0.0337 | 0.015 | 0.053 | 0.208 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | `CL` | 4 | 2 | 0.0545 ± 0.57 | 0.571 | 0.804 | 0.274 | 1.07 | 50% (1/2, ±41) | — |
| iiv_v_vs_proportional_sparse | 12 x 4 | `SIGMA_PROP` | 0.15 | 2 | -0.0201 ± 0.0055 | 0.0208 | 0.00784 | 0.0182 | 0.0712 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | `V` | 20 | 2 | -0.543 ± 1.5 | 1.62 | 2.16 | 1.05 | 4.1 | 50% (1/2, ±41) | — |
| iiv_v_vs_proportional_sparse | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 2 | 0.00929 ± 0.018 | 0.0202 | 0.0253 | 0.014 | 0.0549 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | -0.0391 ± 0.017 | 0.0425 | 0.0236 | 0.0233 | 0.0914 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | `omega_variance[ETA_V]` | 0.0225 | 2 | -0.000338 ± 0.0013 | 0.00133 | 0.00182 | 0.0143 | 0.0559 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| deep_peripheral_extrapolation | 12 x 4 | `CL` | 4 | 2 | 0.0821 ± 0.32 | 0.335 | 0.459 | 0.924 | 3.62 | 100% (2/2, ±33) | — |
| deep_peripheral_extrapolation | 12 x 4 | `Q` | 0.3 | 2 | 0.109 ± 0.19 | 0.222 | 0.273 | 0.795 | 3.12 | 100% (2/2, ±33) | — |
| deep_peripheral_extrapolation | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.0047 ± 0.005 | 0.00687 | 0.00709 | 0.00826 | 0.0324 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| deep_peripheral_extrapolation | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | 0.00923 ± 0.11 | 0.11 | 0.154 | 0.0295 | 0.116 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| deep_peripheral_extrapolation | 12 x 4 | `V` | 20 | 2 | -1.53 ± 1.6 | 2.19 | 2.21 | 1.49 | 5.84 | 50% (1/2, ±41) | — |
| deep_peripheral_extrapolation | 12 x 4 | `VP` | 60 | 2 | -32.8 ± 17 | 36.8 | 23.5 | 114 | 446 | 100% (2/2, ±33) | — |
| deep_peripheral_extrapolation | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.0121 ± 0.014 | 0.0182 | 0.0191 | 0.0251 | 0.0984 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| deep_peripheral_extrapolation | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | -0.0157 ± 0.014 | 0.0212 | 0.0201 | 0.0468 | 0.183 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| deep_peripheral_extrapolation | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | -0.0397 ± 0.029 | 0.0489 | 0.0406 | 0.0325 | 0.127 | 50% (1/2, ±41) | 0% (0/2, ±33) |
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
| absorption_truth_transit | 12 x 4 | `CL` | 4 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 4 | `KTR` | 1.5 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 4 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 4 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 4 | `V` | 20 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 4 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 4 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 4 | `omega_variance[ETA_KA]` | 0.16 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 4 | `CL` | 4 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 4 | `Ka` | 1.2 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 4 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 4 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 4 | `V` | 20 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 4 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 4 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 4 | `omega_variance[ETA_KA]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iiv_v_vs_proportional_sparse | 12 x 4 | `CL` | 4 | 2 | 0.0545 ± 0.57 | 0.571 | 0.804 | 0.274 | 1.07 | 50% (1/2, ±41) |
| iiv_v_vs_proportional_sparse | 12 x 4 | `SIGMA_PROP` | 0.15 | 2 | -0.0201 ± 0.0055 | 0.0208 | 0.00784 | 0.0182 | 0.0712 | 100% (2/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | `V` | 20 | 2 | -0.543 ± 1.5 | 1.62 | 2.16 | 1.05 | 4.1 | 50% (1/2, ±41) |
| iiv_v_vs_proportional_sparse | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 2 | 0.00929 ± 0.018 | 0.0202 | 0.0253 | 0.014 | 0.0549 | 100% (2/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | -0.0391 ± 0.017 | 0.0425 | 0.0236 | 0.0233 | 0.0914 | 50% (1/2, ±41) |
| iiv_v_vs_proportional_sparse | 12 x 4 | `omega_variance[ETA_V]` | 0.0225 | 2 | -0.000338 ± 0.0013 | 0.00133 | 0.00182 | 0.0143 | 0.0559 | 100% (2/2, ±33) |
| deep_peripheral_extrapolation | 12 x 4 | `CL` | 4 | 1 | -0.242 | 0.242 | — | 1.07 | 4.19 | 100% (1/1, ±40) |
| deep_peripheral_extrapolation | 12 x 4 | `Q` | 0.3 | 1 | 0.303 | 0.303 | — | 0.966 | 3.79 | 100% (1/1, ±40) |
| deep_peripheral_extrapolation | 12 x 4 | `SIGMA_ADD` | 0.05 | 1 | -0.00972 | 0.00972 | — | 0.0093 | 0.0365 | 100% (1/1, ±40) |
| deep_peripheral_extrapolation | 12 x 4 | `SIGMA_PROP` | 0.1 | 1 | 0.118 | 0.118 | — | 0.059 | 0.231 | 0% (0/1, ±40) |
| deep_peripheral_extrapolation | 12 x 4 | `V` | 20 | 1 | -3.1 | 3.1 | — | 1.35 | 5.3 | 0% (0/1, ±40) |
| deep_peripheral_extrapolation | 12 x 4 | `VP` | 60 | 1 | -16.2 | 16.2 | — | 156 | 613 | 100% (1/1, ±40) |
| deep_peripheral_extrapolation | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 1 | -0.0257 | 0.0257 | — | 0.0256 | 0.1 | 100% (1/1, ±40) |
| deep_peripheral_extrapolation | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 1 | -0.03 | 0.03 | — | 0.0472 | 0.185 | 100% (1/1, ±40) |
| deep_peripheral_extrapolation | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 1 | -0.0683 | 0.0683 | — | 0.0326 | 0.128 | 0% (0/1, ±40) |
<!-- parameters_conditional:end -->

<!-- held_out:start -->
| Scenario | Subjects x samples | Truth candidate, mean held-out objective | Leader, mean held-out objective |
|---|---|---:|---:|
| iv_truth_1cmt | 12 x 4 | 102.36 ± 27 | 129.79 |
| iv_truth_2cmt | 12 x 4 | 81.469 ± 34 | — |
| residual_truth_proportional | 12 x 4 | 6.0753 ± 17 | 6.0753 ± 17 |
| iiv_truth_no_ka | 12 x 4 | 38.817 ± 48 | 38.817 ± 48 |
| tiny_peripheral_sparse | 12 x 4 | 44.056 ± 47 | — |
| absorption_truth_transit | 12 x 4 | 30.904 ± 6.3 | — |
| weak_iiv_ka_near_boundary | 12 x 4 | 101.28 ± 71 | — |
| iiv_v_vs_proportional_sparse | 12 x 4 | 3.1282 ± 39 | 3.1282 ± 39 |
| deep_peripheral_extrapolation | 12 x 4 | 7.3419 ± 3.8 | — |
<!-- held_out:end -->

<!-- predictive:start -->
| Scenario | Subjects x samples | Truth NPDE mean ± SE | Truth NPDE variance ± SE | Leader NPDE mean ± SE | Leader NPDE variance ± SE | Leader held-out not worse than truth | Held-out best is the truth |
|---|---|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | -0.0661 ± 0.018 | 1.02 ± 0.07 | -0.0837 | 0.952 | 50% (1/2, ±41) | 50% (1/2, ±41) |
| iv_truth_2cmt | 12 x 4 | 0.00209 ± 0.057 | 1.11 ± 0.12 | — | — | 0% (0/2, ±33) | 50% (1/2, ±41) |
| residual_truth_proportional | 12 x 4 | -0.0394 ± 0.075 | 0.999 ± 0.018 | -0.0394 ± 0.075 | 0.999 ± 0.018 | 100% (2/2, ±33) | 50% (1/2, ±41) |
| iiv_truth_no_ka | 12 x 4 | -0.00276 ± 0.042 | 1.03 ± 0.09 | -0.00276 ± 0.042 | 1.03 ± 0.09 | 100% (2/2, ±33) | 100% (2/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | -0.0167 ± 0.012 | 0.982 ± 0.072 | — | — | 0% (0/2, ±33) | 50% (1/2, ±41) |
| absorption_truth_transit | 12 x 4 | -0.0187 ± 0.086 | 1.28 ± 0.029 | — | — | 0% (0/2, ±33) | 100% (2/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | -0.0159 ± 0.068 | 1.02 ± 0.015 | — | — | 0% (0/2, ±33) | 0% (0/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | 0.0597 ± 0.0068 | 0.894 ± 0.00044 | 0.0597 ± 0.0068 | 0.894 ± 0.00044 | 100% (2/2, ±33) | 50% (1/2, ±41) |
| deep_peripheral_extrapolation | 12 x 4 | 0.0359 ± 0.0077 | 1.13 ± 0.11 | — | — | 0% (0/2, ±33) | 50% (1/2, ±41) |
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
| iv_truth_2cmt | 12 x 4 | objective only | disposition 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iv_truth_2cmt | 12 x 4 | rank only | disposition 0/1/1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0/4 |
| residual_truth_proportional | 12 x 4 | geometric v1 | residual 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/6 |
| residual_truth_proportional | 12 x 4 | geometric v2 (main) | residual 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/6 |
| residual_truth_proportional | 12 x 4 | objective only | residual 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/6 |
| residual_truth_proportional | 12 x 4 | rank only | residual 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/6 |
| iiv_truth_no_ka | 12 x 4 | geometric v1 | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iiv_truth_no_ka | 12 x 4 | geometric v2 (main) | iiv 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iiv_truth_no_ka | 12 x 4 | objective only | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iiv_truth_no_ka | 12 x 4 | rank only | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | geometric v1 | disposition 0/1/1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | geometric v2 (main) | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | objective only | disposition 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | rank only | disposition 0/2/2 | 100% (2/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 50% (1/2, ±41) | 0/4 |
| absorption_truth_transit | 12 x 4 | geometric v1 | input_absorption 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| absorption_truth_transit | 12 x 4 | geometric v2 (main) | input_absorption 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| absorption_truth_transit | 12 x 4 | objective only | input_absorption 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| absorption_truth_transit | 12 x 4 | rank only | input_absorption 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v1 | iiv 0/2/2 | 100% (2/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | 0/4 |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v2 (main) | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| weak_iiv_ka_near_boundary | 12 x 4 | objective only | iiv 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| weak_iiv_ka_near_boundary | 12 x 4 | rank only | iiv 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v1 | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v2 (main) | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iiv_v_vs_proportional_sparse | 12 x 4 | objective only | iiv 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iiv_v_vs_proportional_sparse | 12 x 4 | rank only | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| deep_peripheral_extrapolation | 12 x 4 | geometric v1 | disposition 0/1/1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0/4 |
| deep_peripheral_extrapolation | 12 x 4 | geometric v2 (main) | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| deep_peripheral_extrapolation | 12 x 4 | objective only | disposition 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| deep_peripheral_extrapolation | 12 x 4 | rank only | disposition 0/2/2 | 100% (2/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 50% (1/2, ±41) | 0/4 |
<!-- proposals:end -->

<!-- intended_use:start -->
| Scenario | Summary | Time (h) | Dose (mg) | Route | Envelope factor | Truth value (mg/L) |
|---|---|---:|---:|---|---:|---:|
| iv_truth_1cmt | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| iv_truth_2cmt | typical concentration | 24 | 100 | iv | 1.1 | 1.301 |
| residual_truth_proportional | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| iiv_truth_no_ka | typical concentration | 24 | 100 | extravascular | 1.1 | 0.04938 |
| tiny_peripheral_sparse | typical concentration | 24 | 100 | iv | 1.1 | 0.04381 |
| absorption_truth_transit | typical concentration | 24 | 100 | extravascular | 1.1 | 0.06321 |
| weak_iiv_ka_near_boundary | typical concentration | 24 | 100 | extravascular | 1.1 | 0.04938 |
| iiv_v_vs_proportional_sparse | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| deep_peripheral_extrapolation | typical concentration | 72 | 100 | iv | 1.1 | 0.006057 |

| Scenario | Subjects x samples | Truth fits | Truth fit bias ± SE (mg/L) | RMSE (mg/L) |
|---|---|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | 2 | -0.0176 ± 0.0011 | 0.0176 |
| iv_truth_2cmt | 12 x 4 | 2 | 0.0408 ± 0.24 | 0.241 |
| residual_truth_proportional | 12 x 4 | 2 | 0.00426 ± 0.013 | 0.0132 |
| iiv_truth_no_ka | 12 x 4 | 2 | -0.00687 ± 0.0065 | 0.00945 |
| tiny_peripheral_sparse | 12 x 4 | 2 | 0.0229 ± 0.015 | 0.0272 |
| absorption_truth_transit | 12 x 4 | 2 | 0.116 ± 0.11 | 0.161 |
| weak_iiv_ka_near_boundary | 12 x 4 | 2 | -0.00998 ± 0.015 | 0.0181 |
| iiv_v_vs_proportional_sparse | 12 x 4 | 2 | -0.00287 ± 0.014 | 0.0145 |
| deep_peripheral_extrapolation | 12 x 4 | 2 | 0.00715 ± 0.0071 | 0.0101 |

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
| absorption_truth_transit | 12 x 4 | geometric v1 | 0 | — | 0% (0/2, ±33) | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | geometric v2 (main) | 0 | — | 0% (0/2, ±33) | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | objective only | 1 | 1 | 50% (1/2, ±41) | 50% (1/2, ±41) |
| absorption_truth_transit | 12 x 4 | rank only | 2 | 1.89 ± 0.76 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v1 | 2 | 1 ± 0 | 50% (1/2, ±41) | 100% (2/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v2 (main) | 2 | 1 ± 0 | 50% (1/2, ±41) | 100% (2/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | objective only | 2 | 1.1 ± 0.0019 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | rank only | 2 | 1.1 ± 0.0019 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v1 | 2 | 1.02 ± 0.018 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v2 (main) | 2 | 1.02 ± 0.018 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | objective only | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | rank only | 2 | 1.02 ± 0.018 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| deep_peripheral_extrapolation | 12 x 4 | geometric v1 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| deep_peripheral_extrapolation | 12 x 4 | geometric v2 (main) | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| deep_peripheral_extrapolation | 12 x 4 | objective only | 2 | 7.73e+04 ± 6.1e+04 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| deep_peripheral_extrapolation | 12 x 4 | rank only | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
<!-- intended_use:end -->

<!-- evidence-tier: smoke -->
