# Population screening campaign (issue #50)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just population-screening-full`; a smoke run never writes it.

<!-- rates:start -->
| Scenario | Subjects x samples | Policy | Preferred | Plausible alternatives | Indeterminate | Recovery | False certainty | Mean leader margin | Mean leader separation |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_1cmt | 12 x 4 | geometric v2 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_1cmt | 12 x 4 | objective only | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_1cmt | 12 x 4 | rank only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_2cmt | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_2cmt | 12 x 4 | geometric v2 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_2cmt | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 23.4 | — |
| iv_truth_2cmt | 12 x 4 | rank only | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | — | — |
| residual_truth_proportional | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0% (0/2, ±33) | 25.9 | 30.2 |
| residual_truth_proportional | 12 x 4 | geometric v2 (main) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 51.6 | 32.8 |
| residual_truth_proportional | 12 x 4 | objective only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0.000982 | — |
| residual_truth_proportional | 12 x 4 | rank only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_truth_no_ka | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_truth_no_ka | 12 x 4 | geometric v2 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_truth_no_ka | 12 x 4 | objective only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0.338 | — |
| iiv_truth_no_ka | 12 x 4 | rank only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| tiny_peripheral_sparse | 12 x 4 | geometric v1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | — | — |
| tiny_peripheral_sparse | 12 x 4 | geometric v2 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| tiny_peripheral_sparse | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | — | — |
| tiny_peripheral_sparse | 12 x 4 | rank only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | — | — |
<!-- rates:end -->

<!-- limits:start -->
The smoke tier runs two replicates per cell: its rates have no operating-characteristic meaning and are not held to the preregistered limits (`PROTOCOL.md`).
<!-- limits:end -->

<!-- counts:start -->
| Scenario | Subjects x samples | Planned | Generated | Evaluable | Failed | Truth fitted | Truth converged | Truth uncertainty qualified | Mean arms moving | Failures by class |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| iv_truth_1cmt | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 50% (1/2, ±41) | 0.5 | — |
| iv_truth_2cmt | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 1 | — |
| residual_truth_proportional | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | 0 | — |
| iiv_truth_no_ka | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | 1 | — |
| tiny_peripheral_sparse | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0.5 | — |
<!-- counts:end -->

<!-- truth_gates:start -->
| Scenario | Subjects x samples | Truth passes every gate | Truth locally identified | Truth uncertainty qualified | Gates the truth failed (replicates) | Truth metric outcomes |
|---|---|---:|---:|---:|---|---|
| iv_truth_1cmt | 12 x 4 | 50% (1/2, ±41) | 100% (2/2, ±33) | 50% (1/2, ±41) | uncertainty_qualified 1 | PositiveDefinite 2 |
| iv_truth_2cmt | 12 x 4 | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | expected_information_full_rank 1, metric_qualifies 2, uncertainty_qualified 2 | RegularizedRankDeficient 2 |
| residual_truth_proportional | 12 x 4 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | — | PositiveDefinite 2 |
| iiv_truth_no_ka | 12 x 4 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | — | PositiveDefinite 2 |
| tiny_peripheral_sparse | 12 x 4 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | converged 1, expected_information_full_rank 2, metric_qualifies 2, uncertainty_qualified 2 | RegularizedIndefinite 1, RegularizedRankDeficient 1 |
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
| tiny_peripheral_sparse | 12 x 4 | CL | 4 | 2 | -0.87 | 1.45 | 1.65 | 0.792 | 100% (2/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | V | 20 | 2 | 4.2 | 4.27 | 1.15 | 1.64 | 0% (0/2, ±33) |
<!-- recovery:end -->

<!-- held_out:start -->
| Scenario | Subjects x samples | Truth candidate, mean held-out objective | Leader, mean held-out objective |
|---|---|---:|---:|
| iv_truth_1cmt | 12 x 4 | 26.674 | — |
| iv_truth_2cmt | 12 x 4 | 138.31 | — |
| residual_truth_proportional | 12 x 4 | -18.872 | -18.872 |
| iiv_truth_no_ka | 12 x 4 | 56.525 | — |
| tiny_peripheral_sparse | 12 x 4 | 18.832 | — |
<!-- held_out:end -->

<!-- evidence-tier: smoke -->
