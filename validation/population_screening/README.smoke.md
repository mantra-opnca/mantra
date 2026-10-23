# Population screening campaign (issue #50)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just population-screening-full`; a smoke run never writes it.

<!-- progress:start -->
Every policy on the latest full run (`7ca76a7f`), over its 32 cell-replicates (each policy decides the same fits):

| Policy | Limits met | Counted limits met | Recoveries (of 32) | False certainties | False indeterminacies | Limits missed |
|---|---:|---:|---:|---:|---:|---|
| geometric v1 | 39 of 60 | 39 of 59 | 7 | 4 | 13 | 21 limits |
| geometric v2 | 50 of 60 | 50 of 59 | 14 | 1 | 7 | 10 limits |
| geometric v3 | 51 of 60 | 51 of 59 | 14 | 0 | 8 | 9 limits |
| geometric v4 | 53 of 60 | 53 of 59 | 16 | 0 | 6 | 7 limits |
| geometric v5 (main) | 53 of 60 | 53 of 59 | 16 | 0 | 6 | 7 limits |
| objective only | 55 of 60 | — | 21 | 0 | 2 | `iv_truth_1cmt` (recovery floor); `residual_truth_proportional` (recovery floor); `iiv_truth_no_ka` (recovery floor); `iiv_v_vs_proportional_sparse` (class-or-indeterminate floor); `blq_censored_1cmt` (recovery floor) |
| rank only | 41 of 60 | — | 7 | 6 | 0 | 19 limits |
<!-- progress:end -->

<!-- screen:start -->
The screen is an on-demand tier; its prediction is on the full page.
<!-- screen:end -->

<!-- rates:start -->
| Scenario | Subjects x samples | Policy | Preferred | Plausible alternatives | Indeterminate | Recovery | False certainty | Mean leader margin | Mean leader separation |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_1cmt | 12 x 4 | geometric v2 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | — | — |
| iv_truth_1cmt | 12 x 4 | geometric v3 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | — | — |
| iv_truth_1cmt | 12 x 4 | geometric v4 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | — | — |
| iv_truth_1cmt | 12 x 4 | geometric v5 (main) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | — | — |
| iv_truth_1cmt | 12 x 4 | objective only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0.508 ± 0.24 | — |
| iv_truth_1cmt | 12 x 4 | rank only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_2cmt | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_2cmt | 12 x 4 | geometric v2 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_2cmt | 12 x 4 | geometric v3 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_2cmt | 12 x 4 | geometric v4 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_2cmt | 12 x 4 | geometric v5 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iv_truth_2cmt | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 23.4 ± 4.3 | — |
| iv_truth_2cmt | 12 x 4 | rank only | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | — | — |
| residual_truth_proportional | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0% (0/2, ±33) | 25.9 ± 26 | 30.2 ± 30 |
| residual_truth_proportional | 12 x 4 | geometric v2 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 51.6 ± 0.22 | 32.8 ± 28 |
| residual_truth_proportional | 12 x 4 | geometric v3 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 51.6 ± 0.22 | 10.5 ± 0.77 |
| residual_truth_proportional | 12 x 4 | geometric v4 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 51.6 ± 0.22 | 10.5 ± 0.77 |
| residual_truth_proportional | 12 x 4 | geometric v5 (main) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 51.6 ± 0.22 | 10.5 ± 0.77 |
| residual_truth_proportional | 12 x 4 | objective only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0.000982 ± 0.00098 | — |
| residual_truth_proportional | 12 x 4 | rank only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_truth_no_ka | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_truth_no_ka | 12 x 4 | geometric v2 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_truth_no_ka | 12 x 4 | geometric v3 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_truth_no_ka | 12 x 4 | geometric v4 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_truth_no_ka | 12 x 4 | geometric v5 (main) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_truth_no_ka | 12 x 4 | objective only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0.338 ± 0.32 | — |
| iiv_truth_no_ka | 12 x 4 | rank only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| tiny_peripheral_sparse | 12 x 4 | geometric v1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | — | — |
| tiny_peripheral_sparse | 12 x 4 | geometric v2 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| tiny_peripheral_sparse | 12 x 4 | geometric v3 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| tiny_peripheral_sparse | 12 x 4 | geometric v4 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| tiny_peripheral_sparse | 12 x 4 | geometric v5 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| tiny_peripheral_sparse | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| tiny_peripheral_sparse | 12 x 4 | rank only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | — | — |
| absorption_truth_transit | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| absorption_truth_transit | 12 x 4 | geometric v2 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| absorption_truth_transit | 12 x 4 | geometric v3 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| absorption_truth_transit | 12 x 4 | geometric v4 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| absorption_truth_transit | 12 x 4 | geometric v5 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| absorption_truth_transit | 12 x 4 | objective only | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | — | — |
| absorption_truth_transit | 12 x 4 | rank only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v1 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | — | — |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v2 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v3 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v4 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v5 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| weak_iiv_ka_near_boundary | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| weak_iiv_ka_near_boundary | 12 x 4 | rank only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 4.71 ± 0.5 | 0.67 ± 0.33 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v2 | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 4.71 ± 0.5 | 0.67 ± 0.33 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v3 | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0% (0/2, ±33) | 4.71 ± 0.5 | 7.8 ± 1.5 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v4 | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 4.71 ± 0.5 | 7.8 ± 1.5 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v5 (main) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 4.71 ± 0.5 | 7.8 ± 1.5 |
| iiv_v_vs_proportional_sparse | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 4.71 ± 0.5 | — |
| iiv_v_vs_proportional_sparse | 12 x 4 | rank only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| deep_peripheral_extrapolation | 12 x 4 | geometric v1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | — | — |
| deep_peripheral_extrapolation | 12 x 4 | geometric v2 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| deep_peripheral_extrapolation | 12 x 4 | geometric v3 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| deep_peripheral_extrapolation | 12 x 4 | geometric v4 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| deep_peripheral_extrapolation | 12 x 4 | geometric v5 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| deep_peripheral_extrapolation | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| deep_peripheral_extrapolation | 12 x 4 | rank only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | — | — |
| blq_censored_1cmt | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| blq_censored_1cmt | 12 x 4 | geometric v2 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| blq_censored_1cmt | 12 x 4 | geometric v3 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| blq_censored_1cmt | 12 x 4 | geometric v4 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| blq_censored_1cmt | 12 x 4 | geometric v5 (main) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| blq_censored_1cmt | 12 x 4 | objective only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0.154 ± 0.092 | — |
| blq_censored_1cmt | 12 x 4 | rank only | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | — | — |
| covariate_wt_on_cl | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0% (0/2, ±33) | 3 ± 1.3 | 134 ± 1.7 |
| covariate_wt_on_cl | 12 x 4 | geometric v2 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 4.25 | 132 |
| covariate_wt_on_cl | 12 x 4 | geometric v3 | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0% (0/2, ±33) | 3 ± 1.3 | 72.3 ± 49 |
| covariate_wt_on_cl | 12 x 4 | geometric v4 | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 3 ± 1.3 | 72.3 ± 49 |
| covariate_wt_on_cl | 12 x 4 | geometric v5 (main) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 3 ± 1.3 | 72.3 ± 49 |
| covariate_wt_on_cl | 12 x 4 | objective only | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 3 ± 1.3 | — |
| covariate_wt_on_cl | 12 x 4 | rank only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| covariate_weak_effect | 12 x 4 | geometric v1 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| covariate_weak_effect | 12 x 4 | geometric v2 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| covariate_weak_effect | 12 x 4 | geometric v3 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| covariate_weak_effect | 12 x 4 | geometric v4 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| covariate_weak_effect | 12 x 4 | geometric v5 (main) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| covariate_weak_effect | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| covariate_weak_effect | 12 x 4 | rank only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | — | — |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v1 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v2 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v3 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v4 | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v5 (main) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| recirculation_vs_peripheral_iv | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 21.2 | — |
| recirculation_vs_peripheral_iv | 12 x 4 | rank only | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | — | — |
| iov_cl_lumped | 12 x 4 | geometric v1 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 48.1 ± 3.7 | 5.21 ± 0.8 |
| iov_cl_lumped | 12 x 4 | geometric v2 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 48.1 ± 3.7 | 5.21 ± 0.8 |
| iov_cl_lumped | 12 x 4 | geometric v3 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 48.1 ± 3.7 | 170 ± 26 |
| iov_cl_lumped | 12 x 4 | geometric v4 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 48.1 ± 3.7 | 170 ± 26 |
| iov_cl_lumped | 12 x 4 | geometric v5 (main) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 48.1 ± 3.7 | 170 ± 26 |
| iov_cl_lumped | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 48.1 ± 3.7 | — |
| iov_cl_lumped | 12 x 4 | rank only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iov_cl_occasion | 12 x 4 | geometric v1 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 44.3 ± 12 | 5.38 ± 1 |
| iov_cl_occasion | 12 x 4 | geometric v2 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 44.3 ± 12 | 5.38 ± 1 |
| iov_cl_occasion | 12 x 4 | geometric v3 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 44.3 ± 12 | 165 ± 62 |
| iov_cl_occasion | 12 x 4 | geometric v4 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 44.3 ± 12 | 165 ± 62 |
| iov_cl_occasion | 12 x 4 | geometric v5 (main) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 44.3 ± 12 | 165 ± 62 |
| iov_cl_occasion | 12 x 4 | objective only | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 44.3 ± 12 | — |
| iov_cl_occasion | 12 x 4 | rank only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
| iiv_vs_iov_sparse | 12 x 4 | geometric v1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 21.4 | 5.37 |
| iiv_vs_iov_sparse | 12 x 4 | geometric v2 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 21.4 | 5.37 |
| iiv_vs_iov_sparse | 12 x 4 | geometric v3 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 21.4 | 77.6 |
| iiv_vs_iov_sparse | 12 x 4 | geometric v4 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 21.4 | 77.6 |
| iiv_vs_iov_sparse | 12 x 4 | geometric v5 (main) | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 21.4 | 77.6 |
| iiv_vs_iov_sparse | 12 x 4 | objective only | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0% (0/2, ±33) | 21.4 | — |
| iiv_vs_iov_sparse | 12 x 4 | rank only | 0% (0/2, ±33) | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | — | — |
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
| iiv_v_vs_proportional_sparse | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | 0.5 | — |
| deep_peripheral_extrapolation | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 50% (1/2, ±41) | 0.5 | — |
| blq_censored_1cmt | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | 0 | — |
| covariate_wt_on_cl | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | 0 | — |
| covariate_weak_effect | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | 0 | — |
| recirculation_vs_peripheral_iv | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 50% (1/2, ±41) | 0 | — |
| iov_cl_lumped | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | 0 | — |
| iov_cl_occasion | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | 0 | compile_rejection 2 |
| iiv_vs_iov_sparse | 12 x 4 | 2 | 2 | 2 | 0 | 100% (2/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0.5 | — |
<!-- counts:end -->

<!-- arms:start -->
| Scenario | Subjects x samples | Policy | Fold arms | Fold arms with an unconverged refit | Moved: multistart | Moved: subject fold | Moved: residual stratum | Moved: leave one proposal out | Moved: time window thinning | Reported, not counted: unconverged refit | Reported, not counted: leader absent |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | geometric v1 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| iv_truth_1cmt | 12 x 4 | geometric v2 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| iv_truth_1cmt | 12 x 4 | geometric v3 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| iv_truth_1cmt | 12 x 4 | geometric v4 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| iv_truth_1cmt | 12 x 4 | geometric v5 (main) | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| iv_truth_2cmt | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| iv_truth_2cmt | 12 x 4 | geometric v2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| iv_truth_2cmt | 12 x 4 | geometric v3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| iv_truth_2cmt | 12 x 4 | geometric v4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| iv_truth_2cmt | 12 x 4 | geometric v5 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| residual_truth_proportional | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| residual_truth_proportional | 12 x 4 | geometric v2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| residual_truth_proportional | 12 x 4 | geometric v3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| residual_truth_proportional | 12 x 4 | geometric v4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| residual_truth_proportional | 12 x 4 | geometric v5 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iiv_truth_no_ka | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| iiv_truth_no_ka | 12 x 4 | geometric v2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iiv_truth_no_ka | 12 x 4 | geometric v3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iiv_truth_no_ka | 12 x 4 | geometric v4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iiv_truth_no_ka | 12 x 4 | geometric v5 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| tiny_peripheral_sparse | 12 x 4 | geometric v1 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 2 |
| tiny_peripheral_sparse | 12 x 4 | geometric v2 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| tiny_peripheral_sparse | 12 x 4 | geometric v3 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| tiny_peripheral_sparse | 12 x 4 | geometric v4 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| tiny_peripheral_sparse | 12 x 4 | geometric v5 (main) | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| absorption_truth_transit | 12 x 4 | geometric v1 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| absorption_truth_transit | 12 x 4 | geometric v2 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| absorption_truth_transit | 12 x 4 | geometric v3 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| absorption_truth_transit | 12 x 4 | geometric v4 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| absorption_truth_transit | 12 x 4 | geometric v5 (main) | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v5 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v3 | 4 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v5 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| deep_peripheral_extrapolation | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| deep_peripheral_extrapolation | 12 x 4 | geometric v2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| deep_peripheral_extrapolation | 12 x 4 | geometric v3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| deep_peripheral_extrapolation | 12 x 4 | geometric v4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| deep_peripheral_extrapolation | 12 x 4 | geometric v5 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| blq_censored_1cmt | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| blq_censored_1cmt | 12 x 4 | geometric v2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| blq_censored_1cmt | 12 x 4 | geometric v3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| blq_censored_1cmt | 12 x 4 | geometric v4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| blq_censored_1cmt | 12 x 4 | geometric v5 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| covariate_wt_on_cl | 12 x 4 | geometric v1 | 4 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 2 |
| covariate_wt_on_cl | 12 x 4 | geometric v2 | 4 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 2 |
| covariate_wt_on_cl | 12 x 4 | geometric v3 | 4 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 2 |
| covariate_wt_on_cl | 12 x 4 | geometric v4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| covariate_wt_on_cl | 12 x 4 | geometric v5 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| covariate_weak_effect | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| covariate_weak_effect | 12 x 4 | geometric v2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| covariate_weak_effect | 12 x 4 | geometric v3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| covariate_weak_effect | 12 x 4 | geometric v4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| covariate_weak_effect | 12 x 4 | geometric v5 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v5 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| iov_cl_lumped | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iov_cl_lumped | 12 x 4 | geometric v2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iov_cl_lumped | 12 x 4 | geometric v3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iov_cl_lumped | 12 x 4 | geometric v4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iov_cl_lumped | 12 x 4 | geometric v5 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iov_cl_occasion | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iov_cl_occasion | 12 x 4 | geometric v2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iov_cl_occasion | 12 x 4 | geometric v3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iov_cl_occasion | 12 x 4 | geometric v4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iov_cl_occasion | 12 x 4 | geometric v5 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| iiv_vs_iov_sparse | 12 x 4 | geometric v1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| iiv_vs_iov_sparse | 12 x 4 | geometric v2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| iiv_vs_iov_sparse | 12 x 4 | geometric v3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| iiv_vs_iov_sparse | 12 x 4 | geometric v4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| iiv_vs_iov_sparse | 12 x 4 | geometric v5 (main) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
<!-- arms:end -->

<!-- ladder:start -->
The fit-budget ladder is on-demand evidence (`just population-screening-budget-ladder`); no report is checked in.
<!-- ladder:end -->

<!-- design_check:start -->
Design-check report at `3d9e7302`; a variance class is declared where the joint standard error of the effect's log standard deviation is at least 0.3, a covariate class where the joint standard error of the coefficient is at least half the true coefficient, a structural class at every level.

| Scenario | Subjects x samples | Rule | Effect | Fixed-effect FIM state | Smallest relative eigenvalue | Omega block: SE of log SD | Joint observed Hessian: SE of log SD | Joint observed Hessian: SE of the coefficient | Censored records | Class declared | Follows the rule |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| absorption_truth_transit | 12 x 3 | none | — | locally identified at tested points | 0.0052 | — | — | — | — | no | yes |
| absorption_truth_transit | 12 x 6 | none | — | locally identified at tested points | 0.071 | — | — | — | — | no | yes |
| absorption_truth_transit | 24 x 3 | none | — | locally identified at tested points | 0.0052 | — | — | — | — | no | yes |
| absorption_truth_transit | 24 x 6 | none | — | locally identified at tested points | 0.071 | — | — | — | — | no | yes |
| absorption_truth_transit | 48 x 6 | none | — | locally identified at tested points | 0.071 | — | — | — | — | no | yes |
| weak_iiv_ka_near_boundary | 12 x 3 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.0015 | 5.2 | 0.83 | — | — | yes | yes |
| weak_iiv_ka_near_boundary | 12 x 6 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.028 | 0.95 | 0.76 | — | — | yes | yes |
| weak_iiv_ka_near_boundary | 24 x 3 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.0015 | 3.1 | 1.1 | — | — | yes | yes |
| weak_iiv_ka_near_boundary | 24 x 6 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.028 | 0.65 | 0.67 | — | — | yes | yes |
| weak_iiv_ka_near_boundary | 48 x 6 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.028 | 0.45 | 0.44 | — | — | yes | yes |
| iiv_v_vs_proportional_sparse | 12 x 3 | variance log sd se | `ETA_V` | locally identified at tested points | 0.016 | 0.38 | 0.46 | — | — | yes | yes |
| iiv_v_vs_proportional_sparse | 12 x 6 | variance log sd se | `ETA_V` | locally identified at tested points | 0.015 | 0.31 | 0.37 | — | — | yes | yes |
| iiv_v_vs_proportional_sparse | 24 x 3 | variance log sd se | `ETA_V` | locally identified at tested points | 0.016 | 0.27 | 0.32 | — | — | yes | yes |
| iiv_v_vs_proportional_sparse | 24 x 6 | variance log sd se | `ETA_V` | locally identified at tested points | 0.015 | 0.22 | 0.24 | — | — | no | yes |
| iiv_v_vs_proportional_sparse | 48 x 6 | variance log sd se | `ETA_V` | locally identified at tested points | 0.015 | 0.16 | 0.16 | — | — | no | yes |
| deep_peripheral_extrapolation | 12 x 3 | fixed effect direction | — | locally unidentifiable under design | 2.5e-19 | — | — | — | — | yes | yes |
| deep_peripheral_extrapolation | 12 x 6 | fixed effect direction | — | weakly informed under design | 1.6e-09 | — | — | — | — | yes | yes |
| deep_peripheral_extrapolation | 24 x 3 | fixed effect direction | — | locally unidentifiable under design | 3.8e-19 | — | — | — | — | yes | yes |
| deep_peripheral_extrapolation | 24 x 6 | fixed effect direction | — | weakly informed under design | 1.6e-09 | — | — | — | — | yes | yes |
| deep_peripheral_extrapolation | 48 x 6 | fixed effect direction | — | weakly informed under design | 1.6e-09 | — | — | — | — | yes | yes |
| blq_censored_1cmt | 12 x 3 | none | — | indeterminate | 0.17 | — | — | — | 25% | no | yes |
| blq_censored_1cmt | 12 x 6 | none | — | indeterminate | 0.12 | — | — | — | 22% | no | yes |
| blq_censored_1cmt | 24 x 3 | none | — | indeterminate | 0.17 | — | — | — | 24% | no | yes |
| blq_censored_1cmt | 24 x 6 | none | — | indeterminate | 0.12 | — | — | — | 19% | no | yes |
| blq_censored_1cmt | 48 x 6 | none | — | indeterminate | 0.12 | — | — | — | 20% | no | yes |
| covariate_wt_on_cl | 12 x 3 | coefficient se | — | locally identified at tested points | 0.033 | — | — | 0.25 | — | no | yes |
| covariate_wt_on_cl | 12 x 6 | coefficient se | — | locally identified at tested points | 0.04 | — | — | 0.47 | — | yes | yes |
| covariate_wt_on_cl | 24 x 3 | coefficient se | — | locally identified at tested points | 0.043 | — | — | 0.27 | — | no | yes |
| covariate_wt_on_cl | 24 x 6 | coefficient se | — | locally identified at tested points | 0.052 | — | — | 0.26 | — | no | yes |
| covariate_wt_on_cl | 48 x 6 | coefficient se | — | locally identified at tested points | 0.053 | — | — | 0.18 | — | no | yes |
| covariate_weak_effect | 12 x 3 | coefficient se | — | locally identified at tested points | 0.033 | — | — | 0.46 | — | yes | yes |
| covariate_weak_effect | 12 x 6 | coefficient se | — | locally identified at tested points | 0.037 | — | — | 0.46 | — | yes | yes |
| covariate_weak_effect | 24 x 3 | coefficient se | — | locally identified at tested points | 0.045 | — | — | 0.26 | — | yes | yes |
| covariate_weak_effect | 24 x 6 | coefficient se | — | locally identified at tested points | 0.05 | — | — | 0.25 | — | yes | yes |
| covariate_weak_effect | 48 x 6 | coefficient se | — | locally identified at tested points | 0.052 | — | — | 0.17 | — | yes | yes |
| recirculation_vs_peripheral_iv | 12 x 3 | structural | — | locally unidentifiable under design | -3.9e-19 | — | — | — | — | yes | yes |
| recirculation_vs_peripheral_iv | 12 x 6 | structural | — | locally identified at tested points | 0.00045 | — | — | — | — | yes | yes |
| recirculation_vs_peripheral_iv | 24 x 3 | structural | — | locally unidentifiable under design | 3.5e-19 | — | — | — | — | yes | yes |
| recirculation_vs_peripheral_iv | 24 x 6 | structural | — | locally identified at tested points | 0.00045 | — | — | — | — | yes | yes |
| recirculation_vs_peripheral_iv | 48 x 6 | structural | — | locally identified at tested points | 0.00045 | — | — | — | — | yes | yes |
| recirculation_negative_1cmt | 12 x 3 | none | — | locally identified at tested points | 0.17 | — | — | — | — | no | yes |
| recirculation_negative_1cmt | 12 x 6 | none | — | locally identified at tested points | 0.12 | — | — | — | — | no | yes |
| recirculation_negative_1cmt | 24 x 3 | none | — | locally identified at tested points | 0.17 | — | — | — | — | no | yes |
| recirculation_negative_1cmt | 24 x 6 | none | — | locally identified at tested points | 0.12 | — | — | — | — | no | yes |
| recirculation_negative_1cmt | 48 x 6 | none | — | locally identified at tested points | 0.12 | — | — | — | — | no | yes |
| iov_cl_lumped | 12 x 3 | none | — | locally identified at tested points | 0.16 | — | — | — | — | no | yes |
| iov_cl_lumped | 12 x 6 | none | — | locally identified at tested points | 0.11 | — | — | — | — | no | yes |
| iov_cl_lumped | 24 x 3 | none | — | locally identified at tested points | 0.16 | — | — | — | — | no | yes |
| iov_cl_lumped | 24 x 6 | none | — | locally identified at tested points | 0.11 | — | — | — | — | no | yes |
| iov_cl_lumped | 48 x 6 | none | — | locally identified at tested points | 0.11 | — | — | — | — | no | yes |
| iov_cl_occasion | 12 x 3 | none | — | locally identified at tested points | 0.16 | — | — | — | — | no | yes |
| iov_cl_occasion | 12 x 6 | none | — | locally identified at tested points | 0.11 | — | — | — | — | no | yes |
| iov_cl_occasion | 24 x 3 | none | — | locally identified at tested points | 0.16 | — | — | — | — | no | yes |
| iov_cl_occasion | 24 x 6 | none | — | locally identified at tested points | 0.11 | — | — | — | — | no | yes |
| iov_cl_occasion | 48 x 6 | none | — | locally identified at tested points | 0.11 | — | — | — | — | no | yes |
| iiv_vs_iov_sparse | 12 x 3 | variance log sd se | `CL_IOV_OCC1` | locally identified at tested points | 0.16 | 0.23 | 0.28 | — | — | no | yes |
| iiv_vs_iov_sparse | 12 x 6 | variance log sd se | `CL_IOV_OCC1` | locally identified at tested points | 0.11 | 0.17 | 0.19 | — | — | no | yes |
| iiv_vs_iov_sparse | 24 x 3 | variance log sd se | `CL_IOV_OCC1` | locally identified at tested points | 0.16 | 0.16 | 0.17 | — | — | no | yes |
| iiv_vs_iov_sparse | 24 x 6 | variance log sd se | `CL_IOV_OCC1` | locally identified at tested points | 0.11 | 0.12 | 0.12 | — | — | no | yes |
| iiv_vs_iov_sparse | 48 x 6 | variance log sd se | `CL_IOV_OCC1` | locally identified at tested points | 0.11 | 0.085 | 0.093 | — | — | no | yes |
<!-- design_check:end -->

<!-- external:start -->
External-comparison report at `ff456e06`, commensurate with the campaign at `396bb6c5` (**not this campaign**); the first 2 replicates at 48 x 6 of 14 scenarios (`absorption_truth_transit` excluded: neither FeRx nor nlmixr2 carries a transit-absorption kernel at this port, `blq_censored_1cmt` excluded: the port writes observed records only, so a censored record would be dropped from the external data while MANTRA scores it through the likelihood's tail, `covariate_wt_on_cl` excluded: the port writes no covariate record, so a weight effect cannot reach either tool, `covariate_weak_effect` excluded: the port writes no covariate record, so a weight effect cannot reach either tool). FeRx `ferx-core` at `4a9510fe`; nlmixr2 7.0.1, rxode2 5.1.6.

- **FeRx, the same objective at the same point:** 42 of 46 evaluated candidates within the fixed-point tolerance (|difference| <= 1e-06 + 1e-05 |value|; largest |difference| 2.47e+05); 18 unsupported by name, 0 evaluation errors; 2172 of 2208 conditional modes converged in FeRx; 24 of 26 candidate pairs with the same ahead-by-3.84 verdict (largest margin difference 2.47e+05).
- **nlmixr2 FOCEI, a different estimator:** 40 refits converged and 6 failed (a refit that returns its starting values, or whose objective is more than 100 nats from MANTRA's own optimum after nlmixr2's dropped constant, is failed, whatever its message); 14 of 28 replicates have every refit converged, and on those the likelihood-only rule on the campaign's units agrees with `objective_only/1` in 11 and names the same leading unit in 11. Converged refits' objectives are within 22 nats of MANTRA's after nlmixr2's dropped `0.5 n log(2 pi)`.

| Scenario | Replicate | Candidate | MANTRA `LaplaceContinuous` | FeRx `laplace_exact_hessian_n1` + normalization | Difference | Within tolerance |
|---|---:|---|---:|---:|---:|---|
| iv_truth_1cmt | 0 | disposition one_compartment | -110.55384 | -110.55384 | -2.2e-08 | yes |
| iv_truth_1cmt | 0 | disposition two_compartment | -111.12738 | -111.12738 | -7.1e-10 | yes |
| iv_truth_1cmt | 1 | disposition one_compartment | -112.57118 | -112.57118 | -3.5e-09 | yes |
| iv_truth_1cmt | 1 | disposition two_compartment | -112.61528 | -112.61528 | -7e-08 | yes |
| iv_truth_2cmt | 0 | disposition one_compartment | 310.7796 | 310.7796 | -5.8e-08 | yes |
| iv_truth_2cmt | 0 | disposition two_compartment | 195.51362 | 195.51362 | -1.4e-07 | yes |
| iv_truth_2cmt | 1 | disposition one_compartment | 321.19934 | 321.19934 | 1.7e-07 | yes |
| iv_truth_2cmt | 1 | disposition two_compartment | 195.93834 | 195.93834 | 3.3e-08 | yes |
| residual_truth_proportional | 0 | residual combined | -276.52447 | -276.52447 | 1e-08 | yes |
| residual_truth_proportional | 0 | residual proportional | -276.52447 | -276.52447 | -6.8e-09 | yes |
| residual_truth_proportional | 0 | residual additive | -30.890198 | -30.890198 | -1.6e-07 | yes |
| residual_truth_proportional | 1 | residual combined | -339.21789 | -338.65491 | 0.56 | **no** |
| residual_truth_proportional | 1 | residual proportional | -338.98216 | -338.64875 | 0.33 | **no** |
| residual_truth_proportional | 1 | residual additive | 4.9043124 | 4.9043124 | -5.6e-09 | yes |
| iiv_truth_no_ka | 0 | iiv iiv_all | -91.157991 | -91.157972 | 1.8e-05 | yes |
| iiv_truth_no_ka | 0 | iiv no_iiv_ka | -88.811779 | -88.811779 | -1.1e-08 | yes |
| iiv_truth_no_ka | 1 | iiv iiv_all | -119.31794 | -119.31794 | -5.8e-10 | yes |
| iiv_truth_no_ka | 1 | iiv no_iiv_ka | -118.05666 | -118.05666 | 4.3e-09 | yes |
| tiny_peripheral_sparse | 0 | disposition one_compartment | -98.666028 | -98.666028 | 1e-07 | yes |
| tiny_peripheral_sparse | 0 | disposition two_compartment | -100.37341 | -100.37341 | 3.6e-08 | yes |
| tiny_peripheral_sparse | 1 | disposition one_compartment | -83.569257 | -83.569257 | -2.2e-07 | yes |
| tiny_peripheral_sparse | 1 | disposition two_compartment | -83.569257 | -83.569257 | -4e-07 | yes |
| negative_3cmt_on_1cmt | 0 | disposition one_compartment | -106.47814 | -106.47814 | -2.2e-08 | yes |
| negative_3cmt_on_1cmt | 0 | disposition two_compartment | -108.19395 | -108.19395 | -6.9e-09 | yes |
| negative_3cmt_on_1cmt | 0 | disposition three_compartment | -108.19395 | -108.19395 | -1.2e-08 | yes |
| negative_3cmt_on_1cmt | 1 | disposition one_compartment | -71.207554 | -71.207554 | 7.1e-10 | yes |
| negative_3cmt_on_1cmt | 1 | disposition two_compartment | -71.207553 | -71.207554 | -4e-07 | yes |
| negative_3cmt_on_1cmt | 1 | disposition three_compartment | -71.207554 | 246751.42 | 2.5e+05 | **no** |
| weak_iiv_ka_near_boundary | 0 | iiv iiv_all | -127.77473 | -127.7204 | 0.054 | **no** |
| weak_iiv_ka_near_boundary | 0 | iiv no_iiv_ka | -127.73288 | -127.73288 | 8.3e-12 | yes |
| weak_iiv_ka_near_boundary | 1 | iiv iiv_all | -131.99592 | -131.99573 | 0.00019 | yes |
| weak_iiv_ka_near_boundary | 1 | iiv no_iiv_ka | -129.83812 | -129.83812 | -2.6e-08 | yes |
| iiv_v_vs_proportional_sparse | 0 | iiv iiv_all | -325.14758 | -325.14758 | -4.3e-09 | yes |
| iiv_v_vs_proportional_sparse | 0 | iiv no_iiv_v | -310.27329 | -310.27329 | -2.8e-07 | yes |
| iiv_v_vs_proportional_sparse | 1 | iiv iiv_all | -256.82368 | -256.82368 | -3.9e-07 | yes |
| iiv_v_vs_proportional_sparse | 1 | iiv no_iiv_v | -240.64208 | -240.64208 | -4.3e-11 | yes |
| deep_peripheral_extrapolation | 0 | disposition one_compartment | -99.250475 | -99.250475 | -8.6e-10 | yes |
| deep_peripheral_extrapolation | 0 | disposition two_compartment | -100.5869 | -100.5869 | -6.1e-09 | yes |
| deep_peripheral_extrapolation | 1 | disposition one_compartment | -108.7666 | -108.7666 | -1e-09 | yes |
| deep_peripheral_extrapolation | 1 | disposition two_compartment | -108.7666 | -108.7666 | -1.1e-07 | yes |
| recirculation_vs_peripheral_iv | 0 | disposition one_compartment, recirculation no_loop | 298.27584 | — | component generic_ode | — |
| recirculation_vs_peripheral_iv | 0 | disposition one_compartment, recirculation linear_loop | 205.92809 | — | component generic_ode | — |
| recirculation_vs_peripheral_iv | 0 | disposition two_compartment, recirculation no_loop | 197.57382 | — | component generic_ode | — |
| recirculation_vs_peripheral_iv | 1 | disposition one_compartment, recirculation no_loop | 324.64351 | — | component generic_ode | — |
| recirculation_vs_peripheral_iv | 1 | disposition one_compartment, recirculation linear_loop | 198.93927 | — | component generic_ode | — |
| recirculation_vs_peripheral_iv | 1 | disposition two_compartment, recirculation no_loop | 193.67539 | — | component generic_ode | — |
| recirculation_negative_1cmt | 0 | disposition one_compartment, recirculation no_loop | -88.028047 | — | component generic_ode | — |
| recirculation_negative_1cmt | 0 | disposition one_compartment, recirculation linear_loop | -88.028091 | — | component generic_ode | — |
| recirculation_negative_1cmt | 0 | disposition two_compartment, recirculation no_loop | -58.468756 | — | component generic_ode | — |
| recirculation_negative_1cmt | 1 | disposition one_compartment, recirculation no_loop | -109.64086 | — | component generic_ode | — |
| recirculation_negative_1cmt | 1 | disposition one_compartment, recirculation linear_loop | -110.46082 | — | component generic_ode | — |
| recirculation_negative_1cmt | 1 | disposition two_compartment, recirculation no_loop | -110.08283 | — | component generic_ode | — |
| iov_cl_lumped | 0 | iov no_iov | -13.13758 | -13.13758 | -4e-10 | yes |
| iov_cl_lumped | 0 | iov cl_lumped_iov | -313.92696 | — | individual CL_i is not fixed * exp(eta) | — |
| iov_cl_lumped | 1 | iov no_iov | 21.058174 | 21.058174 | 3.3e-09 | yes |
| iov_cl_lumped | 1 | iov cl_lumped_iov | -333.79954 | — | individual CL_i is not fixed * exp(eta) | — |
| iov_cl_occasion | 0 | iov no_iov | 134.35694 | 134.35694 | 1.3e-09 | yes |
| iov_cl_occasion | 0 | iov cl_occasion_kappa | -289.93282 | — | individual CL_i is not fixed * exp(eta) | — |
| iov_cl_occasion | 1 | iov no_iov | -21.425888 | -21.425888 | -1e-09 | yes |
| iov_cl_occasion | 1 | iov cl_occasion_kappa | -326.24606 | — | individual CL_i is not fixed * exp(eta) | — |
| iiv_vs_iov_sparse | 0 | iov no_iov | -402.43629 | -402.43629 | 7.6e-10 | yes |
| iiv_vs_iov_sparse | 0 | iov cl_lumped_iov | -503.95851 | — | individual CL_i is not fixed * exp(eta) | — |
| iiv_vs_iov_sparse | 1 | iov no_iov | -253.22762 | -253.22762 | -1e-07 | yes |
| iiv_vs_iov_sparse | 1 | iov cl_lumped_iov | -390.6236 | — | individual CL_i is not fixed * exp(eta) | — |

FeRx outside the tolerance, diagnosed:

| Scenario | Replicate | Candidate | Difference | FeRx modes converged | Subjects scored differently at MANTRA's modes | Of those, smallest residual variance below FeRx's floor | Largest Q/V (1/h) |
|---|---:|---|---:|---:|---:|---:|---:|
| residual_truth_proportional | 1 | residual combined | 0.563 | 48/48 | 2/48 | 2 | — |
| residual_truth_proportional | 1 | residual proportional | 0.333 | 48/48 | 2/48 | 2 | — |
| negative_3cmt_on_1cmt | 1 | disposition three_compartment | 2.47e+05 | 48/48 | 48/48 | 0 | 5.28e+05 |
| weak_iiv_ka_near_boundary | 0 | iiv iiv_all | 0.0543 | 26/48 | 0/48 | 0 | — |

nlmixr2 replicates not comparable (a refit failed, or a candidate the port refuses by name never reached nlmixr2):

| Scenario | Replicate | Failed or unported candidates |
|---|---:|---|
| residual_truth_proportional | 0 | {'residual': 'proportional'}: returned its starting values |
| residual_truth_proportional | 1 | {'residual': 'proportional'}: objective -3580 nats from MANTRA's optimum: not the same likelihood fitted |
| iiv_v_vs_proportional_sparse | 0 | {'iiv': 'iiv_all'}: returned its starting values; {'iiv': 'no_iiv_v'}: objective -3788 nats from MANTRA's optimum: not the same likelihood fitted |
| iiv_v_vs_proportional_sparse | 1 | {'iiv': 'iiv_all'}: objective -1136 nats from MANTRA's optimum: not the same likelihood fitted; {'iiv': 'no_iiv_v'}: objective -2048 nats from MANTRA's optimum: not the same likelihood fitted |
| recirculation_vs_peripheral_iv | 0 | {'disposition': 'one_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode); {'disposition': 'one_compartment', 'recirculation': 'linear_loop'}: unsupported by name (component generic_ode); {'disposition': 'two_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode) |
| recirculation_vs_peripheral_iv | 1 | {'disposition': 'one_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode); {'disposition': 'one_compartment', 'recirculation': 'linear_loop'}: unsupported by name (component generic_ode); {'disposition': 'two_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode) |
| recirculation_negative_1cmt | 0 | {'disposition': 'one_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode); {'disposition': 'one_compartment', 'recirculation': 'linear_loop'}: unsupported by name (component generic_ode); {'disposition': 'two_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode) |
| recirculation_negative_1cmt | 1 | {'disposition': 'one_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode); {'disposition': 'one_compartment', 'recirculation': 'linear_loop'}: unsupported by name (component generic_ode); {'disposition': 'two_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode) |
| iov_cl_lumped | 0 | {'iov': 'cl_lumped_iov'}: unsupported by name (individual CL_i is not fixed * exp(eta)) |
| iov_cl_lumped | 1 | {'iov': 'cl_lumped_iov'}: unsupported by name (individual CL_i is not fixed * exp(eta)) |
| iov_cl_occasion | 0 | {'iov': 'cl_occasion_kappa'}: unsupported by name (individual CL_i is not fixed * exp(eta)) |
| iov_cl_occasion | 1 | {'iov': 'cl_occasion_kappa'}: unsupported by name (individual CL_i is not fixed * exp(eta)) |
| iiv_vs_iov_sparse | 0 | {'iov': 'cl_lumped_iov'}: unsupported by name (individual CL_i is not fixed * exp(eta)) |
| iiv_vs_iov_sparse | 1 | {'iov': 'cl_lumped_iov'}: unsupported by name (individual CL_i is not fixed * exp(eta)) |

nlmixr2 differences:

| Scenario | Replicate | Campaign objective-only | nlmixr2 likelihood-only |
|---|---:|---|---|
| iiv_truth_no_ka | 1 | plausible_alternatives (cand:9406d77267aeaf23) | plausible_alternatives (cand:a6d3ff53591ae974) |
| negative_3cmt_on_1cmt | 0 | plausible_alternatives (cand:6a2127b87fae4349) | plausible_alternatives (cand:30229b4131de6435) |
| negative_3cmt_on_1cmt | 1 | geometrically_indeterminate (—) | plausible_alternatives (cand:5e29a03c6fa42555) |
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
| blq_censored_1cmt | 12 x 4 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | — | PositiveDefinite 2 |
| covariate_wt_on_cl | 12 x 4 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | — | PositiveDefinite 2 |
| covariate_weak_effect | 12 x 4 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | — | PositiveDefinite 2 |
| recirculation_vs_peripheral_iv | 12 x 4 | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | expected_information_full_rank 1, metric_qualifies 1, uncertainty_qualified 1 | PositiveDefinite 1, RegularizedRankDeficient 1 |
| iov_cl_lumped | 12 x 4 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | — | PositiveDefinite 2 |
| iov_cl_occasion | 12 x 4 | 100% (2/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | — | PositiveDefinite 2 |
| iiv_vs_iov_sparse | 12 x 4 | 50% (1/2, ±41) | 100% (2/2, ±33) | 50% (1/2, ±41) | converged 1, metric_qualifies 1, no_flagged_laplace_block 1, uncertainty_qualified 1 | PositiveDefinite 1, RegularizedIndefinite 1 |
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
| blq_censored_1cmt | 12 x 4 | CL | 4 | 2 | -0.118 | 0.323 | 0.425 | 0.33 | 100% (2/2, ±33) |
| blq_censored_1cmt | 12 x 4 | V | 20 | 2 | -0.828 | 2.76 | 3.73 | 1.93 | 100% (2/2, ±33) |
| covariate_wt_on_cl | 12 x 4 | CL | 4 | 2 | -0.189 | 0.506 | 0.663 | 0.318 | 50% (1/2, ±41) |
| covariate_wt_on_cl | 12 x 4 | V | 20 | 2 | -1.09 | 1.86 | 2.13 | 1.85 | 50% (1/2, ±41) |
| covariate_weak_effect | 12 x 4 | CL | 4 | 2 | -0.307 | 0.409 | 0.382 | 0.373 | 100% (2/2, ±33) |
| covariate_weak_effect | 12 x 4 | V | 20 | 2 | -0.496 | 0.689 | 0.677 | 1.73 | 100% (2/2, ±33) |
| recirculation_vs_peripheral_iv | 12 x 4 | CL | 1 | 2 | -0.0543 | 0.0545 | 0.00609 | 0.0753 | 100% (2/2, ±33) |
| recirculation_vs_peripheral_iv | 12 x 4 | V | 10 | 2 | -0.248 | 0.248 | 0.0072 | 1.04 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | CL | 4 | 2 | -0.309 | 0.309 | 0.00106 | 0.294 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | V | 20 | 2 | 0.333 | 0.404 | 0.324 | 1.85 | 100% (2/2, ±33) |
| iov_cl_occasion | 12 x 4 | CL | 4 | 2 | -0.136 | 0.217 | 0.24 | 0.0442 | 50% (1/2, ±41) |
| iov_cl_occasion | 12 x 4 | V | 20 | 2 | 1.63 | 1.74 | 0.887 | 0.351 | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | CL | 4 | 2 | -0.339 | 0.468 | 0.455 | 0.206 | 50% (1/2, ±41) |
| iiv_vs_iov_sparse | 12 x 4 | V | 20 | 2 | 4.05 | 5.18 | 4.57 | 1.22 | 50% (1/2, ±41) |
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
| blq_censored_1cmt | 12 x 4 | `CL` | 4 | 2 | -0.118 ± 0.3 | 0.323 | 0.425 | 0.33 | 1.29 | 100% (2/2, ±33) | — |
| blq_censored_1cmt | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.0119 ± 0.0062 | 0.0134 | 0.00875 | 0.0149 | 0.0585 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| blq_censored_1cmt | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | 0.00289 ± 0.025 | 0.0251 | 0.0353 | 0.0345 | 0.135 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| blq_censored_1cmt | 12 x 4 | `V` | 20 | 2 | -0.828 ± 2.6 | 2.76 | 3.73 | 1.93 | 7.57 | 100% (2/2, ±33) | — |
| blq_censored_1cmt | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.0104 ± 0.023 | 0.0254 | 0.0328 | 0.0323 | 0.127 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| blq_censored_1cmt | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | -0.0049 ± 0.025 | 0.0257 | 0.0357 | 0.0376 | 0.148 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| blq_censored_1cmt | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | 0.0267 ± 0.028 | 0.0384 | 0.039 | 0.0523 | 0.205 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| covariate_wt_on_cl | 12 x 4 | `CL` | 4 | 2 | -0.189 ± 0.47 | 0.506 | 0.663 | 0.318 | 1.25 | 50% (1/2, ±41) | — |
| covariate_wt_on_cl | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | 0.0063 ± 0.0013 | 0.00643 | 0.00181 | 0.0105 | 0.041 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| covariate_wt_on_cl | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | 0.0198 ± 0.0025 | 0.0199 | 0.00354 | 0.0527 | 0.207 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| covariate_wt_on_cl | 12 x 4 | `THETA_WT_CL` | 0.75 | 2 | 0.165 ± 0.062 | 0.176 | 0.0878 | 0.349 | 1.37 | 100% (2/2, ±33) | — |
| covariate_wt_on_cl | 12 x 4 | `V` | 20 | 2 | -1.09 ± 1.5 | 1.86 | 2.13 | 1.85 | 7.24 | 50% (1/2, ±41) | — |
| covariate_wt_on_cl | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.0104 ± 0.014 | 0.0174 | 0.0197 | 0.0308 | 0.121 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| covariate_wt_on_cl | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | -0.0206 ± 0.027 | 0.0338 | 0.0379 | 0.0332 | 0.13 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| covariate_wt_on_cl | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | 0.0111 ± 0.053 | 0.0543 | 0.0751 | 0.0492 | 0.193 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| covariate_weak_effect | 12 x 4 | `CL` | 4 | 2 | -0.307 ± 0.27 | 0.409 | 0.382 | 0.373 | 1.46 | 100% (2/2, ±33) | — |
| covariate_weak_effect | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.00336 ± 0.0088 | 0.00945 | 0.0125 | 0.00871 | 0.0342 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| covariate_weak_effect | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | 0.00545 ± 0.047 | 0.0472 | 0.0662 | 0.035 | 0.137 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| covariate_weak_effect | 12 x 4 | `THETA_WT_CL` | 0.2 | 2 | 0.585 ± 0.043 | 0.586 | 0.0604 | 0.424 | 1.66 | 100% (2/2, ±33) | — |
| covariate_weak_effect | 12 x 4 | `V` | 20 | 2 | -0.496 ± 0.48 | 0.689 | 0.677 | 1.73 | 6.77 | 100% (2/2, ±33) | — |
| covariate_weak_effect | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.00212 ± 0.0071 | 0.00742 | 0.0101 | 0.0317 | 0.124 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| covariate_weak_effect | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | 0.0134 ± 0.032 | 0.0349 | 0.0456 | 0.045 | 0.176 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| covariate_weak_effect | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | -0.0095 ± 0.0063 | 0.0114 | 0.00892 | 0.0397 | 0.156 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| recirculation_vs_peripheral_iv | 12 x 4 | `CL` | 1 | 2 | -0.0543 ± 0.0043 | 0.0545 | 0.00609 | 0.0753 | 0.295 | 100% (2/2, ±33) | — |
| recirculation_vs_peripheral_iv | 12 x 4 | `Q` | 2 | 2 | -0.581 ± 0.75 | 0.946 | 1.06 | 1.08 | 4.23 | 50% (1/2, ±41) | — |
| recirculation_vs_peripheral_iv | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | 0.0149 ± 0.065 | 0.0666 | 0.0918 | 0.0289 | 0.113 | 50% (1/2, ±41) | 50% (1/2, ±41) |
| recirculation_vs_peripheral_iv | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | -0.0253 ± 0.017 | 0.0306 | 0.0245 | 0.0163 | 0.0639 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| recirculation_vs_peripheral_iv | 12 x 4 | `V` | 10 | 2 | -0.248 ± 0.0051 | 0.248 | 0.0072 | 1.04 | 4.06 | 100% (2/2, ±33) | — |
| recirculation_vs_peripheral_iv | 12 x 4 | `VP` | 5 | 2 | -0.98 ± 0.02 | 0.98 | 0.0288 | 0.982 | 3.85 | 100% (2/2, ±33) | — |
| recirculation_vs_peripheral_iv | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | 0.0285 ± 0.027 | 0.0396 | 0.0388 | 0.0257 | 0.101 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| recirculation_vs_peripheral_iv | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | -0.0243 ± 0.013 | 0.0275 | 0.0182 | 0.028 | 0.11 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| recirculation_vs_peripheral_iv | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | -0.00937 ± 0.043 | 0.0442 | 0.0612 | 0.0416 | 0.163 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `CL` | 4 | 2 | -0.309 ± 0.00075 | 0.309 | 0.00106 | 0.294 | 1.15 | 100% (2/2, ±33) | — |
| iov_cl_lumped | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | 0.00862 ± 0.0083 | 0.012 | 0.0118 | 0.00629 | 0.0246 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | 0.00231 ± 0.014 | 0.0143 | 0.02 | 0.0116 | 0.0456 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `V` | 20 | 2 | 0.333 ± 0.23 | 0.404 | 0.324 | 1.85 | 7.27 | 100% (2/2, ±33) | — |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 2 | -0.000291 ± 0.0015 | 0.00155 | 0.00216 | 0.0228 | 0.0893 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 2 | -0.00405 ± 0.018 | 0.0184 | 0.0254 | 0.0271 | 0.106 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.0291 ± 0.0072 | 0.03 | 0.0102 | 0.0253 | 0.0994 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_variance[CL_IOV_OCC1]` | 0.04 | 2 | 0.00849 ± 0.0063 | 0.0106 | 0.00898 | 0.015 | 0.0589 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_variance[CL_IOV_OCC2]` | 0.04 | 2 | 0.00849 ± 0.0063 | 0.0106 | 0.00898 | 0.015 | 0.0589 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_variance[CL_IOV_OCC3]` | 0.04 | 2 | 0.00849 ± 0.0063 | 0.0106 | 0.00898 | 0.015 | 0.0589 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | -0.0281 ± 0.043 | 0.0516 | 0.0612 | 0.0367 | 0.144 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | 0.012 ± 0.046 | 0.0473 | 0.0648 | 0.0436 | 0.171 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_occasion | 12 x 4 | `CL` | 4 | 2 | -0.136 ± 0.17 | 0.217 | 0.24 | 0.0442 | 0.173 | 50% (1/2, ±41) | — |
| iov_cl_occasion | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | 0.00268 ± 0.00047 | 0.00272 | 0.00067 | 0.00594 | 0.0233 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_occasion | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | -0.00294 ± 0.015 | 0.0157 | 0.0217 | 0.0118 | 0.0463 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_occasion | 12 x 4 | `V` | 20 | 2 | 1.63 ± 0.63 | 1.74 | 0.887 | 0.351 | 1.38 | 0% (0/2, ±33) | — |
| iov_cl_occasion | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.00994 ± 0.018 | 0.0203 | 0.0251 | 0.0242 | 0.0949 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_occasion | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | -0.0231 ± 0.01 | 0.0253 | 0.0145 | 0.0336 | 0.132 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iov_cl_occasion | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | -0.0111 ± 0.011 | 0.0155 | 0.0154 | 0.0336 | 0.132 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `CL` | 4 | 2 | -0.339 ± 0.32 | 0.468 | 0.455 | 0.206 | 0.807 | 50% (1/2, ±41) | — |
| iiv_vs_iov_sparse | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.00284 ± 0.0011 | 0.00306 | 0.00162 | 0.00267 | 0.0104 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | -0.00182 ± 0.0039 | 0.00429 | 0.0055 | 0.00553 | 0.0217 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `V` | 20 | 2 | 4.05 ± 3.2 | 5.18 | 4.57 | 1.22 | 4.77 | 50% (1/2, ±41) | — |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 2 | -0.00177 ± 0.015 | 0.015 | 0.021 | 0.0126 | 0.0495 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 2 | 0.00116 ± 0.006 | 0.0061 | 0.00846 | 0.0124 | 0.0488 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.124 ± 0.095 | 0.156 | 0.134 | 0.0231 | 0.0907 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_variance[CL_IOV_OCC1]` | 0.01 | 2 | 0.00979 ± 0.00044 | 0.0098 | 0.000618 | 0.00354 | 0.0139 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_variance[CL_IOV_OCC2]` | 0.01 | 2 | 0.00979 ± 0.00044 | 0.0098 | 0.000618 | 0.00354 | 0.0139 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_variance[CL_IOV_OCC3]` | 0.01 | 2 | 0.00979 ± 0.00044 | 0.0098 | 0.000618 | 0.00354 | 0.0139 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | 0.0645 ± 0.018 | 0.0669 | 0.025 | 0.0316 | 0.124 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | 0.173 ± 0.1 | 0.202 | 0.148 | 0.0332 | 0.13 | 50% (1/2, ±41) | 0% (0/2, ±33) |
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
| blq_censored_1cmt | 12 x 4 | `CL` | 4 | 2 | -0.118 ± 0.3 | 0.323 | 0.425 | 0.33 | 1.29 | 100% (2/2, ±33) |
| blq_censored_1cmt | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.0119 ± 0.0062 | 0.0134 | 0.00875 | 0.0149 | 0.0585 | 100% (2/2, ±33) |
| blq_censored_1cmt | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | 0.00289 ± 0.025 | 0.0251 | 0.0353 | 0.0345 | 0.135 | 100% (2/2, ±33) |
| blq_censored_1cmt | 12 x 4 | `V` | 20 | 2 | -0.828 ± 2.6 | 2.76 | 3.73 | 1.93 | 7.57 | 100% (2/2, ±33) |
| blq_censored_1cmt | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.0104 ± 0.023 | 0.0254 | 0.0328 | 0.0323 | 0.127 | 100% (2/2, ±33) |
| blq_censored_1cmt | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | -0.0049 ± 0.025 | 0.0257 | 0.0357 | 0.0376 | 0.148 | 100% (2/2, ±33) |
| blq_censored_1cmt | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | 0.0267 ± 0.028 | 0.0384 | 0.039 | 0.0523 | 0.205 | 100% (2/2, ±33) |
| covariate_wt_on_cl | 12 x 4 | `CL` | 4 | 2 | -0.189 ± 0.47 | 0.506 | 0.663 | 0.318 | 1.25 | 50% (1/2, ±41) |
| covariate_wt_on_cl | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | 0.0063 ± 0.0013 | 0.00643 | 0.00181 | 0.0105 | 0.041 | 100% (2/2, ±33) |
| covariate_wt_on_cl | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | 0.0198 ± 0.0025 | 0.0199 | 0.00354 | 0.0527 | 0.207 | 100% (2/2, ±33) |
| covariate_wt_on_cl | 12 x 4 | `THETA_WT_CL` | 0.75 | 2 | 0.165 ± 0.062 | 0.176 | 0.0878 | 0.349 | 1.37 | 100% (2/2, ±33) |
| covariate_wt_on_cl | 12 x 4 | `V` | 20 | 2 | -1.09 ± 1.5 | 1.86 | 2.13 | 1.85 | 7.24 | 50% (1/2, ±41) |
| covariate_wt_on_cl | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.0104 ± 0.014 | 0.0174 | 0.0197 | 0.0308 | 0.121 | 100% (2/2, ±33) |
| covariate_wt_on_cl | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | -0.0206 ± 0.027 | 0.0338 | 0.0379 | 0.0332 | 0.13 | 50% (1/2, ±41) |
| covariate_wt_on_cl | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | 0.0111 ± 0.053 | 0.0543 | 0.0751 | 0.0492 | 0.193 | 100% (2/2, ±33) |
| covariate_weak_effect | 12 x 4 | `CL` | 4 | 2 | -0.307 ± 0.27 | 0.409 | 0.382 | 0.373 | 1.46 | 100% (2/2, ±33) |
| covariate_weak_effect | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | -0.00336 ± 0.0088 | 0.00945 | 0.0125 | 0.00871 | 0.0342 | 100% (2/2, ±33) |
| covariate_weak_effect | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | 0.00545 ± 0.047 | 0.0472 | 0.0662 | 0.035 | 0.137 | 100% (2/2, ±33) |
| covariate_weak_effect | 12 x 4 | `THETA_WT_CL` | 0.2 | 2 | 0.585 ± 0.043 | 0.586 | 0.0604 | 0.424 | 1.66 | 100% (2/2, ±33) |
| covariate_weak_effect | 12 x 4 | `V` | 20 | 2 | -0.496 ± 0.48 | 0.689 | 0.677 | 1.73 | 6.77 | 100% (2/2, ±33) |
| covariate_weak_effect | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.00212 ± 0.0071 | 0.00742 | 0.0101 | 0.0317 | 0.124 | 100% (2/2, ±33) |
| covariate_weak_effect | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | 0.0134 ± 0.032 | 0.0349 | 0.0456 | 0.045 | 0.176 | 100% (2/2, ±33) |
| covariate_weak_effect | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | -0.0095 ± 0.0063 | 0.0114 | 0.00892 | 0.0397 | 0.156 | 100% (2/2, ±33) |
| recirculation_vs_peripheral_iv | 12 x 4 | `CL` | 1 | 1 | -0.05 | 0.05 | — | 0.0794 | 0.311 | 100% (1/1, ±40) |
| recirculation_vs_peripheral_iv | 12 x 4 | `Q` | 2 | 1 | 0.165 | 0.165 | — | 1.95 | 7.64 | 100% (1/1, ±40) |
| recirculation_vs_peripheral_iv | 12 x 4 | `SIGMA_ADD` | 0.05 | 1 | 0.0798 | 0.0798 | — | 0.0539 | 0.211 | 100% (1/1, ±40) |
| recirculation_vs_peripheral_iv | 12 x 4 | `SIGMA_PROP` | 0.1 | 1 | -0.0426 | 0.0426 | — | 0.0193 | 0.0756 | 0% (0/1, ±40) |
| recirculation_vs_peripheral_iv | 12 x 4 | `V` | 10 | 1 | -0.253 | 0.253 | — | 1.44 | 5.64 | 100% (1/1, ±40) |
| recirculation_vs_peripheral_iv | 12 x 4 | `VP` | 5 | 1 | -1 | 1 | — | 1.37 | 5.35 | 100% (1/1, ±40) |
| recirculation_vs_peripheral_iv | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 1 | 0.0559 | 0.0559 | — | 0.0363 | 0.142 | 100% (1/1, ±40) |
| recirculation_vs_peripheral_iv | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 1 | -0.0115 | 0.0115 | — | 0.0329 | 0.129 | 100% (1/1, ±40) |
| recirculation_vs_peripheral_iv | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 1 | 0.0339 | 0.0339 | — | 0.0643 | 0.252 | 100% (1/1, ±40) |
| iov_cl_lumped | 12 x 4 | `CL` | 4 | 2 | -0.309 ± 0.00075 | 0.309 | 0.00106 | 0.294 | 1.15 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | 0.00862 ± 0.0083 | 0.012 | 0.0118 | 0.00629 | 0.0246 | 50% (1/2, ±41) |
| iov_cl_lumped | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | 0.00231 ± 0.014 | 0.0143 | 0.02 | 0.0116 | 0.0456 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `V` | 20 | 2 | 0.333 ± 0.23 | 0.404 | 0.324 | 1.85 | 7.27 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 2 | -0.000291 ± 0.0015 | 0.00155 | 0.00216 | 0.0228 | 0.0893 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 2 | -0.00405 ± 0.018 | 0.0184 | 0.0254 | 0.0271 | 0.106 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 2 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.0291 ± 0.0072 | 0.03 | 0.0102 | 0.0253 | 0.0994 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_variance[CL_IOV_OCC1]` | 0.04 | 2 | 0.00849 ± 0.0063 | 0.0106 | 0.00898 | 0.015 | 0.0589 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_variance[CL_IOV_OCC2]` | 0.04 | 2 | 0.00849 ± 0.0063 | 0.0106 | 0.00898 | 0.015 | 0.0589 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_variance[CL_IOV_OCC3]` | 0.04 | 2 | 0.00849 ± 0.0063 | 0.0106 | 0.00898 | 0.015 | 0.0589 | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | -0.0281 ± 0.043 | 0.0516 | 0.0612 | 0.0367 | 0.144 | 50% (1/2, ±41) |
| iov_cl_lumped | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | 0.012 ± 0.046 | 0.0473 | 0.0648 | 0.0436 | 0.171 | 100% (2/2, ±33) |
| iov_cl_occasion | 12 x 4 | `CL` | 4 | 2 | -0.136 ± 0.17 | 0.217 | 0.24 | 0.0442 | 0.173 | 50% (1/2, ±41) |
| iov_cl_occasion | 12 x 4 | `SIGMA_ADD` | 0.05 | 2 | 0.00268 ± 0.00047 | 0.00272 | 0.00067 | 0.00594 | 0.0233 | 100% (2/2, ±33) |
| iov_cl_occasion | 12 x 4 | `SIGMA_PROP` | 0.1 | 2 | -0.00294 ± 0.015 | 0.0157 | 0.0217 | 0.0118 | 0.0463 | 100% (2/2, ±33) |
| iov_cl_occasion | 12 x 4 | `V` | 20 | 2 | 1.63 ± 0.63 | 1.74 | 0.887 | 0.351 | 1.38 | 0% (0/2, ±33) |
| iov_cl_occasion | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 2 | -0.00994 ± 0.018 | 0.0203 | 0.0251 | 0.0242 | 0.0949 | 100% (2/2, ±33) |
| iov_cl_occasion | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 2 | -0.0231 ± 0.01 | 0.0253 | 0.0145 | 0.0336 | 0.132 | 100% (2/2, ±33) |
| iov_cl_occasion | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 2 | -0.0111 ± 0.011 | 0.0155 | 0.0154 | 0.0336 | 0.132 | 100% (2/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | `CL` | 4 | 1 | -0.0181 | 0.0181 | — | 0.411 | 1.61 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `SIGMA_ADD` | 0.05 | 1 | -0.0017 | 0.0017 | — | 0.00531 | 0.0208 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `SIGMA_PROP` | 0.1 | 1 | 0.00208 | 0.00208 | — | 0.0111 | 0.0434 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `V` | 20 | 1 | 0.816 | 0.816 | — | 2.43 | 9.53 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 1 | -0.0166 | 0.0166 | — | 0.025 | 0.0981 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 1 | 0.00714 | 0.00714 | — | 0.0246 | 0.0965 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 1 | 0 | 0 | — | 0 | 0 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 1 | 0 | 0 | — | 0 | 0 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 1 | 0 | 0 | — | 0 | 0 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 1 | 0 | 0 | — | 0 | 0 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 1 | 0 | 0 | — | 0 | 0 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 1 | 0 | 0 | — | 0 | 0 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 1 | 0 | 0 | — | 0 | 0 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 1 | -0.0294 | 0.0294 | — | 0.0462 | 0.181 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_variance[CL_IOV_OCC1]` | 0.01 | 1 | 0.00936 | 0.00936 | — | 0.00703 | 0.0275 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_variance[CL_IOV_OCC2]` | 0.01 | 1 | 0.00936 | 0.00936 | — | 0.00703 | 0.0275 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_variance[CL_IOV_OCC3]` | 0.01 | 1 | 0.00936 | 0.00936 | — | 0.00703 | 0.0275 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_variance[ETA_CL]` | 0.09 | 1 | 0.0469 | 0.0469 | — | 0.0631 | 0.247 | 100% (1/1, ±40) |
| iiv_vs_iov_sparse | 12 x 4 | `omega_variance[ETA_V]` | 0.09 | 1 | 0.0683 | 0.0683 | — | 0.0663 | 0.26 | 100% (1/1, ±40) |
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
| blq_censored_1cmt | 12 x 4 | 45.397 ± 22 | 45.397 ± 22 |
| covariate_wt_on_cl | 12 x 4 | 57.649 ± 36 | 57.649 ± 36 |
| covariate_weak_effect | 12 x 4 | 254.64 ± 1.6e+02 | 40.16 ± 18 |
| recirculation_vs_peripheral_iv | 12 x 4 | 60.061 ± 10 | — |
| iov_cl_lumped | 12 x 4 | 19.521 ± 0.2 | 19.521 ± 0.2 |
| iov_cl_occasion | 12 x 4 | -3.937 ± 2.7 | -3.937 ± 2.7 |
| iiv_vs_iov_sparse | 12 x 4 | -18.393 ± 16 | -2.2533 |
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
| blq_censored_1cmt | 12 x 4 | 0.053 ± 0.015 | 1.13 ± 0.02 | 0.053 ± 0.015 | 1.13 ± 0.02 | 100% (2/2, ±33) | 100% (2/2, ±33) |
| covariate_wt_on_cl | 12 x 4 | -0.0123 ± 0.026 | 1.04 ± 0.073 | -0.0123 ± 0.026 | 1.04 ± 0.073 | 100% (2/2, ±33) | 50% (1/2, ±41) |
| covariate_weak_effect | 12 x 4 | -0.0925 ± 0.029 | 1.05 ± 0.063 | -0.107 ± 0.044 | 0.999 ± 0.06 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| recirculation_vs_peripheral_iv | 12 x 4 | -0.0304 ± 0.024 | 1.06 ± 0.041 | — | — | 0% (0/2, ±33) | 0% (0/2, ±33) |
| iov_cl_lumped | 12 x 4 | -0.0229 ± 0.0051 | 1.25 ± 0.024 | -0.0229 ± 0.0051 | 1.25 ± 0.024 | 100% (2/2, ±33) | 100% (2/2, ±33) |
| iov_cl_occasion | 12 x 4 | — | — | — | — | 100% (2/2, ±33) | 100% (2/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | -0.0512 ± 0.079 | 1.19 ± 0.017 | 0.0282 | 1.2 | 50% (1/2, ±41) | 100% (2/2, ±33) |
<!-- predictive:end -->

<!-- proposals:start -->
| Scenario | Subjects x samples | Policy | Per axis: TP/FP/FN (replicates) | False inclusion | Overfit | Underfit | Preferred holds the held-out best | Duplicate derivations / tuples |
|---|---|---|---|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | geometric v1 | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_1cmt | 12 x 4 | geometric v2 | disposition 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_1cmt | 12 x 4 | geometric v3 | disposition 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_1cmt | 12 x 4 | geometric v4 | disposition 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_1cmt | 12 x 4 | geometric v5 (main) | disposition 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_1cmt | 12 x 4 | objective only | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_1cmt | 12 x 4 | rank only | disposition 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iv_truth_2cmt | 12 x 4 | geometric v1 | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_2cmt | 12 x 4 | geometric v2 | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_2cmt | 12 x 4 | geometric v3 | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_2cmt | 12 x 4 | geometric v4 | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_2cmt | 12 x 4 | geometric v5 (main) | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iv_truth_2cmt | 12 x 4 | objective only | disposition 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iv_truth_2cmt | 12 x 4 | rank only | disposition 0/1/1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0/4 |
| residual_truth_proportional | 12 x 4 | geometric v1 | residual 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/6 |
| residual_truth_proportional | 12 x 4 | geometric v2 | residual 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/6 |
| residual_truth_proportional | 12 x 4 | geometric v3 | residual 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/6 |
| residual_truth_proportional | 12 x 4 | geometric v4 | residual 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/6 |
| residual_truth_proportional | 12 x 4 | geometric v5 (main) | residual 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/6 |
| residual_truth_proportional | 12 x 4 | objective only | residual 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/6 |
| residual_truth_proportional | 12 x 4 | rank only | residual 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/6 |
| iiv_truth_no_ka | 12 x 4 | geometric v1 | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iiv_truth_no_ka | 12 x 4 | geometric v2 | iiv 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iiv_truth_no_ka | 12 x 4 | geometric v3 | iiv 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iiv_truth_no_ka | 12 x 4 | geometric v4 | iiv 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iiv_truth_no_ka | 12 x 4 | geometric v5 (main) | iiv 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iiv_truth_no_ka | 12 x 4 | objective only | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iiv_truth_no_ka | 12 x 4 | rank only | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | geometric v1 | disposition 0/1/1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 50% (1/2, ±41) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | geometric v2 | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | geometric v3 | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | geometric v4 | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | geometric v5 (main) | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | objective only | disposition 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| tiny_peripheral_sparse | 12 x 4 | rank only | disposition 0/2/2 | 100% (2/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 50% (1/2, ±41) | 0/4 |
| absorption_truth_transit | 12 x 4 | geometric v1 | input_absorption 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| absorption_truth_transit | 12 x 4 | geometric v2 | input_absorption 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| absorption_truth_transit | 12 x 4 | geometric v3 | input_absorption 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| absorption_truth_transit | 12 x 4 | geometric v4 | input_absorption 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| absorption_truth_transit | 12 x 4 | geometric v5 (main) | input_absorption 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| absorption_truth_transit | 12 x 4 | objective only | input_absorption 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| absorption_truth_transit | 12 x 4 | rank only | input_absorption 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v1 | iiv 0/2/2 | 100% (2/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 100% (2/2, ±33) | 0/4 |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v2 | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v3 | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v4 | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v5 (main) | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| weak_iiv_ka_near_boundary | 12 x 4 | objective only | iiv 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| weak_iiv_ka_near_boundary | 12 x 4 | rank only | iiv 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v1 | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v2 | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v3 | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v4 | iiv 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v5 (main) | iiv 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iiv_v_vs_proportional_sparse | 12 x 4 | objective only | iiv 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iiv_v_vs_proportional_sparse | 12 x 4 | rank only | iiv 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| deep_peripheral_extrapolation | 12 x 4 | geometric v1 | disposition 0/1/1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0/4 |
| deep_peripheral_extrapolation | 12 x 4 | geometric v2 | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| deep_peripheral_extrapolation | 12 x 4 | geometric v3 | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| deep_peripheral_extrapolation | 12 x 4 | geometric v4 | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| deep_peripheral_extrapolation | 12 x 4 | geometric v5 (main) | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| deep_peripheral_extrapolation | 12 x 4 | objective only | disposition 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| deep_peripheral_extrapolation | 12 x 4 | rank only | disposition 0/2/2 | 100% (2/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 50% (1/2, ±41) | 0/4 |
| blq_censored_1cmt | 12 x 4 | geometric v1 | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| blq_censored_1cmt | 12 x 4 | geometric v2 | disposition 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| blq_censored_1cmt | 12 x 4 | geometric v3 | disposition 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| blq_censored_1cmt | 12 x 4 | geometric v4 | disposition 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| blq_censored_1cmt | 12 x 4 | geometric v5 (main) | disposition 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| blq_censored_1cmt | 12 x 4 | objective only | disposition 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| blq_censored_1cmt | 12 x 4 | rank only | disposition 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| covariate_wt_on_cl | 12 x 4 | geometric v1 | covariate 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| covariate_wt_on_cl | 12 x 4 | geometric v2 | covariate 0/1/1 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0/4 |
| covariate_wt_on_cl | 12 x 4 | geometric v3 | covariate 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| covariate_wt_on_cl | 12 x 4 | geometric v4 | covariate 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| covariate_wt_on_cl | 12 x 4 | geometric v5 (main) | covariate 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| covariate_wt_on_cl | 12 x 4 | objective only | covariate 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| covariate_wt_on_cl | 12 x 4 | rank only | covariate 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| covariate_weak_effect | 12 x 4 | geometric v1 | covariate 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| covariate_weak_effect | 12 x 4 | geometric v2 | covariate 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| covariate_weak_effect | 12 x 4 | geometric v3 | covariate 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| covariate_weak_effect | 12 x 4 | geometric v4 | covariate 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| covariate_weak_effect | 12 x 4 | geometric v5 (main) | covariate 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| covariate_weak_effect | 12 x 4 | objective only | covariate 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| covariate_weak_effect | 12 x 4 | rank only | covariate 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v1 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/8 |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v2 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/8 |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v3 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/8 |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v4 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/8 |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v5 (main) | disposition 0/0/0; recirculation 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/8 |
| recirculation_vs_peripheral_iv | 12 x 4 | objective only | disposition 2/2/0; recirculation 2/2/0 | 100% (2/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/8 |
| recirculation_vs_peripheral_iv | 12 x 4 | rank only | disposition 0/1/1; recirculation 1/0/0 | 50% (1/2, ±41) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0% (0/2, ±33) | 0/8 |
| iov_cl_lumped | 12 x 4 | geometric v1 | iov 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iov_cl_lumped | 12 x 4 | geometric v2 | iov 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iov_cl_lumped | 12 x 4 | geometric v3 | iov 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iov_cl_lumped | 12 x 4 | geometric v4 | iov 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iov_cl_lumped | 12 x 4 | geometric v5 (main) | iov 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iov_cl_lumped | 12 x 4 | objective only | iov 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iov_cl_lumped | 12 x 4 | rank only | iov 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iov_cl_occasion | 12 x 4 | geometric v1 | iov 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iov_cl_occasion | 12 x 4 | geometric v2 | iov 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iov_cl_occasion | 12 x 4 | geometric v3 | iov 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iov_cl_occasion | 12 x 4 | geometric v4 | iov 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iov_cl_occasion | 12 x 4 | geometric v5 (main) | iov 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iov_cl_occasion | 12 x 4 | objective only | iov 2/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 100% (2/2, ±33) | 0/4 |
| iov_cl_occasion | 12 x 4 | rank only | iov 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
| iiv_vs_iov_sparse | 12 x 4 | geometric v1 | iov 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iiv_vs_iov_sparse | 12 x 4 | geometric v2 | iov 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iiv_vs_iov_sparse | 12 x 4 | geometric v3 | iov 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iiv_vs_iov_sparse | 12 x 4 | geometric v4 | iov 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iiv_vs_iov_sparse | 12 x 4 | geometric v5 (main) | iov 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iiv_vs_iov_sparse | 12 x 4 | objective only | iov 1/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 50% (1/2, ±41) | 0/4 |
| iiv_vs_iov_sparse | 12 x 4 | rank only | iov 0/0/0 | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0% (0/2, ±33) | 0/4 |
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
| blq_censored_1cmt | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| covariate_wt_on_cl | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| covariate_weak_effect | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| recirculation_vs_peripheral_iv | typical concentration | 24 | 100 | iv | 1.1 | 1.301 |
| iov_cl_lumped | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| iov_cl_occasion | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| iiv_vs_iov_sparse | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |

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
| blq_censored_1cmt | 12 x 4 | 2 | -0.00143 ± 0.0063 | 0.00643 |
| covariate_wt_on_cl | 12 x 4 | 2 | 0.0148 ± 0.04 | 0.0429 |
| covariate_weak_effect | 12 x 4 | 2 | 0.0176 ± 0.023 | 0.0292 |
| recirculation_vs_peripheral_iv | 12 x 4 | 2 | 0.00967 ± 0.049 | 0.0496 |
| iov_cl_lumped | 12 x 4 | 2 | 0.0219 ± 0.0023 | 0.022 |
| iov_cl_occasion | 12 x 4 | 2 | 0.0244 ± 0.018 | 0.0303 |
| iiv_vs_iov_sparse | 12 x 4 | 2 | 0.0803 ± 0.073 | 0.108 |

| Scenario | Subjects x samples | Policy | Replicates with a retained set | Spread ratio (max/min) ± SE | Truth within the retained envelope | Retained set is one candidate |
|---|---|---|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 4 | geometric v1 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| iv_truth_1cmt | 12 x 4 | geometric v2 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| iv_truth_1cmt | 12 x 4 | geometric v3 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| iv_truth_1cmt | 12 x 4 | geometric v4 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| iv_truth_1cmt | 12 x 4 | geometric v5 (main) | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| iv_truth_1cmt | 12 x 4 | objective only | 2 | 1.28 ± 0.026 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| iv_truth_1cmt | 12 x 4 | rank only | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iv_truth_2cmt | 12 x 4 | geometric v1 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iv_truth_2cmt | 12 x 4 | geometric v2 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iv_truth_2cmt | 12 x 4 | geometric v3 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iv_truth_2cmt | 12 x 4 | geometric v4 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iv_truth_2cmt | 12 x 4 | geometric v5 (main) | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iv_truth_2cmt | 12 x 4 | objective only | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iv_truth_2cmt | 12 x 4 | rank only | 2 | 1.04 ± 0.038 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| residual_truth_proportional | 12 x 4 | geometric v1 | 2 | 1 ± 0.00015 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| residual_truth_proportional | 12 x 4 | geometric v2 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| residual_truth_proportional | 12 x 4 | geometric v3 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| residual_truth_proportional | 12 x 4 | geometric v4 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| residual_truth_proportional | 12 x 4 | geometric v5 (main) | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| residual_truth_proportional | 12 x 4 | objective only | 2 | 1 ± 0.00015 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| residual_truth_proportional | 12 x 4 | rank only | 2 | 1.16 ± 0.099 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | geometric v1 | 2 | 1 ± 0 | 50% (1/2, ±41) | 100% (2/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | geometric v2 | 2 | 1 ± 0 | 50% (1/2, ±41) | 100% (2/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | geometric v3 | 2 | 1 ± 0 | 50% (1/2, ±41) | 100% (2/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | geometric v4 | 2 | 1 ± 0 | 50% (1/2, ±41) | 100% (2/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | geometric v5 (main) | 2 | 1 ± 0 | 50% (1/2, ±41) | 100% (2/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | objective only | 2 | 1.03 ± 0.025 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_truth_no_ka | 12 x 4 | rank only | 2 | 1.03 ± 0.025 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | geometric v1 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| tiny_peripheral_sparse | 12 x 4 | geometric v2 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| tiny_peripheral_sparse | 12 x 4 | geometric v3 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| tiny_peripheral_sparse | 12 x 4 | geometric v4 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| tiny_peripheral_sparse | 12 x 4 | geometric v5 (main) | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| tiny_peripheral_sparse | 12 x 4 | objective only | 2 | 1.08 ± 0.082 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| tiny_peripheral_sparse | 12 x 4 | rank only | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| absorption_truth_transit | 12 x 4 | geometric v1 | 0 | — | 0% (0/2, ±33) | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | geometric v2 | 0 | — | 0% (0/2, ±33) | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | geometric v3 | 0 | — | 0% (0/2, ±33) | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | geometric v4 | 0 | — | 0% (0/2, ±33) | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | geometric v5 (main) | 0 | — | 0% (0/2, ±33) | 0% (0/2, ±33) |
| absorption_truth_transit | 12 x 4 | objective only | 1 | 1 | 50% (1/2, ±41) | 50% (1/2, ±41) |
| absorption_truth_transit | 12 x 4 | rank only | 2 | 1.89 ± 0.76 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v1 | 2 | 1 ± 0 | 50% (1/2, ±41) | 100% (2/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v2 | 2 | 1 ± 0 | 50% (1/2, ±41) | 100% (2/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v3 | 2 | 1 ± 0 | 50% (1/2, ±41) | 100% (2/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v4 | 2 | 1 ± 0 | 50% (1/2, ±41) | 100% (2/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | geometric v5 (main) | 2 | 1 ± 0 | 50% (1/2, ±41) | 100% (2/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | objective only | 2 | 1.1 ± 0.0019 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| weak_iiv_ka_near_boundary | 12 x 4 | rank only | 2 | 1.1 ± 0.0019 | 50% (1/2, ±41) | 0% (0/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v1 | 2 | 1.02 ± 0.018 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v2 | 2 | 1.02 ± 0.018 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v3 | 2 | 1 ± 0.0023 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v4 | 2 | 1 ± 0.0023 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| iiv_v_vs_proportional_sparse | 12 x 4 | geometric v5 (main) | 2 | 1 ± 0.0023 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| iiv_v_vs_proportional_sparse | 12 x 4 | objective only | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iiv_v_vs_proportional_sparse | 12 x 4 | rank only | 2 | 1.02 ± 0.018 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| deep_peripheral_extrapolation | 12 x 4 | geometric v1 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| deep_peripheral_extrapolation | 12 x 4 | geometric v2 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| deep_peripheral_extrapolation | 12 x 4 | geometric v3 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| deep_peripheral_extrapolation | 12 x 4 | geometric v4 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| deep_peripheral_extrapolation | 12 x 4 | geometric v5 (main) | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| deep_peripheral_extrapolation | 12 x 4 | objective only | 2 | 7.73e+04 ± 6.1e+04 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| deep_peripheral_extrapolation | 12 x 4 | rank only | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| blq_censored_1cmt | 12 x 4 | geometric v1 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| blq_censored_1cmt | 12 x 4 | geometric v2 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| blq_censored_1cmt | 12 x 4 | geometric v3 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| blq_censored_1cmt | 12 x 4 | geometric v4 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| blq_censored_1cmt | 12 x 4 | geometric v5 (main) | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| blq_censored_1cmt | 12 x 4 | objective only | 2 | 1.07 ± 0.019 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| blq_censored_1cmt | 12 x 4 | rank only | 2 | 1.03 ± 0.026 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| covariate_wt_on_cl | 12 x 4 | geometric v1 | 2 | 1.07 ± 0.072 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| covariate_wt_on_cl | 12 x 4 | geometric v2 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| covariate_wt_on_cl | 12 x 4 | geometric v3 | 2 | 1.07 ± 0.072 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| covariate_wt_on_cl | 12 x 4 | geometric v4 | 2 | 1.07 ± 0.072 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| covariate_wt_on_cl | 12 x 4 | geometric v5 (main) | 2 | 1.07 ± 0.072 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| covariate_wt_on_cl | 12 x 4 | objective only | 2 | 1.07 ± 0.072 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| covariate_wt_on_cl | 12 x 4 | rank only | 2 | 1.73 ± 0.59 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| covariate_weak_effect | 12 x 4 | geometric v1 | 2 | 1.28 ± 0.22 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| covariate_weak_effect | 12 x 4 | geometric v2 | 2 | 1.28 ± 0.22 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| covariate_weak_effect | 12 x 4 | geometric v3 | 2 | 1.28 ± 0.22 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| covariate_weak_effect | 12 x 4 | geometric v4 | 2 | 1.28 ± 0.22 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| covariate_weak_effect | 12 x 4 | geometric v5 (main) | 2 | 1.28 ± 0.22 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| covariate_weak_effect | 12 x 4 | objective only | 2 | 1.28 ± 0.22 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| covariate_weak_effect | 12 x 4 | rank only | 2 | 1.28 ± 0.22 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v1 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v2 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v3 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v4 | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| recirculation_vs_peripheral_iv | 12 x 4 | geometric v5 (main) | 1 | 1 | 0% (0/2, ±33) | 50% (1/2, ±41) |
| recirculation_vs_peripheral_iv | 12 x 4 | objective only | 2 | 1.01 ± 0.0013 | 100% (2/2, ±33) | 0% (0/2, ±33) |
| recirculation_vs_peripheral_iv | 12 x 4 | rank only | 2 | 1.08 ± 0.083 | 100% (2/2, ±33) | 50% (1/2, ±41) |
| iov_cl_lumped | 12 x 4 | geometric v1 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | geometric v2 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | geometric v3 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | geometric v4 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | geometric v5 (main) | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | objective only | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iov_cl_lumped | 12 x 4 | rank only | 2 | 1.21 ± 0.015 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| iov_cl_occasion | 12 x 4 | geometric v1 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iov_cl_occasion | 12 x 4 | geometric v2 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iov_cl_occasion | 12 x 4 | geometric v3 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iov_cl_occasion | 12 x 4 | geometric v4 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iov_cl_occasion | 12 x 4 | geometric v5 (main) | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iov_cl_occasion | 12 x 4 | objective only | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iov_cl_occasion | 12 x 4 | rank only | 2 | 1.18 ± 0.01 | 0% (0/2, ±33) | 0% (0/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | geometric v1 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | geometric v2 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | geometric v3 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | geometric v4 | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | geometric v5 (main) | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | objective only | 2 | 1 ± 0 | 0% (0/2, ±33) | 100% (2/2, ±33) |
| iiv_vs_iov_sparse | 12 x 4 | rank only | 2 | 4.57 ± 3.4 | 50% (1/2, ±41) | 0% (0/2, ±33) |
<!-- intended_use:end -->

<!-- evidence-tier: smoke -->
