# Population searches: gage and cma-es (issue #306)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just global-start-full`; a smoke run never writes it.

<!-- provenance:start -->
The study was computed at `dfc4154800` (`smoke` tier).
<!-- provenance:end -->

<!-- figure:start -->
![The population searches' study](assets/global-start-smoke.svg)
<!-- figure:end -->

<!-- oracle:start -->
The NumPy oracle re-derived every recorded update of 8 searches (3170 candidates): 12654 checks, 0 failed. Computed at a working tree based at `dfc4154800` with uncommitted changes to the code.

| Check | Count |
|---|---:|
| `archive` | 2968 |
| `cma_carry` | 193 |
| `cma_clipped` | 1 |
| `cma_constants` | 1984 |
| `cma_ipop` | 2 |
| `cma_rank` | 198 |
| `cma_refusal` | 200 |
| `cma_sampling` | 1149 |
| `cma_update` | 1176 |
| `gage_archive` | 62 |
| `gage_breeding` | 2958 |
| `gage_diversity` | 265 |
| `gage_hypermutation` | 120 |
| `gage_initial` | 90 |
| `gage_injection` | 720 |
| `gage_pilot` | 28 |
| `gage_pool` | 62 |
| `gage_refusal` | 62 |
| `gage_reinitial` | 60 |
| `gage_reinsertion` | 53 |
| `gage_size` | 122 |
| `gage_sobol` | 180 |
| `mode` | 1 |

| Quantity | Largest deviation from the independent recomputation |
|---|---:|
| `cma_C` | 4.06e-16 |
| `cma_constants` | 4.38e-16 |
| `cma_mean` | 4.44e-16 |
| `cma_p_c` | 6.57e-16 |
| `cma_p_sigma` | 6.66e-16 |
| `cma_sampling_over_tolerance` | 0.0556 |
| `cma_sigma` | 3.62e-16 |
| `gage_archive_reinsertion` | 0 |
| `gage_centroid` | 1.89e-15 |
| `gage_diversity_weights` | 5.84e-16 |
| `gage_immigrant` | 0 |
| `gage_rates` | 1.11e-16 |
| `gage_seed` | 0 |
<!-- oracle:end -->

<!-- analytic:start -->
| Surface | Algorithm | Budget | Runs | Known minima in the inventory (mean) | Runs holding every minimum | Runs reaching a global minimum (value <= 0.05) | Best value (min) | Best value (max) | Stops |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `himmelblau` | `cma_es_ipop` | 2000 | 4 | 2.00 of 4 | 0 / 4 | 4 / 4 | 1.893e-13 | 2.221e-12 | budget_exhausted |
| `himmelblau` | `gage_full_engineering` | 2000 | 4 | 0.50 of 4 | 0 / 4 | 2 / 4 | 9.926e-04 | 0.09234 | budget_exhausted, objective_flat |
| `rotated_rastrigin_2` | `cma_es_ipop` | 3000 | 4 | 1.00 of 1 | 4 / 4 | 4 / 4 | 1.247e-12 | 2.186e-11 | budget_exhausted |
| `rotated_rastrigin_2` | `gage_full_engineering` | 3000 | 4 | 0.00 of 1 | 0 / 4 | 0 / 4 | 1 | 3.142 | objective_flat |
<!-- analytic:end -->

<!-- s3:start -->
Reference minimum 391.4926 (`validation/uncertainty_failure`). Each search ranks by `LaplaceContinuous` over all six coordinates, and its two best basins are polished by `rtr`.

| Search | Candidates | Search's best | Search stop | Basins | Polished | Fit objective | Converged | Reaches the reference | Twins reached | Alternative optima | Same optimum |
|---|---:|---:|---|---:|---:|---:|---|---|---|---:|---:|
| `cma-es` | 400 | 403.3442 | `budget_exhausted` | 1 | 1 | 391.4925738 | yes | yes | KA > KE | 0 | 0 |
| `gage` | 400 | 522.0847 | `budget_exhausted` | 14 | 2 | 391.4925738 | yes | yes | KA < KE | 0 | 1 |
<!-- s3:end -->

<!-- threads:start -->
| Search (S3, 120 candidates) | Threads | Result and archive bitwise equal | SHA-256 (prefix) |
|---|---|---|---|
| `cma-es` | 1 vs 4 | yes | `2cb7da3316aea70a` |
| `gage` | 1 vs 4 | yes | `bfb0997d2d116764` |
<!-- threads:end -->

<!-- evidence-tier: smoke -->
