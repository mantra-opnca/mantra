# Population searches: gage, cma-es and multistart (issue #306)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just global-start-full`; a smoke run never writes it.

<!-- provenance:start -->
The study was computed at `22dfbfe986` (`smoke` tier).
<!-- provenance:end -->

<!-- figure:start -->
![The population searches' study](assets/global-start-smoke.svg)
<!-- figure:end -->

<!-- oracle:start -->
The NumPy oracle re-derived every recorded update of 16 searches (8370 candidates): 47923 checks, 0 failed. Computed at `1f7500381a`.

| Check | Count |
|---|---:|
| `archive` | 8136 |
| `cma_carry` | 193 |
| `cma_clipped` | 1 |
| `cma_constants` | 1984 |
| `cma_ipop` | 2 |
| `cma_rank` | 198 |
| `cma_refusal` | 200 |
| `cma_sampling` | 1149 |
| `cma_update` | 1176 |
| `coop_adapt` | 25 |
| `coop_exchange` | 180 |
| `coop_exchanges` | 22 |
| `coop_fill_generations` | 3 |
| `coop_order` | 257 |
| `coop_received` | 23 |
| `coop_reconfigured` | 6 |
| `coop_streams` | 10 |
| `coop_sync` | 45 |
| `coop_threshold_halvings` | 2 |
| `ess_box` | 4343 |
| `ess_child` | 6228 |
| `ess_initial` | 109 |
| `ess_iterations` | 156 |
| `ess_pairs` | 3114 |
| `ess_progress` | 37 |
| `ess_prune_generations` | 19 |
| `ess_refset` | 1117 |
| `ess_replacement` | 142 |
| `ess_sequence` | 171 |
| `ess_stagnation_generations` | 47 |
| `ess_value` | 8649 |
| `ess_walk` | 3092 |
| `ess_walk_improvements` | 438 |
| `gage_archive` | 88 |
| `gage_breeding` | 4124 |
| `gage_diversity` | 350 |
| `gage_hypermutation` | 172 |
| `gage_initial` | 119 |
| `gage_injection` | 1012 |
| `gage_pilot` | 28 |
| `gage_pool` | 88 |
| `gage_refusal` | 88 |
| `gage_reinitial` | 60 |
| `gage_reinsertion` | 70 |
| `gage_size` | 174 |
| `gage_sobol` | 132 |
| `gage_spread` | 143 |
| `mode` | 1 |

| Quantity | Largest deviation from the independent recomputation |
|---|---:|
| `cma_C` | 4.06e-16 |
| `cma_constants` | 4.38e-16 |
| `cma_mean` | 4.44e-16 |
| `cma_p_c` | 6.57e-16 |
| `cma_p_sigma` | 6.65e-16 |
| `cma_sampling_over_tolerance` | 0.0077 |
| `cma_sigma` | 1.90e-16 |
| `ess_child` | 0 |
| `ess_go_beyond` | 0 |
| `ess_value` | 2.42e-15 |
| `gage_archive_reinsertion` | 0 |
| `gage_centroid` | 1.21e-15 |
| `gage_diversity_weights` | 5.94e-16 |
| `gage_immigrant` | 0 |
| `gage_rates` | 1.11e-16 |
| `gage_seed` | 0 |
<!-- oracle:end -->

<!-- analytic:start -->
| Surface | Algorithm | Budget | Runs | Known minima in the inventory (mean) | Runs holding every minimum | Runs reaching a global minimum (value <= 0.05) | Best value (min) | Best value (max) | Stops |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `himmelblau` | `cma_es_ipop` | 2000 | 4 | 2.00 of 4 | 0 / 4 | 4 / 4 | 1.893e-13 | 2.221e-12 | budget_exhausted |
| `himmelblau` | `gage_full_engineering` | 2000 | 4 | 0.50 of 4 | 0 / 4 | 2 / 4 | 0.0141 | 0.3374 | budget_exhausted |
| `rotated_rastrigin_2` | `cma_es_ipop` | 3000 | 4 | 1.00 of 1 | 4 / 4 | 4 / 4 | 1.247e-12 | 2.186e-11 | budget_exhausted |
| `rotated_rastrigin_2` | `gage_full_engineering` | 3000 | 4 | 0.00 of 1 | 0 / 4 | 0 / 4 | 0.1067 | 0.9963 | budget_exhausted |
<!-- analytic:end -->

<!-- s3:start -->
Reference minimum 391.4926 (`validation/uncertainty_failure`). Each search ranks by `LaplaceContinuous` over all six coordinates, and its two best basins are polished by `rtr`. `multistart` scores the package start and eight Sobol' points in the same box and fits each by `rtr`; it builds no basin inventory.

| Search | Candidates | Search's best | Search stop | Basins | Polished | Fit objective | Converged | Reaches the reference | Twins reached | Alternative optima | Same optimum |
|---|---:|---:|---|---:|---:|---:|---|---|---|---:|---:|
| `cma-es` | 400 | 403.3442 | `budget_exhausted` | 1 | 1 | 391.4925738 | yes | yes | KA > KE | 0 | 0 |
| `gage` | 400 | 640.4441 | `budget_exhausted` | 10 | 2 | 391.4925738 | yes | yes | KA < KE | 0 | 1 |
| `multistart` | 9 | 2286.588 | `budget_exhausted` | — | 9 | 391.4925738 | yes | yes | KA < KE, KA > KE | 3 | 1 |
<!-- s3:end -->

<!-- unpolished:start -->
The same searches with no polish: the result is the search's best candidate, and no local optimizer runs on it.

| Search | Candidates | Fit objective | Above the reference | Stop | Converged | Local iterations | KA | KE | Log distance to the nearer twin |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| `cma-es` | 400 | 403.3442 | 11.85 | `budget_exhausted` | no | 0 | 1.076 | 0.1014 | 0.0128 |
| `gage` | 400 | 640.4441 | 249 | `budget_exhausted` | no | 0 | 0.06499 | 1.725 | 0.651 |
<!-- unpolished:end -->

<!-- threads:start -->
| Search (S3: 120 candidates, unpolished; multistart: 5 starts, each fitted) | Threads | Result and archive bitwise equal | SHA-256 (prefix) |
|---|---|---|---|
| `cma-es` | 1 vs 4 | yes | `d46ac544631c0c18` |
| `gage` | 1 vs 4 | yes | `49f665ea19e45a62` |
| `multistart` | 1 vs 4 | yes | `e8e7abc008d1024c` |
<!-- threads:end -->

<!-- evidence-tier: smoke -->
