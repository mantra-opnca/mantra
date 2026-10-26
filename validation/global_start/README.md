# Population searches: gage and cma-es (issue #306)

<!-- provenance:start -->
The study was computed at `9c54572b46` (`full` tier).
<!-- provenance:end -->

`gage` (a real-coded genetic algorithm with the owner's population-management operators) and
`cma-es` (Hansen's CMA-ES with IPOP restarts and injection) are opt-in optimizers of `mantra fit`. They
search a declared box of a population model's chart coordinates and rank candidates by the fit's own
objective. `docs/global-start.md` is the contract. This page is the evidence that the algorithms do
what the contract says, update by update. The comparison against equal-work multistart is a
separate, preregistered campaign: see [Comparison](#comparison).

<!-- figure:start -->
![The population searches' study](assets/global-start.svg)
<!-- figure:end -->

## 1. An independent oracle of every update

The `global_start_oracle` example runs eight searches on analytic surfaces with every update
recorded: the state going in, the draws each operator consumed, the candidates and their values, and
the state coming out. `validation/scripts/verify_global_start_oracle.py` re-derives each update in
NumPy without sharing any production algorithm. For CMA-ES it recomputes the tutorial's constants,
the ranking, the recombination, cumulative step-size adaptation with the `h_sigma` stall, the
rank-one plus rank-mu covariance update, Hansen's (2011) clipping of an injected or repaired step,
the sampling identity `y' C^-1 y = z'z`, a refused update leaving the state unchanged, and IPOP's
doubling. For gage it recomputes, operator by operator, the elite set, both fitness-diversity rules,
the draws without replacement, culling, the duplicate count and hypermutation rate, the
spread-adaptive rate, every offspring, the immigrants, both reinsertion triggers, the seeds, the
fitness-weighted centroids over the finite history, the archive, and the uniform, pilot-run and
refused-generation populations. It does not re-derive the keyed ChaCha streams (it reads the
recorded draws) or the scrambled Sobol' points (it checks they lie in the box). Five plausible wrong
implementations were each caught when introduced into production: no clipping, rank-mu from
unweighted means, no step-size update, a hypermutation exponent of `d`, and a regression trigger
that never fires.

<!-- oracle:start -->
The NumPy oracle re-derived every recorded update of 9 searches (13397 candidates): 49306 checks, 0 failed. Computed at `9c54572b46`.

| Check | Count |
|---|---:|
| `archive` | 13054 |
| `cma_carry` | 419 |
| `cma_clipped` | 1 |
| `cma_constants` | 4264 |
| `cma_ipop` | 6 |
| `cma_rank` | 426 |
| `cma_refusal` | 428 |
| `cma_sampling` | 3644 |
| `cma_update` | 2544 |
| `gage_archive` | 318 |
| `gage_breeding` | 15086 |
| `gage_diversity` | 1500 |
| `gage_hypermutation` | 632 |
| `gage_initial` | 119 |
| `gage_injection` | 4270 |
| `gage_pilot` | 28 |
| `gage_pool` | 318 |
| `gage_refusal` | 318 |
| `gage_reinitial` | 60 |
| `gage_reinsertion` | 300 |
| `gage_size` | 634 |
| `gage_sobol` | 402 |
| `gage_spread` | 534 |
| `mode` | 1 |

| Quantity | Largest deviation from the independent recomputation |
|---|---:|
| `cma_C` | 5.38e-16 |
| `cma_constants` | 7.58e-16 |
| `cma_mean` | 4.44e-16 |
| `cma_p_c` | 6.57e-16 |
| `cma_p_sigma` | 7.37e-16 |
| `cma_sampling_over_tolerance` | 0.0114 |
| `cma_sigma` | 2.30e-16 |
| `gage_archive_reinsertion` | 0 |
| `gage_centroid` | 2.95e-15 |
| `gage_diversity_weights` | 5.94e-16 |
| `gage_immigrant` | 0 |
| `gage_rates` | 1.11e-16 |
| `gage_seed` | 0 |
<!-- oracle:end -->

## 2. Analytic surfaces

Himmelblau has four minima of value zero. A rotated, shifted Rastrigin has one global minimum among
many local ones. Each surface is searched by `cma-es` with IPOP restarts and by `gage` with every
population-management operator, over seeded runs. The table counts how many of the known minima a
run's basin inventory holds, and how many runs reach a global minimum.

<!-- analytic:start -->
| Surface | Algorithm | Budget | Runs | Known minima in the inventory (mean) | Runs holding every minimum | Runs reaching a global minimum (value <= 0.05) | Best value (min) | Best value (max) | Stops |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `himmelblau` | `cma_es_ipop` | 2000 | 20 | 2.30 of 4 | 0 / 20 | 20 / 20 | 3.849e-14 | 2.885e-11 | budget_exhausted |
| `himmelblau` | `gage_full_engineering` | 2000 | 20 | 0.15 of 4 | 0 / 20 | 3 / 20 | 0.0141 | 1.171 | budget_exhausted |
| `rotated_rastrigin_2` | `cma_es_ipop` | 3000 | 20 | 0.85 of 1 | 17 / 20 | 17 / 20 | 5.613e-13 | 0.6182 | budget_exhausted |
| `rotated_rastrigin_2` | `gage_full_engineering` | 3000 | 20 | 0.05 of 1 | 1 / 20 | 1 / 20 | 0.002137 | 4.784 | budget_exhausted |
| `rotated_rastrigin_5` | `cma_es_ipop` | 20000 | 20 | 1.00 of 1 | 20 / 20 | 20 / 20 | 8.924e-12 | 1.216e-07 | budget_exhausted |
| `rotated_rastrigin_5` | `gage_full_engineering` | 20000 | 20 | 0.00 of 1 | 0 / 20 | 0 / 20 | 2.247 | 12.03 | budget_exhausted |
<!-- analytic:end -->

IPOP misses the two-dimensional Rastrigin's global minimum in three of the twenty runs. Each of
the three ends on its budget during a restart, with a best value between 0.06 and 0.62. That is
below the surface's best local minimum (0.995), so each run was inside the global basin when the
budget ran out, and no run converged to another minimum. `verify_global_start.py` holds this.

## 3. S3: an exchange-symmetric population model

S3 of `validation/uncertainty_failure` is exactly symmetric under exchanging its absorption and
elimination rates, with twin minima at 391.4926. Both searches run through the catalog
(`fit_with_optimizer`), and the two best basins are polished by `rtr`. A polish fit that reaches the
selected point from another basin is counted under `same_optimum`. One at an equal objective
elsewhere (the other twin) is an `alternative_optimum`, reported and never merged.

<!-- s3:start -->
Reference minimum 391.4926 (`validation/uncertainty_failure`). Each search ranks by `LaplaceContinuous` over all six coordinates, and its two best basins are polished by `rtr`.

| Search | Candidates | Search's best | Search stop | Basins | Polished | Fit objective | Converged | Reaches the reference | Twins reached | Alternative optima | Same optimum |
|---|---:|---:|---|---:|---:|---:|---|---|---|---:|---:|
| `cma-es` | 1200 | 391.7042 | `budget_exhausted` | 1 | 1 | 391.4925738 | yes | yes | KA > KE | 0 | 0 |
| `gage` | 1200 | 516.6987 | `budget_exhausted` | 21 | 2 | 391.4925738 | yes | yes | KA < KE, KA > KE | 1 | 0 |
<!-- s3:end -->

Without a polish the search is the estimator: the same requests, the result the search's best
candidate, with no local optimizer run on it.

<!-- unpolished:start -->
The same searches with no polish: the result is the search's best candidate, and no local optimizer runs on it.

| Search | Candidates | Fit objective | Above the reference | Stop | Converged | Local iterations | KA | KE | Log distance to the nearer twin |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| `cma-es` | 1200 | 391.7042 | 0.2116 | `budget_exhausted` | no | 0 | 1.085 | 0.1024 | 0.00237 |
| `gage` | 1200 | 516.6987 | 125.2 | `budget_exhausted` | no | 0 | 1.223 | 0.08734 | 0.201 |
<!-- unpolished:end -->

## 4. Thread invariance

<!-- threads:start -->
| Search (S3, 120 candidates) | Threads | Result and archive bitwise equal | SHA-256 (prefix) |
|---|---|---|---|
| `cma-es` | 1 vs 4 | yes | `dd1273edde7ec3b7` |
| `gage` | 1 vs 4 | yes | `c290c013e8e77135` |
<!-- threads:end -->

## Comparison

The preregistered equal-work comparison against Sobol' multistart, the population-management
ablation, the seed-quality test and the mechanistic fixtures with their identifiability gates are
recorded in [`PROTOCOL.md`](PROTOCOL.md) and their own reports.

<!-- evidence-tier: full -->
