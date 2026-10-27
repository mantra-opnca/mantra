# Population searches: gage, cma-es and multistart (issue #306)

<!-- provenance:start -->
The study was computed at `958dbb4611` (`full` tier).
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
The NumPy oracle re-derived every recorded update of 9 searches (13397 candidates): 49306 checks, 0 failed. Computed at `958dbb4611`.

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
elimination rates, with twin minima at 391.4926. Each search runs through the catalog
(`fit_with_optimizer`). For `gage` and `cma-es` the two best basins are polished by `rtr`; `multistart`
fits each of its nine starts by `rtr`. A polish fit that reaches the
selected point from another basin is counted under `same_optimum`. One at an equal objective
elsewhere (the other twin) is an `alternative_optimum`, reported and never merged.

<!-- s3:start -->
Reference minimum 391.4926 (`validation/uncertainty_failure`). Each search ranks by `LaplaceContinuous` over all six coordinates, and its two best basins are polished by `rtr`. `multistart` scores the package start and eight Sobol' points in the same box and fits each by `rtr`; it builds no basin inventory.

| Search | Candidates | Search's best | Search stop | Basins | Polished | Fit objective | Converged | Reaches the reference | Twins reached | Alternative optima | Same optimum |
|---|---:|---:|---|---:|---:|---:|---|---|---|---:|---:|
| `cma-es` | 1200 | 391.7042 | `budget_exhausted` | 1 | 1 | 391.4925738 | yes | yes | KA > KE | 0 | 0 |
| `gage` | 1200 | 516.6987 | `budget_exhausted` | 21 | 2 | 391.4925738 | yes | yes | KA < KE, KA > KE | 1 | 0 |
| `multistart` | 9 | 2286.588 | `budget_exhausted` | — | 9 | 391.4925738 | yes | yes | KA < KE, KA > KE | 3 | 1 |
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
| Search (S3: 120 candidates, unpolished; multistart: 5 starts, each fitted) | Threads | Result and archive bitwise equal | SHA-256 (prefix) |
|---|---|---|---|
| `cma-es` | 1 vs 4 | yes | `dd1273edde7ec3b7` |
| `gage` | 1 vs 4 | yes | `c290c013e8e77135` |
| `multistart` | 1 vs 4 | yes | `ef0d0aec3aad5a69` |
<!-- threads:end -->

## Visual pilot

The preregistered comparison below is sized at about a day of compute, which is a lot to spend
before any picture of what the searches do on these models. This pilot is that picture. It fits
each of the six comparison fixtures by four arms, from one development start, and simulates every
fitted model beside the data. It is not the comparison: one start per fixture, no confidence
intervals, and work is not equalized. `just global-start-pilot` runs it (about two hours).

The four arms are:

- direct `rtr`, from the start (200 iterations);
- Sobol' multistart: eight `rtr` fits (100 iterations each), one from the start and seven from scrambled
  Sobol' points in the box, reporting the best converged fit;
- `gage` with every engineering operator, polished by `rtr`;
- `cma-es` with IPOP, polished by `rtr`.

The two boxes are:

- **near**: the preregistered box about the truth, from the adverse development start. Every
  arm searches that box, and direct `rtr` starts from the adverse start.
- **wide**: a truth-blind box. Each structural coordinate spans three decades either side of a
  centre placed 1.5 decades from the truth in a keyed random direction. Variance and residual
  coordinates span one decade either side. Direct `rtr` starts at the box centre, and no arm sees
  the truth. Searches get 600 candidates (200 near).

What the figures show:

- **Near the truth, a global start is needed and most arms supply it.** Direct `rtr` from the adverse
  start misses three fixtures (S3 by 218 nats, the tier-2 calibration fixture by 9848, uncensored
  viral dynamics by 45). Sobol' multistart and `cma-es` reach the reference on all six. `gage` misses
  the uncensored viral fixture by 55 nats. On Emax its fit lies within `1.3e-7` of the reference,
  but its polish fit did not converge, so it is not counted as a success.
- **In the wide box, eight plain `rtr` fits do best.** Sobol' multistart reaches the reference on
  five of six fixtures in 17 minutes in all. `cma-es` reaches four in 30 minutes: it misses full TMDD
  by 111 nats and Emax by 201. `gage` reaches three in 32 minutes: it misses TMDD by 1398, uncensored
  viral dynamics by 40 and Emax by 1058. From the box centre, direct `rtr` reaches two. On the
  censored viral fixture it cannot even begin: the ODE solve at the centre exceeds its step budget.
- **No arm finds Emax turnover's optimum from the wide box.** The best, `cma-es`, ends 201 nats
  above it. The best converged multistart fit ends 431 above. One multistart fit came to within 63
  nats, but it stopped on its iteration cap without converging. In the work trace it is the gap
  between the line's end and the dot. Every arm's concentration bands except direct `rtr`'s
  leave the data by orders of magnitude. (Direct `rtr` and the multistart report the same fit.)
- **The population searches spent more work than the multistart in the wide box, not less.** They
  used 4.1 to 4.3 million conditional-objective calls, against 2.3 million for the multistart.
  Ranking 600 candidates cold costs more than eight local fits on these fixtures. On S3 and the
  tier-2 fixture every arm takes seconds.

<!-- pilot:start -->
The pilot was computed at `7bbb9675f8`, from development start 0 (never a held-out start). A success is a converged fit within 0.01 of the reference.

| Box | Arm | Successes | Work, all fixtures (calls) | Wall, all fixtures (min) |
|---|---|---:|---:|---:|
| near | direct `rtr` | 3 of 6 | 205,749 | 2.7 |
| near | Sobol' multistart | 6 of 6 | 1,447,208 | 16.7 |
| near | `gage` | 4 of 6 | 1,232,868 | 7.1 |
| near | `cma-es` | 6 of 6 | 1,107,599 | 6.7 |
| wide | direct `rtr` | 2 of 6 | 180,051 | 1.0 |
| wide | Sobol' multistart | 5 of 6 | 2,345,073 | 17.1 |
| wide | `gage` | 3 of 6 | 4,290,991 | 32.2 |
| wide | `cma-es` | 4 of 6 | 4,116,239 | 30.3 |

| Fixture | Box | Arm | Objective above the reference | Success | Converged | Work (calls) | Wall (s) | Failed subject simulations (of 100 replicates) |
|---|---|---|---:|---|---|---:|---:|---:|
| `calibration_tier2` | near | direct `rtr` | 9848 | no | no | 23,524 | 0.0 | 4000 |
| `calibration_tier2` | near | Sobol' multistart | -1.742e-08 | yes | yes | 219,282 | 1.0 | 0 |
| `calibration_tier2` | near | `gage` | -5.315e-09 | yes | yes | 181,943 | 0.2 | 0 |
| `calibration_tier2` | near | `cma-es` | -2.493e-07 | yes | yes | 138,200 | 0.2 | 0 |
| `calibration_tier2` | wide | direct `rtr` | 102.8 | no | no | 62,103 | 0.4 | 0 |
| `calibration_tier2` | wide | Sobol' multistart | -1.827e-08 | yes | yes | 497,737 | 1.3 | 0 |
| `calibration_tier2` | wide | `gage` | -1.479e-09 | yes | yes | 655,062 | 0.6 | 0 |
| `calibration_tier2` | wide | `cma-es` | -1.517e-08 | yes | yes | 450,850 | 0.6 | 0 |
| `emax_turnover` | near | direct `rtr` | 2.726e-08 | yes | yes | 22,248 | 12.1 | 0 |
| `emax_turnover` | near | Sobol' multistart | -4.449e-09 | yes | yes | 150,812 | 67.4 | 0 |
| `emax_turnover` | near | `gage` | 1.303e-07 | no | no | 293,488 | 81.8 | 0 |
| `emax_turnover` | near | `cma-es` | 7.503e-12 | yes | yes | 269,144 | 83.7 | 0 |
| `emax_turnover` | wide | direct `rtr` | 431.6 | no | yes | 48,017 | 20.9 | 0 |
| `emax_turnover` | wide | Sobol' multistart | 431.6 | no | yes | 475,027 | 178.8 | 0 |
| `emax_turnover` | wide | `gage` | 1058 | no | no | 1,273,115 | 384.4 | 0 |
| `emax_turnover` | wide | `cma-es` | 201.3 | no | no | 1,540,628 | 734.5 | 0 |
| `full_tmdd` | near | direct `rtr` | 3.843e-09 | yes | yes | 61,199 | 49.6 | 0 |
| `full_tmdd` | near | Sobol' multistart | -5.924e-10 | yes | yes | 231,812 | 177.0 | 0 |
| `full_tmdd` | near | `gage` | -2.482e-08 | yes | yes | 220,100 | 98.5 | 0 |
| `full_tmdd` | near | `cma-es` | -5.306e-10 | yes | yes | 214,180 | 133.9 | 0 |
| `full_tmdd` | wide | direct `rtr` | 1036 | no | yes | 19,437 | 9.4 | 0 |
| `full_tmdd` | wide | Sobol' multistart | 1.127e-08 | yes | yes | 426,808 | 253.1 | 0 |
| `full_tmdd` | wide | `gage` | 1398 | no | yes | 924,941 | 415.0 | 0 |
| `full_tmdd` | wide | `cma-es` | 111.4 | no | no | 951,240 | 280.4 | 0 |
| `s3` | near | direct `rtr` | 218 | no | yes | 42,332 | 0.1 | 0 |
| `s3` | near | Sobol' multistart | -6.497e-09 | yes | yes | 135,401 | 0.5 | 0 |
| `s3` | near | `gage` | -9.607e-12 | yes | yes | 150,378 | 0.2 | 0 |
| `s3` | near | `cma-es` | -7.219e-12 | yes | yes | 146,631 | 0.3 | 0 |
| `s3` | wide | direct `rtr` | -9.038e-12 | yes | yes | 18,333 | 0.1 | 0 |
| `s3` | wide | Sobol' multistart | -9.038e-12 | yes | yes | 423,225 | 1.6 | 0 |
| `s3` | wide | `gage` | -6.948e-09 | yes | yes | 355,909 | 0.5 | 0 |
| `s3` | wide | `cma-es` | -5.514e-12 | yes | yes | 351,679 | 0.6 | 0 |
| `tcl_viral` | near | direct `rtr` | 45.38 | no | yes | 34,141 | 83.8 | 0 |
| `tcl_viral` | near | Sobol' multistart | -1.944e-10 | yes | yes | 398,821 | 392.7 | 0 |
| `tcl_viral` | near | `gage` | 54.52 | no | no | 197,920 | 124.5 | 77 |
| `tcl_viral` | near | `cma-es` | -2.024e-10 | yes | yes | 149,741 | 86.8 | 0 |
| `tcl_viral` | wide | direct `rtr` | 2.324e-07 | yes | yes | 32,131 | 28.1 | 0 |
| `tcl_viral` | wide | Sobol' multistart | 2.324e-07 | yes | yes | 346,062 | 438.0 | 0 |
| `tcl_viral` | wide | `gage` | 39.7 | no | no | 687,418 | 899.0 | 0 |
| `tcl_viral` | wide | `cma-es` | -3.123e-10 | yes | yes | 493,272 | 260.0 | 0 |
| `tcl_viral_censored` | near | direct `rtr` | 3.172e-07 | yes | yes | 22,305 | 18.0 | 0 |
| `tcl_viral_censored` | near | Sobol' multistart | -4.204e-09 | yes | yes | 311,080 | 363.3 | 0 |
| `tcl_viral_censored` | near | `gage` | 8.470e-07 | yes | yes | 189,039 | 120.6 | 0 |
| `tcl_viral_censored` | near | `cma-es` | 7.476e-08 | yes | yes | 189,703 | 98.8 | 0 |
| `tcl_viral_censored` | wide | direct `rtr` | — | no | — | 30 | 0.1 | — |
| `tcl_viral_censored` | wide | Sobol' multistart | -3.515e-09 | yes | yes | 176,214 | 152.9 | 0 |
| `tcl_viral_censored` | wide | `gage` | 1.119e-08 | yes | yes | 394,546 | 234.2 | 0 |
| `tcl_viral_censored` | wide | `cma-es` | 8.274e-07 | yes | yes | 328,570 | 542.3 | 0 |

![calibration_tier2 (near): data and simulations from each fitted model](assets/global-start-pilot-calibration_tier2-near.svg)

![calibration_tier2 (wide): data and simulations from each fitted model](assets/global-start-pilot-calibration_tier2-wide.svg)

![emax_turnover (near): data and simulations from each fitted model](assets/global-start-pilot-emax_turnover-near.svg)

![emax_turnover (wide): data and simulations from each fitted model](assets/global-start-pilot-emax_turnover-wide.svg)

![full_tmdd (near): data and simulations from each fitted model](assets/global-start-pilot-full_tmdd-near.svg)

![full_tmdd (wide): data and simulations from each fitted model](assets/global-start-pilot-full_tmdd-wide.svg)

![s3 (near): data and simulations from each fitted model](assets/global-start-pilot-s3-near.svg)

![s3 (wide): data and simulations from each fitted model](assets/global-start-pilot-s3-wide.svg)

![tcl_viral (near): data and simulations from each fitted model](assets/global-start-pilot-tcl_viral-near.svg)

![tcl_viral (wide): data and simulations from each fitted model](assets/global-start-pilot-tcl_viral-wide.svg)

![tcl_viral_censored (near): data and simulations from each fitted model](assets/global-start-pilot-tcl_viral_censored-near.svg)

![tcl_viral_censored (wide): data and simulations from each fitted model](assets/global-start-pilot-tcl_viral_censored-wide.svg)
<!-- pilot:end -->

## Wide-box confirmation

The held-out comparison, as [`PROTOCOL.md`](PROTOCOL.md)'s amendment 4 sets it: eight truth-blind wide
boxes per comparison fixture, built as the pilot's wide box was, each searched from its centre by
direct `rtr`, `multistart`, `gage` and `cma-es`. The two searches' budgets hold them to multistart's
work on the development box. `just global-start-wide` runs it (about eight hours). The mechanistic
fixtures' identifiability gates are in [`IDENTIFIABILITY.md`](IDENTIFIABILITY.md).

<!-- wide:start -->
Not run: `just global-start-wide` writes `reports/comparison.json`.
<!-- wide:end -->

<!-- evidence-tier: full -->
