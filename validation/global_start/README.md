# Population searches: gage, cma-es and multistart (issue #306)

<!-- provenance:start -->
The study was computed at `de174fbf9b` (`full` tier).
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

The `global_start_oracle` example runs sixteen searches on analytic surfaces with every update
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

For `ess` it replays the whole state machine from the archive's values. Three of the searches are
cooperative (issue #453): there it replays every worker on its own archive, stops all of them at each
synchronization point, and re-derives the offers, the threshold, who receives, the member replaced
and the settings a worker takes. Nine wrong implementations were planted: the oracle caught seven
(shared streams, a shared scramble, no wait at an exchange, a threshold never halved, the worst
member always replaced, the label dropped, the received member at the ordinary stagnation count),
the thread-invariance test caught proposals collected in arrival order, and a unit test caught a
score read from recency alone.

<!-- oracle:start -->
The NumPy oracle re-derived every recorded update of 16 searches (31397 candidates): 186957 checks, 0 failed. Computed at `1f7500381a`.

| Check | Count |
|---|---:|
| `archive` | 30932 |
| `cma_carry` | 419 |
| `cma_clipped` | 1 |
| `cma_constants` | 4264 |
| `cma_ipop` | 6 |
| `cma_rank` | 426 |
| `cma_refusal` | 428 |
| `cma_sampling` | 3644 |
| `cma_update` | 2544 |
| `coop_adapt` | 100 |
| `coop_exchange` | 700 |
| `coop_exchanges` | 97 |
| `coop_fill_generations` | 3 |
| `coop_order` | 1100 |
| `coop_received` | 32 |
| `coop_reconfigured` | 6 |
| `coop_streams` | 10 |
| `coop_sync` | 194 |
| `coop_threshold_halvings` | 12 |
| `ess_box` | 17894 |
| `ess_child` | 27476 |
| `ess_initial` | 109 |
| `ess_iterations` | 725 |
| `ess_pairs` | 13738 |
| `ess_progress` | 39 |
| `ess_prune_generations` | 126 |
| `ess_refset` | 4811 |
| `ess_replacement` | 847 |
| `ess_sequence` | 726 |
| `ess_stagnation_generations` | 257 |
| `ess_value` | 35666 |
| `ess_walk` | 13184 |
| `ess_walk_improvements` | 1921 |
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
| `ess_child` | 0 |
| `ess_go_beyond` | 0 |
| `ess_value` | 3.55e-15 |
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
| `cma-es` | 1 vs 4 | yes | `d46ac544631c0c18` |
| `gage` | 1 vs 4 | yes | `49f665ea19e45a62` |
| `multistart` | 1 vs 4 | yes | `e8e7abc008d1024c` |
<!-- threads:end -->

## Visual pilot

The comparison as first preregistered was sized at about a day of compute, which is a lot to spend
before any picture of what the searches do on these models. This pilot is that picture, and what it
showed turned the held-out comparison into the wide-box confirmation below (amendment 4). It fits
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
  five of six fixtures in 17 minutes in all. `cma-es` reaches four in 35 minutes: it misses full TMDD
  by 111 nats and Emax by 518. `gage` reaches three in 32 minutes: it misses TMDD by 53, uncensored
  viral dynamics by 40 and Emax by 1008. From the box centre, direct `rtr` reaches two. On the
  censored viral fixture it cannot even begin: the ODE solve at the centre exceeds its step budget.
- **No arm finds Emax turnover's optimum from the wide box.** The best converged fit, the
  multistart's (the same fit as direct `rtr`'s), ends 431 nats above it; `cma-es` ends 518 above
  and `gage` 1008. One multistart fit came to within 63
  nats, but it stopped on its iteration cap without converging. In the work trace it is the gap
  between the line's end and the dot. Every arm's concentration bands except direct `rtr`'s
  leave the data by orders of magnitude. (Direct `rtr` and the multistart report the same fit.)
- **The population searches spent more work than the multistart in the wide box, not less.** They
  used 4.4 to 4.7 million conditional-objective calls, against 2.4 million for the multistart.
  Ranking 600 candidates cold costs more than eight local fits on these fixtures. On S3 and the
  tier-2 fixture every arm takes seconds.

Each fitted model's bands are the visual predictive check every `mantra vpc` computes
(`mantra_predictive_check::vpc`, `docs/vpc.md`), per endpoint and dose: 100 replicates of the data's own
design, each replicate's 5th, 50th and 95th percentiles per time bin, then their median and central 90%
over the replicates (type 7). A stratum with records censored below a limit censors the simulated
values at its lowest limit, so a percentile below it is undefined and its band has a gap there. A fit
whose simulation fails as a whole has no check at all, and the table says so (`all (no check)`).

<!-- pilot:start -->
The pilot was computed at `475c32f85c`, from development start 0 (never a held-out start). A success is a converged fit within 0.01 of the reference.

| Box | Arm | Successes | Work, all fixtures (calls) | Wall, all fixtures (min) |
|---|---|---:|---:|---:|
| near | direct `rtr` | 3 of 6 | 205,835 | 2.8 |
| near | Sobol' multistart | 6 of 6 | 1,455,072 | 16.9 |
| near | `gage` | 4 of 6 | 1,281,660 | 7.5 |
| near | `cma-es` | 6 of 6 | 1,142,787 | 6.9 |
| wide | direct `rtr` | 2 of 6 | 180,051 | 1.0 |
| wide | Sobol' multistart | 5 of 6 | 2,378,099 | 17.3 |
| wide | `gage` | 3 of 6 | 4,416,847 | 31.6 |
| wide | `cma-es` | 4 of 6 | 4,654,463 | 35.3 |

| Fixture | Box | Arm | Objective above the reference | Success | Converged | Work (calls) | Wall (s) | Failed subject simulations (of 100 replicates) |
|---|---|---|---:|---|---|---:|---:|---:|
| `calibration_tier2` | near | direct `rtr` | 9848 | no | no | 23,524 | 0.0 | all (no check) |
| `calibration_tier2` | near | Sobol' multistart | -1.742e-08 | yes | yes | 219,282 | 1.1 | 0 |
| `calibration_tier2` | near | `gage` | -5.315e-09 | yes | yes | 181,943 | 0.3 | 0 |
| `calibration_tier2` | near | `cma-es` | -2.493e-07 | yes | yes | 138,200 | 0.3 | 0 |
| `calibration_tier2` | wide | direct `rtr` | 102.8 | no | no | 62,103 | 0.5 | 0 |
| `calibration_tier2` | wide | Sobol' multistart | -1.827e-08 | yes | yes | 497,737 | 1.5 | 0 |
| `calibration_tier2` | wide | `gage` | -1.479e-09 | yes | yes | 655,062 | 0.7 | 0 |
| `calibration_tier2` | wide | `cma-es` | -1.517e-08 | yes | yes | 450,850 | 0.6 | 0 |
| `emax_turnover` | near | direct `rtr` | 2.726e-08 | yes | yes | 22,248 | 12.0 | 0 |
| `emax_turnover` | near | Sobol' multistart | -4.449e-09 | yes | yes | 158,292 | 72.3 | 0 |
| `emax_turnover` | near | `gage` | 1.303e-07 | no | no | 319,917 | 94.3 | 0 |
| `emax_turnover` | near | `cma-es` | 7.503e-12 | yes | yes | 304,393 | 95.9 | 0 |
| `emax_turnover` | wide | direct `rtr` | 431.6 | no | yes | 48,017 | 20.4 | 0 |
| `emax_turnover` | wide | Sobol' multistart | 431.6 | no | yes | 483,814 | 179.0 | 0 |
| `emax_turnover` | wide | `gage` | 1008 | no | no | 1,388,212 | 385.4 | 0 |
| `emax_turnover` | wide | `cma-es` | 517.8 | no | no | 2,066,098 | 1015.6 | 0 |
| `full_tmdd` | near | direct `rtr` | 3.843e-09 | yes | yes | 61,282 | 49.5 | 0 |
| `full_tmdd` | near | Sobol' multistart | -5.924e-10 | yes | yes | 231,895 | 179.7 | 0 |
| `full_tmdd` | near | `gage` | -2.482e-08 | yes | yes | 242,463 | 109.9 | 0 |
| `full_tmdd` | near | `cma-es` | -5.306e-10 | yes | yes | 214,119 | 133.4 | 0 |
| `full_tmdd` | wide | direct `rtr` | 1036 | no | yes | 19,437 | 9.5 | 0 |
| `full_tmdd` | wide | Sobol' multistart | 1.127e-08 | yes | yes | 451,061 | 257.9 | 0 |
| `full_tmdd` | wide | `gage` | 53.24 | no | no | 935,700 | 381.7 | 0 |
| `full_tmdd` | wide | `cma-es` | 111.4 | no | no | 963,984 | 298.2 | 0 |
| `s3` | near | direct `rtr` | 218 | no | yes | 42,332 | 0.1 | 0 |
| `s3` | near | Sobol' multistart | -6.497e-09 | yes | yes | 135,401 | 0.6 | 0 |
| `s3` | near | `gage` | -9.607e-12 | yes | yes | 150,378 | 0.3 | 0 |
| `s3` | near | `cma-es` | -7.219e-12 | yes | yes | 146,631 | 0.4 | 0 |
| `s3` | wide | direct `rtr` | -9.038e-12 | yes | yes | 18,333 | 0.1 | 0 |
| `s3` | wide | Sobol' multistart | -9.038e-12 | yes | yes | 423,225 | 1.9 | 0 |
| `s3` | wide | `gage` | -6.948e-09 | yes | yes | 355,909 | 0.5 | 0 |
| `s3` | wide | `cma-es` | -5.514e-12 | yes | yes | 351,679 | 0.7 | 0 |
| `tcl_viral` | near | direct `rtr` | 45.38 | no | yes | 34,144 | 89.6 | 0 |
| `tcl_viral` | near | Sobol' multistart | -1.944e-10 | yes | yes | 399,122 | 398.3 | 0 |
| `tcl_viral` | near | `gage` | 54.52 | no | no | 197,920 | 124.7 | 77 |
| `tcl_viral` | near | `cma-es` | -2.024e-10 | yes | yes | 149,741 | 85.4 | 0 |
| `tcl_viral` | wide | direct `rtr` | 2.324e-07 | yes | yes | 32,131 | 28.5 | 0 |
| `tcl_viral` | wide | Sobol' multistart | 2.324e-07 | yes | yes | 346,048 | 441.2 | 0 |
| `tcl_viral` | wide | `gage` | 39.7 | no | no | 687,418 | 895.4 | 0 |
| `tcl_viral` | wide | `cma-es` | -3.123e-10 | yes | yes | 493,272 | 262.3 | 0 |
| `tcl_viral_censored` | near | direct `rtr` | 3.172e-07 | yes | yes | 22,305 | 17.9 | 0 |
| `tcl_viral_censored` | near | Sobol' multistart | -4.204e-09 | yes | yes | 311,080 | 361.3 | 0 |
| `tcl_viral_censored` | near | `gage` | 8.470e-07 | yes | yes | 189,039 | 119.8 | 0 |
| `tcl_viral_censored` | near | `cma-es` | 7.476e-08 | yes | yes | 189,703 | 99.6 | 0 |
| `tcl_viral_censored` | wide | direct `rtr` | — | no | — | 30 | 0.1 | — |
| `tcl_viral_censored` | wide | Sobol' multistart | -3.515e-09 | yes | yes | 176,214 | 153.7 | 0 |
| `tcl_viral_censored` | wide | `gage` | 1.119e-08 | yes | yes | 394,546 | 232.9 | 0 |
| `tcl_viral_censored` | wide | `cma-es` | 8.274e-07 | yes | yes | 328,580 | 540.0 | 0 |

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

What it found:

- **Neither search passes, and multistart beats both.** On the 41 boxes every arm ran, `multistart`
  solved 25. `gage` solved 13, 29 points behind (95% interval −44 to −12). `cma-es` solved 14,
  27 points behind (−43 to −8). Each interval lies wholly below zero. A search solved a box
  multistart missed 2 times (`gage`) and 3 times (`cma-es`); multistart solved 14 boxes each
  search missed.
- **The loss is not a shortfall of work.** Over the boxes, the searches' median work was 1.24 (`gage`)
  and 1.10 (`cma-es`) times multistart's, inside the rule's 1.25 ceiling. With that work, eight
  local fits from spread-out starts reached the reference basin more often than the populations
  did.
- **Where it differs most is viral dynamics.** Uncensored, multistart solved 5 of 8 boxes and
  neither search any. Censored, multistart 5, `cma-es` 2, `gage` 1. On full TMDD, multistart 3,
  each search 1. S3 is easy for both CMA-ES and multistart (8 of 8); the tier-2 calibration
  fixture is a draw (3 or 4 of 8 each).
- **Emax turnover remains unsolved from a wide box.** No arm reached its reference minimum on the
  boxes that ran, as in the pilot. The run was stopped before its last seven Emax boxes
  (`PROTOCOL.md`, deviation 1).
- **Gage's phases do not run.** With neither gage arm passing, the population-management ablation and
  stage 6 are recorded as not run (amendment 3; `reports/comparison_ablation.jsonl`,
  `reports/comparison_stage_6.jsonl`). `gage` and `cma-es` stay opt-in research optimizers.
  `multistart` is the catalog's global start.

The records come from two commits, `5a53cdba` (the amendment) and `e9b6c037` (its renderer), with
no change to the code between them. The analysis is stamped where the deviation was recorded.

<!-- wide:start -->
The confirmation was computed at `96e9c5d25d`. Of 48 planned held-out boxes, 41 ran in every arm; partly run: `emax_turnover/1`; the rest were not run (`PROTOCOL.md`, deviation 1). Decision: neither algorithm clears the preregistered rule; both stay opt-in research options, and the negative result is recorded.

Budgets, set on the development box (multistart's work there is the target):

| Fixture | Multistart's work (calls) | `gage` candidates | `cma-es` candidates |
|---|---:|---:|---:|
| `calibration_tier2` | 507,952 | 372 (first 379) | 677 (first 538) |
| `emax_turnover` | 499,294 | 227 (first 232) | 229 (first 261) |
| `full_tmdd` | 292,143 | 195 (first 160) | 155 (first 157) |
| `s3` | 429,030 | 722 (first 661) | 721 (first 561) |
| `tcl_viral` | 372,579 | 331 (first 343) | 395 (first 364) |
| `tcl_viral_censored` | 162,701 | 215 (first 254) | 252 (first 265) |

Pooled over every box, each arm against `multistart` on the same box (Newcombe's method-10 interval of the paired difference, in percentage points):

| Arm | Successes | Multistart's | Boxes only it / only multistart solved | Difference (points) | 95% interval | Median work / multistart's | Passes |
|---|---:|---:|---:|---:|---|---:|---|
| `gage` | 13 of 41 | 25 of 41 | 2 / 14 | -29.3 | [-44.1, -11.6] | 1.24 | no |
| `cma-es` | 14 of 41 | 25 of 41 | 3 / 14 | -26.8 | [-42.6, -8.2] | 1.1 | no |
| direct `rtr` | 12 of 42 | 25 of 42 | 0 / 13 | -31.0 | [-43.2, -16.3] | 0.1 | — |

Per fixture (Wilson 95% interval of the success rate, in percent):

| Fixture | Arm | Successes | Interval (%) | Median work (calls) | Work / multistart's | Median wall (s) | Runs that failed outright |
|---|---|---:|---|---:|---:|---:|---:|
| `calibration_tier2` | `cma-es` | 3 of 8 | [14, 69] | 373,506 | 0.931 | 0.4 | 0 |
| `calibration_tier2` | direct `rtr` | 3 of 8 | [14, 69] | 49,724 | 0.124 | 0.1 | 0 |
| `calibration_tier2` | `gage` | 4 of 8 | [22, 78] | 377,542 | 0.941 | 0.3 | 0 |
| `calibration_tier2` | `multistart` | 4 of 8 | [22, 78] | 401,332 | 1 | 1.3 | 0 |
| `emax_turnover` | `cma-es` | 0 of 1 | [0, 79] | 587,764 | 4.53 | 136.4 | 0 |
| `emax_turnover` | direct `rtr` | 0 of 2 | [0, 66] | 22,962 | 0.177 | 9.7 | 1 |
| `emax_turnover` | `gage` | 0 of 1 | [0, 79] | 560,511 | 4.32 | 110.9 | 0 |
| `emax_turnover` | `multistart` | 0 of 2 | [0, 66] | 129,692 | 1 | 99.7 | 1 |
| `full_tmdd` | `cma-es` | 1 of 8 | [2, 47] | 208,803 | 1.61 | 56.5 | 0 |
| `full_tmdd` | direct `rtr` | 0 of 8 | [0, 32] | 8,901 | 0.0686 | 1.0 | 4 |
| `full_tmdd` | `gage` | 1 of 8 | [2, 47] | 360,363 | 2.78 | 103.6 | 0 |
| `full_tmdd` | `multistart` | 3 of 8 | [14, 69] | 129,690 | 1 | 105.6 | 0 |
| `s3` | `cma-es` | 8 of 8 | [68, 100] | 443,614 | 1.72 | 0.4 | 0 |
| `s3` | direct `rtr` | 5 of 8 | [31, 86] | 29,814 | 0.116 | 0.1 | 0 |
| `s3` | `gage` | 7 of 8 | [53, 98] | 408,948 | 1.59 | 0.4 | 0 |
| `s3` | `multistart` | 8 of 8 | [68, 100] | 257,648 | 1 | 1.1 | 0 |
| `tcl_viral` | `cma-es` | 0 of 8 | [0, 32] | 297,178 | 1.24 | 162.6 | 0 |
| `tcl_viral` | direct `rtr` | 2 of 8 | [7, 59] | 20,540 | 0.086 | 11.3 | 3 |
| `tcl_viral` | `gage` | 0 of 8 | [0, 32] | 276,023 | 1.16 | 165.3 | 0 |
| `tcl_viral` | `multistart` | 5 of 8 | [31, 86] | 238,834 | 1 | 271.0 | 0 |
| `tcl_viral_censored` | `cma-es` | 2 of 8 | [7, 59] | 196,038 | 0.805 | 109.7 | 0 |
| `tcl_viral_censored` | direct `rtr` | 2 of 8 | [7, 59] | 15,123 | 0.0621 | 9.2 | 2 |
| `tcl_viral_censored` | `gage` | 1 of 8 | [2, 47] | 212,114 | 0.871 | 89.3 | 0 |
| `tcl_viral_censored` | `multistart` | 5 of 8 | [31, 86] | 243,574 | 1 | 181.3 | 0 |

![Wide-box confirmation: success per fixture and arm, and work per box](assets/global-start-wide.svg)
<!-- wide:end -->

## Stage 6's prover

Stage 6 would add a gage proposal that resets a proven pure output scale to its pooled closed form
(`docs/global-start.md`, operator 10). Its operator comparison did not run (amendment 3), but the
protocol records the prover over every fixture, so that the reach of the operator is on the page.
`just global-start-prover` runs it in a few seconds. A parameter is proven only where one
individual parameter `fixed(P)`, with no random effect, reads it, and nothing reads that one but a
single endpoint's output as a quotient or product.

- **Only the unit fixture's `V` is proven.** In the one-compartment (k, V) fixture the concentration
  is `A / V_i`, and the proportional error has a closed-form profile.
- **No mechanistic fixture has a pure scale.** Every structural parameter of S3, the tier-2
  fixture, TMDD, both viral-dynamics fixtures and Emax turnover is refused: its individual
  parameter is more than `fixed(P)` (it carries a random effect or another factor), or the
  dynamics read it. On these fixtures the operator would never fire, whatever an
  ablation found.

<!-- prover:start -->
The prover ran at `f859edfad1`: 1 of 31 structural parameters over 7 fixtures is proven a pure output scale.

| Fixture | Parameter | Verdict | Why |
|---|---|---|---|
| `calibration_tier2` | `CL` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `CL_i`) |
| `calibration_tier2` | `Ka` | refused | read in 1 place outside one endpoint's output, such as `components.0.absorption_rate` |
| `calibration_tier2` | `V` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `V_i`) |
| `emax_turnover` | `CL` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `CL_i`) |
| `emax_turnover` | `EC50` | refused | read in 1 place outside one endpoint's output, such as `components.0.derivatives.2.args.1.arg.args.1.args.1.denominator.args.0.id` |
| `emax_turnover` | `EMAX` | refused | read in 1 place outside one endpoint's output, such as `components.0.derivatives.2.args.1.arg.args.1.args.1.numerator.args.0.id` |
| `emax_turnover` | `KA` | refused | read in 2 places outside one endpoint's output, such as `components.0.derivatives.0.arg.args.0.id` |
| `emax_turnover` | `KOUT` | refused | read in 2 places outside one endpoint's output, such as `components.0.derivatives.2.args.0.args.0.id` |
| `emax_turnover` | `R0` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `R0_i`) |
| `emax_turnover` | `V` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `V_i`) |
| `full_tmdd` | `KDEG` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `R0_i`, `KDEG_i`) |
| `full_tmdd` | `KEL` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `KEL_i`) |
| `full_tmdd` | `KINT` | refused | read in 1 place outside one endpoint's output, such as `components.0.derivatives.2.args.1.arg.args.0.args.1.id` |
| `full_tmdd` | `KOFF` | refused | read in 3 places outside one endpoint's output, such as `components.0.derivatives.0.args.2.args.0.id` |
| `full_tmdd` | `KON` | refused | read in 3 places outside one endpoint's output, such as `components.0.derivatives.0.args.1.arg.args.0.id` |
| `full_tmdd` | `KSYN` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `KSYN_i`, `R0_i`) |
| `one_compartment_k_v` | `K` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `K_i`) |
| `one_compartment_k_v` | `V` | proven | `CONC` of `DV` is a divisor by `V_i`; proportional profile |
| `s3` | `A` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `A_i`) |
| `s3` | `KA` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `Ka_i`, `V_i`) |
| `s3` | `KE` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `CL_i`) |
| `tcl_viral` | `BETA` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `BETA_i`) |
| `tcl_viral` | `CLEAR` | refused | read in 1 place outside one endpoint's output, such as `components.0.derivatives.2.args.1.arg.id` |
| `tcl_viral` | `DELTA` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `DELTA_i`) |
| `tcl_viral` | `PT0` | refused | read in 1 place outside one endpoint's output, such as `components.0.derivatives.2.args.0.args.0.numerator.id` |
| `tcl_viral` | `V0` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `W0_i`) |
| `tcl_viral_censored` | `BETA` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `BETA_i`) |
| `tcl_viral_censored` | `CLEAR` | refused | read in 1 place outside one endpoint's output, such as `components.0.derivatives.2.args.1.arg.id` |
| `tcl_viral_censored` | `DELTA` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `DELTA_i`) |
| `tcl_viral_censored` | `PT0` | refused | read in 1 place outside one endpoint's output, such as `components.0.derivatives.2.args.0.args.0.numerator.id` |
| `tcl_viral_censored` | `V0` | refused | not exactly one individual parameter reads it as `fixed(P)` (read by `W0_i`) |
<!-- prover:end -->

<!-- evidence-tier: full -->
