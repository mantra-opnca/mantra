# Population searches: gage and cma-es (issue #306)

<!-- provenance:start -->
<!-- provenance:end -->

`gage` (a real-coded genetic algorithm with the owner's population-management operators) and
`cma-es` (Hansen's CMA-ES with IPOP restarts and injection) are opt-in optimizers of `mantra fit`. They
search a declared box of a population model's chart coordinates and rank candidates by the fit's own
objective. `docs/global-start.md` is the contract. This page is the evidence that the algorithms do
what the contract says, update by update. The comparison against equal-work multistart is a
separate, preregistered campaign: see [Comparison](#comparison).

<!-- figure:start -->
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
<!-- oracle:end -->

## 2. Analytic surfaces

Himmelblau has four minima of value zero. A rotated, shifted Rastrigin has one global minimum among
many local ones. Each surface is searched by `cma-es` with IPOP restarts and by `gage` with every
population-management operator, over seeded runs. The table counts how many of the known minima a
run's basin inventory holds, and how many runs reach a global minimum.

<!-- analytic:start -->
<!-- analytic:end -->

## 3. S3: an exchange-symmetric population model

S3 of `validation/uncertainty_failure` is exactly symmetric under exchanging its absorption and
elimination rates, with twin minima at 391.4926. Both searches run through the catalog
(`fit_with_optimizer`), and the two best basins are polished by `rtr`. A polish fit that reaches the
selected point from another basin is counted under `same_optimum`. One at an equal objective
elsewhere (the other twin) is an `alternative_optimum`, reported and never merged.

<!-- s3:start -->
<!-- s3:end -->

Without a polish the search is the estimator: the same requests, the result the search's best
candidate, with no local optimizer run on it.

<!-- unpolished:start -->
<!-- unpolished:end -->

## 4. Thread invariance

<!-- threads:start -->
<!-- threads:end -->

## Comparison

The preregistered equal-work comparison against Sobol' multistart, the population-management
ablation, the seed-quality test and the mechanistic fixtures with their identifiability gates are
recorded in [`PROTOCOL.md`](PROTOCOL.md) and their own reports.
