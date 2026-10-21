# Population screening campaign (issue #50)

The Tier-8 known-truth and deliberately ambiguous campaign of `mantra screen-models`
(`docs/model-screening.md`): simulated populations from declared truths, screened from a base
package over a declared candidate space, decided by the geometric research policy
(`population_screening_policy/1`, and `population_screening_policy/2` since the protocol's
amendment of 2026-10-21, each with its own stability arms on the same screening report) and its
two baselines. The protocol and every limit were committed before the first result
(`PROTOCOL.md`, `protocol.json`); the limits never changed, and version 2 was added by a dated
amendment before its own first full run; the maturity of every screening report stays
`research_fixture`.

`just population-screening` runs the smoke tier (five scenarios, 12 subjects x 4 samples, two
replicates) on every commit and writes `README.smoke.md`; `just population-screening-full` runs
the full tier on demand (six scenarios, five information levels, twenty replicates) and rewrites
this page. The study is `crates/mantra-screening/examples/population_screening_study.rs`; the
tables are rendered from `reports/study.json` by `validation/scripts/render_population_screening.py`
and the page is held to the report by `verify_population_screening.py`.

Every proportion below is over the planned replicates (a replicate whose screening failed is in
the denominator), with its count and the half-width of its Wilson 95% interval.

`reports/study_b2161dbd.json` is the second full run, kept under its revision as the record of
the v1 stability treatment before two of its arm rules were corrected (an arm the leading unit
is absent from is reported, not counted; a multistart arm replaces a fit only by a start that
converged). `reports/study_947c9691.json` is the third, the run after that correction and the
last with version 1 alone, kept because the findings below compare with it. `reports/study.json`
is the fourth, the first with `population_screening_policy/2` beside version 1; the policy's
thresholds and the protocol's limits never changed.

## Findings of the full campaign

The campaign is a negative result for both versions of the geometric policy as preregistered,
and it is kept: version 2 meets 27 of its 30 limits, version 1 20, each baseline 24, 95 of the
120. Version 2 is never falsely certain, on any scenario at any information level, and its false
certainty is no higher than `objective_only/1`'s everywhere; it misses the one-compartment
scenario's recovery floor and indeterminacy ceiling and, by one replicate, the two-compartment
recovery floor. The maturity of every screening report stays `research_fixture`.

Both versions are decided on the same screenings: the request names version 2 as its main
policy and the study re-decides version 1, with its own stability arms, on each report. The
amended request has a new hash, and the assignment of subjects to held-out folds is keyed by it
(`KeyedRng(seed, request_hash, ..., "screening.fold_assignment")`), so this run's folds differ
from the third run's while every main fit is the same: the truth candidate's CL and V estimates
and its convergence are byte-identical in all 600 replicates, and version 1's decision moved in
14 of them, each a `stability_transition` taken or released by a subject-fold arm. On these
folds version 1 prefers the two-compartment truth in 10, 10 and 11 of 20 at 12 x 6, 24 x 6 and
48 x 6 (7, 8 and 12 on the third run's) and the ambiguous class in 8, 17, 14, 20 and 20 (6, 17,
11, 19 and 20): the Monte Carlo size of a fold-dependent arm at twenty replicates. The
two-compartment recovery floor at 48 x 6, met exactly on the third run's folds, is missed by one
replicate on these (0.55 against 0.60) under both versions, which decide that scenario
identically in every replicate (the truth is the superset there, and no rule of version 2
bites).

- **The ambiguous scenario is decided as declared.** Version 2 never prefers in
  `tiny_peripheral_sparse` and is class-or-indeterminate in every replicate of every cell (floor
  0.80 met), with zero false certainty (ceiling 0.10 met): the class `flat_disposition` cannot be
  preferred as a whole because its two-compartment member is never admissible, which the
  generator declared, and the decision carries that member's reasons
  (`rank_deficient_information`, `uncertainty_unqualified`, at times `fit_not_converged`).
  Version 1 prefers the class on its one passing member in 8, 17, 14, 20 and 20 of 20, every one
  scored as false certainty.
- **A collapsed random effect supports the simpler model.** In `iiv_truth_no_ka` version 2
  recovers the truth without IIV on Ka in 1, 14, 1, 9 and 17 of 20 (85% at 48 x 6 against a
  floor of 0.50; false indeterminacy 15% against 0.70): the `iiv_all` superset's Ka variance
  collapses, its uncertainty report is unqualified by boundary diagnostics alone (sometimes with
  the metric), and version 2 reads that as the structure the data do not inform. What keeps it
  indeterminate is mostly stability transitions (6, 5, 8, 7 and 2 of 20): a subject-fold arm in
  which the superset's training refit does not converge within the 40-iteration budget, which
  blocks by decision. At three samples the truth itself is admissible in half the replicates and
  the superset is often unconverged on the full data too. Version 1 prefers nothing here.
- **The combined error is an unsupported or uninformed extension.** In
  `residual_truth_proportional` version 2 prefers the proportional truth in 4, 9, 6, 9 and 11 of
  20 (55% at 48 x 6 against 0.50; false indeterminacy 15% against 0.60): the combined candidate
  either passes within the margin of the proportional one (an unsupported extension, not a
  competitor) or is unqualified by the collapsed additive term (an uninformed extension). Where
  it does not prefer, the additive candidate, which is not nested in the proportional one, sits
  within the margin as a plausible alternative in 6 to 11 of 20. Version 1 prefers nothing here
  either: the combined candidate within the margin blocked it.
- **The one-compartment scenario is capped by the fit budget.** Version 2 prefers the
  one-compartment truth in 1, 4, 4, 6 and 5 of 20 (25% at 48 x 6 against a floor of 0.60; false
  indeterminacy 75% against 0.50). Where the two-compartment superset converged and failed only
  the rank, metric or uncertainty gates it supports the truth; at 48 x 6 its fit did not converge
  within the budget in 10 replicates, which blocks under the owner's decision that a fit the
  budget cut short says nothing about whether its structure is informed, and a stability arm
  moved the preference in 5. Version 1 prefers nothing in any replicate.
- **The negative challenge holds.** No policy prefers the three-compartment candidate in any
  replicate. Version 2 prefers the one-compartment truth once, at 48 x 6, and is otherwise
  indeterminate, the supersets being unconverged within the budget in 15 of 20 replicates per
  six-sample cell; its three limits there are met.
- The two baselines decide as in the third run: `objective_only/1` recovers the separated
  two-compartment truth and never the simpler of two nested candidates, and is falsely certain on
  the ambiguous scenario in 25 to 75% of replicates; `condition_eigenvalue_only/1` recovers the
  one-compartment truth in every replicate and is falsely certain in 95 to 100% of the ambiguous
  scenario's.

What this says: version 2 does what the third run's write-up asked of a new version. A superset
the data leave uninformed, or cannot reject by the margin, now supports the simpler model instead
of blocking it, and a declared equivalence is never collapsed to one member; with no limit or
threshold changed, false certainty is zero everywhere. What remains is not the policy's
geometry: a nested superset whose fit the 40-iteration budget cuts short blocks by decision, and
a subject-fold arm whose training refit of the leading or the extending candidate does not
converge moves a preference. Both are statements about the fit budget and the fold arm at these
sample sizes, recorded per cell, and the limits of `protocol.json` stay as committed and are not
all met.

The counts table below reports the stability arms and the arms that moved the decision under
the request's main policy, version 2; the truth candidate's gates are the same ten under either
version.

## Outcomes and recovery

Recovery: the preferred unit contains the truth tuple (or the declared class). False certainty:
preferred and the truth is not in it; in the ambiguous scenario, any single-candidate preference.
The leader margin is the leader's objective advantage over the runner-up, the leader separation
the smallest quadratic separation of predicted laws between the leader and another retained unit.

<!-- rates:start -->
| Scenario | Subjects x samples | Policy | Preferred | Plausible alternatives | Indeterminate | Recovery | False certainty | Mean leader margin | Mean leader separation |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 3 | geometric v2 (main) | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 3 | objective only | 10% (2/20, ±14) | 60% (12/20, ±20) | 30% (6/20, ±19) | 0% (0/20, ±8) | 10% (2/20, ±14) | 0.824 | — |
| iv_truth_1cmt | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 6 | geometric v2 (main) | 20% (4/20, ±17) | 0% (0/20, ±8) | 80% (16/20, ±17) | 20% (4/20, ±17) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 6 | objective only | 5% (1/20, ±11) | 45% (9/20, ±20) | 50% (10/20, ±20) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0.397 | — |
| iv_truth_1cmt | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 3 | geometric v2 (main) | 20% (4/20, ±17) | 0% (0/20, ±8) | 80% (16/20, ±17) | 20% (4/20, ±17) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 3 | objective only | 5% (1/20, ±11) | 45% (9/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0.885 | — |
| iv_truth_1cmt | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 6 | geometric v2 (main) | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 6 | objective only | 15% (3/20, ±15) | 65% (13/20, ±19) | 20% (4/20, ±17) | 15% (3/20, ±15) | 0% (0/20, ±8) | 0.262 | — |
| iv_truth_1cmt | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 48 x 6 | geometric v2 (main) | 25% (5/20, ±18) | 0% (0/20, ±8) | 75% (15/20, ±18) | 25% (5/20, ±18) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 48 x 6 | objective only | 5% (1/20, ±11) | 45% (9/20, ±20) | 50% (10/20, ±20) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0.101 | — |
| iv_truth_1cmt | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 3 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 3 | objective only | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | 10.5 | — |
| iv_truth_2cmt | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 6 | geometric v1 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 34.2 | 29.7 |
| iv_truth_2cmt | 12 x 6 | geometric v2 (main) | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 34.2 | 29.7 |
| iv_truth_2cmt | 12 x 6 | objective only | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 29.3 | — |
| iv_truth_2cmt | 12 x 6 | rank only | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | — | — |
| iv_truth_2cmt | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 24 x 3 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 24 x 3 | objective only | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 85% (17/20, ±15) | 0% (0/20, ±8) | 18.9 | — |
| iv_truth_2cmt | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| iv_truth_2cmt | 24 x 6 | geometric v1 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 60.4 | 58.5 |
| iv_truth_2cmt | 24 x 6 | geometric v2 (main) | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 60.4 | 58.5 |
| iv_truth_2cmt | 24 x 6 | objective only | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 85% (17/20, ±15) | 0% (0/20, ±8) | 59.3 | — |
| iv_truth_2cmt | 24 x 6 | rank only | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 0% (0/20, ±8) | 20% (4/20, ±17) | — | — |
| iv_truth_2cmt | 48 x 6 | geometric v1 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | 116 | 115 |
| iv_truth_2cmt | 48 x 6 | geometric v2 (main) | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | 116 | 115 |
| iv_truth_2cmt | 48 x 6 | objective only | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 117 | — |
| iv_truth_2cmt | 48 x 6 | rank only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | — | — |
| residual_truth_proportional | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 10.5 | 6.53 |
| residual_truth_proportional | 12 x 3 | geometric v2 (main) | 20% (4/20, ±17) | 55% (11/20, ±20) | 25% (5/20, ±18) | 20% (4/20, ±17) | 0% (0/20, ±8) | 16.7 | 9.26 |
| residual_truth_proportional | 12 x 3 | objective only | 10% (2/20, ±14) | 80% (16/20, ±17) | 10% (2/20, ±14) | 5% (1/20, ±11) | 5% (1/20, ±11) | 1.81 | — |
| residual_truth_proportional | 12 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 43.7 | 5.22 |
| residual_truth_proportional | 12 x 6 | geometric v2 (main) | 45% (9/20, ±20) | 30% (6/20, ±19) | 25% (5/20, ±18) | 45% (9/20, ±20) | 0% (0/20, ±8) | 66.4 | 7.49 |
| residual_truth_proportional | 12 x 6 | objective only | 0% (0/20, ±8) | 80% (16/20, ±17) | 20% (4/20, ±17) | 0% (0/20, ±8) | 0% (0/20, ±8) | 13.4 | — |
| residual_truth_proportional | 12 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 24.3 | 5.66 |
| residual_truth_proportional | 24 x 3 | geometric v2 (main) | 30% (6/20, ±19) | 30% (6/20, ±19) | 40% (8/20, ±20) | 30% (6/20, ±19) | 0% (0/20, ±8) | 33.4 | 9.08 |
| residual_truth_proportional | 24 x 3 | objective only | 10% (2/20, ±14) | 55% (11/20, ±20) | 35% (7/20, ±19) | 5% (1/20, ±11) | 5% (1/20, ±11) | 13.6 | — |
| residual_truth_proportional | 24 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 88.4 | 6.96 |
| residual_truth_proportional | 24 x 6 | geometric v2 (main) | 45% (9/20, ±20) | 45% (9/20, ±20) | 10% (2/20, ±14) | 45% (9/20, ±20) | 0% (0/20, ±8) | 132 | 9.28 |
| residual_truth_proportional | 24 x 6 | objective only | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0% (0/20, ±8) | 15.3 | — |
| residual_truth_proportional | 24 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 0% (0/20, ±8) | 209 | 9.23 |
| residual_truth_proportional | 48 x 6 | geometric v2 (main) | 55% (11/20, ±20) | 30% (6/20, ±19) | 15% (3/20, ±15) | 55% (11/20, ±20) | 0% (0/20, ±8) | 265 | 10.9 |
| residual_truth_proportional | 48 x 6 | objective only | 0% (0/20, ±8) | 85% (17/20, ±15) | 15% (3/20, ±15) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40 | — |
| residual_truth_proportional | 48 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.358 | 0.798 |
| iiv_truth_no_ka | 12 x 3 | geometric v2 (main) | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 3 | objective only | 15% (3/20, ±15) | 50% (10/20, ±20) | 35% (7/20, ±19) | 15% (3/20, ±15) | 0% (0/20, ±8) | 1.92 | — |
| iiv_truth_no_ka | 12 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 1.51 | 0.212 |
| iiv_truth_no_ka | 12 x 6 | geometric v2 (main) | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 6 | objective only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 1.22 | — |
| iiv_truth_no_ka | 12 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 3 | geometric v2 (main) | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 3 | objective only | 10% (2/20, ±14) | 55% (11/20, ±20) | 35% (7/20, ±19) | 10% (2/20, ±14) | 0% (0/20, ±8) | 1.36 | — |
| iiv_truth_no_ka | 24 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 2.06 | 0.228 |
| iiv_truth_no_ka | 24 x 6 | geometric v2 (main) | 45% (9/20, ±20) | 5% (1/20, ±11) | 50% (10/20, ±20) | 45% (9/20, ±20) | 0% (0/20, ±8) | 3.93 | 0.165 |
| iiv_truth_no_ka | 24 x 6 | objective only | 15% (3/20, ±15) | 70% (14/20, ±19) | 15% (3/20, ±15) | 10% (2/20, ±14) | 5% (1/20, ±11) | 1.03 | — |
| iiv_truth_no_ka | 24 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 1.35 | 0.148 |
| iiv_truth_no_ka | 48 x 6 | geometric v2 (main) | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 85% (17/20, ±15) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 48 x 6 | objective only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 1.27 | — |
| iiv_truth_no_ka | 48 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 3 | geometric v1 | 40% (8/20, ±20) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | — | — |
| tiny_peripheral_sparse | 12 x 3 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 75% (15/20, ±18) | 25% (5/20, ±18) | — | — |
| tiny_peripheral_sparse | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 6 | geometric v1 | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 0% (0/20, ±8) | 85% (17/20, ±15) | — | — |
| tiny_peripheral_sparse | 12 x 6 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 40% (8/20, ±20) | — | — |
| tiny_peripheral_sparse | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | — | — |
| tiny_peripheral_sparse | 24 x 3 | geometric v1 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | — | — |
| tiny_peripheral_sparse | 24 x 3 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 30% (6/20, ±19) | — | — |
| tiny_peripheral_sparse | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 6 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | — | — |
| tiny_peripheral_sparse | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 40% (8/20, ±20) | — | — |
| tiny_peripheral_sparse | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | objective only | 0% (0/20, ±8) | 15% (3/20, ±15) | 85% (17/20, ±15) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.392 | — |
| negative_3cmt_on_1cmt | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | objective only | 0% (0/20, ±8) | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.611 | — |
| negative_3cmt_on_1cmt | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | objective only | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.57 | — |
| negative_3cmt_on_1cmt | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | objective only | 0% (0/20, ±8) | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.681 | — |
| negative_3cmt_on_1cmt | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v2 (main) | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | objective only | 10% (2/20, ±14) | 15% (3/20, ±15) | 75% (15/20, ±18) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0.491 | — |
| negative_3cmt_on_1cmt | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
<!-- rates:end -->

![rates](assets/population-screening.png)

## Preregistered limits

<!-- limits:start -->
Full tier: at least one preregistered limit is not met: the negative result stays checked in.

| Scenario | Policy | Limit | Threshold | Value | Half-width | Outcome |
|---|---|---|---:|---:|---:|---|
| iv_truth_1cmt | geometric v1 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_1cmt | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v1 | false indeterminacy ceiling at highest information | 0.5 | 1 | 0.081 | **not met** |
| iv_truth_1cmt | geometric v1 | recovery floor at highest information | 0.6 | 0 | 0.081 | **not met** |
| iv_truth_1cmt | geometric v1 | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v1 | paired information indeterminacy does not rise | 1.08 | 1 | 0.081 | met |
| iv_truth_1cmt | geometric v2 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_1cmt | geometric v2 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v2 (main) | false indeterminacy ceiling at highest information | 0.5 | 0.75 | 0.18 | **not met** |
| iv_truth_1cmt | geometric v2 (main) | recovery floor at highest information | 0.6 | 0.25 | 0.18 | **not met** |
| iv_truth_1cmt | geometric v2 (main) | paired information recovery does not fall | -0.128 | 0.25 | 0.18 | met |
| iv_truth_1cmt | geometric v2 (main) | paired information indeterminacy does not rise | 1.13 | 0.75 | 0.18 | met |
| iv_truth_1cmt | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_1cmt | objective only | false certainty ceiling | 0.1 | 0.1 | 0.14 | met |
| iv_truth_1cmt | objective only | false indeterminacy ceiling at highest information | 0.5 | 0.5 | 0.2 | met |
| iv_truth_1cmt | objective only | recovery floor at highest information | 0.6 | 0.05 | 0.11 | **not met** |
| iv_truth_1cmt | objective only | paired information recovery does not fall | -0.114 | 0.05 | 0.11 | met |
| iv_truth_1cmt | objective only | paired information indeterminacy does not rise | 0.501 | 0.5 | 0.2 | met |
| iv_truth_1cmt | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_1cmt | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_1cmt | rank only | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| iv_truth_1cmt | rank only | recovery floor at highest information | 0.6 | 1 | 0.081 | met |
| iv_truth_1cmt | rank only | paired information recovery does not fall | 0.919 | 1 | 0.081 | met |
| iv_truth_1cmt | rank only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| iv_truth_2cmt | geometric v1 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_2cmt | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_2cmt | geometric v1 | false indeterminacy ceiling at highest information | 0.5 | 0.45 | 0.2 | met |
| iv_truth_2cmt | geometric v1 | recovery floor at highest information | 0.6 | 0.55 | 0.2 | **not met** |
| iv_truth_2cmt | geometric v1 | paired information recovery does not fall | -0.2 | 0.55 | 0.2 | met |
| iv_truth_2cmt | geometric v1 | paired information indeterminacy does not rise | 1.2 | 0.45 | 0.2 | met |
| iv_truth_2cmt | geometric v2 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_2cmt | geometric v2 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_2cmt | geometric v2 (main) | false indeterminacy ceiling at highest information | 0.5 | 0.45 | 0.2 | met |
| iv_truth_2cmt | geometric v2 (main) | recovery floor at highest information | 0.6 | 0.55 | 0.2 | **not met** |
| iv_truth_2cmt | geometric v2 (main) | paired information recovery does not fall | -0.2 | 0.55 | 0.2 | met |
| iv_truth_2cmt | geometric v2 (main) | paired information indeterminacy does not rise | 1.2 | 0.45 | 0.2 | met |
| iv_truth_2cmt | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_2cmt | objective only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_2cmt | objective only | false indeterminacy ceiling at highest information | 0.5 | 0.05 | 0.11 | met |
| iv_truth_2cmt | objective only | recovery floor at highest information | 0.6 | 0.95 | 0.11 | met |
| iv_truth_2cmt | objective only | paired information recovery does not fall | 0.586 | 0.95 | 0.11 | met |
| iv_truth_2cmt | objective only | paired information indeterminacy does not rise | 0.414 | 0.05 | 0.11 | met |
| iv_truth_2cmt | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_2cmt | rank only | false certainty ceiling | 0.1 | 1 | 0.081 | **not met** |
| iv_truth_2cmt | rank only | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| iv_truth_2cmt | rank only | recovery floor at highest information | 0.6 | 0 | 0.081 | **not met** |
| iv_truth_2cmt | rank only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iv_truth_2cmt | rank only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| residual_truth_proportional | geometric v1 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| residual_truth_proportional | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| residual_truth_proportional | geometric v1 | false indeterminacy ceiling at highest information | 0.6 | 0.8 | 0.17 | **not met** |
| residual_truth_proportional | geometric v1 | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| residual_truth_proportional | geometric v1 | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| residual_truth_proportional | geometric v1 | paired information indeterminacy does not rise | 0.768 | 0.8 | 0.17 | **not met** |
| residual_truth_proportional | geometric v2 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| residual_truth_proportional | geometric v2 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| residual_truth_proportional | geometric v2 (main) | false indeterminacy ceiling at highest information | 0.6 | 0.15 | 0.15 | met |
| residual_truth_proportional | geometric v2 (main) | recovery floor at highest information | 0.5 | 0.55 | 0.2 | met |
| residual_truth_proportional | geometric v2 (main) | paired information recovery does not fall | 0.000142 | 0.55 | 0.2 | met |
| residual_truth_proportional | geometric v2 (main) | paired information indeterminacy does not rise | 0.404 | 0.15 | 0.15 | met |
| residual_truth_proportional | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| residual_truth_proportional | objective only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| residual_truth_proportional | objective only | false indeterminacy ceiling at highest information | 0.6 | 0.15 | 0.15 | met |
| residual_truth_proportional | objective only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| residual_truth_proportional | objective only | paired information recovery does not fall | -0.0306 | 0 | 0.081 | met |
| residual_truth_proportional | objective only | paired information indeterminacy does not rise | 0.254 | 0.15 | 0.15 | met |
| residual_truth_proportional | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| residual_truth_proportional | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| residual_truth_proportional | rank only | false indeterminacy ceiling at highest information | 0.6 | 0 | 0.081 | met |
| residual_truth_proportional | rank only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| residual_truth_proportional | rank only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| residual_truth_proportional | rank only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| iiv_truth_no_ka | geometric v1 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_truth_no_ka | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iiv_truth_no_ka | geometric v1 | false indeterminacy ceiling at highest information | 0.7 | 1 | 0.081 | **not met** |
| iiv_truth_no_ka | geometric v1 | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| iiv_truth_no_ka | geometric v1 | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iiv_truth_no_ka | geometric v1 | paired information indeterminacy does not rise | 1.08 | 1 | 0.081 | met |
| iiv_truth_no_ka | geometric v2 (main) | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_truth_no_ka | geometric v2 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iiv_truth_no_ka | geometric v2 (main) | false indeterminacy ceiling at highest information | 0.7 | 0.15 | 0.15 | met |
| iiv_truth_no_ka | geometric v2 (main) | recovery floor at highest information | 0.5 | 0.85 | 0.15 | met |
| iiv_truth_no_ka | geometric v2 (main) | paired information recovery does not fall | -0.104 | 0.85 | 0.15 | met |
| iiv_truth_no_ka | geometric v2 (main) | paired information indeterminacy does not rise | 1.1 | 0.15 | 0.15 | met |
| iiv_truth_no_ka | objective only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_truth_no_ka | objective only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| iiv_truth_no_ka | objective only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iiv_truth_no_ka | objective only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| iiv_truth_no_ka | objective only | paired information recovery does not fall | 0.0694 | 0 | 0.081 | **not met** |
| iiv_truth_no_ka | objective only | paired information indeterminacy does not rise | 0.431 | 0 | 0.081 | met |
| iiv_truth_no_ka | rank only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_truth_no_ka | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iiv_truth_no_ka | rank only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iiv_truth_no_ka | rank only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| iiv_truth_no_ka | rank only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iiv_truth_no_ka | rank only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| tiny_peripheral_sparse | geometric v1 | class or indeterminate floor | 0.8 | 0 | 0.081 | **not met** |
| tiny_peripheral_sparse | geometric v1 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| tiny_peripheral_sparse | geometric v1 | false certainty ceiling | 0.1 | 1 | 0.081 | **not met** |
| tiny_peripheral_sparse | geometric v2 (main) | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| tiny_peripheral_sparse | geometric v2 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| tiny_peripheral_sparse | geometric v2 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| tiny_peripheral_sparse | objective only | class or indeterminate floor | 0.8 | 0.6 | 0.2 | **not met** |
| tiny_peripheral_sparse | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| tiny_peripheral_sparse | objective only | false certainty ceiling | 0.1 | 0.55 | 0.2 | **not met** |
| tiny_peripheral_sparse | rank only | class or indeterminate floor | 0.8 | 0 | 0.081 | **not met** |
| tiny_peripheral_sparse | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| tiny_peripheral_sparse | rank only | false certainty ceiling | 0.1 | 1 | 0.081 | **not met** |
| negative_3cmt_on_1cmt | geometric v1 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| negative_3cmt_on_1cmt | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | geometric v1 | three compartment preferred ceiling | 0.05 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | geometric v2 (main) | failure fraction ceiling | 0.3 | 0 | 0 | met |
| negative_3cmt_on_1cmt | geometric v2 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | geometric v2 (main) | three compartment preferred ceiling | 0.05 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | objective only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| negative_3cmt_on_1cmt | objective only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | objective only | three compartment preferred ceiling | 0.05 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | rank only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| negative_3cmt_on_1cmt | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | rank only | three compartment preferred ceiling | 0.05 | 0 | 0.081 | met |
<!-- limits:end -->

## Denominators and failures

<!-- counts:start -->
| Scenario | Subjects x samples | Planned | Generated | Evaluable | Failed | Truth fitted | Truth converged | Truth uncertainty qualified | Mean arms moving | Failures by class |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| iv_truth_1cmt | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 90% (18/20, ±14) | 40% (8/20, ±20) | 0.55 | predictive_simulation 2 |
| iv_truth_1cmt | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.95 | predictive_simulation 2 |
| iv_truth_1cmt | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 75% (15/20, ±18) | 0.7 | — |
| iv_truth_1cmt | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 1.1 | predictive_simulation 6 |
| iv_truth_1cmt | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.95 | predictive_simulation 2 |
| iv_truth_2cmt | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 85% (17/20, ±15) | 0% (0/20, ±8) | 0.8 | — |
| iv_truth_2cmt | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 60% (12/20, ±20) | 0.1 | — |
| iv_truth_2cmt | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 90% (18/20, ±14) | 0% (0/20, ±8) | 0.9 | — |
| iv_truth_2cmt | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 60% (12/20, ±20) | 0.2 | — |
| iv_truth_2cmt | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 65% (13/20, ±19) | 0.25 | — |
| residual_truth_proportional | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 95% (19/20, ±11) | 1.4 | — |
| residual_truth_proportional | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.6 | — |
| residual_truth_proportional | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 90% (18/20, ±14) | 1.1 | — |
| residual_truth_proportional | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.6 | — |
| residual_truth_proportional | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 95% (19/20, ±11) | 0.4 | — |
| iiv_truth_no_ka | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 50% (10/20, ±20) | 0.65 | predictive_simulation 2 |
| iiv_truth_no_ka | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.4 | — |
| iiv_truth_no_ka | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 75% (15/20, ±18) | 1.1 | — |
| iiv_truth_no_ka | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.75 | — |
| iiv_truth_no_ka | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.25 | — |
| tiny_peripheral_sparse | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 85% (17/20, ±15) | 0% (0/20, ±8) | 0.4 | predictive_simulation 4 |
| tiny_peripheral_sparse | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 60% (12/20, ±20) | 20% (4/20, ±17) | 1 | predictive_simulation 6 |
| tiny_peripheral_sparse | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 75% (15/20, ±18) | 0% (0/20, ±8) | 0.7 | predictive_simulation 6 |
| tiny_peripheral_sparse | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 45% (9/20, ±20) | 20% (4/20, ±17) | 1 | predictive_simulation 2 |
| tiny_peripheral_sparse | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 60% (12/20, ±20) | 5% (1/20, ±11) | 1 | predictive_simulation 2 |
| negative_3cmt_on_1cmt | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 50% (10/20, ±20) | 0.4 | predictive_simulation 12 |
| negative_3cmt_on_1cmt | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.95 | predictive_simulation 24, uncertainty_estimation 1 |
| negative_3cmt_on_1cmt | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 85% (17/20, ±15) | 0.75 | predictive_simulation 19 |
| negative_3cmt_on_1cmt | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 1.1 | predictive_simulation 18, uncertainty_estimation 5 |
| negative_3cmt_on_1cmt | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 1.4 | predictive_simulation 25, uncertainty_estimation 1 |
<!-- counts:end -->

The arms that moved each geometric version's decision, by the arm's declared kind, and the
subject-fold arms in which some fitted candidate's training refit did not converge within the
budget:

<!-- arms:start -->
| Scenario | Subjects x samples | Policy | Fold arms | Fold arms with an unconverged refit | Moved: multistart | Moved: subject fold | Moved: residual stratum | Moved: leave one proposal out | Moved: time window thinning | Moved: subject fold with an unconverged refit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 3 | geometric v1 | — | — | — | — | — | — | — | — |
| iv_truth_1cmt | 12 x 3 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| iv_truth_1cmt | 12 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| iv_truth_1cmt | 12 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| iv_truth_1cmt | 24 x 3 | geometric v1 | — | — | — | — | — | — | — | — |
| iv_truth_1cmt | 24 x 3 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| iv_truth_1cmt | 24 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| iv_truth_1cmt | 24 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| iv_truth_1cmt | 48 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| iv_truth_1cmt | 48 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| iv_truth_2cmt | 12 x 3 | geometric v1 | — | — | — | — | — | — | — | — |
| iv_truth_2cmt | 12 x 3 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| iv_truth_2cmt | 12 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| iv_truth_2cmt | 12 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| iv_truth_2cmt | 24 x 3 | geometric v1 | — | — | — | — | — | — | — | — |
| iv_truth_2cmt | 24 x 3 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| iv_truth_2cmt | 24 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| iv_truth_2cmt | 24 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| iv_truth_2cmt | 48 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| iv_truth_2cmt | 48 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| residual_truth_proportional | 12 x 3 | geometric v1 | — | — | — | — | — | — | — | — |
| residual_truth_proportional | 12 x 3 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| residual_truth_proportional | 12 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| residual_truth_proportional | 12 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| residual_truth_proportional | 24 x 3 | geometric v1 | — | — | — | — | — | — | — | — |
| residual_truth_proportional | 24 x 3 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| residual_truth_proportional | 24 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| residual_truth_proportional | 24 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| residual_truth_proportional | 48 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| residual_truth_proportional | 48 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| iiv_truth_no_ka | 12 x 3 | geometric v1 | — | — | — | — | — | — | — | — |
| iiv_truth_no_ka | 12 x 3 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| iiv_truth_no_ka | 12 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| iiv_truth_no_ka | 12 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| iiv_truth_no_ka | 24 x 3 | geometric v1 | — | — | — | — | — | — | — | — |
| iiv_truth_no_ka | 24 x 3 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| iiv_truth_no_ka | 24 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| iiv_truth_no_ka | 24 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| iiv_truth_no_ka | 48 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| iiv_truth_no_ka | 48 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| tiny_peripheral_sparse | 12 x 3 | geometric v1 | — | — | — | — | — | — | — | — |
| tiny_peripheral_sparse | 12 x 3 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| tiny_peripheral_sparse | 12 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| tiny_peripheral_sparse | 12 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| tiny_peripheral_sparse | 24 x 3 | geometric v1 | — | — | — | — | — | — | — | — |
| tiny_peripheral_sparse | 24 x 3 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| tiny_peripheral_sparse | 24 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| tiny_peripheral_sparse | 24 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| tiny_peripheral_sparse | 48 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| tiny_peripheral_sparse | 48 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v1 | — | — | — | — | — | — | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v1 | — | — | — | — | — | — | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v1 | — | — | — | — | — | — | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v2 (main) | — | — | — | — | — | — | — | — |
<!-- arms:end -->

## The fit budget

<!-- ladder:start -->
The fit-budget ladder is on-demand evidence (`just population-screening-budget-ladder`); no report is checked in.
<!-- ladder:end -->

## Was the truth candidate itself admissible?

The policy can only prefer a candidate that passes every gate. This table says, per cell, how
often the truth candidate did: whether its expected information at its fitted point had full
numerical rank (`locally_identified_at_tested_points`), whether its uncertainty report was
qualified (the observed Laplace Hessian factored with no ridge), which gates it failed and how
its metric came out.

<!-- truth_gates:start -->
| Scenario | Subjects x samples | Truth passes every gate | Truth locally identified | Truth uncertainty qualified | Gates the truth failed (replicates) | Truth metric outcomes |
|---|---|---:|---:|---:|---|---|
| iv_truth_1cmt | 12 x 3 | 40% (8/20, ±20) | 100% (20/20, ±8) | 40% (8/20, ±20) | converged 2, metric_qualifies 10, no_flagged_laplace_block 1, uncertainty_qualified 12 | PositiveDefinite 10, RegularizedIndefinite 2, RegularizedRankDeficient 8 |
| iv_truth_1cmt | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iv_truth_1cmt | 24 x 3 | 75% (15/20, ±18) | 100% (20/20, ±8) | 75% (15/20, ±18) | converged 3, metric_qualifies 3, uncertainty_qualified 5 | PositiveDefinite 17, RegularizedRankDeficient 3 |
| iv_truth_1cmt | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iv_truth_1cmt | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iv_truth_2cmt | 12 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 6, expected_information_full_rank 20, metric_qualifies 13, uncertainty_qualified 20 | PositiveDefinite 7, RegularizedIndefinite 1, RegularizedRankDeficient 12 |
| iv_truth_2cmt | 12 x 6 | 50% (10/20, ±20) | 75% (15/20, ±18) | 60% (12/20, ±20) | converged 2, expected_information_full_rank 5, metric_qualifies 8, uncertainty_qualified 8 | PositiveDefinite 12, RegularizedRankDeficient 8 |
| iv_truth_2cmt | 24 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 3, expected_information_full_rank 20, metric_qualifies 14, uncertainty_qualified 20 | PositiveDefinite 6, RegularizedIndefinite 1, RegularizedRankDeficient 13 |
| iv_truth_2cmt | 24 x 6 | 50% (10/20, ±20) | 80% (16/20, ±17) | 60% (12/20, ±20) | converged 3, expected_information_full_rank 4, metric_qualifies 7, uncertainty_qualified 8 | PositiveDefinite 13, RegularizedRankDeficient 7 |
| iv_truth_2cmt | 48 x 6 | 65% (13/20, ±19) | 95% (19/20, ±11) | 65% (13/20, ±19) | converged 1, expected_information_full_rank 1, metric_qualifies 7, uncertainty_qualified 7 | PositiveDefinite 13, RegularizedRankDeficient 7 |
| residual_truth_proportional | 12 x 3 | 95% (19/20, ±11) | 100% (20/20, ±8) | 95% (19/20, ±11) | uncertainty_qualified 1 | PositiveDefinite 20 |
| residual_truth_proportional | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| residual_truth_proportional | 24 x 3 | 90% (18/20, ±14) | 100% (20/20, ±8) | 90% (18/20, ±14) | converged 2, uncertainty_qualified 2 | PositiveDefinite 20 |
| residual_truth_proportional | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| residual_truth_proportional | 48 x 6 | 95% (19/20, ±11) | 100% (20/20, ±8) | 95% (19/20, ±11) | converged 1, uncertainty_qualified 1 | PositiveDefinite 20 |
| iiv_truth_no_ka | 12 x 3 | 50% (10/20, ±20) | 100% (20/20, ±8) | 50% (10/20, ±20) | converged 1, metric_qualifies 10, uncertainty_qualified 10 | PositiveDefinite 10, RegularizedRankDeficient 10 |
| iiv_truth_no_ka | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iiv_truth_no_ka | 24 x 3 | 75% (15/20, ±18) | 100% (20/20, ±8) | 75% (15/20, ±18) | metric_qualifies 5, uncertainty_qualified 5 | PositiveDefinite 15, RegularizedRankDeficient 5 |
| iiv_truth_no_ka | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iiv_truth_no_ka | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| tiny_peripheral_sparse | 12 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 4, expected_information_full_rank 20, metric_qualifies 15, uncertainty_qualified 20 | PositiveDefinite 5, RegularizedIndefinite 1, RegularizedRankDeficient 14 |
| tiny_peripheral_sparse | 12 x 6 | 5% (1/20, ±11) | 5% (1/20, ±11) | 20% (4/20, ±17) | converged 8, expected_information_full_rank 19, metric_qualifies 13, uncertainty_qualified 16 | PositiveDefinite 7, RegularizedIndefinite 5, RegularizedRankDeficient 8 |
| tiny_peripheral_sparse | 24 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 6, expected_information_full_rank 20, metric_qualifies 11, uncertainty_qualified 20 | PositiveDefinite 9, RegularizedIndefinite 1, RegularizedRankDeficient 10 |
| tiny_peripheral_sparse | 24 x 6 | 0% (0/20, ±8) | 0% (0/20, ±8) | 20% (4/20, ±17) | converged 11, expected_information_full_rank 20, metric_qualifies 11, uncertainty_qualified 16 | PositiveDefinite 9, RegularizedIndefinite 5, RegularizedRankDeficient 6 |
| tiny_peripheral_sparse | 48 x 6 | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | converged 8, expected_information_full_rank 20, metric_qualifies 15, uncertainty_qualified 19 | PositiveDefinite 5, RegularizedIndefinite 4, RegularizedRankDeficient 11 |
| negative_3cmt_on_1cmt | 12 x 3 | 50% (10/20, ±20) | 100% (20/20, ±8) | 50% (10/20, ±20) | converged 1, metric_qualifies 8, uncertainty_qualified 10 | PositiveDefinite 12, RegularizedIndefinite 1, RegularizedRankDeficient 7 |
| negative_3cmt_on_1cmt | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| negative_3cmt_on_1cmt | 24 x 3 | 85% (17/20, ±15) | 100% (20/20, ±8) | 85% (17/20, ±15) | metric_qualifies 3, uncertainty_qualified 3 | PositiveDefinite 17, RegularizedRankDeficient 3 |
| negative_3cmt_on_1cmt | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| negative_3cmt_on_1cmt | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
<!-- truth_gates:end -->

## The truth candidate's own fit and the predictive evidence

Bias, RMSE and nominal 95% coverage (estimate +/- 1.96 reported SD) of CL and V from the truth
candidate's fit, unconditional over planned replicates (coverage's denominator is the planned
count, so a replicate with no qualified report counts as not covered). The held-out objective is
the sum over folds of the held-out subjects' marginal objective under each fold's training fit,
for the truth candidate and for the leader.

<!-- recovery:start -->
| Scenario | Subjects x samples | Parameter | Truth | Estimates | Bias | RMSE | Empirical SD | Mean reported SD | 95% coverage |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 3 | CL | 4 | 20 | -0.0835 | 0.356 | 0.355 | 0.357 | 90% (18/20, ±14) |
| iv_truth_1cmt | 12 x 3 | V | 20 | 20 | 0.153 | 2.01 | 2.06 | 1.93 | 85% (17/20, ±15) |
| iv_truth_1cmt | 12 x 6 | CL | 4 | 20 | -0.0174 | 0.321 | 0.329 | 0.328 | 100% (20/20, ±8) |
| iv_truth_1cmt | 12 x 6 | V | 20 | 20 | -0.195 | 1.78 | 1.82 | 1.76 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 3 | CL | 4 | 20 | 0.02 | 0.278 | 0.285 | 0.242 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 3 | V | 20 | 20 | 0.566 | 1.89 | 1.85 | 1.33 | 80% (16/20, ±17) |
| iv_truth_1cmt | 24 x 6 | CL | 4 | 20 | 0.0297 | 0.26 | 0.265 | 0.239 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 6 | V | 20 | 20 | 0.484 | 1.75 | 1.72 | 1.33 | 90% (18/20, ±14) |
| iv_truth_1cmt | 48 x 6 | CL | 4 | 20 | -0.00149 | 0.188 | 0.193 | 0.174 | 100% (20/20, ±8) |
| iv_truth_1cmt | 48 x 6 | V | 20 | 20 | 0.357 | 1.21 | 1.19 | 0.919 | 90% (18/20, ±14) |
| iv_truth_2cmt | 12 x 3 | CL | 1 | 20 | -0.0608 | 0.171 | 0.164 | 0.108 | 85% (17/20, ±15) |
| iv_truth_2cmt | 12 x 3 | V | 10 | 20 | -0.565 | 2.14 | 2.11 | 1.26 | 70% (14/20, ±19) |
| iv_truth_2cmt | 12 x 6 | CL | 1 | 20 | -0.0159 | 0.0883 | 0.0892 | 0.0869 | 90% (18/20, ±14) |
| iv_truth_2cmt | 12 x 6 | V | 10 | 20 | -0.0608 | 1.17 | 1.2 | 1.16 | 90% (18/20, ±14) |
| iv_truth_2cmt | 24 x 3 | CL | 1 | 20 | -0.04 | 0.169 | 0.168 | 0.0994 | 95% (19/20, ±11) |
| iv_truth_2cmt | 24 x 3 | V | 10 | 20 | -0.572 | 1.57 | 1.5 | 1.4 | 75% (15/20, ±18) |
| iv_truth_2cmt | 24 x 6 | CL | 1 | 20 | 0.0177 | 0.0714 | 0.0709 | 0.0642 | 85% (17/20, ±15) |
| iv_truth_2cmt | 24 x 6 | V | 10 | 20 | -0.127 | 0.853 | 0.866 | 0.87 | 100% (20/20, ±8) |
| iv_truth_2cmt | 48 x 6 | CL | 1 | 20 | 0.00856 | 0.0527 | 0.0533 | 0.0445 | 80% (16/20, ±17) |
| iv_truth_2cmt | 48 x 6 | V | 10 | 20 | -0.104 | 0.518 | 0.52 | 0.549 | 100% (20/20, ±8) |
| residual_truth_proportional | 12 x 3 | CL | 4 | 20 | -0.0295 | 0.376 | 0.385 | 0.372 | 95% (19/20, ±11) |
| residual_truth_proportional | 12 x 3 | V | 20 | 20 | 0.891 | 2.39 | 2.27 | 1.88 | 90% (18/20, ±14) |
| residual_truth_proportional | 12 x 6 | CL | 4 | 20 | -0.0395 | 0.364 | 0.371 | 0.372 | 95% (19/20, ±11) |
| residual_truth_proportional | 12 x 6 | V | 20 | 20 | 0.826 | 2.3 | 2.2 | 1.79 | 90% (18/20, ±14) |
| residual_truth_proportional | 24 x 3 | CL | 4 | 20 | -0.00676 | 0.275 | 0.282 | 0.265 | 95% (19/20, ±11) |
| residual_truth_proportional | 24 x 3 | V | 20 | 20 | 0.572 | 1.64 | 1.58 | 1.32 | 85% (17/20, ±15) |
| residual_truth_proportional | 24 x 6 | CL | 4 | 20 | -0.00666 | 0.267 | 0.274 | 0.261 | 95% (19/20, ±11) |
| residual_truth_proportional | 24 x 6 | V | 20 | 20 | 0.615 | 1.69 | 1.62 | 1.26 | 80% (16/20, ±17) |
| residual_truth_proportional | 48 x 6 | CL | 4 | 20 | -0.0321 | 0.164 | 0.165 | 0.177 | 100% (20/20, ±8) |
| residual_truth_proportional | 48 x 6 | V | 20 | 20 | 0.345 | 1.13 | 1.1 | 0.929 | 85% (17/20, ±15) |
| iiv_truth_no_ka | 12 x 3 | CL | 4 | 20 | -0.0657 | 0.451 | 0.457 | 0.427 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 12 x 3 | V | 20 | 20 | 0.25 | 3.35 | 3.43 | 3.34 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 12 x 6 | CL | 4 | 20 | -0.0837 | 0.3 | 0.295 | 0.318 | 100% (20/20, ±8) |
| iiv_truth_no_ka | 12 x 6 | V | 20 | 20 | -0.21 | 1.59 | 1.62 | 1.7 | 90% (18/20, ±14) |
| iiv_truth_no_ka | 24 x 3 | CL | 4 | 20 | 0.00734 | 0.39 | 0.4 | 0.311 | 90% (18/20, ±14) |
| iiv_truth_no_ka | 24 x 3 | V | 20 | 20 | 0.331 | 2.35 | 2.39 | 2.31 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 24 x 6 | CL | 4 | 20 | -0.0322 | 0.236 | 0.24 | 0.242 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 24 x 6 | V | 20 | 20 | -0.14 | 1.19 | 1.21 | 1.3 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 48 x 6 | CL | 4 | 20 | -0.0545 | 0.195 | 0.192 | 0.175 | 80% (16/20, ±17) |
| iiv_truth_no_ka | 48 x 6 | V | 20 | 20 | -0.0381 | 0.974 | 0.999 | 0.949 | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 12 x 3 | CL | 4 | 20 | -0.464 | 1.14 | 1.07 | 0.942 | 90% (18/20, ±14) |
| tiny_peripheral_sparse | 12 x 3 | V | 20 | 20 | 0.478 | 4.1 | 4.18 | 1.86 | 60% (12/20, ±20) |
| tiny_peripheral_sparse | 12 x 6 | CL | 4 | 20 | 0.0599 | 0.528 | 0.539 | 0.57 | 85% (17/20, ±15) |
| tiny_peripheral_sparse | 12 x 6 | V | 20 | 20 | 0.121 | 4.93 | 5.05 | 2.73 | 65% (13/20, ±19) |
| tiny_peripheral_sparse | 24 x 3 | CL | 4 | 20 | -0.365 | 0.944 | 0.893 | 0.597 | 90% (18/20, ±14) |
| tiny_peripheral_sparse | 24 x 3 | V | 20 | 20 | -0.513 | 2.55 | 2.57 | 2.07 | 90% (18/20, ±14) |
| tiny_peripheral_sparse | 24 x 6 | CL | 4 | 20 | -0.717 | 1.12 | 0.878 | 0.795 | 75% (15/20, ±18) |
| tiny_peripheral_sparse | 24 x 6 | V | 20 | 20 | 0.627 | 2.38 | 2.36 | 1.72 | 90% (18/20, ±14) |
| tiny_peripheral_sparse | 48 x 6 | CL | 4 | 20 | -0.421 | 0.844 | 0.751 | 0.385 | 75% (15/20, ±18) |
| tiny_peripheral_sparse | 48 x 6 | V | 20 | 20 | 1.34 | 2.19 | 1.78 | 1.18 | 80% (16/20, ±17) |
| negative_3cmt_on_1cmt | 12 x 3 | CL | 4 | 20 | 0.0246 | 0.228 | 0.232 | 0.387 | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 3 | V | 20 | 20 | -0.687 | 2.09 | 2.02 | 1.72 | 85% (17/20, ±15) |
| negative_3cmt_on_1cmt | 12 x 6 | CL | 4 | 20 | 0.0371 | 0.254 | 0.258 | 0.357 | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | V | 20 | 20 | -0.6 | 1.81 | 1.75 | 1.65 | 85% (17/20, ±15) |
| negative_3cmt_on_1cmt | 24 x 3 | CL | 4 | 20 | -0.00565 | 0.286 | 0.294 | 0.267 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 24 x 3 | V | 20 | 20 | -0.638 | 1.22 | 1.07 | 1.22 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 24 x 6 | CL | 4 | 20 | -0.0188 | 0.256 | 0.262 | 0.257 | 95% (19/20, ±11) |
| negative_3cmt_on_1cmt | 24 x 6 | V | 20 | 20 | -0.596 | 1.18 | 1.05 | 1.19 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 48 x 6 | CL | 4 | 20 | 0.00659 | 0.135 | 0.139 | 0.178 | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | V | 20 | 20 | -0.301 | 0.514 | 0.428 | 0.895 | 100% (20/20, ±8) |
<!-- recovery:end -->

<!-- held_out:start -->
| Scenario | Subjects x samples | Truth candidate, mean held-out objective | Leader, mean held-out objective |
|---|---|---:|---:|
| iv_truth_1cmt | 12 x 3 | 23.03 | 15.054 |
| iv_truth_1cmt | 12 x 6 | 8.3252 | 7.0309 |
| iv_truth_1cmt | 24 x 3 | 22.608 | 19.543 |
| iv_truth_1cmt | 24 x 6 | -32.352 | -38.808 |
| iv_truth_1cmt | 48 x 6 | -77.741 | -80.048 |
| iv_truth_2cmt | 12 x 3 | 202.07 | — |
| iv_truth_2cmt | 12 x 6 | 70.871 | 64.284 |
| iv_truth_2cmt | 24 x 3 | 104.41 | — |
| iv_truth_2cmt | 24 x 6 | 114.25 | 113.49 |
| iv_truth_2cmt | 48 x 6 | 210.06 | 211.33 |
| residual_truth_proportional | 12 x 3 | 6.3971 | 11.132 |
| residual_truth_proportional | 12 x 6 | -37.333 | -35.912 |
| residual_truth_proportional | 24 x 3 | -20.795 | -21.025 |
| residual_truth_proportional | 24 x 6 | -112.21 | -114.67 |
| residual_truth_proportional | 48 x 6 | -243.22 | -243.22 |
| iiv_truth_no_ka | 12 x 3 | 31.079 | 48.946 |
| iiv_truth_no_ka | 12 x 6 | -4.91 | -5.8495 |
| iiv_truth_no_ka | 24 x 3 | -0.61937 | -7.4378 |
| iiv_truth_no_ka | 24 x 6 | -50.383 | -47.812 |
| iiv_truth_no_ka | 48 x 6 | -120.2 | -119.48 |
| tiny_peripheral_sparse | 12 x 3 | 63.072 | — |
| tiny_peripheral_sparse | 12 x 6 | 8.3313 | — |
| tiny_peripheral_sparse | 24 x 3 | 33.173 | — |
| tiny_peripheral_sparse | 24 x 6 | -34.881 | — |
| tiny_peripheral_sparse | 48 x 6 | -79.317 | — |
| negative_3cmt_on_1cmt | 12 x 3 | 36.29 | — |
| negative_3cmt_on_1cmt | 12 x 6 | 3.5153 | — |
| negative_3cmt_on_1cmt | 24 x 3 | 23.922 | — |
| negative_3cmt_on_1cmt | 24 x 6 | -33.773 | — |
| negative_3cmt_on_1cmt | 48 x 6 | -81.78 | -97.319 |
<!-- held_out:end -->

<!-- evidence-tier: full -->
