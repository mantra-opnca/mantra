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
last with version 1 alone. `reports/study_cf975acf.json` is the fourth, the first with
`population_screening_policy/2` beside version 1, at the request's original budget of 40
iterations. `reports/study.json` is the fifth, under the protocol's second amendment (the
budget raised to 200 after the fit-budget ladder below, with the spectral kernel's elimination
eigenvalue and the keying of the stability draws corrected first); the policies, their
thresholds and the protocol's limits never changed.

## Findings of the full campaign

`population_screening_policy/2` meets every one of its 30 preregistered limits on the fifth
full run, with zero false certainty on every scenario at every information level and a false
certainty no higher than `objective_only/1`'s everywhere, which is the protocol's graduation
criterion (`PROTOCOL.md`): version 2 leaves experimental status as that protocol defines it.
Version 1 meets 21 of the same limits, `objective_only/1` 26 and `condition_eigenvalue_only/1`
24, 101 of the 120, so the report's `all_limits_met` stays false. The maturity of every
screening report stays `research_fixture`: the campaign measures a research policy's operating
characteristics on simulated truths, and the `calibrated_population_screening` gates of issue
#50 are not these.

No limit, threshold, tier or seed changed between the fourth run and this one. What changed is
the protocol's second amendment and two corrections it records (`PROTOCOL.md`, "Amendments"):

- **The fit budget.** The fourth run's three misses had one cause: on simpler-truth data the
  nested superset's optimum is the subset's boundary (a peripheral volume walking to infinity, a
  random-effect variance collapsing), its fit was cut short by the 40-iteration budget, and a
  fit the budget cuts short blocks the decision under both versions by design. The fit-budget
  ladder below (`reports/budget_ladder.json`) measured the superset's fit at 40, 100, 200 and
  400 iterations on the highest information level, and the budget is 200: the smallest rung at
  which no extension the ladder could converge is cut short.
- **The kernel's elimination eigenvalue.** The ladder's first rung exposed a defect of the
  spectral kernel, not of the budget: the two-compartment superset of a one-compartment truth
  walked `Q` to `1e13`, where the quadratic formula's smaller root had lost every digit of the
  elimination eigenvalue, every conditional-mode search failed, and the fit descended noise to a
  trust-region collapse that no budget ends. The eigenvalue of smallest magnitude is now Vieta's
  product with the determinant formed from the parameters (`crates/mantra-engine/src/mammillary.rs`;
  `validation/mammillary/README.md`): the objective of that fit is constant from `Q = 1e6` to
  `1e16` with every subject converged. Every two-compartment fit moves in its last bits, so the
  truth candidate's fit differs from the fourth run's in 198 of the 200 replicates whose truth is
  two-compartment, and in 6 of the 400 whose truth is one-compartment (the budget).
- **The keying of the stability draws.** The fold, thinning and multistart draws are keyed by the
  events' fingerprint, never the request hash, so an amendment no longer redraws them (between
  the third and fourth runs the redrawn folds had moved version 1 in 14 replicates;
  `reports/study_947c9691.json` and `reports/study_cf975acf.json` are that record). The arms are
  redrawn once more against the fourth run by the change, and never again by a request-only
  change.

Per scenario, under version 2 (the request's main policy; version 1 is re-decided with its own
stability arms on the same reports):

- **The one-compartment truth is recovered.** 5, 17, 8, 19 and 20 of 20 at 12 x 3, 12 x 6,
  24 x 3, 24 x 6 and 48 x 6 (floor 0.60 at 48 x 6; false indeterminacy 0 against 0.50). At 48 x 6
  every replicate is preferred with no reason left; at three samples the truth itself is
  admissible in 8 and 15 of 20, and the superset within the margin fails the rank, metric or
  uncertainty gate and supports it. Version 1 prefers nothing here in any replicate: the
  rank-deficient superset blocks it.
- **The two-compartment truth is recovered where it is admissible.** 0, 7, 0, 10 and 13 of 20
  (floor 0.60 at 48 x 6 met at 0.65), identically under both versions in every replicate (the
  truth is the superset there, and no rule of version 2 bites). The truth is admissible in 10, 10
  and 13 of the six-sample replicates and never at three samples, where its expected
  information is not of full numerical rank.
- **The residual truth is recovered, with the additive candidate a plausible alternative.** 4,
  11, 8, 9 and 11 of 20 (floor 0.50 at 48 x 6 met at 0.55; false indeterminacy 0.15 against
  0.60); the combined candidate is an unsupported or uninformed extension, and the additive
  candidate, not nested in the proportional one, sits within the margin in 12, 7, 6, 9 and 6.
- **The collapsed Ka variance supports the simpler model.** 3, 17, 11, 15 and 18 of 20 (floor
  0.50 met at 0.90; false indeterminacy 0.10 against 0.70). What is left indeterminate is mostly
  a stability arm.
- **The ambiguous scenario is decided as declared.** Never a single candidate, class or
  indeterminate in every replicate (the class as a whole once, at 12 x 6, where both members
  passed). Version 1 prefers the class on one passing member in 7, 19, 13, 20 and 20, all but one
  of them false certainty.
- **The negative challenge holds.** No version prefers the three-compartment candidate;
  `objective_only/1` does once, at 24 x 3, within its ceiling of 0.05. Version 2 prefers the
  one-compartment truth in 0, 4, 0, 3 and 10 of 20 and is otherwise indeterminate, mostly by a
  stability arm: the three-compartment candidate's training refit on half the subjects does not
  converge within the budget in 20 to 30 of each cell's 40 subject-fold arms.
- The baselines decide as before: `objective_only/1` recovers the two-compartment truth and never
  the simpler of two nested candidates; `condition_eigenvalue_only/1` recovers every
  one-compartment truth in every replicate and is falsely certain on the ambiguous scenario and on
  the two-compartment truth.

What remains after this run is the fold arm, recorded per cell in the arms table below. Of the
arms that moved a preferred decision of version 2 to `stability_transition` across the 30 cells,
77 are subject-fold arms and 3 multistart arms, of no other kind; 52 of the 77 are arms in which
some candidate's training refit on half the subjects did not converge within the budget (every
one of the one-compartment scenario's 7, 35 of the negative challenge's 45), so the arm read the
extending candidate as unconverged where the main decision read it as uninformed. Whether such an
arm is one the preference can be tested on, as the multistart arm already is not counted by a
start that did not converge, is the next decision, not taken here; the limits are met with the
arm counted.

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
| iv_truth_1cmt | 12 x 3 | geometric v2 (main) | 25% (5/20, ±18) | 0% (0/20, ±8) | 75% (15/20, ±18) | 25% (5/20, ±18) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 3 | objective only | 5% (1/20, ±11) | 80% (16/20, ±17) | 15% (3/20, ±15) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0.974 | — |
| iv_truth_1cmt | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 6 | geometric v2 (main) | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 85% (17/20, ±15) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 6 | objective only | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.333 | — |
| iv_truth_1cmt | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 3 | geometric v2 (main) | 40% (8/20, ±20) | 0% (0/20, ±8) | 60% (12/20, ±20) | 40% (8/20, ±20) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 3 | objective only | 5% (1/20, ±11) | 65% (13/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0.632 | — |
| iv_truth_1cmt | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 6 | geometric v2 (main) | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 6 | objective only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.288 | — |
| iv_truth_1cmt | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 48 x 6 | geometric v2 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 48 x 6 | objective only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.396 | — |
| iv_truth_1cmt | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 3 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 3 | objective only | 80% (16/20, ±17) | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 10 | — |
| iv_truth_2cmt | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 6 | geometric v1 | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | 34.2 | 29.7 |
| iv_truth_2cmt | 12 x 6 | geometric v2 (main) | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | 34.2 | 29.7 |
| iv_truth_2cmt | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 29.4 | — |
| iv_truth_2cmt | 12 x 6 | rank only | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | — | — |
| iv_truth_2cmt | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 24 x 3 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 24 x 3 | objective only | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 19.2 | — |
| iv_truth_2cmt | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| iv_truth_2cmt | 24 x 6 | geometric v1 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 60.4 | 58.5 |
| iv_truth_2cmt | 24 x 6 | geometric v2 (main) | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 60.4 | 58.5 |
| iv_truth_2cmt | 24 x 6 | objective only | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 59.3 | — |
| iv_truth_2cmt | 24 x 6 | rank only | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 0% (0/20, ±8) | 20% (4/20, ±17) | — | — |
| iv_truth_2cmt | 48 x 6 | geometric v1 | 65% (13/20, ±19) | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 116 | 115 |
| iv_truth_2cmt | 48 x 6 | geometric v2 (main) | 65% (13/20, ±19) | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 116 | 115 |
| iv_truth_2cmt | 48 x 6 | objective only | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 117 | — |
| iv_truth_2cmt | 48 x 6 | rank only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | — | — |
| residual_truth_proportional | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 9.54 | 6.53 |
| residual_truth_proportional | 12 x 3 | geometric v2 (main) | 20% (4/20, ±17) | 60% (12/20, ±20) | 20% (4/20, ±17) | 20% (4/20, ±17) | 0% (0/20, ±8) | 16.7 | 9.26 |
| residual_truth_proportional | 12 x 3 | objective only | 10% (2/20, ±14) | 85% (17/20, ±15) | 5% (1/20, ±11) | 5% (1/20, ±11) | 5% (1/20, ±11) | 0.941 | — |
| residual_truth_proportional | 12 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 41.6 | 5 |
| residual_truth_proportional | 12 x 6 | geometric v2 (main) | 55% (11/20, ±20) | 35% (7/20, ±19) | 10% (2/20, ±14) | 55% (11/20, ±20) | 0% (0/20, ±8) | 66.4 | 7.49 |
| residual_truth_proportional | 12 x 6 | objective only | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0% (0/20, ±8) | 7.81 | — |
| residual_truth_proportional | 12 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 22.2 | 5.36 |
| residual_truth_proportional | 24 x 3 | geometric v2 (main) | 40% (8/20, ±20) | 30% (6/20, ±19) | 30% (6/20, ±19) | 40% (8/20, ±20) | 0% (0/20, ±8) | 33.4 | 9.08 |
| residual_truth_proportional | 24 x 3 | objective only | 10% (2/20, ±14) | 60% (12/20, ±20) | 30% (6/20, ±19) | 5% (1/20, ±11) | 5% (1/20, ±11) | 11.5 | — |
| residual_truth_proportional | 24 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 88.4 | 6.96 |
| residual_truth_proportional | 24 x 6 | geometric v2 (main) | 45% (9/20, ±20) | 45% (9/20, ±20) | 10% (2/20, ±14) | 45% (9/20, ±20) | 0% (0/20, ±8) | 132 | 9.28 |
| residual_truth_proportional | 24 x 6 | objective only | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0% (0/20, ±8) | 15.3 | — |
| residual_truth_proportional | 24 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 0% (0/20, ±8) | 213 | 9.35 |
| residual_truth_proportional | 48 x 6 | geometric v2 (main) | 55% (11/20, ±20) | 30% (6/20, ±19) | 15% (3/20, ±15) | 55% (11/20, ±20) | 0% (0/20, ±8) | 267 | 11 |
| residual_truth_proportional | 48 x 6 | objective only | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25.1 | — |
| residual_truth_proportional | 48 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.358 | 0.798 |
| iiv_truth_no_ka | 12 x 3 | geometric v2 (main) | 15% (3/20, ±15) | 0% (0/20, ±8) | 85% (17/20, ±15) | 15% (3/20, ±15) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 3 | objective only | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0% (0/20, ±8) | 1.54 | — |
| iiv_truth_no_ka | 12 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 1.51 | 0.212 |
| iiv_truth_no_ka | 12 x 6 | geometric v2 (main) | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 85% (17/20, ±15) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 6 | objective only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 1.22 | — |
| iiv_truth_no_ka | 12 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.37 | 0.194 |
| iiv_truth_no_ka | 24 x 3 | geometric v2 (main) | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 3 | objective only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0% (0/20, ±8) | 1.42 | — |
| iiv_truth_no_ka | 24 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 2.12 | 0.205 |
| iiv_truth_no_ka | 24 x 6 | geometric v2 (main) | 75% (15/20, ±18) | 5% (1/20, ±11) | 20% (4/20, ±17) | 75% (15/20, ±18) | 0% (0/20, ±8) | 3.93 | 0.165 |
| iiv_truth_no_ka | 24 x 6 | objective only | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 5% (1/20, ±11) | 5% (1/20, ±11) | 1.08 | — |
| iiv_truth_no_ka | 24 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 1.35 | 0.148 |
| iiv_truth_no_ka | 48 x 6 | geometric v2 (main) | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 48 x 6 | objective only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 1.27 | — |
| iiv_truth_no_ka | 48 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 3 | geometric v1 | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0% (0/20, ±8) | 35% (7/20, ±19) | — | — |
| tiny_peripheral_sparse | 12 x 3 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | — | — |
| tiny_peripheral_sparse | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 6 | geometric v1 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 5% (1/20, ±11) | 90% (18/20, ±14) | — | — |
| tiny_peripheral_sparse | 12 x 6 | geometric v2 (main) | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | — | — |
| tiny_peripheral_sparse | 24 x 3 | geometric v1 | 65% (13/20, ±19) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | — | — |
| tiny_peripheral_sparse | 24 x 3 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 15% (3/20, ±15) | — | — |
| tiny_peripheral_sparse | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 6 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | — | — |
| tiny_peripheral_sparse | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | objective only | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.193 | — |
| negative_3cmt_on_1cmt | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v2 (main) | 20% (4/20, ±17) | 0% (0/20, ±8) | 80% (16/20, ±17) | 20% (4/20, ±17) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | objective only | 0% (0/20, ±8) | 70% (14/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.597 | — |
| negative_3cmt_on_1cmt | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v2 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | objective only | 5% (1/20, ±11) | 25% (5/20, ±18) | 70% (14/20, ±19) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0.82 | — |
| negative_3cmt_on_1cmt | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v2 (main) | 15% (3/20, ±15) | 0% (0/20, ±8) | 85% (17/20, ±15) | 15% (3/20, ±15) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | objective only | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.487 | — |
| negative_3cmt_on_1cmt | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v2 (main) | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | objective only | 0% (0/20, ±8) | 85% (17/20, ±15) | 15% (3/20, ±15) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.366 | — |
| negative_3cmt_on_1cmt | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
<!-- rates:end -->

![rates](assets/population-screening.png)

## Preregistered limits

<!-- limits:start -->
Full tier: not every listed policy meets every preregistered limit (`all_limits_met` is their conjunction).

- geometric v1: 21 of 30 limits met; stays experimental.
- geometric v2 (main): 30 of 30 limits met; meets the protocol's graduation criterion (every limit, false certainty no higher than objective-only's on every scenario).
- objective only: 26 of 30 limits met.
- rank only: 24 of 30 limits met.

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
| iv_truth_1cmt | geometric v2 (main) | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v2 (main) | recovery floor at highest information | 0.6 | 1 | 0.081 | met |
| iv_truth_1cmt | geometric v2 (main) | paired information recovery does not fall | 0.169 | 1 | 0.081 | met |
| iv_truth_1cmt | geometric v2 (main) | paired information indeterminacy does not rise | 0.831 | 0 | 0.081 | met |
| iv_truth_1cmt | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_1cmt | objective only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| iv_truth_1cmt | objective only | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| iv_truth_1cmt | objective only | recovery floor at highest information | 0.6 | 0 | 0.081 | **not met** |
| iv_truth_1cmt | objective only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iv_truth_1cmt | objective only | paired information indeterminacy does not rise | 0.231 | 0 | 0.081 | met |
| iv_truth_1cmt | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_1cmt | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_1cmt | rank only | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| iv_truth_1cmt | rank only | recovery floor at highest information | 0.6 | 1 | 0.081 | met |
| iv_truth_1cmt | rank only | paired information recovery does not fall | 0.919 | 1 | 0.081 | met |
| iv_truth_1cmt | rank only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| iv_truth_2cmt | geometric v1 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_2cmt | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_2cmt | geometric v1 | false indeterminacy ceiling at highest information | 0.5 | 0.35 | 0.19 | met |
| iv_truth_2cmt | geometric v1 | recovery floor at highest information | 0.6 | 0.65 | 0.19 | met |
| iv_truth_2cmt | geometric v1 | paired information recovery does not fall | -0.193 | 0.65 | 0.19 | met |
| iv_truth_2cmt | geometric v1 | paired information indeterminacy does not rise | 1.19 | 0.35 | 0.19 | met |
| iv_truth_2cmt | geometric v2 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_2cmt | geometric v2 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_2cmt | geometric v2 (main) | false indeterminacy ceiling at highest information | 0.5 | 0.35 | 0.19 | met |
| iv_truth_2cmt | geometric v2 (main) | recovery floor at highest information | 0.6 | 0.65 | 0.19 | met |
| iv_truth_2cmt | geometric v2 (main) | paired information recovery does not fall | -0.193 | 0.65 | 0.19 | met |
| iv_truth_2cmt | geometric v2 (main) | paired information indeterminacy does not rise | 1.19 | 0.35 | 0.19 | met |
| iv_truth_2cmt | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_2cmt | objective only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_2cmt | objective only | false indeterminacy ceiling at highest information | 0.5 | 0.05 | 0.11 | met |
| iv_truth_2cmt | objective only | recovery floor at highest information | 0.6 | 0.95 | 0.11 | met |
| iv_truth_2cmt | objective only | paired information recovery does not fall | 0.686 | 0.95 | 0.11 | met |
| iv_truth_2cmt | objective only | paired information indeterminacy does not rise | 0.314 | 0.05 | 0.11 | met |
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
| residual_truth_proportional | geometric v1 | paired information indeterminacy does not rise | 0.718 | 0.8 | 0.17 | **not met** |
| residual_truth_proportional | geometric v2 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| residual_truth_proportional | geometric v2 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| residual_truth_proportional | geometric v2 (main) | false indeterminacy ceiling at highest information | 0.6 | 0.15 | 0.15 | met |
| residual_truth_proportional | geometric v2 (main) | recovery floor at highest information | 0.5 | 0.55 | 0.2 | met |
| residual_truth_proportional | geometric v2 (main) | paired information recovery does not fall | 0.000142 | 0.55 | 0.2 | met |
| residual_truth_proportional | geometric v2 (main) | paired information indeterminacy does not rise | 0.354 | 0.15 | 0.15 | met |
| residual_truth_proportional | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| residual_truth_proportional | objective only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| residual_truth_proportional | objective only | false indeterminacy ceiling at highest information | 0.6 | 0.1 | 0.14 | met |
| residual_truth_proportional | objective only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| residual_truth_proportional | objective only | paired information recovery does not fall | -0.0306 | 0 | 0.081 | met |
| residual_truth_proportional | objective only | paired information indeterminacy does not rise | 0.187 | 0.1 | 0.14 | met |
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
| iiv_truth_no_ka | geometric v2 (main) | false indeterminacy ceiling at highest information | 0.7 | 0.1 | 0.14 | met |
| iiv_truth_no_ka | geometric v2 (main) | recovery floor at highest information | 0.5 | 0.9 | 0.14 | met |
| iiv_truth_no_ka | geometric v2 (main) | paired information recovery does not fall | 0.0134 | 0.9 | 0.14 | met |
| iiv_truth_no_ka | geometric v2 (main) | paired information indeterminacy does not rise | 0.987 | 0.1 | 0.14 | met |
| iiv_truth_no_ka | objective only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_truth_no_ka | objective only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| iiv_truth_no_ka | objective only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iiv_truth_no_ka | objective only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| iiv_truth_no_ka | objective only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iiv_truth_no_ka | objective only | paired information indeterminacy does not rise | 0.181 | 0 | 0.081 | met |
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
| tiny_peripheral_sparse | objective only | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| tiny_peripheral_sparse | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| tiny_peripheral_sparse | objective only | false certainty ceiling | 0.1 | 0.15 | 0.15 | **not met** |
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
| negative_3cmt_on_1cmt | objective only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| negative_3cmt_on_1cmt | objective only | three compartment preferred ceiling | 0.05 | 0.05 | 0.11 | met |
| negative_3cmt_on_1cmt | rank only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| negative_3cmt_on_1cmt | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | rank only | three compartment preferred ceiling | 0.05 | 0 | 0.081 | met |
<!-- limits:end -->

## The design checks behind the declared classes

Each ambiguous scenario's equivalence class is the generator's declaration, independent of the
policy. Since the fifth amendment the declaration follows a design check recorded before the
scenario ran (`just population-screening-design-check`, `PROTOCOL.md` "Amendments"): the deep
peripheral's class where the design's own pre-fit assessment finds the Q/VP direction null or
weak, a variance class at the information levels where the joint standard error of the effect's
log standard deviation at the truth is at least 0.3. The last column holds the declaration to the
rule.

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

## Denominators and failures

<!-- counts:start -->
| Scenario | Subjects x samples | Planned | Generated | Evaluable | Failed | Truth fitted | Truth converged | Truth uncertainty qualified | Mean arms moving | Failures by class |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| iv_truth_1cmt | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 40% (8/20, ±20) | 0.3 | — |
| iv_truth_1cmt | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.15 | — |
| iv_truth_1cmt | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 75% (15/20, ±18) | 0.5 | — |
| iv_truth_1cmt | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.05 | — |
| iv_truth_1cmt | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
| iv_truth_2cmt | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0.7 | — |
| iv_truth_2cmt | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 60% (12/20, ±20) | 0.25 | — |
| iv_truth_2cmt | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0.85 | — |
| iv_truth_2cmt | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 65% (13/20, ±19) | 0.2 | — |
| iv_truth_2cmt | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 65% (13/20, ±19) | 0.15 | — |
| residual_truth_proportional | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 95% (19/20, ±11) | 1.2 | — |
| residual_truth_proportional | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.45 | — |
| residual_truth_proportional | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 90% (18/20, ±14) | 0.8 | — |
| residual_truth_proportional | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.6 | — |
| residual_truth_proportional | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.45 | — |
| iiv_truth_no_ka | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 50% (10/20, ±20) | 0.4 | predictive_simulation 2 |
| iiv_truth_no_ka | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.25 | — |
| iiv_truth_no_ka | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 75% (15/20, ±18) | 0.2 | — |
| iiv_truth_no_ka | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.45 | — |
| iiv_truth_no_ka | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.2 | — |
| tiny_peripheral_sparse | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 90% (18/20, ±14) | 0% (0/20, ±8) | 0.45 | uncertainty_estimation 1 |
| tiny_peripheral_sparse | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 25% (5/20, ±18) | 0.9 | — |
| tiny_peripheral_sparse | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0.75 | — |
| tiny_peripheral_sparse | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 40% (8/20, ±20) | 1 | uncertainty_estimation 1 |
| tiny_peripheral_sparse | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 35% (7/20, ±19) | 1 | — |
| negative_3cmt_on_1cmt | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 55% (11/20, ±20) | 0.45 | boundary_identifiability 2, predictive_simulation 21, uncertainty_estimation 2 |
| negative_3cmt_on_1cmt | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 1.1 | boundary_identifiability 1, predictive_simulation 29, uncertainty_estimation 1 |
| negative_3cmt_on_1cmt | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 85% (17/20, ±15) | 0.75 | boundary_identifiability 2, predictive_simulation 40, uncertainty_estimation 2 |
| negative_3cmt_on_1cmt | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 1.2 | boundary_identifiability 7, predictive_simulation 29, uncertainty_estimation 8 |
| negative_3cmt_on_1cmt | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.65 | boundary_identifiability 3, predictive_simulation 37, uncertainty_estimation 3 |
<!-- counts:end -->

The arms that moved each geometric version's decision, by the arm's declared kind, and the
subject-fold arms in which some fitted candidate's training refit did not converge within the
budget:

<!-- arms:start -->
| Scenario | Subjects x samples | Policy | Fold arms | Fold arms with an unconverged refit | Moved: multistart | Moved: subject fold | Moved: residual stratum | Moved: leave one proposal out | Moved: time window thinning | Reported, not counted: unconverged refit | Reported, not counted: leader absent |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 3 | geometric v1 | 40 | 7 | 0 | 0 | 0 | 0 | 0 | — | — |
| iv_truth_1cmt | 12 x 3 | geometric v2 (main) | 40 | 7 | 0 | 2 | 0 | 0 | 0 | — | — |
| iv_truth_1cmt | 12 x 6 | geometric v1 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | — | — |
| iv_truth_1cmt | 12 x 6 | geometric v2 (main) | 40 | 2 | 0 | 2 | 0 | 0 | 0 | — | — |
| iv_truth_1cmt | 24 x 3 | geometric v1 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | — | — |
| iv_truth_1cmt | 24 x 3 | geometric v2 (main) | 40 | 4 | 0 | 2 | 0 | 0 | 0 | — | — |
| iv_truth_1cmt | 24 x 6 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | — | — |
| iv_truth_1cmt | 24 x 6 | geometric v2 (main) | 40 | 1 | 0 | 1 | 0 | 0 | 0 | — | — |
| iv_truth_1cmt | 48 x 6 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | — | — |
| iv_truth_1cmt | 48 x 6 | geometric v2 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | — | — |
| iv_truth_2cmt | 12 x 3 | geometric v1 | 40 | 5 | 0 | 0 | 0 | 0 | 0 | — | — |
| iv_truth_2cmt | 12 x 3 | geometric v2 (main) | 40 | 5 | 0 | 0 | 0 | 0 | 0 | — | — |
| iv_truth_2cmt | 12 x 6 | geometric v1 | 40 | 5 | 0 | 3 | 0 | 0 | 0 | — | — |
| iv_truth_2cmt | 12 x 6 | geometric v2 (main) | 40 | 5 | 0 | 3 | 0 | 0 | 0 | — | — |
| iv_truth_2cmt | 24 x 3 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | — | — |
| iv_truth_2cmt | 24 x 3 | geometric v2 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | — | — |
| iv_truth_2cmt | 24 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| iv_truth_2cmt | 24 x 6 | geometric v2 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| iv_truth_2cmt | 48 x 6 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | — | — |
| iv_truth_2cmt | 48 x 6 | geometric v2 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | — | — |
| residual_truth_proportional | 12 x 3 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | — | — |
| residual_truth_proportional | 12 x 3 | geometric v2 (main) | 40 | 1 | 0 | 2 | 0 | 0 | 0 | — | — |
| residual_truth_proportional | 12 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| residual_truth_proportional | 12 x 6 | geometric v2 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| residual_truth_proportional | 24 x 3 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| residual_truth_proportional | 24 x 3 | geometric v2 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| residual_truth_proportional | 24 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| residual_truth_proportional | 24 x 6 | geometric v2 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| residual_truth_proportional | 48 x 6 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | — | — |
| residual_truth_proportional | 48 x 6 | geometric v2 (main) | 40 | 1 | 0 | 1 | 0 | 0 | 0 | — | — |
| iiv_truth_no_ka | 12 x 3 | geometric v1 | 40 | 11 | 0 | 0 | 0 | 0 | 0 | — | — |
| iiv_truth_no_ka | 12 x 3 | geometric v2 (main) | 40 | 11 | 0 | 7 | 0 | 0 | 0 | — | — |
| iiv_truth_no_ka | 12 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| iiv_truth_no_ka | 12 x 6 | geometric v2 (main) | 40 | 0 | 0 | 2 | 0 | 0 | 0 | — | — |
| iiv_truth_no_ka | 24 x 3 | geometric v1 | 40 | 7 | 0 | 1 | 0 | 0 | 0 | — | — |
| iiv_truth_no_ka | 24 x 3 | geometric v2 (main) | 40 | 7 | 0 | 4 | 0 | 0 | 0 | — | — |
| iiv_truth_no_ka | 24 x 6 | geometric v1 | 40 | 0 | 1 | 2 | 0 | 0 | 0 | — | — |
| iiv_truth_no_ka | 24 x 6 | geometric v2 (main) | 40 | 0 | 1 | 5 | 0 | 0 | 0 | — | — |
| iiv_truth_no_ka | 48 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| iiv_truth_no_ka | 48 x 6 | geometric v2 (main) | 40 | 0 | 0 | 1 | 0 | 0 | 0 | — | — |
| tiny_peripheral_sparse | 12 x 3 | geometric v1 | 40 | 3 | 0 | 1 | 0 | 0 | 0 | — | — |
| tiny_peripheral_sparse | 12 x 3 | geometric v2 (main) | 40 | 3 | 0 | 0 | 0 | 0 | 0 | — | — |
| tiny_peripheral_sparse | 12 x 6 | geometric v1 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | — | — |
| tiny_peripheral_sparse | 12 x 6 | geometric v2 (main) | 40 | 3 | 0 | 0 | 0 | 0 | 0 | — | — |
| tiny_peripheral_sparse | 24 x 3 | geometric v1 | 40 | 4 | 0 | 1 | 0 | 0 | 0 | — | — |
| tiny_peripheral_sparse | 24 x 3 | geometric v2 (main) | 40 | 4 | 0 | 0 | 0 | 0 | 0 | — | — |
| tiny_peripheral_sparse | 24 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| tiny_peripheral_sparse | 24 x 6 | geometric v2 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| tiny_peripheral_sparse | 48 x 6 | geometric v1 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | — | — |
| tiny_peripheral_sparse | 48 x 6 | geometric v2 (main) | 40 | 2 | 0 | 0 | 0 | 0 | 0 | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v1 | 40 | 20 | 0 | 0 | 0 | 0 | 0 | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v2 (main) | 40 | 20 | 0 | 3 | 0 | 0 | 0 | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v1 | 40 | 23 | 0 | 0 | 0 | 0 | 0 | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v2 (main) | 40 | 23 | 1 | 16 | 0 | 0 | 0 | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v1 | 40 | 30 | 0 | 0 | 0 | 0 | 0 | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v2 (main) | 40 | 30 | 0 | 5 | 0 | 0 | 0 | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v1 | 40 | 21 | 0 | 0 | 0 | 0 | 0 | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v2 (main) | 40 | 21 | 1 | 12 | 0 | 0 | 0 | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v1 | 40 | 24 | 0 | 0 | 0 | 0 | 0 | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v2 (main) | 40 | 24 | 0 | 9 | 0 | 0 | 0 | — | — |
<!-- arms:end -->

## The fit budget

The ladder behind the protocol's second amendment (`validation/scripts/screening_budget_ladder.py`,
`just population-screening-budget-ladder`, on demand): the scenarios whose truth is a nested
subset of another candidate, at the full tier's highest information level, screened once per
budget with nothing else changed, and what every extension candidate's fit says at its stop. A
fit "meets the converged gate" where it converged and did not stop at the objective's noise
floor; an unconverged stop is the iteration budget or the optimizer's last rejection by name. The
truth candidate's fit is the same at every budget except in the residual scenario, where the
proportional truth itself converges in 19 of 20 at 40 iterations and in every replicate above.
The three replicates of the three-compartment candidate that stop short at 200 and at 400 stop
at the trust region's collapse, not at the budget.

<!-- ladder:start -->
Ladder at 48 x 6, 20 replicates per scenario, budgets 40, 100, 200, 400 (the campaign's budget is 200; report revision 3ebe250f). The truth candidate's own fit is byte-identical across budgets in every scenario: **no**.

| Scenario | Extension | Budget | Meets the converged gate | Converged | At the noise floor | Unconverged stops | Rank deficient at the stop | Uncertainty qualified | Mean iterations | Max gradient norm at the stop | Null coordinates | Median of the added parameters |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|
| iv_truth_1cmt | disposition two_compartment | 40 | 11/20 | 11/20 | 0/20 | iteration_budget 9 | 13/20 | 1/20 | 32.1 | 47 | log_Q, log_VP | Q 0.735; VP 549 |
| iv_truth_1cmt | disposition two_compartment | 100 | 20/20 | 20/20 | 0/20 | — | 14/20 | 4/20 | 38.4 | 9.8e-05 | log_Q, log_VP | Q 0.735; VP 558 |
| iv_truth_1cmt | disposition two_compartment | 200 | 20/20 | 20/20 | 0/20 | — | 14/20 | 4/20 | 38.4 | 9.8e-05 | log_Q, log_VP | Q 0.735; VP 558 |
| iv_truth_1cmt | disposition two_compartment | 400 | 20/20 | 20/20 | 0/20 | — | 14/20 | 4/20 | 38.4 | 9.8e-05 | log_Q, log_VP | Q 0.735; VP 558 |
| residual_truth_proportional | residual base | 40 | 18/20 | 20/20 | 2/20 | — | 13/20 | 4/20 | 24.6 | 0.0029 | log_SIGMA_ADD | SIGMA_ADD 4.03e-09 |
| residual_truth_proportional | residual additive_normal | 40 | 20/20 | 20/20 | 0/20 | — | 0/20 | 20/20 | 12.1 | 0.00015 | — | SIGMA_ADD 0.128 |
| residual_truth_proportional | residual base | 100 | 18/20 | 20/20 | 2/20 | — | 13/20 | 4/20 | 24.6 | 0.0029 | log_SIGMA_ADD | SIGMA_ADD 4.03e-09 |
| residual_truth_proportional | residual additive_normal | 100 | 20/20 | 20/20 | 0/20 | — | 0/20 | 20/20 | 12.1 | 0.00015 | — | SIGMA_ADD 0.128 |
| residual_truth_proportional | residual base | 200 | 18/20 | 20/20 | 2/20 | — | 13/20 | 4/20 | 24.6 | 0.0029 | log_SIGMA_ADD | SIGMA_ADD 4.03e-09 |
| residual_truth_proportional | residual additive_normal | 200 | 20/20 | 20/20 | 0/20 | — | 0/20 | 20/20 | 12.1 | 0.00015 | — | SIGMA_ADD 0.128 |
| residual_truth_proportional | residual base | 400 | 18/20 | 20/20 | 2/20 | — | 13/20 | 4/20 | 24.6 | 0.0029 | log_SIGMA_ADD | SIGMA_ADD 4.03e-09 |
| residual_truth_proportional | residual additive_normal | 400 | 20/20 | 20/20 | 0/20 | — | 0/20 | 20/20 | 12.1 | 0.00015 | — | SIGMA_ADD 0.128 |
| iiv_truth_no_ka | iiv base | 40 | 20/20 | 20/20 | 0/20 | — | 7/20 | 6/20 | 27.6 | 0.00075 | omega_log_cholesky_2_2 | omega_covariance[ETA_KA,ETA_CL] -0.00165; omega_covariance[ETA_KA,ETA_V] -0.00141; omega_variance[ETA_KA] 0.00234 |
| iiv_truth_no_ka | iiv base | 100 | 20/20 | 20/20 | 0/20 | — | 7/20 | 6/20 | 27.6 | 0.00075 | omega_log_cholesky_2_2 | omega_covariance[ETA_KA,ETA_CL] -0.00165; omega_covariance[ETA_KA,ETA_V] -0.00141; omega_variance[ETA_KA] 0.00234 |
| iiv_truth_no_ka | iiv base | 200 | 20/20 | 20/20 | 0/20 | — | 7/20 | 6/20 | 27.6 | 0.00075 | omega_log_cholesky_2_2 | omega_covariance[ETA_KA,ETA_CL] -0.00165; omega_covariance[ETA_KA,ETA_V] -0.00141; omega_variance[ETA_KA] 0.00234 |
| iiv_truth_no_ka | iiv base | 400 | 20/20 | 20/20 | 0/20 | — | 7/20 | 6/20 | 27.6 | 0.00075 | omega_log_cholesky_2_2 | omega_covariance[ETA_KA,ETA_CL] -0.00165; omega_covariance[ETA_KA,ETA_V] -0.00141; omega_variance[ETA_KA] 0.00234 |
| negative_3cmt_on_1cmt | disposition three_compartment | 40 | 2/20 | 2/20 | 0/20 | iteration_budget 18 | 12/20 | 0/20 | 39.5 | 3.5e+02 | log_Q, log_Q2, log_VP, log_VP2 | Q 0.515; Q2 0.185; VP 7.39; VP2 2.34 |
| negative_3cmt_on_1cmt | disposition two_compartment | 40 | 10/20 | 11/20 | 1/20 | iteration_budget 9 | 11/20 | 1/20 | 30.8 | 76 | log_Q, log_VP | Q 0.112; VP 0.636 |
| negative_3cmt_on_1cmt | disposition three_compartment | 100 | 16/20 | 16/20 | 0/20 | iteration_budget 4 | 15/20 | 0/20 | 67.8 | 76 | log_Q, log_Q2, log_VP, log_VP2 | Q 0.187; Q2 0.0175; VP 1.05; VP2 6.3 |
| negative_3cmt_on_1cmt | disposition two_compartment | 100 | 17/20 | 18/20 | 1/20 | iteration_budget 2 | 12/20 | 3/20 | 40.8 | 71 | log_Q, log_VP | Q 0.14; VP 0.73 |
| negative_3cmt_on_1cmt | disposition three_compartment | 200 | 17/20 | 17/20 | 0/20 | trust-region-collapsed 3 | 15/20 | 0/20 | 74.3 | 18 | log_Q, log_Q2, log_VP, log_VP2 | Q 0.217; Q2 0.00716; VP 1.05; VP2 6.3 |
| negative_3cmt_on_1cmt | disposition two_compartment | 200 | 19/20 | 20/20 | 1/20 | — | 13/20 | 4/20 | 46.5 | 0.00013 | log_Q, log_VP | Q 0.115; VP 0.471 |
| negative_3cmt_on_1cmt | disposition three_compartment | 400 | 17/20 | 17/20 | 0/20 | trust-region-collapsed 3 | 15/20 | 0/20 | 74.3 | 18 | log_Q, log_Q2, log_VP, log_VP2 | Q 0.217; Q2 0.00716; VP 1.05; VP2 6.3 |
| negative_3cmt_on_1cmt | disposition two_compartment | 400 | 19/20 | 20/20 | 1/20 | — | 13/20 | 4/20 | 46.5 | 0.00013 | log_Q, log_VP | Q 0.115; VP 0.471 |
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
| iv_truth_1cmt | 12 x 3 | 40% (8/20, ±20) | 100% (20/20, ±8) | 40% (8/20, ±20) | converged 1, metric_qualifies 10, no_flagged_laplace_block 1, uncertainty_qualified 12 | PositiveDefinite 10, RegularizedIndefinite 1, RegularizedRankDeficient 9 |
| iv_truth_1cmt | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iv_truth_1cmt | 24 x 3 | 75% (15/20, ±18) | 100% (20/20, ±8) | 75% (15/20, ±18) | converged 2, metric_qualifies 4, uncertainty_qualified 5 | PositiveDefinite 16, RegularizedRankDeficient 4 |
| iv_truth_1cmt | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iv_truth_1cmt | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iv_truth_2cmt | 12 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 4, expected_information_full_rank 20, metric_qualifies 13, uncertainty_qualified 20 | PositiveDefinite 7, RegularizedRankDeficient 13 |
| iv_truth_2cmt | 12 x 6 | 50% (10/20, ±20) | 75% (15/20, ±18) | 60% (12/20, ±20) | expected_information_full_rank 5, metric_qualifies 8, uncertainty_qualified 8 | PositiveDefinite 12, RegularizedRankDeficient 8 |
| iv_truth_2cmt | 24 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 1, expected_information_full_rank 20, metric_qualifies 13, uncertainty_qualified 20 | PositiveDefinite 7, RegularizedRankDeficient 13 |
| iv_truth_2cmt | 24 x 6 | 50% (10/20, ±20) | 80% (16/20, ±17) | 65% (13/20, ±19) | converged 2, expected_information_full_rank 4, metric_qualifies 7, uncertainty_qualified 7 | PositiveDefinite 13, RegularizedRankDeficient 7 |
| iv_truth_2cmt | 48 x 6 | 65% (13/20, ±19) | 95% (19/20, ±11) | 65% (13/20, ±19) | converged 1, expected_information_full_rank 1, metric_qualifies 7, uncertainty_qualified 7 | PositiveDefinite 13, RegularizedRankDeficient 7 |
| residual_truth_proportional | 12 x 3 | 95% (19/20, ±11) | 100% (20/20, ±8) | 95% (19/20, ±11) | uncertainty_qualified 1 | PositiveDefinite 20 |
| residual_truth_proportional | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| residual_truth_proportional | 24 x 3 | 90% (18/20, ±14) | 100% (20/20, ±8) | 90% (18/20, ±14) | converged 2, uncertainty_qualified 2 | PositiveDefinite 20 |
| residual_truth_proportional | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| residual_truth_proportional | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iiv_truth_no_ka | 12 x 3 | 50% (10/20, ±20) | 100% (20/20, ±8) | 50% (10/20, ±20) | metric_qualifies 10, uncertainty_qualified 10 | PositiveDefinite 10, RegularizedRankDeficient 10 |
| iiv_truth_no_ka | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iiv_truth_no_ka | 24 x 3 | 75% (15/20, ±18) | 100% (20/20, ±8) | 75% (15/20, ±18) | metric_qualifies 5, uncertainty_qualified 5 | PositiveDefinite 15, RegularizedRankDeficient 5 |
| iiv_truth_no_ka | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iiv_truth_no_ka | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| tiny_peripheral_sparse | 12 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 2, expected_information_full_rank 20, metric_qualifies 15, uncertainty_qualified 20 | PositiveDefinite 5, RegularizedIndefinite 1, RegularizedRankDeficient 13 |
| tiny_peripheral_sparse | 12 x 6 | 5% (1/20, ±11) | 5% (1/20, ±11) | 25% (5/20, ±18) | expected_information_full_rank 19, metric_qualifies 12, uncertainty_qualified 15 | PositiveDefinite 8, RegularizedRankDeficient 12 |
| tiny_peripheral_sparse | 24 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 2, expected_information_full_rank 20, metric_qualifies 10, uncertainty_qualified 20 | PositiveDefinite 10, RegularizedRankDeficient 10 |
| tiny_peripheral_sparse | 24 x 6 | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | converged 1, expected_information_full_rank 20, metric_qualifies 10, uncertainty_qualified 12 | PositiveDefinite 10, RegularizedRankDeficient 9 |
| tiny_peripheral_sparse | 48 x 6 | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | expected_information_full_rank 20, metric_qualifies 11, uncertainty_qualified 13 | PositiveDefinite 9, RegularizedRankDeficient 11 |
| negative_3cmt_on_1cmt | 12 x 3 | 55% (11/20, ±20) | 100% (20/20, ±8) | 55% (11/20, ±20) | metric_qualifies 7, uncertainty_qualified 9 | PositiveDefinite 13, RegularizedRankDeficient 7 |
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
| iv_truth_1cmt | 12 x 3 | CL | 4 | 20 | -0.0414 | 0.325 | 0.33 | 0.317 | 90% (18/20, ±14) |
| iv_truth_1cmt | 12 x 3 | V | 20 | 20 | -0.0557 | 1.89 | 1.94 | 1.68 | 85% (17/20, ±15) |
| iv_truth_1cmt | 12 x 6 | CL | 4 | 20 | -0.0174 | 0.321 | 0.329 | 0.328 | 100% (20/20, ±8) |
| iv_truth_1cmt | 12 x 6 | V | 20 | 20 | -0.195 | 1.78 | 1.82 | 1.76 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 3 | CL | 4 | 20 | 0.02 | 0.278 | 0.285 | 0.242 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 3 | V | 20 | 20 | 0.566 | 1.89 | 1.85 | 1.33 | 80% (16/20, ±17) |
| iv_truth_1cmt | 24 x 6 | CL | 4 | 20 | 0.0297 | 0.26 | 0.265 | 0.239 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 6 | V | 20 | 20 | 0.484 | 1.75 | 1.72 | 1.33 | 90% (18/20, ±14) |
| iv_truth_1cmt | 48 x 6 | CL | 4 | 20 | -0.00149 | 0.188 | 0.193 | 0.174 | 100% (20/20, ±8) |
| iv_truth_1cmt | 48 x 6 | V | 20 | 20 | 0.357 | 1.21 | 1.19 | 0.919 | 90% (18/20, ±14) |
| iv_truth_2cmt | 12 x 3 | CL | 1 | 20 | -0.0541 | 0.162 | 0.157 | 0.112 | 90% (18/20, ±14) |
| iv_truth_2cmt | 12 x 3 | V | 10 | 20 | -0.583 | 2.14 | 2.11 | 1.3 | 75% (15/20, ±18) |
| iv_truth_2cmt | 12 x 6 | CL | 1 | 20 | -0.0159 | 0.0883 | 0.0892 | 0.0869 | 90% (18/20, ±14) |
| iv_truth_2cmt | 12 x 6 | V | 10 | 20 | -0.0608 | 1.17 | 1.2 | 1.16 | 90% (18/20, ±14) |
| iv_truth_2cmt | 24 x 3 | CL | 1 | 20 | -0.0399 | 0.169 | 0.169 | 0.0997 | 95% (19/20, ±11) |
| iv_truth_2cmt | 24 x 3 | V | 10 | 20 | -0.583 | 1.56 | 1.48 | 1.4 | 75% (15/20, ±18) |
| iv_truth_2cmt | 24 x 6 | CL | 1 | 20 | 0.0138 | 0.0689 | 0.0693 | 0.0635 | 85% (17/20, ±15) |
| iv_truth_2cmt | 24 x 6 | V | 10 | 20 | -0.119 | 0.847 | 0.861 | 0.863 | 100% (20/20, ±8) |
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
| tiny_peripheral_sparse | 12 x 3 | CL | 4 | 20 | -0.467 | 1.13 | 1.06 | 0.985 | 90% (18/20, ±14) |
| tiny_peripheral_sparse | 12 x 3 | V | 20 | 20 | 0.543 | 4.17 | 4.24 | 1.87 | 60% (12/20, ±20) |
| tiny_peripheral_sparse | 12 x 6 | CL | 4 | 20 | -0.094 | 0.663 | 0.673 | 0.634 | 95% (19/20, ±11) |
| tiny_peripheral_sparse | 12 x 6 | V | 20 | 20 | -1.61 | 6.08 | 6.02 | 2.8 | 60% (12/20, ±20) |
| tiny_peripheral_sparse | 24 x 3 | CL | 4 | 20 | -0.372 | 0.946 | 0.892 | 0.6 | 90% (18/20, ±14) |
| tiny_peripheral_sparse | 24 x 3 | V | 20 | 20 | -1.24 | 3.82 | 3.71 | 2.19 | 85% (17/20, ±15) |
| tiny_peripheral_sparse | 24 x 6 | CL | 4 | 20 | -0.749 | 1.2 | 0.962 | 0.636 | 65% (13/20, ±19) |
| tiny_peripheral_sparse | 24 x 6 | V | 20 | 20 | 0.0725 | 2.61 | 2.68 | 1.74 | 85% (17/20, ±15) |
| tiny_peripheral_sparse | 48 x 6 | CL | 4 | 20 | -0.366 | 0.795 | 0.724 | 0.424 | 80% (16/20, ±17) |
| tiny_peripheral_sparse | 48 x 6 | V | 20 | 20 | 0.373 | 1.21 | 1.18 | 0.966 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 12 x 3 | CL | 4 | 20 | 0.0583 | 0.246 | 0.245 | 0.378 | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 3 | V | 20 | 20 | -0.793 | 1.96 | 1.84 | 1.67 | 85% (17/20, ±15) |
| negative_3cmt_on_1cmt | 12 x 6 | CL | 4 | 20 | 0.0371 | 0.254 | 0.258 | 0.357 | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | V | 20 | 20 | -0.6 | 1.81 | 1.75 | 1.65 | 85% (17/20, ±15) |
| negative_3cmt_on_1cmt | 24 x 3 | CL | 4 | 20 | -0.00565 | 0.286 | 0.294 | 0.267 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 24 x 3 | V | 20 | 20 | -0.638 | 1.22 | 1.07 | 1.22 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 24 x 6 | CL | 4 | 20 | -0.0188 | 0.256 | 0.262 | 0.257 | 95% (19/20, ±11) |
| negative_3cmt_on_1cmt | 24 x 6 | V | 20 | 20 | -0.596 | 1.18 | 1.05 | 1.19 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 48 x 6 | CL | 4 | 20 | 0.00659 | 0.135 | 0.139 | 0.178 | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | V | 20 | 20 | -0.301 | 0.514 | 0.428 | 0.895 | 100% (20/20, ±8) |
<!-- recovery:end -->

Every parameter of the truth (fixed effects, residual parameters, Omega cells) from the truth
candidate's own fit, since the fourth amendment: unconditional over planned replicates, with the
bias's Monte Carlo standard error, the mean width of the nominal 95% interval and, for a variance,
covariance or residual parameter, the replicates in which the fit's metric carried no information
on it or its boundary diagnostics reported it collapsed.

<!-- parameters:start -->
Not recorded: this report was made before the fourth amendment added it; the next full run carries it.
<!-- parameters:end -->

The same, conditional on a qualified uncertainty report (the coverage denominator is the
qualified count).

<!-- parameters_conditional:start -->
Not recorded: this report was made before the fourth amendment added it; the next full run carries it.
<!-- parameters_conditional:end -->

<!-- held_out:start -->
| Scenario | Subjects x samples | Truth candidate, mean held-out objective | Leader, mean held-out objective |
|---|---|---:|---:|
| iv_truth_1cmt | 12 x 3 | 34.066 | 24.096 |
| iv_truth_1cmt | 12 x 6 | 20.834 | 22.214 |
| iv_truth_1cmt | 24 x 3 | 24.423 | 23.441 |
| iv_truth_1cmt | 24 x 6 | -26.793 | -26.794 |
| iv_truth_1cmt | 48 x 6 | -82.251 | -82.251 |
| iv_truth_2cmt | 12 x 3 | 106.41 | — |
| iv_truth_2cmt | 12 x 6 | 84.255 | 106.14 |
| iv_truth_2cmt | 24 x 3 | 105.99 | — |
| iv_truth_2cmt | 24 x 6 | 115.23 | 112.83 |
| iv_truth_2cmt | 48 x 6 | 211.87 | 211.36 |
| residual_truth_proportional | 12 x 3 | 9.751 | 5.2054 |
| residual_truth_proportional | 12 x 6 | -41.462 | -40.232 |
| residual_truth_proportional | 24 x 3 | -20.608 | -23.005 |
| residual_truth_proportional | 24 x 6 | -115.97 | -114.17 |
| residual_truth_proportional | 48 x 6 | -240.11 | -242.19 |
| iiv_truth_no_ka | 12 x 3 | 27.522 | 95.298 |
| iiv_truth_no_ka | 12 x 6 | -0.50285 | 0.060124 |
| iiv_truth_no_ka | 24 x 3 | 7.8806 | 18.657 |
| iiv_truth_no_ka | 24 x 6 | -53.686 | -56.067 |
| iiv_truth_no_ka | 48 x 6 | -121.17 | -123.76 |
| tiny_peripheral_sparse | 12 x 3 | 50.132 | — |
| tiny_peripheral_sparse | 12 x 6 | 1.8623 | -32.717 |
| tiny_peripheral_sparse | 24 x 3 | 42.388 | — |
| tiny_peripheral_sparse | 24 x 6 | -26.654 | — |
| tiny_peripheral_sparse | 48 x 6 | -82.735 | — |
| negative_3cmt_on_1cmt | 12 x 3 | 29.594 | — |
| negative_3cmt_on_1cmt | 12 x 6 | 4.4928 | 6.5637 |
| negative_3cmt_on_1cmt | 24 x 3 | 23.346 | — |
| negative_3cmt_on_1cmt | 24 x 6 | -32.908 | -23.332 |
| negative_3cmt_on_1cmt | 48 x 6 | -80.826 | -78.959 |
<!-- held_out:end -->

The in-sample NPDE (labeled in-sample, never held-out) of the truth candidate and of the main
policy's leader, the mean of the per-replicate means and variances with their standard errors;
and the held-out agreement rates: the leader's summed held-out objective at most the truth
candidate's, and the fitted candidate with the lowest summed held-out objective being the truth.

<!-- predictive:start -->
Not recorded: this report was made before the fourth amendment added it; the next full run carries it.
<!-- predictive:end -->

## Proposals and the intended use

Proposal-level confusion against the truth tuple, per axis of the space and over replicates: a
preferred decision carries the truth's proposal (TP) or misses it (FN), and carries proposals the
truth does not (FP, distinct proposals); **false inclusion** is any FP; **overfit** and
**underfit** are a single preferred candidate that strictly nests the truth candidate, or is
strictly nested in it, by the frozen ledger's nesting; the last column is whether a preferred
decision holds the held-out best candidate. The duplicate-derivation rate is the derivations
beyond the first of every duplicate class over the tuples enumerated (the spaces here have none).

<!-- proposals:start -->
Not recorded: this report was made before the fourth amendment added it; the next full run carries it.
<!-- proposals:end -->

Each fixture declares an intended-use summary (`typical_concentration`: the typical subject's
prediction at the declared time after the declared dose, eta zero), simulated from the truth
package and from every fitted candidate's fitted package. The first table is the declaration and
the truth's own value; the second the truth candidate's fit's recovery of it; the third the
spread over each policy's retained set (the preferred unit, the leader and its alternatives, or
the indeterminate retained set): the ratio of the largest to the smallest retained prediction,
whether the truth's value lies within the retained envelope widened by the declared factor, and
how often the retained set is a single candidate, a point with no spread. A screening whose
retained set carries the truth's value is one whose indeterminacy a downstream decision can
use as evidence; a single preferred candidate whose point misses it is not.

<!-- intended_use:start -->
Not recorded: this report was made before the fourth amendment added it; the next full run carries it.
<!-- intended_use:end -->

## Established tools at commensurate points

The sixth amendment's external comparison (`just population-screening-external`, on demand),
reported only at shared semantic points and never as a parity claim. FeRx's exact one-node
Laplace objective (`laplace_exact_hessian_n1`, the harness of `validation/ferx/`) is evaluated
at every fitted candidate's own optimum on the campaign's own replicates and held to the
fixed-point gate's tolerance for a summed objective, with the pairwise margins the policy reads;
nlmixr2's FOCEI, a different estimator, refits every candidate from its starting values and the
likelihood-only rule on its objective is compared with the campaign's `objective_only/1` outcome
on the same replicate, every difference listed. Neither tool carries a transit-absorption kernel
at this port, so the transit scenario is excluded by name.

<!-- external:start -->
The external-comparison report (`just population-screening-external`) is not checked in.
<!-- external:end -->

<!-- evidence-tier: full -->
