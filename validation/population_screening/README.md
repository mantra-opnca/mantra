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
converged). `reports/study.json` is the run after that correction; the policy's thresholds and
the protocol's limits did not change.

## Findings of the full campaign

The campaign is a negative result for the geometric policy as preregistered, and it is kept: 69
of the 90 limits are met, as many as in the run before, with the two-compartment scenario's
limits now met by the geometric policy and the ambiguous scenario's now failed by it. The second
full run added the "Was the truth candidate itself admissible?" table below, which separates the
causes the first write-up ran together; the third corrected two rules of the v1 stability
treatment (`reports/study_b2161dbd.json` is the run before that correction) and moved exactly
the cells those rules had been deciding.

- **The truth candidate was often not admissible under the policy's own gates.** The
  two-compartment truth never passes them at three samples per subject (its expected information
  at the fitted point is not of full numerical rank under that schedule and its observed-Hessian
  metric is rank-deficient) and passes them in 50 to 65% of the six-sample replicates. The
  one-compartment truth passes in 40 to 75% of the three-sample replicates (its 2 x 2 Omega goes
  to a boundary: a fitted correlation of -1 between the CL and V effects) and in every six-sample
  replicate; the proportional-error truth in 90 to 100%; the Ka-without-IIV truth in 50 to 75% at
  three samples and 100% at six. The tiny-peripheral truth is never admissible, as the generator
  declared.
- **Where the two-compartment truth was admissible, the geometric policy prefers it.** At
  12 x 6, 24 x 6 and 48 x 6 the truth passes every gate in 10, 10 and 13 of 20 replicates and is
  preferred in 7, 8 and 12 of them (recovery 35%, 40% and 60%) with no false certainty; the
  scenario's six limits for the geometric policy are met, the recovery floor at 48 x 6 exactly
  (0.60 against 0.60). The admissible replicates it does not prefer are `stability_transition`
  in 3, 2 and 1: a subject-fold arm whose training refit of the truth did not converge within
  the 40-iteration budget and so fails the convergence gate within the margin of the
  one-compartment fit. In the second run the same cells were indeterminate in 10, 10 and 13
  because the leave-one-proposal-out arm that removes the leader's own proposal was counted; it
  is now reported as omitting the leading unit and never counted. At three samples nothing is
  preferred, since the truth is never admissible there.
- **The ambiguous scenario is false certainty for the geometric policy, which the defective
  arm rule had been hiding.** The policy prefers the declared class `flat_disposition` in 6, 17,
  11, 19 and 20 of 20 replicates, every time with the one-compartment candidate as the class's
  only passing member: the two-compartment member is within the margin of it (in 67 of the 73)
  and gated by its rank-deficient expected information, but a gated member of the leading unit
  never blocks, where the same candidate outside the class would make the decision indeterminate
  with `rank_deficient_information`. The protocol scores a preference whose passing members are
  one candidate as false certainty (30 to 100%, against a ceiling of 0.10), and
  class-or-indeterminate is 0% at the highest information. In the second run every one of those
  preferences was turned indeterminate by the omitted arms (both leave-one-proposal-out arms
  remove a member of the class), which is why the first write-up read this scenario as a
  success. The class rule, a unit preferred on the strength of whichever members pass, is a v1
  semantic rather than a defect of an arm; a v2 would let a gated member of the leading class
  block like any other candidate within the margin, or prefer a class only where every member
  passes.
- **Where the truth was admissible in a nested space, the superset blocked.** In `iv_truth_1cmt`
  and `iiv_truth_no_ka` at six samples the superset candidate (a peripheral the data do not
  inform, a random effect with no variance) sits within `3.84` of the leader and fails the rank
  gate or the uncertainty qualification, which the policy counts as a reason not to decide rather
  than as evidence for the simpler model. Where both candidates pass (`residual_truth_proportional`)
  the leader is a plausible alternative, never preferred: the proportional and combined fits are
  within the margin of each other, and no stability arm moves anything there. The geometric
  policy prefers nothing in any replicate of these three scenarios or of the negative challenge
  and is indeterminate in 95 to 100% of every cell of `iv_truth_1cmt`, `iiv_truth_no_ka` and
  `negative_3cmt_on_1cmt`; the correction of the arm rules changed none of these decisions.
- `objective_only/1` recovers the separated two-compartment truth (70% at 12 x 3 rising to 95%
  at 48 x 6) with no false certainty there, and never recovers a truth that is the simpler of
  two nested candidates (0 to 15% on `iv_truth_1cmt`): a superset model is never behind its
  subset by an objective margin. On the ambiguous `tiny_peripheral_sparse` it prefers a single
  candidate in 25 to 55% of replicates, false certainty by the generator's declaration.
- `condition_eigenvalue_only/1` recovers the one-compartment truth in every replicate (the
  superset's expected information is rank-deficient there) and is falsely certain in 95 to 100%
  of the ambiguous scenario's replicates and in 100% of `iv_truth_2cmt` at 12 x 3, where the
  two-compartment truth's own expected information is rank-deficient under the sparse schedule.
- The negative challenge holds for every policy: no policy prefers the three-compartment
  candidate in any replicate.

What this says: at three samples per subject the designs do not make the richer truths
admissible under gates this strict, which the campaign records per cell; where a separated truth
is admissible the geometric policy prefers it and is never falsely certain about it; it cannot
prefer a simpler model over a superset it cannot reject by likelihood alone, and its class rule
turns a declared equivalence into a single-member preference. The limits of `protocol.json`
stay as committed and are not all met; the remaining changes (a superset's rank-deficient or
unqualified block supports the simpler candidate; a margin on nested pairs; a gated member of the
leading class blocks) are a new policy version to be preregistered beside this one. The maturity
of every screening report stays `research_fixture`.

## Outcomes and recovery

Recovery: the preferred unit contains the truth tuple (or the declared class). False certainty:
preferred and the truth is not in it; in the ambiguous scenario, any single-candidate preference.
The leader margin is the leader's objective advantage over the runner-up, the leader separation
the smallest quadratic separation of predicted laws between the leader and another retained unit.

<!-- rates:start -->
| Scenario | Subjects x samples | Policy | Preferred | Plausible alternatives | Indeterminate | Recovery | False certainty | Mean leader margin | Mean leader separation |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 3 | objective only | 10% (2/20, ±14) | 60% (12/20, ±20) | 30% (6/20, ±19) | 0% (0/20, ±8) | 10% (2/20, ±14) | 0.824 | — |
| iv_truth_1cmt | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 6 | objective only | 5% (1/20, ±11) | 45% (9/20, ±20) | 50% (10/20, ±20) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0.397 | — |
| iv_truth_1cmt | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 3 | objective only | 5% (1/20, ±11) | 45% (9/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0.885 | — |
| iv_truth_1cmt | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 6 | objective only | 15% (3/20, ±15) | 65% (13/20, ±19) | 20% (4/20, ±17) | 15% (3/20, ±15) | 0% (0/20, ±8) | 0.262 | — |
| iv_truth_1cmt | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 48 x 6 | objective only | 5% (1/20, ±11) | 45% (9/20, ±20) | 50% (10/20, ±20) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0.101 | — |
| iv_truth_1cmt | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 3 | objective only | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | 10.5 | — |
| iv_truth_2cmt | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 6 | geometric v1 | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | 34.2 | 29.7 |
| iv_truth_2cmt | 12 x 6 | objective only | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 29.3 | — |
| iv_truth_2cmt | 12 x 6 | rank only | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | — | — |
| iv_truth_2cmt | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 24 x 3 | objective only | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 85% (17/20, ±15) | 0% (0/20, ±8) | 18.9 | — |
| iv_truth_2cmt | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| iv_truth_2cmt | 24 x 6 | geometric v1 | 40% (8/20, ±20) | 0% (0/20, ±8) | 60% (12/20, ±20) | 40% (8/20, ±20) | 0% (0/20, ±8) | 60.4 | 58.5 |
| iv_truth_2cmt | 24 x 6 | objective only | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 85% (17/20, ±15) | 0% (0/20, ±8) | 59.3 | — |
| iv_truth_2cmt | 24 x 6 | rank only | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 0% (0/20, ±8) | 20% (4/20, ±17) | — | — |
| iv_truth_2cmt | 48 x 6 | geometric v1 | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | 116 | 115 |
| iv_truth_2cmt | 48 x 6 | objective only | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 117 | — |
| iv_truth_2cmt | 48 x 6 | rank only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | — | — |
| residual_truth_proportional | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 10.5 | 6.53 |
| residual_truth_proportional | 12 x 3 | objective only | 10% (2/20, ±14) | 80% (16/20, ±17) | 10% (2/20, ±14) | 5% (1/20, ±11) | 5% (1/20, ±11) | 1.81 | — |
| residual_truth_proportional | 12 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 43.7 | 5.22 |
| residual_truth_proportional | 12 x 6 | objective only | 0% (0/20, ±8) | 80% (16/20, ±17) | 20% (4/20, ±17) | 0% (0/20, ±8) | 0% (0/20, ±8) | 13.4 | — |
| residual_truth_proportional | 12 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 24.3 | 5.66 |
| residual_truth_proportional | 24 x 3 | objective only | 10% (2/20, ±14) | 55% (11/20, ±20) | 35% (7/20, ±19) | 5% (1/20, ±11) | 5% (1/20, ±11) | 13.6 | — |
| residual_truth_proportional | 24 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 88.4 | 6.96 |
| residual_truth_proportional | 24 x 6 | objective only | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0% (0/20, ±8) | 15.3 | — |
| residual_truth_proportional | 24 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 0% (0/20, ±8) | 209 | 9.23 |
| residual_truth_proportional | 48 x 6 | objective only | 0% (0/20, ±8) | 85% (17/20, ±15) | 15% (3/20, ±15) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40 | — |
| residual_truth_proportional | 48 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.358 | 0.798 |
| iiv_truth_no_ka | 12 x 3 | objective only | 15% (3/20, ±15) | 50% (10/20, ±20) | 35% (7/20, ±19) | 15% (3/20, ±15) | 0% (0/20, ±8) | 1.92 | — |
| iiv_truth_no_ka | 12 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 1.51 | 0.212 |
| iiv_truth_no_ka | 12 x 6 | objective only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 1.22 | — |
| iiv_truth_no_ka | 12 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 3 | objective only | 10% (2/20, ±14) | 55% (11/20, ±20) | 35% (7/20, ±19) | 10% (2/20, ±14) | 0% (0/20, ±8) | 1.36 | — |
| iiv_truth_no_ka | 24 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 2.06 | 0.228 |
| iiv_truth_no_ka | 24 x 6 | objective only | 15% (3/20, ±15) | 70% (14/20, ±19) | 15% (3/20, ±15) | 10% (2/20, ±14) | 5% (1/20, ±11) | 1.03 | — |
| iiv_truth_no_ka | 24 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 1.35 | 0.148 |
| iiv_truth_no_ka | 48 x 6 | objective only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 1.27 | — |
| iiv_truth_no_ka | 48 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 3 | geometric v1 | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | — | — |
| tiny_peripheral_sparse | 12 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 75% (15/20, ±18) | 25% (5/20, ±18) | — | — |
| tiny_peripheral_sparse | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 6 | geometric v1 | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 0% (0/20, ±8) | 85% (17/20, ±15) | — | — |
| tiny_peripheral_sparse | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 40% (8/20, ±20) | — | — |
| tiny_peripheral_sparse | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | — | — |
| tiny_peripheral_sparse | 24 x 3 | geometric v1 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0% (0/20, ±8) | 55% (11/20, ±20) | — | — |
| tiny_peripheral_sparse | 24 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 30% (6/20, ±19) | — | — |
| tiny_peripheral_sparse | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 6 | geometric v1 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | — | — |
| tiny_peripheral_sparse | 24 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | — | — |
| tiny_peripheral_sparse | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 40% (8/20, ±20) | — | — |
| tiny_peripheral_sparse | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | objective only | 0% (0/20, ±8) | 15% (3/20, ±15) | 85% (17/20, ±15) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.392 | — |
| negative_3cmt_on_1cmt | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | objective only | 0% (0/20, ±8) | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.611 | — |
| negative_3cmt_on_1cmt | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | objective only | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.57 | — |
| negative_3cmt_on_1cmt | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | objective only | 0% (0/20, ±8) | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.681 | — |
| negative_3cmt_on_1cmt | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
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
| iv_truth_2cmt | geometric v1 | false indeterminacy ceiling at highest information | 0.5 | 0.4 | 0.2 | met |
| iv_truth_2cmt | geometric v1 | recovery floor at highest information | 0.6 | 0.6 | 0.2 | met |
| iv_truth_2cmt | geometric v1 | paired information recovery does not fall | -0.197 | 0.6 | 0.2 | met |
| iv_truth_2cmt | geometric v1 | paired information indeterminacy does not rise | 1.2 | 0.4 | 0.2 | met |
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
| tiny_peripheral_sparse | objective only | class or indeterminate floor | 0.8 | 0.6 | 0.2 | **not met** |
| tiny_peripheral_sparse | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| tiny_peripheral_sparse | objective only | false certainty ceiling | 0.1 | 0.55 | 0.2 | **not met** |
| tiny_peripheral_sparse | rank only | class or indeterminate floor | 0.8 | 0 | 0.081 | **not met** |
| tiny_peripheral_sparse | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| tiny_peripheral_sparse | rank only | false certainty ceiling | 0.1 | 1 | 0.081 | **not met** |
| negative_3cmt_on_1cmt | geometric v1 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| negative_3cmt_on_1cmt | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | geometric v1 | three compartment preferred ceiling | 0.05 | 0 | 0.081 | met |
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
| iv_truth_1cmt | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 90% (18/20, ±14) | 40% (8/20, ±20) | 0.45 | predictive_simulation 2 |
| iv_truth_1cmt | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 1.1 | predictive_simulation 4 |
| iv_truth_1cmt | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 75% (15/20, ±18) | 0.8 | predictive_simulation 2 |
| iv_truth_1cmt | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 1.3 | predictive_simulation 6 |
| iv_truth_1cmt | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 1.2 | predictive_simulation 4 |
| iv_truth_2cmt | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 85% (17/20, ±15) | 0% (0/20, ±8) | 0.75 | — |
| iv_truth_2cmt | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 60% (12/20, ±20) | 0.25 | — |
| iv_truth_2cmt | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 90% (18/20, ±14) | 0% (0/20, ±8) | 0.85 | — |
| iv_truth_2cmt | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 60% (12/20, ±20) | 0.3 | — |
| iv_truth_2cmt | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 65% (13/20, ±19) | 0.2 | — |
| residual_truth_proportional | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 95% (19/20, ±11) | 1.6 | — |
| residual_truth_proportional | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 1.8 | — |
| residual_truth_proportional | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 90% (18/20, ±14) | 1.9 | — |
| residual_truth_proportional | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 1.8 | — |
| residual_truth_proportional | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 95% (19/20, ±11) | 1.6 | — |
| iiv_truth_no_ka | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 50% (10/20, ±20) | 0.6 | — |
| iiv_truth_no_ka | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 1.4 | — |
| iiv_truth_no_ka | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 75% (15/20, ±18) | 1 | — |
| iiv_truth_no_ka | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 1.4 | — |
| iiv_truth_no_ka | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 1.4 | — |
| tiny_peripheral_sparse | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 85% (17/20, ±15) | 0% (0/20, ±8) | 0.1 | predictive_simulation 2 |
| tiny_peripheral_sparse | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 60% (12/20, ±20) | 20% (4/20, ±17) | 0.1 | predictive_simulation 10 |
| tiny_peripheral_sparse | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 75% (15/20, ±18) | 0% (0/20, ±8) | 0.15 | — |
| tiny_peripheral_sparse | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 45% (9/20, ±20) | 20% (4/20, ±17) | 0.05 | predictive_simulation 10 |
| tiny_peripheral_sparse | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 60% (12/20, ±20) | 5% (1/20, ±11) | 0 | — |
| negative_3cmt_on_1cmt | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 50% (10/20, ±20) | 0 | predictive_simulation 11 |
| negative_3cmt_on_1cmt | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.15 | predictive_simulation 17, uncertainty_estimation 1 |
| negative_3cmt_on_1cmt | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 85% (17/20, ±15) | 0 | predictive_simulation 19 |
| negative_3cmt_on_1cmt | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.35 | predictive_simulation 12, uncertainty_estimation 5 |
| negative_3cmt_on_1cmt | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.65 | predictive_simulation 18, uncertainty_estimation 1 |
<!-- counts:end -->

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
| iv_truth_1cmt | 12 x 3 | 44.747 | — |
| iv_truth_1cmt | 12 x 6 | -0.86962 | — |
| iv_truth_1cmt | 24 x 3 | 20.54 | — |
| iv_truth_1cmt | 24 x 6 | -32.185 | — |
| iv_truth_1cmt | 48 x 6 | -83.59 | — |
| iv_truth_2cmt | 12 x 3 | 111.32 | — |
| iv_truth_2cmt | 12 x 6 | 80.876 | 80.197 |
| iv_truth_2cmt | 24 x 3 | 132.99 | — |
| iv_truth_2cmt | 24 x 6 | 115 | 115.22 |
| iv_truth_2cmt | 48 x 6 | 209.46 | 208.76 |
| residual_truth_proportional | 12 x 3 | 9.9075 | 17.95 |
| residual_truth_proportional | 12 x 6 | -18.734 | -47.318 |
| residual_truth_proportional | 24 x 3 | -16.487 | -16.865 |
| residual_truth_proportional | 24 x 6 | -117.74 | -109.35 |
| residual_truth_proportional | 48 x 6 | -240.79 | -234.21 |
| iiv_truth_no_ka | 12 x 3 | 32.561 | — |
| iiv_truth_no_ka | 12 x 6 | 11.73 | — |
| iiv_truth_no_ka | 24 x 3 | -0.43781 | — |
| iiv_truth_no_ka | 24 x 6 | -54.565 | -48.63 |
| iiv_truth_no_ka | 48 x 6 | -121.18 | — |
| tiny_peripheral_sparse | 12 x 3 | 135.94 | 35.014 |
| tiny_peripheral_sparse | 12 x 6 | 26.543 | -3.9125 |
| tiny_peripheral_sparse | 24 x 3 | 36.594 | 36.076 |
| tiny_peripheral_sparse | 24 x 6 | -31.844 | -35.296 |
| tiny_peripheral_sparse | 48 x 6 | -78.171 | -82.2 |
| negative_3cmt_on_1cmt | 12 x 3 | 27.618 | — |
| negative_3cmt_on_1cmt | 12 x 6 | -1.2187 | — |
| negative_3cmt_on_1cmt | 24 x 3 | 27.29 | — |
| negative_3cmt_on_1cmt | 24 x 6 | -32.243 | — |
| negative_3cmt_on_1cmt | 48 x 6 | -76.786 | — |
<!-- held_out:end -->

<!-- evidence-tier: full -->
