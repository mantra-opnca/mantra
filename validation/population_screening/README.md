# Population screening campaign (issue #50)

The Tier-8 known-truth and deliberately ambiguous campaign of `mantra screen-models`
(`docs/model-screening.md`): simulated populations from declared truths, screened from a base
package over a declared candidate space, decided by the geometric research policy
`population_screening_policy/1` and its two baselines. The protocol and every limit were
committed before the first result (`PROTOCOL.md`, `protocol.json`); the maturity of every
screening report stays `research_fixture`.

`just population-screening` runs the smoke tier (five scenarios, 12 subjects x 4 samples, two
replicates) on every commit and writes `README.smoke.md`; `just population-screening-full` runs
the full tier on demand (six scenarios, five information levels, twenty replicates) and rewrites
this page. The study is `crates/mantra-screening/examples/population_screening_study.rs`; the
tables are rendered from `reports/study.json` by `validation/scripts/render_population_screening.py`
and the page is held to the report by `verify_population_screening.py`.

Every proportion below is over the planned replicates (a replicate whose screening failed is in
the denominator), with its count and the half-width of its Wilson 95% interval.

## Outcomes and recovery

Recovery: the preferred unit contains the truth tuple (or the declared class). False certainty:
preferred and the truth is not in it; in the ambiguous scenario, any single-candidate preference.
The leader margin is the leader's objective advantage over the runner-up, the leader separation
the smallest quadratic separation of predicted laws between the leader and another retained unit.

<!-- rates:start -->
<!-- rates:end -->

![rates](assets/population-screening.png)

## Preregistered limits

<!-- limits:start -->
<!-- limits:end -->

## Denominators and failures

<!-- counts:start -->
<!-- counts:end -->

## The truth candidate's own fit and the predictive evidence

Bias, RMSE and nominal 95% coverage (estimate +/- 1.96 reported SD) of CL and V from the truth
candidate's fit, unconditional over planned replicates (coverage's denominator is the planned
count, so a replicate with no qualified report counts as not covered). The held-out objective is
the sum over folds of the held-out subjects' marginal objective under each fold's training fit,
for the truth candidate and for the leader.

<!-- recovery:start -->
<!-- recovery:end -->

<!-- held_out:start -->
<!-- held_out:end -->
