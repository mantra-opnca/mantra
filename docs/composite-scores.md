# Composite item scores

Issue #422. Many clinical endpoints are composite scores: sums or other functions of many items,
each of them a model endpoint of its own (an item response model, `examples/models/irt-adas-cog-reduced`).
MANTRA models the items and never the total as an endpoint, so every analysis of the total is a
function of the items' laws. This page states what that function is in each place it is computed:
the score definition, scoring assessments, the expected score and its law, derived metrics,
predictive checks and decisions.

## The score definition

`mantra.score-definition/v1alpha1` (`mantra_model::score_definition`, `schemas/score-definition.schema.json`)
is an analysis artifact beside the model. It names the model's endpoints and never changes the
model hash or becomes a likelihood endpoint. It declares:

- **items**: each one is an endpoint, plus the score of every category the endpoint's law can put
  mass on. The map kinds are `identity`, `reverse` (`min + max - value`) and `table` (any score,
  fractional or skipping). A category the law can produce but the map does not declare is refused
  by name. It is never scored as zero.
- **nodes**: a closed, typed DAG over the items. The node kinds are `sum` (weights and an offset;
  a subscale is a sum that another node reads), `product`, `piecewise` (a comparison of an item or
  node with a threshold) and `constant`. There is no expression language and no callback.
- **output**: the node or item whose value is the score.
- **support**: the instrument's declared `lattice` or `bounded` support. Compilation proves what it
  can and refuses a definition whose proven support leaves the declared one. The proof is every
  value where the score is affine, or where the joint categories enumerate within
  `SUPPORT_ENUMERATION_LIMIT`; otherwise it is conservative interval bounds.
- **assessment**: `same_time`. A subject's item records at one time form one assessment. A second
  record of an item at that time is refused, naming both source rows.
- **incomplete**: `non_evaluable` is the default. With `prorate {minimum_answered}`, an affine
  score whose coefficients are all positive is rescaled over the answered items, and the result is
  named `prorated` everywhere it appears.

Each compiled definition carries a digest (`score_digest`), and every result that reads a score
names its id and digest. An unknown or repeated id, a cycle, an empty map, a non-finite weight or
a support that cannot hold is refused by name, each problem listed.

## Scoring assessments: `mantra score`

`mantra score MODEL EVENTS --definition D [--fit F] [--simulation S]` writes
`mantra.composite-score-report/v1alpha1`. Each assessment carries its status (`complete`,
`prorated` or `non_evaluable`), its score, and every item in declared order with its source row,
recorded category and record state. The record states are `missing`, `censored`, `excluded`,
`failed` (a simulated record with no value) and `absent` (no record at that time). An aggregate
record is refused: an item is one subject's category. A non-evaluable assessment is kept and
counted. It is never dropped.

- Without `--simulation`, the observed assessments are scored. They carry no expected score: an
  expectation needs a declared conditioning, which a derived-metric request states.
- With `--simulation`, each replicate's assessments are scored from the categories that replicate
  drew. Nothing is drawn again, so the items' streams are unchanged. When the simulation used one
  set of parameters on a single-level plan, each assessment also carries
  `E[T | the replicate's effects]` from its items' predictions. The report says why where it does
  not, in `expected_unavailable`:
  - a simulation with parameter uncertainty, a posterior predictive simulation or a FREM
    simulation: the replicate's parameters are not the model's;
  - occasion, period or group effects: a record's law depends on more than the subject's effects.
- A failed subject-replicate stays in `failures`.

## The law of a score

`mantra_engine::composite_score` builds the law of the score given the arguments that make the items
conditionally independent (the subject's effects and each item's prediction):

- **each item's law** is its own enumerated mass function, mapped onto its declared categories. A
  continuous item law is refused.
- **an affine score** has an exact law: a convolution of its scaled item laws, as a dynamic
  programme over the values the partial sums take. Its mean is the sum of the item means. No joint
  outcome is enumerated.
- **any other score** has the exact enumeration of joint outcomes within the request's
  `enumeration_limit`, or with `monte_carlo {draws, seed}` declared, a keyed Monte Carlo estimate
  of the same law. That result is named: its basis is `monte_carlo_score_law`, and the report's
  `termination_reason` says so. Past the limit, with no estimator declared, the score is refused by
  name.
- **the plug-in** `g(E[s_1], ..., E[s_J])` is never computed. For a score that is not affine it is
  a different quantity from `E[g(s)]`. So is `1[E[T] >= c]` from `P(T >= c)`, for every score.
- **derivatives**: the derivatives of the mean and of a tail probability with respect to each
  item's prediction and residual parameters (cutpoints, mixture weights) are exact. Each
  category's mass is `exp(-nll)`, differentiated by forward AD of the item's own likelihood. A
  pathwise derivative of a realised (drawn) score does not exist and is not offered.

`ordered_logistic` declares its exact mean, `1 + sum_k expit(eta - c_k)`, so the plain prediction
diagnostics of an ordered item read its expectation and not its linear predictor
(`docs/likelihood-library.md`).

## Derived metrics: a composite target

A `mantra.derived-metric-request/v1alpha3` may name `"target": {"composite": DEFINITION}` in place
of an endpoint (`docs/derived-metrics.md`). Versions `v1alpha1` and `v1alpha2` are read as before
and refuse a composite target by name. A score is defined at assessment times, so the following
are refused by name:

- a `continuous_prediction` trajectory;
- a periodic regimen;
- decision seeds;
- items whose law is a hidden Markov chain, an observed lag, an aggregate or a clock reading.

On a schedule:

- `sampled_prediction` reduces `E[T(t) | effects]` from the score's law.
- `observed_outcome` draws every item from its law on the realisation's keyed noise stream and
  reduces the realised score. A censored item would make the score unknown, so an observed outcome
  with censoring is refused.
- `probability_of_condition` is the score law's exact tail. On a series that is an
  `absolute_change_from_reference` to a `trajectory_value`, it is the exact law of the realised
  change, a responder probability: baseline and follow-up are scored under the same effects and
  are independent given them. It is never the indicator of the expected change crossing the
  threshold. The irt-adas-cog-reduced example shows the gap:
  - the typical subject's expected total changes by 2.68 points over three years, so a threshold
    on the expected change says the subject does not worsen by 3;
  - the exact probability of worsening by 3 points or more is 0.54 (`expected/expected-total.json`).

The `typical`, `population`, parameter-uncertainty and `individual` populations work as for an
endpoint. A population summary therefore mixes per-realisation laws over effect draws, never
convolving population-marginal item laws.

## Predictive checks: scores in a derived-metric VPC

A `mantra.derived-metric-vpc-request/v1alpha2` may declare `scores`. Each score id then becomes an
endpoint name that the `derived` blocks and views read (`docs/vpc.md`). Every series, metric and
view works as it does for an endpoint's visits:

- totals by visit;
- change from baseline;
- threshold proportions and responder shares;
- floor and ceiling shares, through a condition at the support's bounds;
- quantiles over subjects. Lattice ties are kept as the score's own values.

The observed side scores the recorded categories. Each replicate scores the categories it drew,
which matches Ueckert et al. (2014), whose simulated item responses "are summed back to the total
score". A non-evaluable assessment is a missing visit on its side, and the summary notes count
them per score. The following are refused:

- a score id that is an endpoint id;
- a score read as an event time;
- `scores` in a `v1alpha1` request.

An expected-score band is not drawn. The expected score is a different quantity from the drawn
score that the check compares, so it belongs in a different check.

## Decisions

A decision criterion's metric may take a composite target (`docs/decision-analysis.md`).

- Under `observed_outcome`, a criterion reduces realised scores, `E[L(T)]`.
- Under `sampled_prediction`, it reduces expected scores.
- A smooth responder criterion is `metric_summary` of `probability_of_condition`, the exact tail.
- `indicator_rate` of a `condition_at_time` on expected scores is the rate of subjects whose
  expected score clears the threshold. It is a different number, and the test
  `crates/mantra-design/tests/composite_criteria.rs` holds the two apart.
- Decision gradients are not built for a composite score. A candidate search uses enumeration or
  scans.

## Evidence

- `crates/mantra-reference/src/composite_score.rs`: an independent oracle that enumerates the
  joint item outcomes by hand.
- `crates/mantra-engine/tests/composite_score.rs` and `composite_derived_metrics.rs`: laws, means,
  tails and derivatives against the oracle and finite differences. Also:
  - the plug-in failing `E[g] != g(E)`;
  - observed-outcome lattice values;
  - each refusal by name;
  - simulation scoring with missing items and duplicate records.
- `crates/mantra-predictive-check/tests/composite_vpc.rs`: every observed and replicate statistic
  recomputed by hand from the records.
- `crates/mantra-design/tests/composite_criteria.rs`: decision criteria on the ordinal example.
- `validation/composite_scores/`: the evidence study.
- `examples/models/irt-adas-cog-reduced`: the scored assessments, the expected-total profile and
  the total-score VPC.

## References

- Ueckert S, Plan EL, Ito K, Karlsson MO, Corrigan B, Hooker AC. Improved utilization of ADAS-cog
  assessment data through item response theory based pharmacometric modeling. Pharm Res.
  2014;31(8):2152-2165.
- Ueckert S. Modeling composite assessment data using item response theory. CPT Pharmacometrics
  Syst Pharmacol. 2018;7(4):205-218.
