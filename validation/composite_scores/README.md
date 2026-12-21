# Composite item scores (issue #422)

A composite score is a function of many item endpoints. MANTRA models the items and computes
every analysis of the score from the items' laws (`docs/composite-scores.md`). This study holds
those computations to an independent oracle on the item response example
`examples/models/irt-adas-cog-reduced` and its reduced total (`score-definition.json`):

- four binary items, one point each;
- two ordered items whose categories 1 to 4 score 0 to 3, for a total from 0 to 10;
- one latent disability `D_i(t) = ETA_D0 + (SLOPE + ETA_S) t`.

`validation/scripts/composite_scores_evidence.py` runs the release binary and writes
`reports/composite_scores.json`. The oracle is written in the script:

- each item's law comes from the model's parameters: `expit(A_j (D - B_j))` for a binary item,
  proportional odds on `A_j D` with cut points `c1, c1 + d2, c1 + d2 + d3` for an ordered one;
- each score's law comes from enumerating every joint outcome of the items, or from a
  convolution in the scale design;
- each score is evaluated by walking the definition's DAG.

It shares no code with the engine. The script fails if any statement below stops holding. The
tables are rendered from the report by `validation/scripts/render_composite_scores.py`, and the
figure by `validation/scripts/plot_composite_scores.py`.

![The typical subject's total: its exact law at baseline and year 3, the law of its change, and a nonlinear score's expectation against its plug-in](assets/composite_scores.png)

## The total, its change and a responder probability

`mantra metrics` is run with a composite target on the typical subject (`fixtures/total_profile.derived-metric-request.json`).
Every expected value agrees with the oracle within a relative `1e-12`. The total is affine, so
its expectation equals the sum of the items' expected scores, as the last column shows:

<!-- total:start -->
| time (years) | E[total], MANTRA | E[total], oracle | E[change], MANTRA | sum of E[item score] |
|---:|---:|---:|---:|---:|
| 0 | 3.498968388 | 3.498968388 | 0 | 3.498968388 |
| 1 | 4.394962292 | 4.394962292 | 0.8959939047 | 4.394962292 |
| 2 | 5.308465695 | 5.308465695 | 1.809497307 | 5.308465695 |
| 3 | 6.174231271 | 6.174231271 | 2.675262883 | 6.174231271 |
<!-- total:end -->

A tail is a different matter. A responder probability is the law's exact tail; for a change from
baseline, it is the joint law of the two visits, which are independent given the effects. A
threshold on the expected value gives the wrong answer:

<!-- tails:start -->
| quantity at year 3 | MANTRA | oracle | plug-in reading |
|---|---:|---:|---:|
| P(change from baseline >= 3) | 0.5394488874 | 0.5394488874 | 1[E[change] >= 3] = 0 |
| P(total >= 6) | 0.6563563426 | 0.6563563426 | 1[E[total] >= 6] = 1 |
<!-- tails:end -->

## A nonlinear score

The binary subscale times the total (`fixtures/interaction.score-definition.json`) is not affine,
and its two factors share the binary items. Its law therefore comes from enumerating all 256 joint
outcomes, and its expectation differs from the score of the items' expectations, `g(E[items])`.
The plug-in is never computed by MANTRA: the column below is the oracle's, shown for contrast.

The declared Monte Carlo estimate (`monte_carlo`, 20,000 draws, keyed) appears in the next
column. It is named `monte_carlo_score_law` in the report's basis and termination reason, and `z`
is its distance from the exact value in standard errors.

<!-- nonlinear:start -->
| time (years) | E[g], MANTRA | E[g], oracle | g(E[items]) | Monte Carlo | z |
|---:|---:|---:|---:|---:|---:|
| 0 | 6.869062915 | 6.869062915 | 6.00794 | 6.92665 | 1.43 |
| 1 | 10.3449128 | 10.3449128 | 9.46511 | 10.3484 | 0.07 |
| 2 | 14.51746298 | 14.51746298 | 13.7004 | 14.5505 | 0.58 |
| 3 | 18.92121248 | 18.92121248 | 18.2307 | 18.9654 | 0.73 |
<!-- nonlinear:end -->

Past an enumeration limit of 10, with no estimator declared, the score is refused by name:

<!-- nonlinear-refusal:start -->
```text
numerical failure: subject s01 failed derived-metric evaluation: unsupported feature: score `INTERACTION` is not affine and has 256 joint item outcomes, past the enumeration limit of 10; declare a Monte Carlo estimate of its law (a composite target's `monte_carlo`, its draws and seed) or raise `enumeration_limit` (hint: pass --capture-failures to record the failure in the report instead)
```
<!-- nonlinear-refusal:end -->

## A simulation scored

`mantra score --simulation` is run on 20 replicates of the example. The oracle recomputes each
assessment's total from the categories the replicate drew. It also recomputes the expected total
from the replicate's effects (the `eta` of its records):

<!-- simulation:start -->
2400 assessments (20 replicates, seed 422): 0 differ from the oracle's total or expected total.
<!-- simulation:end -->

## Adversarial records

Each case edits one record of the example's events. An unanswered item makes its assessment
non-evaluable: the assessment is kept, counted and named with the item's state, unless proration
is declared. A record that cannot be scored is refused, naming the record.

<!-- adversarial:start -->
| record | outcome | holds |
|---|---|---|
| missing | non_evaluable, item state missing | yes |
| excluded | non_evaluable, item state excluded | yes |
| censored | non_evaluable, item state censored | yes |
| prorated (minimum 5 answered) | prorated, 10.8 = 9 x 6/5 | yes |
| a second record of an item at one time | refused: validation error: subject s01: score `TOTAL`: item `cmd` has two records at time 0 (source rows 2 and 99999); an assessment reads one record per item | yes |
| a value outside an item's categories | refused: validation error: subject s01: item `lng` (endpoint `LNG`) has the value 7, which is not one of its declared categories (1, 2, 3, 4) | yes |
<!-- adversarial:end -->

## Thread invariance

Three results are each run at 1, 2 and 8 threads:

- the realised-score metrics (`observed_outcome`, 50 noise draws per subject);
- the 20-replicate simulation;
- its scores.

The digests below leave out only the run record's `threads` field:

<!-- invariance:start -->
| result | 1 thread | 2 threads | 8 threads |
|---|---|---|---|
| observed_outcome_metrics | a0f92841e30dad7f | a0f92841e30dad7f | a0f92841e30dad7f |
| simulation | 16379dc666e5162c | 16379dc666e5162c | 16379dc666e5162c |
| scores | e81041f787ef5b5c | e81041f787ef5b5c | e81041f787ef5b5c |

Identical: yes.
<!-- invariance:end -->

## Scale

The example's items are copied into a model with 300 item endpoints, and an affine total is
scored over them. Its law is the exact convolution of the 300 item laws, so the number of joint
outcomes does not matter. The oracle convolves the same laws in its own code. The same total,
squared, is not affine, and it is refused with its order of magnitude stated, never a saturated
count:

<!-- scale:start -->
300 items, support 0 to 500, about 10^120.4 joint outcomes.

|  | MANTRA | oracle |
|---|---:|---:|
| E[total] at year 3 | 308.711563525 | 308.711563525 |
| P(total >= 309) | 0.50800904952 | 0.50800904952 |

The same total, squared:

```text
numerical failure: subject s01 failed derived-metric evaluation: unsupported feature: score `SCALE` is not affine and has about 10^120.4 joint item outcomes, past the enumeration limit of 1048576; declare a Monte Carlo estimate of its law (a composite target's `monte_carlo`, its draws and seed) or raise `enumeration_limit` (hint: pass --capture-failures to record the failure in the report instead)
```
<!-- scale:end -->
