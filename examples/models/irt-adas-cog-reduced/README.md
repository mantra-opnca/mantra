# Longitudinal item response model, reduced ADAS-Cog-like

Cognitive scales such as the ADAS-Cog are sums of many items of different kinds. An item response
model scores each item against one latent variable, here a subject's cognitive disability `D_i(t)`,
instead of modelling the total score, so every item contributes the information it actually carries
and items of different type (binary, ordered) share one disease trajectory. This example is the
smallest coherent version of that model: four binary items, two ordered items, and a disability that
changes linearly in time with between-subject variability in baseline and slope. Each item is its own
endpoint; the items are never collapsed into a total score.

**Provenance:** adapted from Ueckert et al. (2014), who built an item response model of the full
ADAS-Cog (binary, binomial, count and ordered items) and a longitudinal disability model
`D_i(t) = D_i0 + a_i t`. Kept: the latent disability scale (baseline `D ~ N(0, 1)`, higher is more
impaired), the linear trajectory with random intercept and slope, the logistic item characteristic
curves and the proportional-odds model of rated items. Changed: six synthetic items instead of the
ADAS-Cog's, binary items as two-parameter logistic curves without the source's lower asymptote
(`irt-mixed-item-3pl` adds it), item parameters estimated together with the trajectory rather than
fixed from a baseline calibration, no baseline-slope correlation and no dropout model. Parameter
values are illustrative; the typical progression `SLOPE = 0.35` per year and its standard deviation
`0.39` (`Var(ETA_S) = 0.15`) are the source's values for its LEADe subject. No ADNI or other patient
data are used.
**Status:** runnable. This example is a regression check, not validation; the likelihood families are
checked in [`validation/likelihood_library/`](../../../validation/likelihood_library/README.md).

## Model

The latent disability, in units of the baseline population's standard deviation, is

    D_i(t) = ETA_D0 + (SLOPE + ETA_S) * t          t in years

with `(ETA_D0, ETA_S)` in one subject-level block with covariance `diag(1, 0.15)`. The baseline mean
is 0 by construction (no population parameter) and the variance of `ETA_D0` is held at 1 in a fit
(`held.json`, `mantra.held-parameter-request/v1alpha1`): together they fix the location and the scale
of the latent variable, which the items alone do not identify (shifting or stretching `D` and
compensating every `a_j`, `b_j` and cut point leaves the likelihood unchanged). Holding the diagonal
sub-block of `ETA_D0` also holds its covariance with `ETA_S` at 0.

The model is a doseless `generic_ode` whose one state is the study time `T` (`dT/dt = 1`, `T(0) = 0`;
proved affine, so it runs on the matrix exponential). `D` itself is not a state, because a state is an
amount and must be non-negative while `D` takes either sign; each item's output port computes `D`
from `T` and the individual parameters `D0_i = ETA_D0`, `S_i = SLOPE + ETA_S`.

Item characteristic curves (y = 1 is an error; ordered categories 1..4, 1 = no impairment):

    binary item j:   P(y = 1 | D) = expit(a_j (D - b_j))                          (2PL)
    ordered item j:  P(y <= k | D) = expit(c_jk - a_j D),   c_j1 = C1_j,
                     c_j2 = c_j1 + D2_j,  c_j3 = c_j2 + D3_j                       (proportional odds)

so a higher `D` raises the error probability and moves an ordered item to higher categories. `b_j` is
the disability at which a binary item is failed half the time; `a_j` is the steepness.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| SLOPE | 0.35 | 1/a | real | typical change of D per year |
| A_ORI, B_ORI | 1.5, -0.5 | 1 | positive, real | binary item "orientation" |
| A_NAM, B_NAM | 1.0, 1.0 | 1 | positive, real | binary item "naming" |
| A_CMD, B_CMD | 2.0, 0.5 | 1 | positive, real | binary item "commands" |
| A_PRX, B_PRX | 1.2, 0.0 | 1 | positive, real | binary item "praxis" |
| A_LNG | 1.5 | 1 | positive | ordered item "spoken language": discrimination |
| C1_LNG, D2_LNG, D3_LNG | -0.5, 1.5, 1.5 | 1 | real, positive, positive | its first cut point and increments (residual parameters of its endpoint) |
| A_WFD | 1.0 | 1 | positive | ordered item "word finding": discrimination |
| C1_WFD, D2_WFD, D3_WFD | 0.0, 1.2, 1.2 | 1 | real, positive, positive | its cut points |
| Var(ETA_D0) | 1 (held) | 1 | | baseline disability variance: fixes the scale |
| Var(ETA_S) | 0.15 | 1/a² | | between-subject variance of the slope |

The item names only label synthetic items; they do not reproduce ADAS-Cog item parameters.

## Data

Synthetic: 30 subjects, each assessed at 0, 1, 2 and 3 years, six item responses per visit (720
records, `design.py`), simulated from the model's own values (`mantra simulate --seed 2365001`). The
follow-up is longer than the source's 18 months so that 30 subjects inform the slope variance at all.
There is no dose, no covariate, no missing or censored record. The simulation's realized random
effects have a mean slope of 0.50 per year and a slope variance of 0.070 (sample of 30 from
`N(0.35, 0.15)`).

## Likelihood and objective

Binary items: `distribution` `bernoulli`, `theta` bound to the prediction through the logit link.
Ordered items: `distribution` `ordered_logistic` with `eta` bound to the prediction (identity link)
and the cut points `c1`, `d2`, `d3` bound to the item's residual parameters. The library names the
location parameter `eta` (`crates/mantra-model/src/distributions.rs`); `docs/likelihood-library.md`'s
table also calls it `eta`. Items are conditionally independent given `D_i(t)`.

The population objective is `LaplaceContinuous`. `ordered_logistic` declares no closed-form Fisher
weight (`ExpectedInformationSupport::Unsupported`), which decides what runs:

- the default `information` kind, the weighted-Jacobian expected information, is refused by name
  (workflow `information-refused`);
- `information --kind monte_carlo_expected_fim` runs: the expectation of the score outer product over
  20 simulated populations, each subject's random effects marginalized by Laplace, for the eleven
  structural parameters in their charts (`log` for the discriminations);
- the default optimizer `rtr` falls back to the Monte Carlo score outer product (16 simulated
  populations per assembly, block-diagonal) as its metric; it converges, but slowly (70-100 s), with a
  qualified report: that the fit's metric was a Monte Carlo estimate is `fit_metric_provenance`, not
  a boundary finding (issue #390);
- `lbfgs` needs only the gradient and converges to the same point in about 10 s, also qualified.

Both fits report standard errors from `full_observed_laplace_hessian`, the observed Hessian of the
Laplace objective in the declared charts, pushed to natural units by the delta method.

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/irt-adas-cog-reduced
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 13 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra information $D/model.json $D/events.json          # refused: no Fisher weight
target/release/mantra information $D/model.json $D/events.json --kind monte_carlo_expected_fim \
    --samples 20 --seed 7 --threads 1
target/release/mantra fit $D/model.json $D/events.json --held-request $D/held.json \
    --optimizer lbfgs --max-iterations 200 --threads 1
target/release/mantra fit $D/model.json $D/events.json --held-request $D/held.json --threads 1
```

`build.sh` writes `model.json` with `mantra model` commands. The checked fits start from
`A_ORI = 1, A_NAM = 1.5, A_CMD = 1.2, B_CMD = 0, SLOPE = 0.2, A_LNG = 1, C1_LNG = 0`. Both converge to
objective 548.3926 with the same estimates (`expected/fit-lbfgs.json`, `expected/fit.json`), for
example (standard errors in brackets):

| Parameter | Generating value | Estimate |
|---|---|---|
| SLOPE | 0.35 (realized mean 0.50) | 0.527 (0.116) |
| Var(ETA_S) | 0.15 (realized 0.070) | 0.060 (0.051) |
| A_ORI, B_ORI | 1.5, -0.5 | 1.24 (0.37), -0.64 (0.36) |
| A_CMD, B_CMD | 2.0, 0.5 | 1.85 (0.51), 1.04 (0.29) |
| A_LNG | 1.5 | 1.35 (0.33) |
| A_WFD | 1.0 | 0.75 (0.21) |

The estimates follow the realized sample rather than the generating values, and are within about
two standard errors of the latter; thirty subjects estimate the slope variance only roughly.

## Predictive check

The `vpc-nam-*` and `vpc-lng-*` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, requests `vpc-nam-request.json` and `vpc-lng-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figures are compared byte for byte by `check`; they are pictures of this fit, not validation evidence.

Two categorical checks (`mantra.categorical-vpc-request/v1alpha1`, `statistic: at_least`), one per item type: the binary naming item (`NAM`, P(NAM >= 1)) and the four-level language item (`LNG`, P(LNG >= 2, 3, 4)), at each annual visit, observed (line) against the 90% interval across the replicates (band, median dashed). Every observed proportion lies inside its interval. The other four items can be checked the same way.

![Categorical predictive check of the binary naming item](figures/vpc-nam.svg)

![Categorical predictive check of the ordered language item](figures/vpc-lng.svg)

## A composite score

`score-definition.json` (`mantra.score-definition/v1alpha1`, issue #422, `docs/composite-scores.md`)
declares a reduced total, from 0 to 10 points: each binary item scores its 0/1 response, and each
ordered item its category minus one (1..4 to 0..3). The model is still the items'. Every analysis of
the total is computed from their laws.

- `score-observed` (`mantra score`) scores the 120 recorded assessments: none is incomplete, and the
  observed mean total rises from 3.3 at baseline to 5.8 at 3 years.
- `score-simulation` scores the `simulate` replicate from the categories it drew, with no new draw.
  Beside each total it gives the expected total, given that replicate's random effects.
- `expected-total` (`mantra metrics` with a composite target) is the typical subject's expected
  total, from 3.50 at baseline to 6.17 at 3 years. Its expected change is 2.68 points, and its
  probability of worsening by 3 points or more is 0.54. The second comes from the exact law of the
  change, baseline and follow-up being independent given the effects. A threshold on the expected
  change (2.68 < 3) would say no worsening at all.
- `vpc-total` checks the total by the derived-metric VPC (`vpc-total-request.json`): each observed
  assessment is scored from its recorded items and each replicate's from the items it drew. Every
  one of the 12 observed percentiles lies in its interval. So do the 3-year quantiles over subjects
  and the share worsening by 3 points or more (16 of 30 observed, 0.53, against 0.43 to 0.70).

![Derived-metric predictive check of the reduced total](figures/vpc-total.svg)

## Limitations

- No lower asymptote (guessing) on the binary items; `irt-mixed-item-3pl` adds it.
- Binomial (word recall) and count (number cancellation) items of the source are not included,
  although `binomial` and the count families are in the likelihood library.
- The baseline-slope correlation of the source is not estimated: holding `Var(ETA_D0)` as a diagonal
  sub-block requires its covariance with `ETA_S` to be 0. Fixing the scale through one item's
  discrimination instead would free the correlation.
- No dropout model; the synthetic design has none.
- The item parameters are estimated from 30 subjects, where the source fixed them from a calibration
  on 2,744 patients' baseline data.

## References

- Ueckert S, Plan EL, Ito K, Karlsson MO, Corrigan B, Hooker AC. Improved utilization of ADAS-cog
  assessment data through item response theory based pharmacometric modeling. Pharm Res.
  2014;31(8):2152-2165. [doi:10.1007/s11095-014-1315-5](https://doi.org/10.1007/s11095-014-1315-5)
