# Item response model with 3PL binary items beside graded items

A binary cognitive item can be failed for reasons unrelated to the disability being measured: a
lapse of attention, a misheard word. The three-parameter logistic (3PL) item curve gives such an item
a lower asymptote `c_j`, the probability that an unimpaired subject fails it. This example scores a
longitudinal latent disability with three 3PL binary items and two ordered (graded) items, and shows
that the 3PL curve is expressed exactly, as a finite mixture, by the existing `mixed_likelihood`
kind.

**Provenance:** adapted from Ueckert et al. (2014), whose ADAS-Cog item response model gives binary
items the failure probability `p = c + (1 - c) expit(a (D - b))` and models rater-assessed items by
proportional odds, with a linear longitudinal disability. Changed: five synthetic items, no
binomial or count items, no baseline-slope correlation, no dropout model, and illustrative item
parameters. As in the source, where every item parameter was fixed from a calibration on 2,744
patients' baseline data, the lower asymptotes are held at their calibrated (here: generating) values
in the fit; the other item parameters and the trajectory are estimated. `SLOPE = 0.35` per year and
`Var(ETA_S) = 0.15` are the source's values for its LEADe subject.
**Status:** runnable. This example is a regression check, not validation; the mixture kind's evidence
is [`validation/mixed_likelihoods/`](../../../validation/mixed_likelihoods/README.md) and the
families' [`validation/likelihood_library/`](../../../validation/likelihood_library/README.md).

## Model

The latent disability and its identifiability constraints are those of
[`irt-adas-cog-reduced`](../irt-adas-cog-reduced/README.md):

    D_i(t) = ETA_D0 + (SLOPE + ETA_S) * t          t in years, higher D = more impairment

with `(ETA_D0, ETA_S)` in one block, covariance `diag(1, 0.15)`, the baseline mean 0 by construction
and `Var(ETA_D0)` held at 1 (`held.json`), so the latent location and scale are fixed. A doseless
`generic_ode` carries the study time `T`; each item's output port computes `D = D0_i + S_i T` and its
linear predictor.

Item characteristic curves (y = 1 is an error; ordered categories 1..4, 1 = no impairment):

    3PL binary item j:  P(y = 1 | D) = c_j + (1 - c_j) expit(a_j (D - b_j)),   c_j = expit(LC_j)
    ordered item j:     P(y <= k | D) = expit(c_jk - a_j D)

The 3PL curve is written as a two-component `mixed_likelihood`: a `bernoulli` with
`theta = expit(prediction)` (the reference component, relative logit 0) and a `point_mass` at `y = 1`
whose relative logit is the residual parameter `LC_j`. Its weight is `expit(LC_j) = c_j`, so

    P(y = 1) = c_j * 1 + (1 - c_j) expit(a_j (D - b_j)),   P(y = 0) = (1 - c_j)(1 - expit(a_j (D - b_j)))

which is the 3PL item exactly, not an approximation: the mixture is the 3PL's own generative reading
(with probability `c_j` an error regardless of `D`, otherwise a 2PL response).

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| SLOPE | 0.35 | 1/a | real | typical change of D per year |
| A_REC, B_REC, LC_REC | 1.5, 0.0, -2.197 | 1 | positive, real, real | 3PL item "recall": c = 0.10 |
| A_CMD, B_CMD, LC_CMD | 2.0, 0.5, -2.944 | 1 | positive, real, real | 3PL item "commands": c = 0.05 |
| A_NAM, B_NAM, LC_NAM | 1.2, 1.0, -1.386 | 1 | positive, real, real | 3PL item "naming": c = 0.20 |
| A_LNG; C1_LNG, D2_LNG, D3_LNG | 1.5; -0.5, 1.5, 1.5 | 1 | positive; real, positive, positive | ordered item "spoken language" |
| A_WFD; C1_WFD, D2_WFD, D3_WFD | 1.0; 0.0, 1.2, 1.2 | 1 | positive; real, positive, positive | ordered item "word finding" |
| Var(ETA_D0) | 1 (held) | 1 | | fixes the latent scale |
| Var(ETA_S) | 0.15 | 1/a² | | slope variance |

`LC_*` and the cut points are residual parameters, each owned by its item's endpoint. The item names
only label synthetic items.

## Data

Synthetic: 30 subjects assessed at 0, 1, 2 and 3 years, five items per visit (600 records,
`design.py`), simulated from the model's own values (`mantra simulate --seed 2365002`; a 3PL item is
drawn from its mixture). No dose, covariate, missing or censored record. The realized random effects
have a mean baseline of 0.21, a mean slope of 0.26 per year and a slope variance of 0.21.

## Likelihood and objective

Binary items: `mixed_likelihood` (above). Ordered items: `distribution` `ordered_logistic`, `eta`
bound to the prediction, cut points to residual parameters. The population objective is
`LaplaceContinuous`.

A mixture's Fisher weight is evaluated exactly at run time by enumerating the `{0, 1}` support
(`ExpectedInformationSupport::Enumerated`), so the 3PL endpoints would admit the weighted-Jacobian
expected information. `ordered_logistic` declares none, so `mantra information`'s default kind is
refused by name, naming `LNG` (workflow `information-refused`; the mixtures pass that check), and the
default optimizer `rtr` would fit on the Monte Carlo score outer product. The checked fit uses `lbfgs`
(gradient only) and reports standard errors from `full_observed_laplace_hessian`, the observed Hessian
of the Laplace objective in the declared charts.

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/irt-mixed-item-3pl
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 13 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra information $D/model.json $D/events.json          # refused: LNG has no Fisher weight
target/release/mantra fit $D/model.json $D/events.json --held-request $D/held.json \
    --optimizer lbfgs --max-iterations 300 --threads 1
```

The checked fit starts from `A_REC = 1, A_CMD = 1.2, A_NAM = 1.5, SLOPE = 0.2, A_LNG = 1` and
converges (objective 488.156, qualified uncertainty, `expected/fit.json`), for example:

| Parameter | Generating value | Estimate (SE) |
|---|---|---|
| SLOPE | 0.35 (realized 0.26) | 0.217 (0.127) |
| Var(ETA_S) | 0.15 (realized 0.21) | 0.28 |
| A_REC, B_REC | 1.5, 0.0 | 0.96 (0.33), -0.52 (0.36) |
| A_CMD, B_CMD | 2.0, 0.5 | 2.75 (0.88), 0.47 (0.25) |
| A_NAM, B_NAM | 1.2, 1.0 | 1.28 (0.46), 0.29 (0.31) |

**Why the lower asymptotes are held.** Holding only `Var(ETA_D0)` and estimating `LC_*` as well, the
same `lbfgs` fit stops after 88 iterations without converging: `LC_REC` and `LC_CMD` run to about -16
and -32 (`c` effectively 0, standard errors near 1000) and `LC_NAM` to -0.42 (`c = 0.40`). Thirty
subjects with three or four visits do not separate a lower asymptote from a shallower slope `a_j`;
the source calibrated its item parameters on thousands of subjects. To see it, run the fit with a
held request that names only the `ETA_D0` group.

## Predictive check

The `vpc-lng-*` and `vpc-rec-*` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, requests `vpc-lng-request.json` and `vpc-rec-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figures are compared byte for byte by `check`; they are pictures of this fit, not validation evidence.

A categorical check (`mantra.categorical-vpc-request/v1alpha1`, `statistic: at_least`) of the four-level language item (`LNG`): P(LNG >= 2, 3, 4) at each annual visit, observed (line) against the 90% interval across the replicates (band, median dashed). Every observed proportion lies inside its interval.

![Categorical predictive check of the ordered language item](figures/vpc-lng.svg)

The 3PL recall item (`REC`) is a `mixed_likelihood` of a Bernoulli and a point mass at 1, both discrete, so a categorical check reads it (issue #394): P(REC >= 1), the proportion recalled, at each annual visit. Every observed proportion lies inside its interval. The other two 3PL items (`CMD`, `NAM`) take the same check.

![Categorical predictive check of the 3PL recall item](figures/vpc-rec.svg)

## Limitations

- The lower asymptotes are not estimated (above); a calibration cohort (many baseline-only
  subjects) would be the way to estimate them.
- No upper asymptote (the source's word-recognition item), no binomial or count items.
- The baseline-slope correlation is held at 0 by holding `ETA_D0`'s diagonal sub-block.
- Item parameters other than the asymptotes are estimated from 30 subjects; the estimates are rough.

## References

- Ueckert S, Plan EL, Ito K, Karlsson MO, Corrigan B, Hooker AC. Improved utilization of ADAS-cog
  assessment data through item response theory based pharmacometric modeling. Pharm Res.
  2014;31(8):2152-2165. [doi:10.1007/s11095-014-1315-5](https://doi.org/10.1007/s11095-014-1315-5)
