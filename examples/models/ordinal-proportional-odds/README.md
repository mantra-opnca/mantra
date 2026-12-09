# Ordered categorical response by proportional odds

An analgesic trial records pain relief as an ordered score (0 none, 1 a little, 2 some, 3 a lot). A
proportional-odds (cumulative logit) model treats the score as a latent continuous relief cut at
fixed thresholds: the drug and the subject shift the latent location, and the same shift applies to
every threshold. Here the location is an Emax function of the concentration each subject's own PK
predicts, plus a subject random effect. The observation model is the library `ordered_logistic`
family.

**Provenance:** adapted from Sheiner's (1994) mixed-effects proportional-odds analysis of analgesic
trials, which models the cumulative logits of an ordered relief score with a drug effect driven by
concentration and a subject random effect. Kept: the proportional-odds form, the concentration-driven
Emax drug effect and the subject effect on the location. Changed: four categories instead of
Sheiner's scale, no placebo-response time course, no dropout model, and the exposure taken from
individual PK parameters fixed at an earlier PK fit (the IPP method of Zhang, Beal and Sheiner 2003)
rather than estimated. Parameter values and data are invented.
**Status:** runnable. This example is a regression check, not validation. The `ordered_logistic`
density, censored contributions and simulator are checked against independent references in
[`validation/likelihood_library/`](../../../validation/likelihood_library/README.md).

## Model

Exposure: the one-compartment oral `generic_ode` of the binary example (states `depot`, `central` in
mg; `C = central / V_i`), with `CL_i`, `V_i`, `KA_i` read from the covariates `CLI` (L/h), `VI` (L)
and `KAI` (1/h).

Latent location (output port `LOCATION`, dimensionless):

    eta_ij = ETA_U_i + EMAX * C_i(t_j) / (EC50 + C_i(t_j))

Categories `y = 1..4` hold scores 0..3 (the family's support starts at 1). With cutpoints
`c1 = C1`, `c2 = C1 + D2`, `c3 = C1 + D2 + D3`:

    P(y <= k) = expit(c_k - eta),  k = 1, 2, 3
    logit P(y >= k + 1) = eta - c_k

so a larger `eta` moves probability to higher relief, equally on every cumulative logit.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| EMAX | 4.0 | 1 | positive | maximal shift of the latent location |
| EC50 | 1.0 | mg/L | positive | concentration giving half of EMAX |
| C1 | 1.0 | 1 | real | first cutpoint (`residual` role, the family's `c1`) |
| D2 | 1.5 | 1 | positive | `c2 - c1` (the family's `d2`) |
| D3 | 1.5 | 1 | positive | `c3 - c2` (the family's `d3`) |
| Var(ETA_U) | 1.0 | 1 | variance | between-subject variance of the location (block `IIV`) |

At placebo a typical subject reports no relief with probability `1 - expit(-1) = 0.73`.

The location parameter is named `eta` in the code (`crates/mantra-model/src/distributions.rs`) and
in this package's likelihood binding; it is not a random effect.

## Data

The data are synthetic. 40 subjects, 10 per arm, take placebo or 25, 100 or 400 mg as one oral dose
at time 0. Each subject's `CLI`, `VI` and `KAI` were drawn once from lognormal distributions around
4 L/h, 20 L and 1.5 /h by [`design.py`](design.py) (seed 23602). Relief is scored at 0.5, 1, 2, 3,
4, 6 and 8 h. The scores were simulated from the model's own values (`examples.py generate-data`,
seed 2361102). Counts of categories 1/2/3/4 by arm: placebo 44/16/6/4, 25 mg 27/22/11/10, 100 mg
24/9/12/25, 400 mg 3/12/21/34. No missing or censored records.

## Likelihood and objective

Each score contributes `-ln P(y)` under the cumulative-logit probabilities above; scores of a subject
are independent given `ETA_U`. The population objective is `LaplaceContinuous`.

`ordered_logistic` declares `ExpectedInformationSupport::Unsupported`: no closed-form Fisher weight is
known for it. What that means for each command:

- `information` with an expected-information kind is refused by name (the
  `expected-information-refused` workflow).
- The gradient-only optimizers (`bfgs`, `lbfgs`) need no expected information. `bfgs` is the
  recommended optimizer here (`fit-bfgs`, about 2 s).
- The default `rtr` (and `fisher`) still run: their metric falls back to a Monte
  Carlo score outer product (16 simulated population replicates per assembly, seeded). The `fit`
  workflow shows it reaching the same optimum as `bfgs` in about 12 to 19 s. Its uncertainty report is
  the same `full_observed_laplace_hessian` and is unqualified only because the fit's boundary
  diagnostics name that noisy metric.

Both fits report standard errors from `full_observed_laplace_hessian`, the observed Hessian of the
Laplace objective, which needs no expected information.

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/ordinal-proportional-odds
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --optimizer bfgs --threads 1
target/release/mantra information $D/model.json $D/events.json --threads 1   # refused by name
target/release/mantra fit $D/model.json $D/events.json --threads 1           # rtr, Monte Carlo metric
```

Both fits start from `EMAX = 2, EC50 = 2.5` and converge to the same point:

| Parameter | Generating value | Estimate | SE |
|---|--:|--:|--:|
| EMAX | 4.0 | 3.64 | 0.63 |
| EC50 (mg/L) | 1.0 | 1.77 | 1.01 |
| C1 | 1.0 | 0.61 | 0.34 |
| D2 | 1.5 | 1.24 | 0.15 |
| D3 | 1.5 | 1.14 | 0.15 |
| Var(ETA_U) | 1.0 | 0.69 | 0.31 |

The `bfgs` report is qualified. Every estimate is within about two standard errors of its generating
value; EC50 is the least precise (relative SE near 60%), as expected from 40 subjects of four-level
data.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

A categorical check with `statistic: at_least`: the proportion of assessments at or above each relief level but the first (P(RELIEF >= k)), observed (line) against the 90% interval across the replicates (band, median dashed). The proportion in each category would carry one redundant panel; the tails carry none. Two observed proportions of 21, both at 6 h (P(RELIEF >= 2) and P(RELIEF >= 3)), lie just above their intervals.

![Categorical predictive check of the relief scores](figures/vpc.svg)

## Limitations

- No placebo response over time and no informative dropout, both central to Sheiner's analysis of
  analgesic trials (a dropout hazard would need a time-to-event endpoint beside this one).
- The PK is not estimated (sequential IPP approach); its uncertainty does not propagate.
- The Laplace approximation of each subject's integral is not exact for a categorical response, and
  its error is not measured here.
- The model is a `generic_ode` rather than the closed-form `one_compartment_linear`; see the binary
  example's README for why an output port of a closed-form component is avoided.

## References

- Sheiner LB. A new approach to the analysis of analgesic drug trials, illustrated with bromfenac
  data. Clin Pharmacol Ther. 1994;56(3):309-322.
  [doi:10.1038/clpt.1994.142](https://doi.org/10.1038/clpt.1994.142)
- Zhang L, Beal SL, Sheiner LB. Simultaneous vs. sequential analysis for population PK/PD data I:
  best-case performance. J Pharmacokinet Pharmacodyn. 2003;30(6):387-404.
  [doi:10.1023/B:JOPA.0000012998.04442.1f](https://doi.org/10.1023/B:JOPA.0000012998.04442.1f)
