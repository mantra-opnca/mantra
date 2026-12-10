# Zero-inflated daily seizure counts

Daily seizure diaries hold more seizure-free days than a Poisson law with the subject's rate
predicts. A zero-inflated Poisson (ZIP) model reads each day as one of two kinds: with probability
`w0` a structural zero (a day on which no seizure occurs whatever the rate), otherwise a Poisson
count with the subject's expected daily count. The drug lowers the rate through the concentration
each subject's own PK predicts. The observation model is a `mixed_likelihood`: a `poisson`
distribution beside a `point_mass` at zero.

**Provenance:** adapted. The ZIP model is Lambert's (1992); Trocóniz et al. (2009) compared it with
Poisson and negative binomial mixed-effects models of daily seizure counts, and Plan (2014) covers it
in a count-data tutorial. Kept: a ZIP count per day with a subject random effect on the baseline
rate. Changed: a constant zero-inflation probability, a concentration-driven drug effect with
individual PK parameters fixed at an earlier PK fit (the IPP method of Zhang, Beal and Sheiner 2003),
and invented values and data.
**Status:** runnable. This example is a regression check, not validation. The `mixed_likelihood`
kind, its zero inflation, its exact enumerated Fisher weight and its simulator are checked in
[`validation/mixed_likelihoods/`](../../../validation/mixed_likelihoods/README.md); partial resets in
[`validation/initial_state/`](../../../validation/initial_state/README.md).

## Model

The structural model is the one of the [`seizure-counts`](../seizure-counts/README.md) example with a
one-day diary period (time in days):

    d(depot)/dt    = -KA_i * depot
    d(central)/dt  =  KA_i * depot - (CL_i / V_i) * central
    d(EXPECTED)/dt =  BASE_i * IC50 / (IC50 + C(t)),   C = central / V_i,   BASE_i = BASE * exp(ETA_BASE)

A `reset` of `EXPECTED` after each day's count (count `order` 0, reset `order` 1) makes each count's
Poisson mean `mu` the integral of the rate over that day. The endpoint reads `EXPECTED` through the
output port `MEAN_COUNT`.

Observation (`mixed_likelihood`, components in order: the Poisson is the reference, the point mass
carries the relative logit `LOGIT_ZERO`):

    w0 = exp(LOGIT_ZERO) / (1 + exp(LOGIT_ZERO))
    P(Y = 0) = w0 + (1 - w0) exp(-mu)
    P(Y = y) = (1 - w0) mu^y exp(-mu) / y!,   y >= 1

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| BASE | 2.0 | 1/d | positive | typical seizure rate on an at-risk day, no drug |
| IC50 | 2.0 | mg/L | positive | concentration halving the rate |
| LOGIT_ZERO | -0.5 | 1 | real | relative logit of a structural zero (`w0 = 0.38`; `residual` role) |
| Var(ETA_BASE) | 0.3 | 1 | variance | between-subject variance of log BASE (block `IIV`) |

## Data

The data are synthetic. 18 subjects, 6 per arm, take placebo or 100 or 300 mg by mouth once daily at
06:00 (day + 0.25) from day 7 to day 13. Seizures are counted for each diary day, at days 1 to 14
(seven baseline days). Each subject's `CLI` (L/d), `VI` (L) and `KAI` (1/d) were drawn once from
lognormal distributions around 48 L/d, 50 L and 24 /d by [`design.py`](design.py) (seed 23604). The
counts were simulated from the model's own values (`examples.py generate-data`, seed 2361104): 125 of
the 252 daily counts are zero. No missing or censored records.

## Likelihood and objective

Each day contributes `-ln P(Y = y)` above; days of a subject are independent given `ETA_BASE`. The
population objective is `LaplaceContinuous`.

A `mixed_likelihood` has no closed-form Fisher weight; it declares
`ExpectedInformationSupport::Enumerated`: the expected information `E[(d nll / d mu)^2]` is summed
exactly over the count support at run time. Expected-information consumers therefore work on it, and
the default `rtr` uses it as its metric; `bfgs` and `lbfgs` apply too. The fit's uncertainty step
reports `full_observed_laplace_hessian`.

The rate is nonlinear in the state, so the stiff integrator solves the system; with 14 resets per
subject the fit takes about 10 s and is in the `full` tier.

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/zero-inflated-counts
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1 --output fit.json
target/release/mantra simulate $D/model.json $D/events.json --fit fit.json --seed 12 --threads 1
```

The checked fit starts from `BASE = 1.2, IC50 = 4, LOGIT_ZERO = 0` and converges in 7 iterations,
with a qualified uncertainty report:

| Parameter | Generating value | Estimate | SE |
|---|--:|--:|--:|
| BASE (1/d) | 2.0 | 2.45 | 0.31 |
| IC50 (mg/L) | 2.0 | 3.30 | 1.21 |
| LOGIT_ZERO | -0.5 | -0.43 | 0.16 |
| Var(ETA_BASE) | 0.3 | 0.17 | 0.08 |

The structural-zero logit is recovered closely. BASE and the baseline variance sit about 1.5 standard
errors from their generating values and IC50 about one: 18 subjects of daily counts, of which half
are zeros that carry little information on the rate, estimate the drug effect only roughly. This is a
demonstration of the likelihood, not a recovery study.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

A categorical check (`mantra.categorical-vpc-request/v1alpha1`, `categories: counts`, maximum 4): the proportion of subjects with 0, 1, 2, 3 and 4 or more seizures on each day, observed (line) against the 90% interval across the replicates (band, median dashed). The `mixed_likelihood` of a point mass at zero and a Poisson is a count, so the categorical check reads it (issue #394); the zero panel holds both the structural and the Poisson zeros. Every observed proportion lies inside its interval.

![Categorical predictive check of the daily seizure counts](figures/vpc.svg)

## Limitations

- The zero-inflation probability is constant. A `mixed_likelihood` weight may instead be
  `linear_in_prediction` (its logit linear in the expected count), which this example does not use.
- A hurdle (a truncated Poisson for the positive counts) is the same kind with `exclude: [0]` on the
  Poisson; it rejects censored records by name.
- No day-to-day (Markov) dependence, no overdispersion beyond the zeros (a zero-inflated negative
  binomial is the same construction with `neg_binomial_2`), no placebo effect, and the PK is not
  estimated (sequential IPP approach).

## References

- Lambert D. Zero-inflated Poisson regression, with an application to defects in manufacturing.
  Technometrics. 1992;34(1):1-14. [doi:10.2307/1269547](https://doi.org/10.2307/1269547)
- Trocóniz IF, Plan EL, Miller R, Karlsson MO. Modelling overdispersion and Markovian features in
  count data. J Pharmacokinet Pharmacodyn. 2009;36(5):461-477.
  [doi:10.1007/s10928-009-9131-y](https://doi.org/10.1007/s10928-009-9131-y)
- Plan EL. Modeling and simulation of count data. CPT Pharmacometrics Syst Pharmacol. 2014;3:e129.
  [doi:10.1038/psp.2014.27](https://doi.org/10.1038/psp.2014.27)
- Zhang L, Beal SL, Sheiner LB. Simultaneous vs. sequential analysis for population PK/PD data I:
  best-case performance. J Pharmacokinet Pharmacodyn. 2003;30(6):387-404.
  [doi:10.1023/B:JOPA.0000012998.04442.1f](https://doi.org/10.1023/B:JOPA.0000012998.04442.1f)
