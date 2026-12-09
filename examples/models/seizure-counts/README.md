# Weekly seizure counts with a negative binomial likelihood

An antiepileptic drug is judged by how far it lowers seizure frequency. Patients keep a seizure
diary; this example scores the weekly totals. A subject's seizure rate falls as the concentration
their own PK predicts rises, the expected weekly count is that rate integrated over the week, and the
count scatters around it more than a Poisson law allows (overdispersion). The observation model is
the library `neg_binomial_2` family.

**Provenance:** adapted from the mixed-effects count models of daily seizure counts in Trocóniz et al.
(2009), who found the negative binomial best among Poisson, zero-inflated and negative binomial
models, and from Plan's (2014) count-data tutorial. Kept: a negative binomial count with a subject
random effect on the baseline rate and a drug effect on the rate. Changed: weekly rather than daily
totals, no Markov (previous-day) dependence, a concentration-driven rather than dose-driven effect with
individual PK parameters fixed at an earlier PK fit (the IPP method of Zhang, Beal and Sheiner 2003),
and invented values and data.
**Status:** runnable. This example is a regression check, not validation. The `neg_binomial_2`
density, CDF, Fisher weight and simulator are checked in
[`validation/likelihood_library/`](../../../validation/likelihood_library/README.md); partial resets
in [`validation/initial_state/`](../../../validation/initial_state/README.md); the `generic_ode`
solver in [`validation/ode/`](../../../validation/ode/README.md).

## Model

One `generic_ode` component holds the PK and the expected count (time in days):

    d(depot)/dt    = -KA_i * depot                                     (mg)
    d(central)/dt  =  KA_i * depot - (CL_i / V_i) * central            (mg)
    d(EXPECTED)/dt =  lambda_i(t) = BASE_i * IC50 / (IC50 + C(t))      (seizures)
    C(t) = central / V_i,   BASE_i = BASE * exp(ETA_BASE)

`CL_i` (L/d), `V_i` (L) and `KA_i` (1/d) are read from the covariates `CLI`, `VI` and `KAI`. The drug
inhibits the rate fully at high concentration (a maximal inhibition of one); `IC50` is the
concentration that halves it. At each week's end a `reset` record returns `EXPECTED` to zero after
the count is read (the count has `order` 0, the reset `order` 1), so each count's expected value is
the integral of the rate over exactly that week:

    E[Y_week] = mu = integral over the week of lambda_i(t) dt

The endpoint `SEIZURES` reads `EXPECTED` through the output port `MEAN_COUNT` (a compartment
prediction would be read in the events' amount unit, mg).

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| BASE | 1.5 | 1/d | positive | typical seizure rate with no drug |
| IC50 | 2.0 | mg/L | positive | concentration halving the rate |
| PHI | 4.0 | 1 | positive | negative binomial overdispersion (`residual` role, the family's `phi`) |
| Var(ETA_BASE) | 0.5 | 1 | variance | between-subject variance of log BASE (block `IIV`) |

## Data

The data are synthetic. 24 subjects, 8 per arm, take placebo or 100 or 300 mg by mouth once daily at
06:00 (day + 0.25) from day 14 to day 34. Seizures are totalled per week at days 7, 14 (two baseline
weeks), 21, 28 and 35. Each subject's `CLI`, `VI` and `KAI` were drawn once from lognormal
distributions around 48 L/d, 50 L and 24 /d by [`design.py`](design.py) (seed 23603). The counts were
simulated from the model's own values (`examples.py generate-data`, seed 2361103). No missing or
censored records.

## Likelihood and objective

Each weekly count contributes the negative binomial mass with mean `mu` and variance
`mu + mu^2 / PHI`; counts of a subject are independent given `ETA_BASE`. The population objective is
`LaplaceContinuous`.

`neg_binomial_2` declares `ExpectedInformationSupport::ClosedForm` for its mean
(`phi / (mu (mu + phi))`), so the default `rtr` uses its expected-information metric; `bfgs` and
`lbfgs` apply too. The fit's uncertainty step reports `full_observed_laplace_hessian`. The
`diagnostics` workflow reports eta and epsilon shrinkage from the conditional modes at the package's
values; the full report also carries the generalized residuals for a count family (Pearson, deviance
geodesic and randomized PIT).

The rate is nonlinear in the state, so the system is solved by the stiff integrator (BDF), not the
matrix exponential: a fit takes about 20 to 35 s and is in the `full` tier.

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/seizure-counts
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra diagnostics $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1 --output fit.json
target/release/mantra simulate $D/model.json $D/events.json --fit fit.json --seed 12 --threads 1
```

The checked fit starts from `BASE = 1, IC50 = 4, PHI = 10` and converges in 6 iterations:

| Parameter | Generating value | Estimate | SE |
|---|--:|--:|--:|
| BASE (1/d) | 1.5 | 1.38 | 0.23 |
| IC50 (mg/L) | 2.0 | 1.99 | 0.58 |
| PHI | 4.0 | 2.97 | 0.65 |
| Var(ETA_BASE) | 0.5 | 0.49 | 0.17 |

The uncertainty report is qualified. `simulate-fitted` simulates one replicate of the fitted model,
the input of a predictive check.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

A categorical check (`mantra.categorical-vpc-request/v1alpha1`, `categories: counts` up to 4, `statistic: at_least`): the proportion of weekly counts at or above 1, 2, 3 and 4 at each assessment, observed (line) against the 90% interval across the replicates (band, median dashed). The three arms are pooled. Every observed proportion lies inside its interval; the proportions fall after day 14, when dosing starts.

![Categorical predictive check of the weekly seizure counts](figures/vpc.svg)

## Limitations

- Weekly totals carry no information on day-to-day dependence; Trocóniz et al. modelled Markov
  features of daily counts, which `observed_lag_likelihood` (`docs/likelihood-library.md`) could
  express for daily data.
- A maximal inhibition below one was tried first and was not identifiable from two dose levels: the
  estimate went to its bound. The example fixes it at one, a structural choice.
- No placebo effect, no dropout, and the PK is not estimated (sequential IPP approach).
- The model is a `generic_ode` because the expected count is an integral of the state-dependent rate;
  see the binary example's README for why an output port of a closed-form component is avoided.

## References

- Trocóniz IF, Plan EL, Miller R, Karlsson MO. Modelling overdispersion and Markovian features in
  count data. J Pharmacokinet Pharmacodyn. 2009;36(5):461-477.
  [doi:10.1007/s10928-009-9131-y](https://doi.org/10.1007/s10928-009-9131-y)
- Plan EL. Modeling and simulation of count data. CPT Pharmacometrics Syst Pharmacol. 2014;3:e129.
  [doi:10.1038/psp.2014.27](https://doi.org/10.1038/psp.2014.27)
- Zhang L, Beal SL, Sheiner LB. Simultaneous vs. sequential analysis for population PK/PD data I:
  best-case performance. J Pharmacokinet Pharmacodyn. 2003;30(6):387-404.
  [doi:10.1023/B:JOPA.0000012998.04442.1f](https://doi.org/10.1023/B:JOPA.0000012998.04442.1f)
