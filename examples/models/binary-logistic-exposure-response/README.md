# Binary exposure-response by logistic regression

Does the probability of an adverse event rise with drug concentration? Each subject is assessed
repeatedly for a yes/no event, and the log-odds of the event at an assessment rise linearly with the
concentration the subject's own PK predicts at that time. A subject random effect on the log-odds
carries the between-subject differences in susceptibility that make one subject's assessments
correlated. The observation model is the library `bernoulli` family on the logit link.

**Provenance:** adapted. The logistic exposure-response model of a binary clinical endpoint follows
Overgaard et al. (2015); the exposure enters as in a sequential PK/PD analysis in which each
subject's PK parameters are fixed at their estimates from an earlier PK fit (the IPP method of Zhang,
Beal and Sheiner 2003). Parameter values, the design and the drug are invented for the example.
**Status:** runnable. This example is a regression check, not validation. The `bernoulli` family's
density, censoring and Fisher weight are checked in
[`validation/likelihood_library/`](../../../validation/likelihood_library/README.md); the
`generic_ode` kernel in [`validation/ode/`](../../../validation/ode/README.md).

## Model

Exposure. A one-compartment model with first-order absorption, written as a `generic_ode` with states
`depot` and `central` (mg):

    d(depot)/dt   = -KA_i * depot
    d(central)/dt =  KA_i * depot - (CL_i / V_i) * central
    C(t) = central / V_i                                      (mg/L)

An oral dose (`extravascular` in the events) enters `depot` through the component's declared route
set. The compiler proves the system affine and propagates it exactly by the matrix exponential
(notice `proved_affine_matrix_exponential_backend`). `CL_i`, `V_i` and `KA_i` are read from the
subject's covariates `CLI` (L/h), `VI` (L) and `KAI` (1/h). No PK parameter is estimated here.

Response. The endpoint `AE` observes the output port `LOGIT_P`:

    logit P(AE = 1 at t) = logit(P0) + ETA_B0 + SLOPE * C(t)

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| P0 | 0.08 | 1 | bounded (0, 1) | probability of the event at zero concentration in a typical subject |
| SLOPE | 0.8 | L/mg | real | change in log-odds per mg/L |
| Var(ETA_B0) | 1.0 | 1 | variance | between-subject variance of the log-odds (block `IIV`) |

`P0` is declared as a probability rather than a log-odds intercept so that every parameter is read
on its natural scale; the fitter steps it on its logit chart.

## Data

The data are synthetic. 32 subjects, 8 per arm, take placebo or 100, 200 or 400 mg by mouth once
daily for 5 days (doses at 0, 24, 48, 72 and 96 h). Each subject's `CLI`, `VI` and `KAI` were drawn
once from lognormal distributions around 5 L/h, 50 L and 1 /h by
[`design.py`](design.py) (seed 23601). The event is assessed 8 times: 1, 4 and 12 h after the first
dose, before and 4 h after the fourth dose (at 72 h the assessment has `order` 0 and the dose
`order` 1), and 1, 4 and 24 h after the fifth. The responses were simulated from the model's own
values (`examples.py generate-data`, seed 2361101): 5, 12, 19 and 43 of 64 assessments are events in
the placebo, 100, 200 and 400 mg arms. There are no missing or censored records.

## Likelihood and objective

Each assessment contributes the Bernoulli mass of its 0/1 value with `theta = expit(LOGIT_P)`. The
assessments of a subject are independent given `ETA_B0`. The population objective is
`LaplaceContinuous`; with one random effect and up to eight binary records per subject the Laplace
approximation of the subject integral is not exact, and this example does not measure its error.

`bernoulli` declares `ExpectedInformationSupport::ClosedForm` (`1 / (theta (1 - theta))`, chained
through the logit link), so the default optimizer `rtr` uses its expected-information metric and the
gradient-only optimizers (`bfgs`, `lbfgs`) apply as well. The fit's uncertainty step reports
standard errors from `full_observed_laplace_hessian`. The `information` workflow reports
`population_laplace_nll_observed_hessian`, the observed Hessian of the Laplace objective at the
package's values in the declared charts (`logit_P0`, `SLOPE`, the log-Cholesky coordinate of Omega).

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/binary-logistic-exposure-response
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1
target/release/mantra information $D/model.json $D/events.json \
    --kind population_laplace_nll_observed_hessian --threads 1
```

The checked fit starts from `P0 = 0.2, SLOPE = 0.3` (set on a copy with `mantra model
set-parameter`) and converges in under a second to `P0 = 0.050` (SE 0.022), `SLOPE = 0.90 L/mg`
(SE 0.15) and `Var(ETA_B0) = 1.30` (SE 0.82), with a qualified uncertainty report. The generating
values are 0.08, 0.8 and 1.0: each estimate is within about 1.5 standard errors of it. A random-effect
variance on the logit scale from 32 subjects is estimated only roughly.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

A categorical check (`mantra.categorical-vpc-request/v1alpha1`) with `statistic: at_least`: the proportion of assessments with an adverse event (P(AE >= 1)) at each assessment time, observed (line) against the 90% interval of the same proportion across the replicates (band, median dashed). The dose arms are pooled. One observed proportion of 8 (at 1 h, 0.22 against a lower bound of 0.25) falls just outside its interval.

![Categorical predictive check of the adverse-event proportion](figures/vpc.svg)

## Limitations

- The PK is not estimated: individual PK parameters enter as data, so their uncertainty does not
  propagate into the exposure-response estimates (the known cost of the IPP approach). A
  simultaneous fit would add a concentration endpoint and estimate both.
- The model is linear in concentration on the logit scale. An Emax on the logit is a one-line change
  of the output port, but 32 subjects of binary data do not inform an EC50 well.
- The model is written as a `generic_ode` rather than the closed-form `one_compartment_linear`
  because an endpoint that observes an output port of a closed-form component is compiled as the
  lowered `generic_ode`, and a fit then writes that lowered component into its result, which makes the
  default uncertainty step report `uncertainty_unavailable` ("fit result differs from the supplied
  model package beyond fitted parameter values and Omega"). Writing the `generic_ode` directly is the
  same model with nothing lowered (issue #388).
- No Markov dependence between consecutive assessments; see the observed-lag likelihoods
  (`docs/likelihood-library.md`) for that.

## References

- Overgaard RV, Ingwersen SH, Tornøe CW. Establishing good practices for exposure-response analysis
  of clinical endpoints in drug development. CPT Pharmacometrics Syst Pharmacol.
  2015;4(10):565-575. [doi:10.1002/psp4.12015](https://doi.org/10.1002/psp4.12015)
- Zhang L, Beal SL, Sheiner LB. Simultaneous vs. sequential analysis for population PK/PD data I:
  best-case performance. J Pharmacokinet Pharmacodyn. 2003;30(6):387-404.
  [doi:10.1023/B:JOPA.0000012998.04442.1f](https://doi.org/10.1023/B:JOPA.0000012998.04442.1f)
