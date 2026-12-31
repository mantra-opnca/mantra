# Inter-occasion variability

A subject's clearance and absorption are not the same at every visit. Karlsson and Sheiner (1993)
showed that leaving this inter-occasion variability (IOV) out of a population model biases the
between-subject variances it estimates. This example gives each subject three weekly doses of an
oral drug, treats each dose as the start of a new occasion, and lets CL and Ka move from occasion
to occasion around the subject's own values.

**Provenance:** inspired by Karlsson & Sheiner (1993): their IOV model (a random effect redrawn at
every occasion and added to the subject's between-subject effect) is kept, but they simulated
intravenous models in NONMEM, and this example is an oral one-compartment model with values chosen
to resemble an adult theophylline-like drug, not taken from their paper. The data are synthetic.
**Status:** runnable. This example is a regression check, not validation; see
[`validation/iov_fitting/`](../../../validation/iov_fitting/README.md) for the occasion fitter and
[`validation/iov_uncertainty/`](../../../validation/iov_uncertainty/README.md) for its uncertainty
report.

## Model

One compartment with first-order absorption from a gut depot (`one_compartment_linear`,
`extravascular_first_order`, F = 1), evaluated in closed form:

    C(t) = Dose * Ka_i / (V_i * (Ka_i - CL_i/V_i)) * (exp(-(CL_i/V_i) t) - exp(-Ka_i t))

summed over the doses (superposition across occasions; the weekly gap leaves essentially no drug).

Individual parameters, with subject effects `eta` and occasion effects `kappa` (occasion `k`):

    CL_ik = CL * exp(ETA_CL + KAPPA_CL_k)
    V_i   = V  * exp(ETA_V)
    Ka_ik = Ka * exp(ETA_KA + KAPPA_KA_k)

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 2.8 | L/h | positive | typical clearance |
| V | 32.0 | L | positive | typical volume |
| Ka | 1.5 | 1/h | positive | typical absorption rate constant |
| SIGMA_ADD | 0.05 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

Random effects:

| Block | Level | Effects | Covariance (generating values) |
|---|---|---|---|
| IIV | subject | ETA_CL, ETA_V, ETA_KA | diag(0.09, 0.04, 0.16), a dense 3x3 block |
| IOV | occasion | KAPPA_CL, KAPPA_KA | diag(0.04, 0.09), a dense 2x2 block |

So CL varies about 30% (CV) between subjects and about 20% between occasions; Ka varies 40% and
30%. The covariances are zero in the generating model but are free in both blocks, so a fit
estimates them.

The occasion block's rule is
`{"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"}, "before_first_boundary": "reject"}`:
every dose opens a new occasion, each occasion takes an independent draw of `(KAPPA_CL, KAPPA_KA)`,
and a record before the first dose would be refused. Occasions come from this event-triggered
rule, never from a dataset occasion column ([`docs/model-ir.md`](../../../docs/model-ir.md),
"Occasion-level random effects"). `mantra inspect-occasions` shows the resolved schedule.

`build.sh` writes the package with `mantra model` commands; the occasion level and its rule are
`set-level`.

## Data

Synthetic: 16 subjects, each given 300 mg orally at 0, 168 and 336 h, sampled 0.5, 1, 2, 4, 8, 12
and 24 h after each dose (`DV`, mg/L; 21 observations a subject, 336 in all). The design is written
by `design.py`; the values were simulated from the model's own values with seed 2361101 (subject
and occasion effects and residual noise drawn). No value falls below any limit, and there is no
censoring or missing record. A dose and an observation never share a time.

## Likelihood and objective

`DV` uses `combined_normal`: variance `SIGMA_ADD^2 + (SIGMA_PROP * C)^2`.

The population objective is `LaplaceContinuous`, with each subject's subject and occasion effects
`[eta; kappa_1; kappa_2; kappa_3]` integrated together by one Laplace approximation at their joint
mode. Because the plan has an occasion-level block, `mantra fit` routes it to the **occasion
fitter** (`latent_structure: occasion`, optimizer `rtr[occasion; warm_start_with_predictor]`): a
Riemannian trust region on an expected-information metric over the fixed effects, the Omega and Pi
(occasion covariance) log-Cholesky charts and the residual scales. The default uncertainty step
reports standard errors from the occasion-aware expected information (dense among Omega, Pi and the
residual block; `validation/iov_uncertainty`).

`evaluate-population` on this plan uses the occasion evaluator's production treatment, which
composes block searches under a carry-over budget and reports the error it estimates for doing so
(`estimated_carry_over_error_nats`, about 0.003 nats here); its report names the objective inside
`objective_decomposition`, which is what the `evaluate` workflow records.

## Running it

```sh
target/release/mantra model check examples/models/iov-occasions/model.json
target/release/mantra inspect-occasions examples/models/iov-occasions/model.json examples/models/iov-occasions/events.json
target/release/mantra simulate examples/models/iov-occasions/model.json examples/models/iov-occasions/events.json \
    --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population examples/models/iov-occasions/model.json examples/models/iov-occasions/events.json
target/release/mantra fit start.model.json examples/models/iov-occasions/events.json --threads 1 --max-iterations 300 --output fit.json
target/release/mantra simulate examples/models/iov-occasions/model.json examples/models/iov-occasions/events.json \
    --fit fit.json --seed 12 --threads 1
target/release/mantra information examples/models/iov-occasions/model.json examples/models/iov-occasions/events.json   # refused
```

`start.model.json` is the package with `CL = 4.0`, `V = 25.0` and `Ka = 1.0` (the workflow's
`start`). The occasion fitter's default iteration cap is 30; this fit needs 39 iterations, so the
workflow raises it. It converges in under 2 s:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h) | 2.8 | 3.06 | 0.27 |
| V (L) | 32.0 | 31.6 | 1.6 |
| Ka (1/h) | 1.5 | 1.34 | 0.15 |
| Omega CL | 0.09 | 0.113 | 0.044 |
| Omega V | 0.04 | 0.040 | 0.015 |
| Omega Ka | 0.16 | 0.160 | 0.069 |
| Pi CL (IOV) | 0.04 | 0.034 | 0.009 |
| Pi Ka (IOV) | 0.09 | 0.075 | 0.022 |
| SIGMA_ADD (mg/L) | 0.05 | 0.057 | 0.018 |
| SIGMA_PROP | 0.1 | 0.091 | 0.005 |

Every estimate is within about one standard error of its generating value (16 subjects).

The last workflow is a declared refusal: the default kind of `mantra information` does not take an
occasion-level plan and says so by name (`does not support occasion-level random effects`). The occasion-aware expected
information is reached through the fit's uncertainty report instead.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The check is uncorrected (`correction: none`), which reads no population prediction (issue #393). The replicates draw a new clearance and absorption effect at each dose, as the fit does. One observed percentile of 63 (the median at 0.5 h) falls just below its interval.

![Visual predictive check of the fit](figures/vpc.svg)

The `pcvpc`, `pcvpc-plot` and `pcvpc-figure` workflows correct the same check by prediction (request
`pcvpc-request.json`). An occasion-level plan's population prediction is not defined by itself, so the
request declares its reference (`reference_prediction: all_effects_zero`, issue #405): the prediction with
the subject's and every occasion's effects at zero and the doses as recorded, which the summary names. The check
is against time after dose: the three occasions' records at one time after dose share a bin, and each is
scaled by the bin's median reference over its own, which takes out the accumulation from earlier doses
(the third occasion's reference is higher than the first's at the same time after dose). Every observed
percentile of 21 lies inside its interval.

![Prediction-corrected check of the fit](figures/pcvpc.svg)

## Limitations

- At most one occasion-level block (plus an optional period block nested in it) and exactly one
  subject-level block are supported; a likelihood may not read an occasion effect.
- `geometry` and the default `information` kind refuse occasion-level plans. The refusal of
  `information` lists the kinds that serve one, each at a declared value of the random effects; the
  occasion fitter's uncertainty report is the marginal quantity.
- Inter-occasion variability in bioavailability, which Karlsson and Sheiner did not study, is not
  shown.
- The occasion fitter's observed-Hessian uncertainty metric does not exist (see
  `validation/iov_uncertainty`); the reported standard errors come from the expected information.

## References

- Karlsson MO, Sheiner LB. The importance of modeling interoccasion variability in population
  pharmacokinetic analyses. J Pharmacokinet Biopharm. 1993;21:735-750.
  [doi:10.1007/BF01113502](https://doi.org/10.1007/BF01113502)
