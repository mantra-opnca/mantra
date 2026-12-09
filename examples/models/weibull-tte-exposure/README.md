# Weibull time to event with exposure as a covariate

Does higher exposure bring a first adverse event sooner? Each subject contributes one time: the day
of their first event, or the end of follow-up if they had none (right censoring). A Weibull
proportional-hazards model describes the time, and each subject's steady-state exposure scales the
hazard: `ln lambda_i` is linear in the subject's AUC over a dosing interval. The observation model is
the library `weibull_ph` family.

**Provenance:** adapted from the parametric time-to-event models of Holford's (2013) tutorial: a
Weibull hazard, right censoring at the end of follow-up, and a drug effect on the hazard. Changed:
the exposure is a subject-level summary (steady-state AUC from the daily dose and an individual
clearance estimated in an earlier PK analysis) rather than a concentration that drives the hazard
over time; values and data are invented. For a hazard that follows the concentration over time, see
the `joint-pk-tte-alectinib` example.
**Status:** runnable. This example is a regression check, not validation. The `weibull_ph` hazard,
the right-censored contribution `-ln S`, the simulator's administrative censoring (Kaplan-Meier
against the model survival) and right-censored recovery with the default `rtr` are in
[`validation/tte/`](../../../validation/tte/README.md).

## Model

Exposure, from covariates (time in days):

    AUC_i = DOSE_i / CL_i                    (mg.d/L; DOSE mg once daily, CL_i = CLI in L/d)

Hazard and survival (Weibull PH, `h(t) = lambda k t^(k - 1)`):

    ln lambda_i = ln LAMBDA0 + BETA * AUC_i
    S_i(t) = exp(-lambda_i t^K)

so `exp(BETA * AUC)` is the hazard ratio against placebo. The endpoint `AE_ONSET` observes the output
port `LOG_LAMBDA` through the family's `log` link (`lambda = exp(prediction)`); the shape `K` is the
family's `k`, a `residual`-role parameter. An event-time record is placed at time 0 and carries the
event time as its value (the family reads the record value, as in `validation/tte/`).

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| LAMBDA0 | 0.0004 | d^-K (declared `1`) | positive | hazard scale on placebo |
| BETA | 0.48 | L/(mg.d) | real | log hazard ratio per mg.d/L of AUC |
| K | 1.3 | 1 | positive | Weibull shape (hazard rising with time) |
| Var(ETA_V) | 0.04 | 1 | variance | inert, held in the fit (below) |

`LAMBDA0`'s unit depends on the shape `K`, which is estimated, so it is declared dimensionless.

The grammar requires exactly one structural component and one subject-level random-effect block. The
component is the subject's one-compartment disposition (a `generic_ode` with state `central`, no dose
records), which the event-time record does not read. The block holds one effect, `ETA_V`, on the
volume `V_i = VI * exp(ETA_V)`, which no record reads either. An effect that enters no record leaves
every subject's integral equal to its integrand, so the `LaplaceContinuous` objective is here the exact
likelihood of the event times. Its variance has no information, so the fit holds it with the analysis
request [`held-request.json`](held-request.json).

## Data

The data are synthetic. 120 subjects, 30 per arm, take placebo or 100, 200 or 400 mg once daily;
`DOSE`, `CLI` (lognormal around 120 L/d) and `VI` (around 50 L) are covariates. Follow-up ends at
day 364. [`generate.py`](generate.py) draws each event time by inversion, `T = (E / lambda_i)^(1/K)`
with `E ~ Exp(1)`, from the generating values above (seed 2361106; standard library only, no MANTRA
code) and writes an event after day 364 as a `censored_observation` with `direction: right` and
`uloq: 364`. 27 of 120 records are right-censored (13, 10, 4 and 0 in the four arms).

A script writes the data because the library's `simulate` generator applies only a left-censoring
(LLOQ) rule. `mantra simulate` itself censors administratively: on
[`followup-design.events.json`](followup-design.events.json) (`generate.py --design`, the same
subjects with every record right-censored at day 364) it draws each event time and reports a draw
within follow-up as observed and a later one as censored. The `simulate` workflow runs it (62 of 240
records censored over two replicates).

## Likelihood and objective

An observed time contributes `-ln f(t) = -ln lambda_i - ln K - (K - 1) ln t + lambda_i t^K`; a
right-censored record `-ln S(364) = lambda_i 364^K`. The population objective is `LaplaceContinuous`
(exact here, see above).

`weibull_ph` declares `ExpectedInformationSupport::ClosedForm` for its prediction-bound parameter
(`1 / lambda^2`). The shape `K` has no expected-information entry: the fitter's residual block is
replaced by the empirical outer product of the subjects' scores (issue #200), and the fit's boundary
diagnostics say so. That diagnostic leaves the uncertainty report unqualified although the observed
Hessian it uses (`full_observed_laplace_hessian`) is positive definite. `bfgs` and `lbfgs` reach the
same estimates; with `bfgs` the report is also unqualified, its diagnostic reading the missing entry
for `K` as an uninformed coordinate.

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/weibull-tte-exposure
target/release/mantra model check $D/model.json
target/release/mantra inspect-model $D/model.json
target/release/mantra simulate $D/model.json $D/followup-design.events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --held-request $D/held-request.json --threads 1
```

The checked fit starts from `LAMBDA0 = 0.001, BETA = 0.2, K = 1` and converges in 9 iterations
(about 3 s):

| Parameter | Generating value | Estimate | SE |
|---|--:|--:|--:|
| LAMBDA0 | 0.0004 | 0.00023 | 0.00016 |
| BETA (L/(mg.d)) | 0.48 | 0.62 | 0.09 |
| K | 1.3 | 1.38 | 0.12 |

`LAMBDA0` and `K` are strongly correlated (estimate correlation -0.97: a scale and a shape read from one time per subject).
`BETA` lies 1.6 standard errors above its generating value; one data set of 120 subjects says no
more than that.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

A Kaplan-Meier check (`mantra.survival-vpc-request/v1alpha1`) by dose arm (`stratify` on `DOSE` with breaks 50, 150 and 300 mg): each arm's observed Kaplan-Meier curve against the 90% interval of the replicates' curves (band, median dashed), event times beyond 364 days censored there on both sides alike.

![Kaplan-Meier predictive check by dose arm](figures/vpc.svg)

## Limitations

- Exposure is one number per subject; the hazard does not follow the concentration over time
  (`docs/likelihood-library.md`: a pointwise family reads one prediction per record).
- No frailty: with one event per subject a random effect on the hazard is confounded with the
  Weibull shape. The inert `ETA_V` exists only because the compiler requires a subject-level block (issue #389).
- Only administrative right censoring; no dropout, left truncation or repeated events.
- `generate.py` repeats the generating values written in `model.json`; change both together.

## References

- Holford N. A time to event tutorial for pharmacometricians. CPT Pharmacometrics Syst Pharmacol.
  2013;2(5):e43. [doi:10.1038/psp.2013.18](https://doi.org/10.1038/psp.2013.18)
