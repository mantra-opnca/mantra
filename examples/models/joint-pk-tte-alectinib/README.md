# Joint model of longitudinal PK and progression-free survival (alectinib-inspired)

Does a patient's drug exposure change their risk of disease progression? A joint model answers that
from one likelihood: the concentration measurements inform each patient's individual pharmacokinetics,
and the same individual concentration trajectory drives the hazard of progression, so uncertainty in a
patient's exposure is integrated over rather than plugged in. This example is a population PK model
with a progression hazard that follows the current concentration: a `time_to_event` endpoint
(issue #387) whose prediction is the hazard, integrated by the compiler into a cumulative-hazard state,
with event times drawn by the simulator.

**Provenance:** inspired by Lin et al. (2024), a proof-of-concept joint model of alectinib trough
concentrations and progression-free survival (PFS) in ALK-positive non-small-cell lung cancer. From the
abstract and record we could read: the longitudinal part was a mixed-effects model of
sigmoid-transformed trough concentrations, the survival part a proportional-hazards model, and the
associations the current and the averaged transformed trough concentration (a hazard ratio of 0.891 per
unit of the averaged one, 95% CI 0.805-0.988), where conventional and time-dependent Cox models found no
significant relationship. Adapted here: the joint estimation and a **current-value** association.
Different here: the longitudinal part is a one-compartment PK model of concentrations (not a mixed model
of transformed troughs), the baseline hazard is constant (not semi-parametric), the association is on
the untransformed concentration, and every parameter value is this example's own. The apparent
clearance and volume are illustrative values chosen to give a steady state near 0.6 mg/L under
600 mg twice daily; they are not taken from a verified alectinib population PK source. The data are synthetic; no
study data are used. (The task brief named "Groenland SL et al." for this DOI; the DOI resolves to Lin
et al., cited below.)
**Status:** runnable. This example is a regression check, not validation; parametric survival
likelihoods, and the trajectory-driven `time_to_event` endpoint with its event-time simulator, are
checked in [`validation/tte/`](../../../validation/tte/README.md).

## Model

Time in days, amounts in mg, concentrations in mg/L. Drug input is a zero-order rate of 1200 mg/d
(600 mg twice daily, averaged; see Limitations) into the central amount `A`:

    dA/dt  = R(t) - CL_i / V * A                    C(t) = A / V
    h(t)   = H0 * exp(BETA * (C(t) - 0.6))          (output port HAZ, the PFS endpoint's prediction)
    CL_i = CL * exp(ETA_CL),   ETA_CL ~ N(0, 0.12)

The model declares the hazard once, as the `PFS` endpoint's prediction; the compiler adds the
cumulative hazard `H(t) = integral_0^t h(s) ds` as a state of the same `generic_ode`, integrated with
the PK by the same solver. `0.6 mg/L` is a fixed reference concentration, so
`H0` is the hazard at the reference and `exp(BETA * 0.1)` the hazard ratio per 0.1 mg/L.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 1966 | L/d | positive | apparent clearance (81.9 L/h; illustrative) |
| V | 4016 | L | positive | apparent volume |
| Var(ETA_CL) | 0.12 | 1 | | between-subject variance of log CL |
| H0 | 0.0027 | 1/d | positive | hazard at C = 0.6 mg/L (median PFS about 8.5 months) |
| BETA | -3.0 | L/mg | real | log hazard ratio per mg/L: HR 0.74 per +0.1 mg/L |
| PROP | 0.15 | 1 | nonnegative | proportional residual SD of concentrations |

## Data

Synthetic, written by `generate.py` (NumPy/SciPy only, independent of MANTRA, seed 2365006): 30
subjects on the 1200 mg/d input for 548 days (18 months). For each subject the script draws `ETA_CL`,
computes `C(t)` in closed form, integrates `H(t)` by adaptive quadrature and solves `H(T) = -ln U` by
Brent's method; a subject whose `H(548) < -ln U` is censored at 548 days. Concentrations are sampled
at days 1, 7, 28, 84, 168 and 336 while the subject is progression-free, with 15% proportional error.
The result: 21 progressions and 9 administratively censored subjects, 151 concentration records.
Each subject also carries its end of follow-up, 548 days, as the covariate `FU`, which the model's
`end_of_follow_up` names.

Record states: a progression is an `observation` on endpoint `PFS` **at the event time**, its value
the time in days (a value that is not its own time is refused); a censored subject is a
`censored_observation` with `direction: right` on `PFS` at 548 days.
The dose record precedes every observation. Concentration samples after progression do not exist in
the design (treatment and sampling stop at progression).

The data come from the independent script rather than `mantra simulate`, so that what the example
checks of the simulator does not also produce its data. `mantra simulate` draws the same law: for each
subject a uniform `U`, the time where `H(t) = -ln U` found on the solver's dense output, an
observation at that time if it falls before `FU` and a right-censored record at `FU` otherwise
(workflow `simulate`).

## Likelihood and objective

- `CONC`: `proportional_normal` on the output `CONC`.
- `PFS`: `time_to_event(end_of_follow_up = FU)` on the prediction `h(t)` (output `HAZ`): an event
  contributes `-ln f(t) = H(t) - ln h(t)`, a right-censored record `-ln S(t) = H(t)`.

The population objective is `LaplaceContinuous` over `ETA_CL`: each subject's concentrations and
survival record are integrated over the same random effect. That is the joint likelihood. A
**two-stage plug-in analysis** would instead fit the PK first, fix each subject's empirical Bayes
estimate of `C(t)`, and fit the hazard on those predicted concentrations as if they were known: it
ignores the uncertainty in each subject's exposure, lets no survival information inform the PK, and
tends to bias the association towards zero when the exposure is poorly determined. Here the progression
record also informs `ETA_CL`, and the uncertainty of `BETA` includes the exposure's.

At the package's values a hand computation in NumPy/SciPy (closed-form `C(t)`, quadrature for `H`) of
four subjects' conditional negative log-likelihoods at MANTRA's conditional modes agrees with
`evaluate-population`'s `conditional_nll` to about 1e-9 (a one-off check while building the example,
not part of the harness).

**What runs.** A `time_to_event` endpoint declares `MonteCarloScore` expected information, so the
default optimizer `rtr` builds its metric from simulated replicate data sets, each subject's event time
drawn afresh. Its uncertainty step reports standard errors from `full_observed_laplace_hessian`, the
observed Hessian of the Laplace objective in the declared charts. The fit and every simulation use
`--generic-ode-rtol 1e-10`.

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/joint-pk-tte-alectinib
target/release/mantra model check $D/model.json
target/release/mantra evaluate-population $D/model.json $D/events.json --generic-ode-rtol 1e-10
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 \
    --generic-ode-rtol 1e-10 --threads 1
target/release/mantra fit $D/model.json $D/events.json --max-iterations 300 \
    --generic-ode-rtol 1e-10 --threads 1 --output fit.json
target/release/mantra simulate $D/model.json $D/events.json --fit fit.json --replicates 200 \
    --seed 736 --generic-ode-rtol 1e-10 --threads 1 --output sim.json
target/release/mantra vpc $D/model.json $D/events.json --fit fit.json --simulation sim.json \
    --request $D/vpc-request.json --output vpc.json
.venv/bin/python3 -I $D/generate.py --output /tmp/events.json                       # regenerate the data
```

The checked fit starts from `CL = 1500, V = 3000, H0 = 0.002, BETA = 0` (no association), `PROP = 0.25`
and converges with the default `rtr` (objective 24.773, qualified, `expected/fit.json`), at the same
objective and estimates as the earlier hand-written model's `lbfgs` fit, whose `custom` likelihood read
a cumulative-hazard state it declared itself:

| Parameter | Generating value | Estimate (SE) |
|---|---|---|
| CL | 1966 L/d | 1904 (111) |
| V | 4016 L | 3814 (135) |
| Var(ETA_CL) | 0.12 | 0.095 (0.026) |
| H0 | 0.0027 1/d | 0.0024 (0.0005) |
| BETA | -3.0 L/mg | -2.0 (1.2) |
| PROP | 0.15 | 0.151 (0.010) |

`BETA` is within one standard error of its generating value; with 21 events and a between-subject
spread of steady-state concentration of about 0.2 mg/L, the association is estimated imprecisely.

The Kaplan-Meier predictive check (`vpc-request.json`: 200 replicates of the fitted model on the
observed design, each subject's progression time drawn from its own hazard and censored at its `FU`)
keeps the observed curve inside the replicates' 90% interval over the 18 months:

![Kaplan-Meier VPC of progression-free survival](figures/vpc.svg)

The concentrations are checked against the same replicates (`vpc-conc-*` workflows, request
`vpc-request-conc.json`, uncorrected): the observed 5th, 50th and 95th percentiles at each sampling day
against the 90% interval of each across the replicates. Sampling stops at each subject's observed
progression, so 14 of the 30 subjects are left at day 336, and they are the ones whose higher
concentrations lowered their hazard (`BETA < 0`). The replicates keep those sampling times but draw each
subject's clearance afresh, so they do not select on it: the observed median at day 336 (0.85 mg/L)
lies above its interval (0.52 to 0.77 mg/L). That is informative dropout, which the check reads as the
design's and does not simulate; the other 17 observed percentiles lie inside their intervals but one
(the 95th at day 1, just above).

![VPC of the concentrations](figures/vpc-conc.svg)

## Limitations

- A simulated progression does not stop the subject's concentration sampling: the simulator keeps
  every other endpoint's records (no dropout after the event), so the concentration check cannot
  reproduce the dropout the data have (above; issue #401 tracks terminal events).
- Twice-daily dosing is averaged to a zero-order input: a dose record every 12 hours for 18 months
  would make the events file hundreds of times larger, and with an elimination half-life of about 1.4
  days the within-day fluctuation is modest. The hazard therefore follows the smoothed concentration.
- A constant baseline hazard; no averaged-exposure association (it would be a third state
  integrating `C`), no dose reductions or interruptions, no informative dropout.
- One event per subject: repeated events, left truncation and left- or interval-censored event
  records are refused by name.

## References

- Lin L, van der Noort V, Steeghs N, Ruiter G, Beijnen JH, Huitema ADR. A joint model of longitudinal
  pharmacokinetic and time-to-event data to study exposure-response relationships: a proof-of-concept
  study with alectinib. Cancer Chemother Pharmacol. 2024;94(3):453-459.
  [doi:10.1007/s00280-024-04698-w](https://doi.org/10.1007/s00280-024-04698-w)
