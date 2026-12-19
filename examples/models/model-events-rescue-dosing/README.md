# Model-triggered dosing: a rescue dose when the concentration falls below a target

In therapeutic drug monitoring and in rescue protocols, a dose is given *because* the patient's
level fell below a target: its time is a consequence of the patient's own pharmacokinetics, not a
line in the dosing record. A model that is handed those dose times as data treats a decision the
model drives as if it were fixed. This example declares the decision in the model instead: a
**model event rule** (issue #194) that gives a 500 mg IV rescue dose 1 h after the concentration
first falls through 10 mg/L. The supplied events hold only the loading dose and the samples; the
engine locates each subject's crossing on its own trajectory, applies the dose, and differentiates
through the crossing time.

**Provenance:** inspired by doses a model generates at times it computes, as mrgsolve documents
them (modeled events and modeled doses, chapter 12 of its user guide). No mrgsolve program,
published model or data set is reproduced: this is a one-compartment IV model with illustrative
values, and the data are synthetic.
**Status:** runnable. This example is a regression check, not validation; see
[`validation/model_events/`](../../../validation/model_events/README.md) for the exact timing
derivatives against closed forms, the agreement with an independent oracle, the comparison with
mrgsolve's dynamic-dosing example and the recovery study through threshold decisions.

## Model

One compartment, written as a `generic_ode` because a rule's generated instants are moving stops
of the integrator's event loop (the package's notice `proved_affine_kept_on_integrator` says so: the
system is affine and would otherwise run on the matrix exponential):

    dA/dt = -(CL_i / V_i) A,      CONC = A / V_i
    CL_i = CL * exp(ETA_CL),      V_i = V * exp(ETA_V)

`CONC` is an output port (mg/L), read by the endpoint and by the rule.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 5.0 | L/h | positive | typical clearance |
| V | 50.0 | L | positive | typical volume |
| SIGMA_ADD | 0.3 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

Random effects: one subject-level block, `ETA_CL` and `ETA_V`, diag(0.04, 0.01).

The rule (`scientific_model.model_events`):

```json
{"id": "rescue", "lifecycle": "once",
 "trigger": {"kind": "threshold", "direction": "falling",
             "expression": {"op": "divide", "numerator": {"op": "state", "id": "A"},
                            "denominator": {"op": "individual", "id": "V_i"}},
             "threshold": {"source": "literal", "value": 10.0}},
 "events": [{"delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
             "action": {"kind": "dose", "administration": "iv",
                        "amount": {"source": "literal", "value": 500.0}}}]}
```

The crossing is located on the flow (the integrator's dense output, never a solver step), and its
time `t*` is differentiated exactly by the implicit function theorem, `dt*/dp = -(dg/dx . dx/dp) /
(dg/dx . f)`, at every derivative order; the dose follows at `t* + 1 h`. `lifecycle: once` gives one
rescue per subject. For the typical subject the concentration falls through 10 mg/L at
`ln(2) / 0.1 = 6.93 h`, so the rescue is at 7.93 h.

`build.sh` writes the package with `mantra model` commands; the output port is `add-output`, and the
rule is the one `patch`, since the authoring vocabulary has no leaf for a model-triggered event yet.

## Data

Synthetic: 16 subjects, each given 1000 mg as an IV bolus at time 0 and sampled at 0.5, 1, 2, 4,
13, 16, 20, 24 and 30 h (`DV`, mg/L; 144 observations). No rescue dose is in the events. The
design is written by `design.py`; the values were simulated by `mantra simulate` with seed 2361107,
each subject's rescue placed on its own simulated trajectory. No record is censored or missing.

The sampling skips 4 to 13 h on purpose. A threshold decision is piecewise constant in the
parameters, so the objective jumps where one changes: a rescue that moves across an observation
time moves that observation by 500 mg / V, about 10 mg/L. With the samples away from the
crossings, the fit's iterates do not walk across such a jump (the recovery study in
`validation/model_events` uses the same device). In this draw the subjects' rescue times range
from 6.6 to 14.0 h; the one rescue after 13 h stays between its subject's 13 and 16 h samples at the
estimates.

## Likelihood and objective

`DV` uses `combined_normal`: variance `SIGMA_ADD^2 + (SIGMA_PROP * CONC)^2`. The population
objective is `LaplaceContinuous`; each evaluation, every conditional-mode iterate included,
decides the subject's events on the trajectory at its own point. A decision adds no derivative
term; the crossing's timing derivatives are the exact ones above.

## Running it

```sh
target/release/mantra model check examples/models/model-events-rescue-dosing/model.json
target/release/mantra model-events examples/models/model-events-rescue-dosing/model.json \
    examples/models/model-events-rescue-dosing/events.json --output trace.json
target/release/mantra simulate examples/models/model-events-rescue-dosing/model.json \
    examples/models/model-events-rescue-dosing/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population examples/models/model-events-rescue-dosing/model.json \
    examples/models/model-events-rescue-dosing/events.json
target/release/mantra fit start.model.json examples/models/model-events-rescue-dosing/events.json --threads 1
target/release/mantra model-events examples/models/model-events-rescue-dosing/model.json \
    examples/models/model-events-rescue-dosing/events.json --fit fit.json
```

`mantra model-events` writes the generated-event trace (`mantra.model-event-trace/v1alpha1`): for
each subject its located crossings with their transversality, and each generated event with its
time, trigger, status and `time_located: true`. At the package's values and zero random effects
every subject's crossing is at 6.93 h, with transversality 3.0 (the quantity refused at or below
`1e-6`).

`start.model.json` is the package with `CL = 7` and `V = 40`. The fit (`rtr`) converges in 16
iterations, about a minute with one thread, with a qualified uncertainty report:

| Quantity | Generating | This draw's realized value | Estimate (SE) |
|---|---|---|---|
| CL (L/h) | 5.0 | 4.61 (geometric mean) | 4.60 (0.23) |
| V (L) | 50.0 | 49.4 (geometric mean) | 49.1 (1.7) |
| Omega CL | 0.04 | 0.036 | 0.038 (0.014) |
| Omega V | 0.01 | 0.015 | 0.018 (0.007) |
| SIGMA_ADD (mg/L) | 0.3 | | 0.34 (0.09) |
| SIGMA_PROP | 0.1 | | 0.088 (0.008) |
| objective (`LaplaceContinuous`) | | | 249.87 |

The realized column is the mean and variance of the random effects the simulation drew: this draw's
clearances average 8% below the typical value, and the fit recovers the data set's own value. The
result's `model_events` states, at the estimates and modes, 16 crossings resolved and applied and a
smallest transversality of 1.51, far from the refusal band. At the fitted typical values the
crossing moves to 7.59 h and the rescue to 8.59 h (the `model-events-fitted` workflow).

`mantra diagnostics` refuses the model by name: it would run the model without the events its
rules generate. The commands that take a model with rules are `simulate`, `evaluate-population`,
`model-events`, `fit`, `fit-pipeline` and `uncertainty`.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The check is uncorrected and against time (`x: time`, issue #393): the rescue doses are not in the events, and each replicate's rules give them at its own times, so `mantra vpc` refuses by name what reads the design's dose times (time after dose, a selection by dose); a prediction correction would declare its reference as the typical trajectory with the doses the rules generate on it (`typical_with_model_events`, issue #405), and none is drawn here. The replicates compare what the rule does, not only the planned dose: the rescue doses (near 8 h for a typical subject) hold the concentrations up between the 4 h and 13 h samples, where the planned dose alone would have them fall by more than half. One observed percentile of 27 (the 95th at 0.5 h) falls just above its interval.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- The objective is discontinuous where a decision changes. A design with samples close to the
  crossing times lets the fit cross such a jump: a first draft of this example, with a rule that
  fired each time the concentration fell through the target (four rescues per subject) and samples
  every few hours, took about 70 s for one `evaluate-population` of 16 subjects, and with larger
  variances one subject's conditional Hessian was not positive definite at its mode (the evaluation
  fails by name). This version gives one rescue per subject and keeps the samples away from it.
- A crossing that is tangential, a touch within `1e-8` of the threshold, or a jump across the
  threshold at a record is refused by name (`docs/model-events.md`).
- `diagnostics`, `information` and the other commands not listed above refuse a model with rules.
- No NONMEM, mrgsolve or other tool's behaviour is claimed.

## References

- mrgsolve user guide, chapter 12: Modeled events (simple MTIME, section 12.3; modeled doses,
  section 12.5). Metrum Research Group. <https://mrgsolve.org/user-guide/mtime.html>
