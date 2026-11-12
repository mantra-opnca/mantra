# Model-triggered events (issue #194)

A model rule (`scientific_model.model_events`, `docs/model-events.md`) emits a dose, a reset or a
solver stop at a time the model computes: after the state start, after a supplied record, or after
an earlier generated event, with a delay that is a literal or an individual parameter. The events
are generated in a declared total order, applied by the same flow composition a moving switch uses
(so their times carry exact derivatives at every order), and traced.

This page compares MANTRA with **independent closed forms** and with **explicit event tables**
written by hand. The closed forms are in `validation/scripts/model_events_evidence.py` and use no
MANTRA code; the reference oracle `mantra_reference::model_events` shares only the declaration types
with the engine and is exercised in `crates/mantra-engine/tests/model_events_execution.rs`. No
claim of compatibility with another tool's event handling is made: a rule is a declared part of a
MANTRA model, evaluated by MANTRA, and no external program was run for this page.

The system is `dA/dt = -k A` with `k = K exp(ETA_K)`, a 10 mg dose at 0 and a rescue dose of 5 mg
`TRES exp(ETA_T)` hours after the state start (`TRES = 6 h`, `ETA = (0.1, 0.1)`), observed at 1, 3,
5, 8, 10, 14 and 20 h. After the dose `A = 10 exp(-k t) + 5 exp(-k (t - tau))`, so
`dA/dETA_T = 5 k tau exp(-k (t - tau))` for `t > tau` and **zero before it**: a solver that treats
the generated time as data returns zero everywhere.

## What MANTRA computes against the closed forms

<!-- generated:model-events-agreement:begin -->
| scenario | value | d/dETA_T | d2/dETA_T2 | d/dETA_K (abs) |
|---|---:|---:|---:|---:|
| rescue dose at `TRES * exp(ETA_T)` | 5.33e-11 | 8.99e-11 | 8.99e-11 | 1.28e-09 |
| `model_event_reached` switch at the same instant | 4.41e-11 | 1.21e-10 | 1.17e-10 | 1.13e-09 |

Relative to the largest magnitude on the grid; the tolerances are 2e-06, 5e-05 and 0.0005.
<!-- generated:model-events-agreement:end -->

The second row is the same system with the elimination rate doubling at the rescue dose, written
with the readable leaf `model_event_reached("rescue", 0)` instead of a time comparison: the leaf is
lowered at compile time to the anchored moving switch of that event's trigger and delay, so the
switch and the dose share one exact instant and are crossed together.

![A rescue dose at a model-computed time and its timing derivative](assets/model_events_timing.svg)

## Generated events equal the explicit event table

Each scenario below is run twice: once from a rule, once from an event document that lists the same
doses at the same times. At fixed times the two take the same arithmetic and agree bit for bit.

<!-- generated:model-events-twins:begin -->
| scenario | events | bitwise equal to the explicit table | error to closed form |
|---|---|:---:|---:|
| chain | a dose 2.5 h after the state start and another 4 h after that one | yes | 6.34e-07 |
| each_dose | a 1 mg dose 2.5 h after every supplied dose (a follow-up dose per supplied dose) | yes | 3.75e-07 |
| series | a batch of three 1 mg doses 4 h apart, the first 2.5 h after the state start | yes | 4.56e-07 |
<!-- generated:model-events-twins:end -->

## Timelines of the kind the mrgsolve guide documents

Two timelines the [mrgsolve modeled-events guide, section 12.3](https://mrgsolve.org/user-guide/mtime.html)
describes (a stop at `mtime(14.12)` with no dose or observation, and a stop at `TIME + 8.2` after a
dose) and the retimed dose series of its [`evtools-9`
cohort 5](https://mrgsolve.org/blog/posts/evtools.html#evtools-9-pre-code-dosing-cohorts-in-the-model)
(75 mg beginning at 48 h) are recreated here as MANTRA model rules and compared with independent
closed forms and an explicit event table. **No mrgsolve program was run:** the guide and the blog
post (read 2026-11-11; the `mrgsolve/dynamic-dosing` repository at its default branch) are the
sources of the timelines' shape, and every expected number is computed here. The published
vignettes are scheduling examples, not evidence of state-responsive dosing. The stops change the
elimination rate through the readable leaf `model_event_reached("rescue", 0)`.

<!-- generated:model-events-timelines:begin -->
| timeline | value | d/dETA_K |
|---|---:|---:|
| a stop at 14.12 h with no dose or observation (`mtime(14.12)`) | 1.66e-10 | 2.21e-09 |
| a stop 8.2 h after every dose (`TIME + 8.2`) | 5.97e-09 | 2.99e-08 |

A retimed series, 75 mg from 48 h every 24 h (four doses, after a 100 mg dose at 0): bitwise equal to its explicit event table: yes; error to the closed form 4.58e-08.
<!-- generated:model-events-timelines:end -->

The state-responsive platelet monitoring of the same repository (a dose held when a measured count
is below a limit) needs a dose value that reads the state at the visit, which this increment
refuses by name (`docs/model-events.md`); it is not recreated.

## Threshold triggers: crossings located on the flow

A threshold rule fires where a function of the amounts crosses a number, in a direction. The
crossing is located on the subject's own flow, from the integrator's dense output (below), and its
timing derivatives are found exactly, at every order, when the solve reaches it. The system
is `dA/dt = -k A` with 100 mg at 0 and a 60 mg rescue dose at every falling crossing of 20 mg, so the
crossings are at `ln(5)/k` and every `ln(4)/k` after it; the second system is a depot-central course
whose central amount rises through 20 mg once. Below, each rescue's delay and the rule's hysteresis
change which crossings fire: a rule that has fired rearms only if the amount is back at the threshold
plus the hysteresis, which on a decay is at the rescue dose or never.

<!-- generated:model-events-threshold:begin -->
| threshold rule | value | d/dETA_K | d2/dETA_K2 |
|---|---:|---:|---:|
| a 60 mg dose each time `A` falls to 20 | 9.02e-09 | 6.69e-09 | 7.87e-09 |
| 10 mg into the central compartment each time it rises through 20 | 5.99e-10 | 3.70e-10 | 2.44e-09 |

Relative to the largest magnitude on the grid; the derivatives of the closed form are Richardson-extrapolated central differences. The crossing's time is `ln(5)/k` and the state just after it is 80, so `d(tau)/dETA_K = -tau`.

| rescue delay (h) | hysteresis (mg) | events the engine applies (h) | max abs error to closed form |
|---:|---:|---|---:|
| 0 | 0 | 4.854265, 9.035502, 13.216739, 17.397976 | 4.30e-08 |
| 3 | 0 | 7.854265, 14.518461 | 2.26e-08 |
| 3 | 10 | 7.854265, 14.518461 | 2.26e-08 |
| 3 | 100 | 7.854265 | 1.27e-08 |
<!-- generated:model-events-threshold:end -->

### Located inside the solve (issue #326)

The crossings are found on each accepted step of the subject's value-only solve, from the stepper's
dense output: the signed function is sampled at both ends and eight interior points of every step,
every turning point that faces the threshold is refined by golden section, and every sign change by an
Illinois iteration. A subject with `c` crossings costs `c + 1` solves (#194's uniform scan of 256
points, and its bisection, cost 40 to 60 solves for each). What #194's scan could not see, two
crossings within one cell and a crossing just after a jump, is found; a turning point within `1e-8` of
the function's scale of the threshold is refused, since the decision solve's own error (about `1e-9`
of the state's scale at its tightened `rtol` of `1e-10`) does not decide whether it crosses.

<!-- generated:model-events-detection:begin -->
| case | located (h) | closed form (h) | pair or jump to crossing (h) | relative residual |
|---|---|---|---:|---:|
| rising and falling crossings of a level 1e-5 below the central peak | 1.474063, 1.488243 | 1.474063, 1.488243 | 0.0142 | 1.32e-09 |
| falling crossings of 25 mg; 6.3 mg into the central compartment at 6 h | 5.121030, 6.011945 | 5.121030, 6.011945 | 0.0119 | 1.95e-10 |

The old scan's cell on this 12 h course was 12/256 = 0.047 h: the close pair, and the jump and the crossing after it, each lie inside one cell. The residual is the closed-form amount at the located time against the level, relative to the level: near the peak the slope is small and the time is ill conditioned, so this, not the time, is what the solve's accuracy bounds. A level 1e-12 below the peak is refused: "unsupported feature: subject 1: model event rule up: the function touches the threshold at about 1.4811402658139132 without crossing it; a tangential crossing is refused (issue #194)"
<!-- generated:model-events-detection:end -->

A crossing whose rate vanishes against the function's scale and a function that jumps across the
threshold at a record are refused by name, and a fit of a model with a threshold is refused.

## Beside the model's dose values and processed values (issue #326)

A rule may be triggered by the administration of a dose whose lag the model supplies: it fires at
the dose's moving instant, so its event moves with the lag. A processed value's window may hold a
generated jump, and a read on it (the window's maximum, the stretch above a level it starts) moves
with the jump. Each against its closed form, to second order in `ETA_T`:

<!-- generated:model-events-beside:begin -->
| scenario | value | d/dETA_T | d2/dETA_T2 | d/dETA_K |
|---|---:|---:|---:|---:|
| rescue 2 h after each administration the model lags by `0.5 exp(ETA_T)`, `A` on the grid | 2.99e-10 | 2.99e-10 | 2.99e-10 | 6.45e-09 |
| window maximum, on the generated jump | 6.63e-11 | 3.65e-10 | 3.65e-10 | 6.93e-10 |
| its time, from the window's start | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| time above 5.5 mg, which the jump starts | 2.88e-10 | 2.99e-10 | 1.44e-10 | 4.19e-10 |

The first row is relative to the largest magnitude on the grid (the eta_K column absolute), the others to `max(|closed form|, 1)`; the tolerances are the table above's. A read on the generated jump taken as data would give the maximum the derivative `5 k tau` (10.993) in place of `-10 k tau exp(-k tau)` (-2.440).
<!-- generated:model-events-beside:end -->

A generated event at a model-lagged dose's administration or at a corner of a spread dose's arrival
window is refused when the solve reaches the dose; a threshold, delay or event value that reads a
processed value is refused when the model compiles
(`crates/mantra-engine/tests/model_events_dose_values.rs`).

## Rule memory, guards and state reads (issue #326)

A monitored regimen: 10 mg every 12 h at `10 (1 - 0.25 count)` with bioavailability `1 - hold`
(dose values that read two registers), and a visit every 24 h, before the dose at its time, where a
rule lifts a hold from the previous visit and steps the dose down (`set` at the visit's own instant),
and a second rule, guarded by the assessed amount, holds the next doses where it is above 10 mg. The
engine's decisions and registers against a protocol loop written here, and its amounts against the
closed form; and a top-up dose whose amount reads the state just before it, at its moving instant:

<!-- generated:model-events-memory:begin -->
| visit (h) | amount (mg) | next doses | step-downs | margin | agrees |
|---:|---:|---|---:|---:|---|
| 24 | 7.8073 | given | 0 | 0.219 | yes |
| 48 | 9.8800 | given | 0 | 0.012 | yes |
| 72 | 10.4303 | held | 0 | 0.041 | yes |
| 96 | 2.7691 | given | 1 | 0.723 | yes |
| 120 | 6.5906 | given | 1 | 0.341 | yes |

| scenario | value | first derivative | second derivative |
|---|---:|---:|---:|
| monitored regimen, `A` on the grid, in `ETA_K` | 8.47e-11 | 3.48e-10 | 1.28e-09 |
| top-up of `5 + A/2` read before it, in `ETA_T` | 1.12e-10 | 2.02e-10 | 2.02e-10 |

The margin is the hold's comparison of the assessed amount with the limit, relative to its sides; one within `1e-6` that would change the decision is refused by name.
<!-- generated:model-events-memory:end -->

### Against mrgsolve's platelet monitoring example (on demand)

mrgsolve's dynamic-dosing example doses valemetostat daily as a zero-order infusion whose duration
and bioavailability the model supplies, and holds, restarts and steps down the dose on the platelets
it measures at clinic visits. `fixtures/platelet.model.json` is our own re-expression of the
published equations at the reference covariates: the monitor is four registers set by two guarded
rules at a `VISIT` marker, read by the model's dose values. Two translation choices, both stated in
the fixture: the Emax terms are written in the ratio to their EC50, and the effect compartment
starts at `1e-30` mg/L, since the first Emax term's exponent is below one and its derivative is
unbounded at exactly zero. Both simulators run the same subjects at the same random effects
(`just on-demand model-events-platelet`, `validation/scripts/model_events_platelet.py`); the slice
`prediction` has no residual error, and the slice `measured` gives MANTRA mrgsolve's own residual
draw at each visit (`--supplied-draws`, `--guard-reads measured`):

<!-- generated:model-events-platelet:begin -->
| slice | subject | holds | step-downs | stopped | hold / dose hours differing | platelets (max rel.) | visit draw (max abs.) | smallest decisive margin |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| prediction | 1 | 0 | 0 | no | 0 / 0 | 3.14e-09 | - | 0.539 |
| prediction | 2 | 0 | 0 | no | 0 / 0 | 3.46e-10 | - | 0.667 |
| prediction | 3 | 0 | 0 | no | 0 / 0 | 3.78e-09 | - | 0.524 |
| prediction | 4 | 0 | 0 | no | 0 / 0 | 4.01e-09 | - | 0.377 |
| prediction | 5 | 3 | 3 | no | 0 / 0 | 2.00e-07 | - | 0.015 |
| prediction | 6 | 4 | 4 | yes | 0 / 0 | 3.82e-07 | - | 0.030 |
| prediction | 7 | 3 | 3 | no | 0 / 0 | 9.35e-07 | - | 0.005 |
| prediction | 8 | 0 | 0 | no | 0 / 0 | 5.92e-09 | - | 0.603 |
| measured | 1 | 0 | 0 | no | 0 / 0 | 3.14e-09 | 2.22e-16 | 0.096 |
| measured | 2 | 0 | 0 | no | 0 / 0 | 3.46e-10 | 2.22e-16 | 0.474 |
| measured | 3 | 0 | 0 | no | 0 / 0 | 3.78e-09 | 1.11e-16 | 0.595 |
| measured | 4 | 0 | 0 | no | 0 / 0 | 4.01e-09 | 2.22e-16 | 0.299 |
| measured | 5 | 3 | 3 | no | 0 / 0 | 3.46e-07 | 1.11e-16 | 0.045 |
| measured | 6 | 4 | 4 | yes | 0 / 0 | 4.07e-07 | 1.11e-16 | 0.017 |
| measured | 7 | 4 | 4 | yes | 0 / 0 | 9.35e-07 | 1.11e-16 | 0.027 |
| measured | 8 | 1 | 1 | no | 0 / 0 | 5.92e-09 | 1.11e-16 | 0.250 |

8 subjects, 9241 hours each, mrgsolve 2.0.1 on `model/platelet.mod` (sha256 `3428f2e12eb5`), `model/monitor.h` (sha256 `b1b3c82c1c9d`) at commit `abab83da964b` (GPL-2.0, fetched at run time and not committed). Random effects from the published Omega, 194 drawn to keep 8 within the truncation. The platelets agree within 0.0001 relative at every hour; every hour's hold and dose agree; in the measured slice each visit reads mrgsolve's own draw (the measured value over the prediction, `1 + sigma z`, within rounding). MANTRA revision: `c3a243d149`.
<!-- generated:model-events-platelet:end -->

## Order, ties and the horizon

<!-- generated:model-events-order:begin -->
| a reset and a 20 mg dose at 7.5 h, applied | max abs error |
|---|---:|
| dose first | 3.27e-07 |
| reset first | 5.86e-07 |

A generated event after the last record: 1 emitted, 0 applied, 1 beyond the horizon, and the solve is bitwise the one without the rule.
<!-- generated:model-events-order:end -->

A generated event is ordered by `(time, priority, rule position, ordinal)`. Two rules at one time and
one priority, and a generated event at the time of any supplied record, are refused by name for the
subject rather than ordered by accident:

<!-- generated:model-events-refusals:begin -->
| case | message |
|---|---|
| tie with record | validation error: subject 1: model event rule r: event 0 falls at 8, together with the record at source row 4; whether that record sees the state before or after a generated event is not declared, so the tie is refused (move the event or the record) (issue #194) |
| two rules one priority | validation error: subject 1: model event rule b: event 0 falls at 7.5, the instant of event 0 of rule a, and the two rules share priority 0: the order of two rules at one time and priority is refused rather than left to declaration order; give them different priorities (issue #194) |
<!-- generated:model-events-refusals:end -->

## Recovery of a model-computed rescue time

`mantra fit` (the default `rtr` under `LaplaceContinuous`) fits a population simulated from the
closed form with NumPy, from a perturbed start, where `ETA_T` makes each subject's rescue time
`tau = TRES exp(ETA_T)` its own. The gradient and Hessian the optimizer and the uncertainty report
use are the subject solves' exact derivatives, timing derivatives included; every subject's `tau`
lies between the observations at 4 h and 8 h. **Where `tau` crosses an observation time the objective
is discontinuous** (a dose before an observation is in it, a dose after is not), so a conditional mode
there is a discontinuity, not a stationary point, and the design keeps `tau` away from every
observation. The table is the recovery against the truth, not a calibration study: eight replicates
cannot say whether a 95% interval covers 95% of the time.

<!-- generated:model-events-recovery:begin -->
| parameter | truth | start | mean relative error | max \|z\| | inside the 95% interval |
|---|---:|---:|---:|---:|---:|
| K | 0.3 | 0.24 | -1.12% | 1.03 | 8 / 8 |
| TRES | 6 | 5 | -0.02% | 1.84 | 8 / 8 |

8 replicates of 40 subjects. Every fit converged: True; uncertainty reports qualified: 6 of 8 (the others stopped at the trust region's plateau with the gradient above its tolerance, which a fit resolved only to an integrator's tolerance can do, and are unqualified by name). The control without the rescue rule has an objective 718.6 higher on the first replicate's data. Bounds: |z| at most 3, mean relative error at most 3% (K) and 2% (TRES), control gap at least 50.
<!-- generated:model-events-recovery:end -->

## What is not claimed

- `generic_ode` only; every other kernel refuses a rule by name. Group-, occasion- and period-level
  random effects carry events at the full derivative scope; block elimination and every structured fit
  refuse by name. A fit is `LaplaceContinuous` through `rtr` only (`mantra fit`, `mantra uncertainty`); AGQ,
  the expected-curvature approximation, both first-order laws, the prior-moment law, the iterative
  two-stage stage, population searches and priors are refused by name until each is verified with
  generated events (`docs/model-events.md`).
- Derivatives are validated here to order two against closed forms and central differences away
  from collisions (orders three and four in `crates/mantra-engine/tests/model_events_execution.rs`); the objective is discontinuous where a timing parameter crosses an observation
  time, and a collision of a generated instant with a record is refused, not smoothed.
- No NONMEM/FOCEI compatibility is claimed from MTIME-like behavior.

## Reproduce

```sh
cargo run --release -p mantra-engine --example model_events_evidence -- .
python3 validation/scripts/model_events_evidence.py .
```

`just validation` runs both and `python3 validation/scripts/model_events_evidence.py . --check`
fails if this page is not what the reports render to.
