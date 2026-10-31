# Named clocks (issue #303)

A model reads time only through a clock it names. This page collects the evidence for each clock
as it lands: the literal event time `{"op": "time", "unit": ...}` (`docs/model-ir.md`, "The event
time"), the signed timeline it is read on, the anchored clocks `time_since`/`time_until` with
`has_time_anchor` ("Anchored clocks"), and the declared and periodic clocks: a domain origin such as
birth, a dose clock filtered by a declared tag, `nominal_time`, `regimen_cycle_time`, `phase`, and
the starts of the model's occasions and periods ("Nominal time, regimen cycles and phases"), the
calendar clocks a subject's declared calendar origin gives ("Calendar clocks"), and the switches
whose instants move with the parameters ("Switch instants that move with the parameters"). It then
shows that a clock's value does not depend on how a solve is cut ("Execution invariance") and that
its unit is checked, never converted ("Units"). It also covers the clocks read by outputs,
likelihoods, dose values and designs ("Clocks read by outputs and likelihoods"). The replicate
recovery of a moving switch instant is its own page, [`replicates/`](replicates/README.md).

## Engine against independent closed forms

`crates/mantra-engine/examples/clocks_evidence.rs` writes what MANTRA computes for each system
below on a quarter-hour grid to 24 h, from the state start where it is before zero
(`reports/engine.json`). The `prehistory` row is the exception: it runs on a half-day grid from
-60 to 28 d. Each run reports the amount and its first `eta` derivative under four steppers, and
derivatives of orders 2 to 4 from the default integrator. `validation/scripts/clocks_evidence.py`
computes every expected value with no MANTRA code. For each system it uses the closed form,
differentiated to fourth order by truncated Taylor series. The `prehistory` row has no closed form,
so its values come from scipy's integrator on the system and its sensitivity equations. Each
system also has a wrong-clock control. It writes `reports/agreement.json`, the figures and the tables here, and fails
when an error exceeds its tolerance: `2e-6` for the value, `2e-5`, `5e-5`, `1e-4` and `2e-4` for
orders 1 to 4, each relative to the largest amount on the grid. It also fails when a control comes
within `1e-2` of the closed form. Both run under `just validation`.

![Each system: MANTRA's amounts on the closed form, with the wrong-clock control](assets/clocks_curves.svg)

<!-- generated:clocks-agreement:begin -->
| System | Dynamics | Value (bdf / tsit45 / rodas4 / rodas4_jet) | d/d eta (same) | d2, d3, d4 | Wrong-clock control, distance |
|---|---|---:|---:|---:|---|
| `sine` | `dA/dt = -k (1 + a sin(w time)) A` | 1.5e-10 / 4.0e-13 / 2.7e-10 / 2.7e-10 | 2.3e-10 / 1.8e-12 / 4.1e-08 / 5.5e-10 | 9.8e-10 / 2.8e-10 / 5.2e-10 | time re-origined at each dose: 2.1e-01 |
| `delayed` | `dA/dt = H(time - 6) R exp(c time) - k A` | 1.8e-10 / 6.0e-13 / 3.1e-10 / 3.1e-10 | 5.0e-09 / 8.5e-13 / 1.3e-08 / 5.1e-10 | 1.3e-09 / 1.5e-10 / 9.4e-10 | — |
| `after_dose` | `dA/dt = R H(time_since(last dose) - 2) - k A` | 5.0e-09 / 1.0e-08 / 1.0e-09 / 1.0e-09 | 1.8e-09 / 3.8e-09 / 2.2e-08 / 1.1e-09 | 5.8e-09 / 2.7e-08 / 7.1e-08 | the literal `time` in its place: 3.0e-01 |
| `redosed` | `dA/dt = -k (1 + a sin(w time_since(last dose))) A` | 1.7e-10 / 3.6e-13 / 3.1e-10 / 3.1e-10 | 2.1e-10 / 1.6e-12 / 3.8e-08 / 6.4e-10 | 2.3e-10 / 1.8e-10 / 7.7e-10 | the literal `time` in its place: 2.2e-01 |
| `phase_input` | `dA/dt = R e^eta phase(time, 6, 1)` | 1.4e-09 / 7.8e-15 / 1.0e-14 / 1.1e-14 | 4.6e-10 / 9.7e-15 / 1.1e-14 / 1.1e-14 | 2.1e-09 / 4.2e-09 / 4.2e-09 | the same ramp never wrapped: 2.3e+00 |
| `regimen_input` | `dA/dt = R e^eta c regimen_cycle_time(MAINT)` | 2.8e-09 / 7.4e-15 / 3.0e-15 / 1.7e-15 | 9.4e-10 / 8.2e-15 / 4.5e-15 / 3.5e-15 | 2.2e-09 / 3.2e-09 / 3.2e-09 | `time mod 6` from the first start: 1.3e-01 |
| `age_input` | `dA/dt = R e^eta c time_since(first BIRTH)` | 2.4e-09 / 1.2e-14 / 5.4e-15 / 5.2e-15 | 2.4e-09 / 1.3e-14 / 4.7e-15 / 4.2e-15 | 1.4e-09 / 2.2e-09 / 2.2e-09 | the literal `time` in its place: 5.5e-01 |
| `calendar_input` | `dA/dt = R e^eta c calendar(time_of_day)` | 2.9e-09 / 1.5e-14 / 5.5e-15 / 3.4e-15 | 2.7e-09 / 1.5e-14 / 5.5e-15 / 3.5e-15 | 3.7e-09 / 5.9e-09 / 5.9e-09 | `(20 + time) mod 24`, no zone: 5.0e-02 |
| `prehistory` | `dA/dt = -(CL / V) F(GA + time_since(birth)) A`, from a state start at -60 d | 6.6e-10 / 1.6e-13 / 1.1e-10 / 1.1e-10 | 4.3e-10 / 7.3e-13 / 3.5e-09 / 4.1e-10 | 1.3e-09 / 5.7e-10 / 2.6e-09 | the age counted from the origin: 2.1e-01 |
<!-- generated:clocks-agreement:end -->

![Largest error of each order against its tolerance](assets/clocks_errors.svg)

`sine` and `delayed` read the literal `time`, `after_dose` and `redosed` read `time_since` the last
dose, and the last three rows read the declared and periodic clocks of the section below. The
controls are the plausible wrong clocks: for `sine`, a time re-origined at each dose; for
`after_dose`, the literal time in place of the dose clock (the input then stays on after the second
dose); for `redosed`, the literal time as well (which is the `sine` system); for the last four, a
phase that never wraps, a cycle counted from the regimen's first start only, the literal time in
place of an age, and a time of day counted as `(20 + time) mod 24` with no zone.

**The origin.** Moving every record and the state start 8 h earlier on the event axis leaves a
model that reads only anchored clocks where it was, and moves one that reads the literal `time`:

<!-- generated:clocks-origin-shift:begin -->
| Model | Largest change, every record and the state start moved -8 h |
|---|---:|
| `redosed` (reads only `time_since`) | 2.4e-15 |
| `sine` (reads the literal `time`) | 3.0e-01 |
<!-- generated:clocks-origin-shift:end -->

## The literal event time

The fixtures under [`fixtures/`](fixtures/) are closed-form systems whose expected values are
derived by hand in the tests, never through a MANTRA kernel:

| fixture | system | what it holds |
|---|---|---|
| `sine_elimination` | `dA/dt = -k (1 + a sin(w time)) A`, doses at 0 and 12 h | the absolute time in the dynamics under every stepper; derivatives of orders 1-4 in `eta` and the time-dependent `d/d log w` |
| `delayed_input` | `dA/dt = H(time - 6) R exp(c time) - k A` | a switch in time stopped at, and differentiated across |
| `one_value` | a clock state `dT/dt = 1`, an output `time - T`, a dose of `DRATE * time`, a likelihood reading `time` | one time in the dynamics, an output, a dose value and a likelihood, on the integrator and on the matrix exponential |

**One time everywhere.** The `one_value` fixture reads `time` in four places at once, and each
must see the record's own event time. Its clock state `dT/dt = 1` starts with the state, so the
output `time - T` is the state start at every record. Its dose amounts `DRATE * time` give the
closed-form amount only if each dose read its own time. The time its likelihood read is recovered
from the value of its `observed_nll`. It runs on both backends, from a state start at 0 and from one
at -4 h (`reports/engine.json`, compared by `clocks_evidence.py`, which fails above `1e-9`, `2e-6`
and `1e-12`):

<!-- generated:clocks-one-value:begin -->
| State start | Backend | `time - T` against the state start | Amount (the dose values `DRATE time`) against the closed form | Time the likelihood read against the record's |
|---:|---|---:|---:|---:|
| 0 h | matrix exponential | 0.0e+00 | 2.9e-16 | 0.0e+00 |
| 0 h | integrator | 5.0e-14 | 4.3e-08 | 0.0e+00 |
| -4 h | matrix exponential | 0.0e+00 | 2.9e-16 | 0.0e+00 |
| -4 h | integrator | 1.4e-14 | 4.3e-08 | 0.0e+00 |
<!-- generated:clocks-one-value:end -->

A time re-origined at each dose would put `time - T` at minus the last dose's time. One re-origined
at the state start would make it zero from the -4 h start.

The tests are `crates/mantra-engine/tests/clocks_literal_time.rs` and two in
`crates/mantra-engine/src/ode.rs` (`rosenbrock_steppers_read_a_smooth_covariate_at_absolute_time`,
`rodas4_jet_refuses_a_transit_dosed_component`). Each fails under a plausible wrong clock:

- a time re-origined at each dose (the control differs by more than 1% after the second dose);
- a time frozen at a segment's start, or counted twice by a stepper that already integrates on the
  absolute axis. Both faults were found in the Rosenbrock steppers while building this and fixed:
  `rodas4` was 2% off on a smooth covariate and up to 60% off on the event time;
- a dose value read at the wrong time;
- a likelihood that never sees the record's time;
- a time unit other than the events'.

Refused by name, each with a test: a switch whose instant is not affine in `time`, moves with a
parameter, or is an equality; a clock in a closed-form kernel's kinetics; a clock unit that is not a
time or not the events'; events with no units; the directional and adjoint research primitives;
and `rodas4_jet` on a transit input, which it used to solve without its input.

## The signed timeline

An event document that declares a `timeline` may hold records before its origin, and a subject's
`state_start` record says where its state begins (zero where it declares none). The tests are
`crates/mantra-engine/tests/clocks_signed_timeline.rs` and `crates/mantra-data/tests/signed_timeline.rs`:

| test | what it holds | the wrong implementation it fails under |
|---|---|---|
| origin-shift control | every kernel family (one-compartment, mammillary with depots, Michaelis-Menten, zero-order, transit, matrix exponential, `generic_ode` on the matrix exponential, the integrator and nonlinear, `iov_lumped`): moving every record and the state start by -8 h moves each prediction and leaves its value and its eta derivatives | a kernel that starts its state at zero (it integrates eight hours of nothing, or starts a declared baseline early) |
| state start before the origin | the one-value fixture's clock state starts where the state does, so `time - T` is the state start, -4, at every record, on both backends | a kernel that starts at the origin (the gap reads 0) |
| a baseline that reads time | `A0 (2 + time / TAU)` is applied at the state start (-2) and again at a reset (3), on the matrix exponential, the integrator and the closed-form one-compartment kernel | a baseline evaluated at zero, or once |
| the data rules | a negative time needs a declared timeline; no action or observation is before the state start, a declared value may be; at most one state start; it sorts first at its time; round trip; a CSV `state_start` EVID class and negative TIME only under the profile's timeline | a negative record read without saying what zero is, or a record before the state existed |
| FREM origin | a numeric `time_origin` is checked against each subject's state start; `{"anchor": "state_start"}` follows it | a trajectory started somewhere other than its state |
| the checkpointed adjoint | refuses a state start away from zero by name | an adjoint chained from zero over a state that began elsewhere |

**Signed prehistory.** The `prehistory` row of the first table (`fixtures/prehistory.*.json`, in
days) is a neonate born at -60 d, where its state starts. It receives a course of 100 mg at -42, -35
and -28 d, is observed throughout, and starts a new course at the origin (0, 7 and 14 d). Its
clearance matures with the postmenstrual age `GA + time_since(birth)`:
`dA/dt = -(CL e^eta / V) F A`, `F = r^3 / (1 + r^3)`, `r = PMA / TM50`. The expected values have no
closed form here. `clocks_evidence.py` integrates the system and its `eta` derivatives of orders 1-4
with `scipy.integrate.solve_ivp` (DOP853, relative tolerance `1e-12`) piece by piece between doses.
The table's control is the age counted from the origin. Starting the state at the origin, so that
the prior course is never given, is a second control, and the script fails unless both separate.

![The signed prehistory: MANTRA on the scipy reference, with the two wrong controls](assets/clocks_prehistory.svg)

## Anchored clocks

`time_since` and `time_until` a typed anchor, with a selection and a side, and `has_time_anchor`
(`docs/model-ir.md`, "Anchored clocks"). In the dynamics a clock is `time - anchor` between anchor
instants, where every solve stops: the `after_dose` and `redosed` rows above, at every derivative
order and stepper. At a record, a likelihood reads the clock with the record's own side of an anchor
at its instant. The tables below are the clocks a likelihood read at each observation record
(`reports/engine.json`), compared with the values the definitions give (`clocks_evidence.py`,
exactly); a dash is a clock with no anchor there, read through its `has_time_anchor`.

Doses at 2 and 12 h. The observation at 12 h is ordered before the dose at 12 h, which `side`
decides and canonical order does not:

<!-- generated:clocks-records-selection:begin -->
| Clock | Anchor | Select | Side | t = 1 | t = 2 | t = 5 | t = 12 | t = 15 |
|---|---|---|---|---:|---:|---:|---:|---:|
| `time_since` | `dose(basis=record)` | last | after | — | 0 | 3 | 0 | 3 |
| `time_since` | `dose(basis=record)` | last | before | — | — | 3 | 10 | 3 |
| `time_until` | `dose(basis=record)` | next | before | 1 | 0 | 7 | 0 | — |
| `time_until` | `dose(basis=record)` | next | after | 1 | 10 | 7 | — | — |
| `time_since` | `dose(basis=record)` | first | after | — | 0 | 3 | 10 | 13 |
| `time_since` | `dose(basis=record)` | #2 | after | — | — | — | 0 | 3 |
| `time_until` | `dose(basis=record)` | #2 | before | 11 | 10 | 7 | 0 | — |
| `time_since` | `previous_record` | last | after | — | 0 | 3 | 7 | 3 |
| `time_since` | `previous_observation(endpoint=DV)` | last | after | — | 1 | 3 | 7 | 3 |
| `time_since` | `state_start` | last | after | 1 | 2 | 5 | 12 | 15 |
<!-- generated:clocks-records-selection:end -->

A dose at 1 h with a data lag of 0.5 h and a duration of 3 h, marker occurrences at 3 and 7 h, a
reset of `A` alone at 6 h and of every compartment at 9 h:

<!-- generated:clocks-records-anchors:begin -->
| Clock | Anchor | Select | Side | t = 2 | t = 5 | t = 8 | t = 10 |
|---|---|---|---|---:|---:|---:|---:|
| `time_since` | `dose(basis=record)` | last | after | 1 | 4 | 7 | 9 |
| `time_since` | `dose(basis=administration)` | last | after | 0.5 | 3.5 | 6.5 | 8.5 |
| `time_since` | `infusion_start` | last | after | 0.5 | 3.5 | 6.5 | 8.5 |
| `time_since` | `infusion_end` | last | after | — | 0.5 | 3.5 | 5.5 |
| `time_since` | `reset(compartments=["A"])` | last | after | — | — | 2 | 1 |
| `time_since` | `reset(compartments=all)` | last | after | — | — | — | 1 |
| `time_since` | `marker(series=ADA)` | last | after | — | 2 | 1 | 3 |
| `time_since` | `marker(series=ADA)` | first | after | — | 2 | 5 | 7 |
| `time_since` | `dose(administration=extravascular, basis=record)` | last | after | — | — | — | — |
<!-- generated:clocks-records-anchors:end -->

Refused, each by name (the messages as the engine gives them):

<!-- generated:clocks-refusals:begin -->
| Case | Message |
|---|---|
| time since the next anchor | validation error: `time_since` with anchor `dose` selects `next`, which is a later anchor: time since it would be negative; use `time_until` with `next` (issue #303) |
| time until the last anchor | validation error: `time_until` with anchor `dose` selects `last`, which is an earlier anchor: time until it would be negative; use `time_since` with `last` (issue #303) |
| anchor index 0 | validation error: `time_since` with anchor `dose` selects index 0; anchors are counted from 1 (issue #303) |
| a previous record in the dynamics | unsupported feature: `time_since {"anchor":{"kind":"previous_record"},"select":"last","side":"after","unit":{"symbol":"h"}}` is read inside generic_ode dynamics, where it has no value: it is defined only at a record (issue #303) |
| a clock unit that is not a time | validation error: unit check, generic_ode PK: d(A)/dt: `time_since` declares unit `mg`, which is not a time |
| an unguarded read at a record before any anchor | validation error: subject 1 reads `time_since {"anchor":{"kind":"dose","basis":"record"},"select":"last","side":"after","unit":{"symbol":"h"}}` without a value at event time 1 (at an observation record); read it inside a `select` on its `has_time_anchor`, or supply the anchor (issue #303) |
| an unguarded read in the dynamics after the last anchor | validation error: subject 1 reads `time_until {"anchor":{"kind":"dose","basis":"record"},"select":"next","side":"before","unit":{"symbol":"h"}}` without a value at event time 12 (inside generic_ode dynamics); read it inside a `select` on its `has_time_anchor`, or supply the anchor (issue #303) |
| a reset of an undeclared compartment | validation error: `time_since` anchors on a reset of compartment GUT, which the model does not declare (issue #303) |
| a nominal time in the dynamics | unsupported feature: `nominal_time` is read inside generic_ode dynamics, where it has no value: it is defined only at a record (issue #303) |
| an unguarded nominal time at a record without one | validation error: subject 1 reads `nominal_time` without a value at event time 2.2 (at an observation record); read it inside a `select` on its `has_time_anchor`, or declare the record's nominal_time (issue #303) |
| a dose tag without a level | validation error: `time_since` with anchor `dose` names a dose tag without a level or a level without a tag; a tag filter names both (issue #303) |
| a phase of a phase | validation error: `phase` reads a phase; a phase is of a clock, not of another phase (issue #303) |
| a phase of a value that is not a clock | validation error: unit check, endpoint DV, observed_nll: `phase` takes a clock (issue #303) |
| a phase period that is not positive | validation error: `phase` declares a period that is not a positive number (issue #303) |
| a regimen occurrence without a period | validation error: subject 1 reads `regimen_cycle_time` of series MAINT, whose occurrence at source row 4 carries no positive numeric period; a regimen's occurrence states its cycle period as its value, in the events' time unit (issue #303) |
| a calendar clock of a subject without a calendar origin | validation error: subject 1 reads `calendar {"projection":"time_of_day"}` without a value at event time 1.1 (at an observation record); read it inside a `select` on its `has_time_anchor`, or declare the subject's calendar_origin (issue #303) |
| a calendar origin in a zone the bundled tz database does not have | validation error: time zone `Mars/Olympus_Mons` is not in the bundled tz database: failed to find time zone `Mars/Olympus_Mons` in time zone database (issue #303) |
| an occasion start without an occasion-level block | validation error: `time_since {"anchor":{"kind":"occasion_start"},"select":"last","side":"after","unit":{"symbol":"h"}}` anchors on the start of an occasion, but the model declares no occasion-level random-effect block, whose rule is what defines it (issue #303) |
| a switch whose instant reads the state | validation error: select compares only data (observation, lloq, uloq, lag, has_lag, dt, summary, has_summary), a declared covariate and the event time, plus constants: a comparison that read a parameter, random effect, prediction or state would make the branch a discontinuous function of the parameters, which the derivative contract does not cover |
| a switch that moves with a parameter in an output | unsupported feature: a `select` in an output or likelihood compares the event time with a parameter: the value would jump in the parameters where the instant crosses it; a switch at an instant that moves with the parameters is supported inside generic_ode dynamics only (issue #303) |
| a model-sourced infusion duration on a directly dosed generic_ode | unsupported feature: routes.iv.dose_values.duration is not supported for a directly-dosed generic_ode: its dose jumps are instantaneous boluses (a model-sourced amount, bioavailability or lag is supported, the lag's instant carried across with its derivatives, issue #303; rate and duration would change the infusion terms inside the right-hand side) |
| a moving switch at a dose time | unsupported feature: subject 1: a switch of a generic_ode at a time that moves with the parameters falls at 6, together with the dose or reset at source row 1; its derivative there is one-sided (issue #303) |
<!-- generated:clocks-refusals:end -->

## Declared and periodic clocks

A domain origin, a filtered dose, a schedule and a period are each declared, never inferred
(`docs/model-ir.md`, "Nominal time, regimen cycles and phases"). Birth is an occurrence of a declared
marker series, so an age is `time_since` it; a regimen is a declared numeric series whose value at
each occurrence is its cycle period; a phase is of a named clock against a declared period and
origin. In the dynamics each is affine in the event time between the instants where it changes,
where every solve stops: the `phase_input`, `regimen_input` and `age_input` rows of the first table,
at every derivative order and stepper. With no elimination, the amount is the dose plus
`R exp(eta)` times the input's integral, and every `eta` derivative is that second term.

![The declared-clock systems: MANTRA's amounts on the closed form, with the wrong-clock control](assets/clocks_declared.svg)

`phase_input` wraps every 6 h from 1 h; `regimen_input` runs cycles of 6 h from 1 h and of 4 h
from a second start at 14 h (where `time mod 6` would still be counting from 1 h); `age_input` reads
the time since a birth at -10 h, where the subject's state also starts, across an observation before
time zero and a dose at zero.

At records: tablet doses at 0 and 8 h and a solution dose at 4 h, each with its declared
`formulation` tag, and observations off their schedule (the second declares no nominal time):

<!-- generated:clocks-records-declared:begin -->
| Clock | t = 1.1 | t = 2.2 | t = 5.9 | t = 8 | t = 13.5 |
|---|---:|---:|---:|---:|---:|
| `nominal_time` | 1 | — | 6 | 8 | 12 |
| `time` (the wrong clock for the schedule) | 1.1 | 2.2 | 5.9 | 8 | 13.5 |
| `time_since` the last dose with `formulation = tablet` | 1.1 | 2.2 | 5.9 | 0 | 5.5 |
| `time_since` the last dose with `formulation = solution` | — | — | 1.9 | 4 | 9.5 |
| `time_since` the last dose, unfiltered (the wrong clock for a tablet's) | 1.1 | 2.2 | 1.9 | 0 | 5.5 |
| `phase` (period 2, origin 0.5) of `time_since` the last dose | 0.3 | 0.85 | 0.7 | 0.75 | 0.5 |
| `phase` (period 2, origin 0.5) of `time_until` the next dose, `before` | 0.2 | 0.65 | 0.8 | 0.75 | — |
<!-- generated:clocks-records-declared:end -->

The occasion and period starts come from the model's own rules (the period-recovery fixture of
`validation/nested_random_effects`: an occasion opens at every second dose, a period at every dose),
with doses at 0, 10, 20 and 30 h:

<!-- generated:clocks-records-occasions:begin -->
| Clock | t = 5 | t = 15 | t = 25 | t = 35 |
|---|---:|---:|---:|---:|
| `time_since` the last `occasion_start` | 5 | 15 | 5 | 15 |
| `time_since` the last `period_start` | 5 | 5 | 5 | 5 |
<!-- generated:clocks-records-occasions:end -->

## Calendar clocks

A subject's `calendar_origin` record says which UTC instant one event time is and the IANA zone its
civil time is read in; `calendar(time_of_day | day_of_week | day_of_year | date_ordinal)` projects
it (`docs/model-ir.md`, "Calendar clocks"). The engine reads the zone rules from the tz database
bundled with the build (`jiff`), never the machine's; the expected values here come from Python's
`zoneinfo`, which reads the machine's database, so the two implementations are independent. New
York's 2024 rules are settled in both. Event time 0 is 20:00 EDT on Saturday 2 November 2024; New
York falls back from 02:00 EDT to 01:00 EST at event time 6, so 01:30 occurs twice and Sunday has 25
hours. In the dynamics the time of day is affine between local midnights and transitions, where
every solve stops: the `calendar_input` row of the first table, to 36 h, against
`(20 + time) mod 24`, which is an hour off from the fold on.

<!-- generated:clocks-calendar-records:begin -->
| Clock | t = 1 | t = 4.5 | t = 5.5 | t = 6.5 | t = 28 | t = 30 |
|---|---:|---:|---:|---:|---:|---:|
| Local time (zoneinfo) | Sat 21:00 EDT | Sun 00:30 EDT | Sun 01:30 EDT | Sun 01:30 EST | Sun 23:00 EST | Mon 01:00 EST |
| `calendar(time_of_day)` | 21 | 0.5 | 1.5 | 1.5 | 23 | 1 |
| `calendar(day_of_week)` | 6 | 7 | 7 | 7 | 7 | 1 |
| `calendar(day_of_year)` | 307 | 308 | 308 | 308 | 308 | 309 |
| `calendar(date_ordinal)` | 20029 | 20030 | 20030 | 20030 | 20030 | 20031 |
<!-- generated:clocks-calendar-records:end -->

A data binding turns local readings into event time before any floating-point execution
(`docs/data-binding.md`, "Calendar timestamps"): each reading is made an instant through the
declared zone, a reading inside a fold by the declared `ambiguous` rule, and TIME is its elapsed
time from the subject's origin reading, as integer nanoseconds divided once. A reading inside a
spring-forward gap is refused. The same CSV (origin 20:00 on 2 November, the 01:30 reading inside
the fold, a birth anchor column) under each rule, against `zoneinfo` with `fold` 0 and 1:

<!-- generated:clocks-calendar-binding:begin -->
| `ambiguous` | 2024-11-02 20:00 (dose) | 2024-11-03 00:30 | 2024-11-03 01:30 | 2024-11-03 20:00 | BIRTH 2024-11-01 08:00 |
|---|---:|---:|---:|---:|---:|
| `earlier` | 0 | 4.5 | 5.5 | 25 | -36 |
| `later` | 0 | 4.5 | 6.5 | 25 | -36 |
| `reject` | refused: data row 2: validation error: TIME: local time 2024-11-03T01:30:00 occurs twice in America/New_York (a daylight-saving fold) and the binding declares `ambiguous: reject` (issue #303) |  |  |  |  |
<!-- generated:clocks-calendar-binding:end -->

The refusals of these sections are in the table above. The tests are
`crates/mantra-engine/tests/clocks_declared.rs` (the same systems with their solver stops, the record
clocks, the refusals), `crates/mantra-data/tests/calendar_binding.rs` and the calendar module's own
tests (folds, gaps, the epoch day count), and the text forms in
`crates/mantra-authoring/src/expression_text.rs`.

## Switch instants that move with the parameters

A switch of a `generic_ode`'s dynamics in time (a `select` on a clock, or `max`, `min`, `abs`,
`relu` of one) may sit at an instant that depends on a fixed parameter or a random effect, such as
an estimated lag `T = TLAG exp(ETA_T)`; so may a dose whose model-sourced `lag` is one
(`docs/model-ir.md`, "Switch instants that move with the parameters"). Each solve stops at the
instant's current value `tau0`; the state just after it, as a function of the parameters at that
fixed time, is `Phi+(-delta)(J(Phi-(delta)(x-)))`, with `delta = T - tau0` carrying `T`'s
derivatives, `Phi-` and `Phi+` the flows of the dynamics held on each side of the switch, and `J`
the dose's jump (none at a switch). In a derivative carrier of order `K` `delta^(K+1)` is zero, so
the engine computes each flow exactly in that algebra by `K` Picard iterations on `K + 1` nodes
(`crates/mantra-engine/src/switch_jumps.rs`); to first order it is the familiar
`x+ = x- + (f- - f+) dT`. The dynamics on each side are compiled with the switching node held on
that side, never chosen by comparing values at the instant, where the comparison is rounding.

Three systems with `T = 6 exp(ETA_T)` and `k = 0.3 exp(0.1)`, derivatives along `ETA_T` at
`ETA_T = 0.1` (`T = 6.63`) against their closed forms, differentiated by the script's own Taylor
series: a jump (an input that turns on at `T`), a kink (an input `relu(time - T)`, continuous at `T`,
so its first-order jump is zero and only the second and higher orders carry the switch), and a dose
whose lag is `T` (`issue #197` item 2, lifted here), on the integrator and on the matrix exponential
its affine dynamics would otherwise run on. The control holds the instant as data, as a solver
that stepped over the switch would: every derivative in `ETA_T` is then zero.

![Derivatives along ETA_T across the moving instant](assets/clocks_switch.svg)

<!-- generated:clocks-switch:begin -->
| System | Dynamics | Value (bdf / tsit45 / rodas4 / rodas4_jet) | d/d ETA_T (same) | d2, d3, d4 | Instant held as data: d1 / d2 distance |
|---|---|---:|---:|---:|---:|
| `jump` | `dA/dt = H(time - T) R exp(c time) - k A` | 9.8e-11 / 1.8e-13 / 3.3e-10 / 3.3e-10 | 1.4e-10 / 5.5e-13 / 8.3e-10 / 8.3e-10 | 4.8e-10 / 6.6e-10 / 3.2e-09 | 1.0e+00 / 3.6e+00 |
| `kink` | `dA/dt = (R / TLAG) relu(time - T) - k A` | 1.5e-10 / 9.0e-14 / 9.6e-11 / 9.6e-11 | 2.9e-10 / 1.2e-13 / 1.7e-08 / 1.8e-10 | 1.8e-10 / 3.9e-10 / 1.8e-09 | 4.6e-01 / 9.6e-01 |
| `lagged_dose` | `dA/dt = -k A`, the dose's lag `T` (integrator) | 5.5e-09 / 1.4e-10 / 1.9e-09 / 1.9e-09 | 1.2e-08 / 3.1e-10 / 4.3e-09 / 4.3e-09 | 3.4e-08 / 4.0e-08 / 1.8e-07 | 2.2e+00 / 7.0e+00 |
| `lagged_dose_exponential` | the same on the matrix exponential | 1.8e-16 / 1.8e-16 / 1.8e-16 / 1.8e-16 | 3.7e-16 / 3.7e-16 / 3.7e-16 / 3.7e-16 | 3.0e-15 / 1.2e-14 / 4.7e-14 | 2.2e+00 / 7.0e+00 |
| `smoothed_jump` | the jump with `smoothing: {width: 1 h}` | 9.8e-11 / 6.7e-13 / 3.3e-10 / 3.3e-10 | 1.4e-10 / 1.1e-12 / 4.6e-08 / 8.3e-10 | 4.5e-10 / 6.0e-10 / 2.9e-09 | 8.7e-01 / 6.5e+00 |
| `spread_dose` | the lagged dose with `lag_spread: {width: 1 h}` | 2.9e-10 / 8.2e-13 / 3.0e-10 / 2.6e-10 | 6.4e-10 / 1.8e-12 / 4.8e-09 / 3.9e-08 | 1.2e-09 / 2.9e-09 / 1.3e-08 | 1.1e+01 / 2.4e+02 |
<!-- generated:clocks-switch:end -->

**Recovery.** `validation/scripts/clocks_switch_recovery.py` simulates 40 subjects of the kink
system from its closed form with NumPy (seed 303; `ETA_K` and `ETA_T` drawn with variances 0.09 and
0.04, proportional error 10%, 18 samples from 0.5 to 24 h), fits them with `mantra fit` from a
perturbed start, and fits a control whose lag has no random effect. It fails unless the fit
converges with a qualified uncertainty report, every estimate lies within three standard errors of
the truth, and the control's objective is worse by more than 10.

<!-- generated:clocks-switch-recovery:begin -->
| Parameter | Truth | Start | Estimate | Standard error | (estimate - truth) / SE |
|---|---:|---:|---:|---:|---:|
| `K` | 0.3 | 0.24 | 0.3307 | 0.016 | +1.92 |
| `R` | 5 | 4 | 4.95 | 0.15 | -0.33 |
| `TLAG` | 6 | 5.2 | 5.867 | 0.17 | -0.77 |
| `SIGMA_PROP` | 0.1 | 0.15 | 0.09703 | 0.0027 | -1.09 |
| `omega_ETA_K` | 0.09 | 0.15 | 0.09277 | 0.021 | +0.13 |
| `omega_ETA_T` | 0.04 | 0.08 | 0.03379 | 0.0077 | -0.81 |
| objective |  |  | 586.25 |  |  |
| control without `ETA_T`: objective (`omega_ETA_K` 0.0998) |  |  | 1105.55 |  |  |
<!-- generated:clocks-switch-recovery:end -->

**A jump at a moving instant.** Where the right-hand side jumps at `T` (the `jump` system), a
sample's prediction is continuous in `T` but its slope is not: for `T` before the sample time `t`
the input has run for `t - T` and `dA(t)/dT = (f- - f+)` carried to `t`, for `T` after it nothing
has, so `A(t)` has a kink at `T = t`. The conditional likelihood of a subject is then kinked at every
sample time `T` crosses, with a local minimum wherever the residual there makes the kink a V, and a
subject's mode can sit on one, where the Laplace curvature is one-sided. The derivatives above are
exact between sample times; what the kink costs a fit is measured on the same design simulated from
the jump:

<!-- generated:clocks-switch-jump:begin -->
| Jump, on its own data | Result |
|---|---|
| subjects whose conditional mode at the truth puts `T` on a sample time | 1 of 40: 1 (T = 5.5, gradient 55) |
| subjects that failed at the truth | 0 |
| fit from the perturbed start | refused: Error: numerical failure: subject 35 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) |
<!-- generated:clocks-switch-jump:end -->

A dose whose lag moves with the parameters is one step further: a sample's prediction jumps where
the lag crosses its time (the dose has or has not arrived), as for any estimated absorption lag. A
kink in the right-hand side, as in the `kink` system, keeps every sample's prediction continuously
differentiable in `T`.

**Declared smoothing.** A model may trade the exact switch for a declared approximation that
keeps such data usable (`docs/model-ir.md`): a `select` may declare `smoothing: {width, unit}`,
which blends its branches by the ramp `clamp((lhs - rhs) / width + 1/2, 0, 1)` (the jump averaged
over instants spread uniformly across the window), and a `dose_values` block may declare
`lag_spread: {width, unit}`, under which each dose arrives as a triangular input of that width
around its shifted time (the dose averaged over arrival times with that density). Both are part of
the model, so simulation and estimation use the same one, and both are the exact construct as the
width goes to zero. The ramp's two corners and the triangle's three are kinks that move with the
parameters, carried by the same flows; the `smoothed_jump` and `spread_dose` rows of the table
above are those systems against their closed forms. The jump's own data, fitted with the smoothed
model from the same perturbed start:

<!-- generated:clocks-switch-smoothed:begin -->
| Jump data, smoothed model (width 0.5 h) | Truth | Estimate | Standard error | (estimate - truth) / SE |
|---|---:|---:|---:|---:|
| `K` | 0.3 | 0.3308 | 0.016 | +1.91 |
| `R` | 5 | 5.058 | 0.073 | +0.80 |
| `C` | 0.05 | 0.04934 | 0.0011 | -0.59 |
| `TLAG` | 6 | 5.849 | 0.17 | -0.87 |
| `SIGMA_PROP` | 0.1 | 0.09837 | 0.0028 | -0.59 |
| `omega_ETA_K` | 0.09 | 0.09401 | 0.021 | +0.19 |
| `omega_ETA_T` | 0.04 | 0.03538 | 0.0079 | -0.58 |
| objective |  | 1049.35 |  |  |
<!-- generated:clocks-switch-smoothed:end -->

A switch whose instant reads the state, a covariance cell or a marker is refused by name (its
instant would have to be searched for), as is a parameter-dependent `select` on time in an output,
a likelihood, a dose value or an initial state, where the value itself would jump in the
parameters. A moving instant that falls exactly at a dose or reset, or at another moving instant,
is refused for that subject: its derivative there is one-sided. The occasion-aware loops refuse a
moving switch by name (an occasion's random effects would move it per occasion); the directional
and checkpointed-adjoint research primitives already refuse any model that reads time. The
refusals are in the table above. The tests are `crates/mantra-engine/tests/clocks_switch_jumps.rs`
and the module's own tests of the flow.

## Execution invariance

A clock's value depends on the subject's records and its definition, never on how a solve is cut.
Each system below is run as committed and again with its execution changed:
- **More records.** Observation records off every grid, each one more stop and restart of the
  integrator.
- **An inert clock.** The first derivative is multiplied by a `select` on `time_since` a marker
  whose two branches are both 1. The marker's occurrences become stops of the solve that change
  nothing else.
- **Another backend.** The `one_value` fixture runs on the integrator in place of the matrix
  exponential.

The table shows the largest change at the committed records, relative to the largest value
(`reports/engine.json`, compared by `clocks_evidence.py`). The script fails above the page's
closed-form tolerances (`2e-6` for the value, `2e-5` for the derivative), above `1e-12` for extra
records on the matrix exponential, and where an inert clock added no stop. The control reads the
sine system's time from the last stop of the solve (every record and dose of the 40-record run),
which is the segment-local coordinate an integrator restarts from:

<!-- generated:clocks-invariance:begin -->
| System | Change to the execution | Clock stops | Records | Largest change of the value | of d/d eta |
|---|---|---:|---:|---:|---:|
| `sine` | 40 more records | 0 → 0 | 96 → 135 | 1.0e-10 | 2.4e-10 |
| `sine` | an inert clock with 7 anchors | 0 → 7 | 96 → 96 | 2.8e-11 | 8.5e-11 |
| `sine` | both | 0 → 7 | 96 → 135 | 1.2e-10 | 2.7e-10 |
| `prehistory` | 144 more records | 0 → 0 | 176 → 320 | 5.5e-10 | 5.7e-10 |
| `prehistory` | an inert clock with 6 anchors | 0 → 6 | 176 → 176 | 3.8e-11 | 5.0e-11 |
| `one_value` | the integrator in place of the matrix exponential | 0 → 0 | 16 → 16 | 8.4e-09 | 6.5e-08 |
| `one_value` | 78 more records (matrix exponential) | 0 → 0 | 16 → 94 | 4.4e-16 | 8.4e-16 |
| `one_value` | 78 more records (integrator) | 0 → 0 | 16 → 94 | 8.5e-09 | 6.5e-08 |
| `sine` | control: the time counted from the last stop of the solve |  |  | 1.4e-01 |  |
<!-- generated:clocks-invariance:end -->

The changes on the integrator are its own error at its tolerances. On the matrix exponential the
change is rounding. The steppers' agreement is the first table's. The thread count and the
evaluation order of a population are `validation/execution`'s, and the checkpointed adjoint refuses
a model that reads time.

## Units

A clock declares its unit, which must be the events' time unit in scale, and it is never
converted at run time (`docs/model-ir.md`). The `sine` subject is written as a CSV with TIME in
minutes and bound by the data binding of `fixtures/one_compartment_oral.binding.json`, with and
without the conversion to hours (`reports/engine.json`):

<!-- generated:clocks-units:begin -->
| Events (a CSV with TIME in minutes) and model | Result |
|---|---|
| bound to hours (`factor` 1/60), the model in hours | event times equal the native document's: yes; largest change of the prediction 0.0e+00 |
| kept in minutes, the model in hours | refused: validation error: `time` is declared in `h` (scale 3.6e3 s) but the events use `min` (scale 6e1 s); a clock is never converted at run time, so convert the events (the data binding's `units.time`) or re-declare the model (issue #303) |
| kept in minutes, the model re-declared in minutes (rates per minute, every clock `min`) | largest change of the prediction 2.0e-10 |
| control: the clock read in minutes by dynamics written in hours | distance from the closed form 1.4e-01 |
<!-- generated:clocks-units:end -->

The binding converts each time exactly (15 min is 0.25 h), so the bound document is the native one.
The model re-declared in minutes is the same system in other units, and the integrator's steps in
those units differ at its tolerance.

## Clocks read by outputs and likelihoods

Stage 6 put a clock wherever a model reads one:
- **Likelihoods.** A likelihood weight or variance reads the record's own clocks, and so does the
  Fisher weight of every expected-information consumer (`clocks_record_weights.rs`).
- **Dose values.** A dose value reads its clock at its own dose record (`clocks_anchored.rs`).
- **Trajectories.** An output's clocks are read along a derived-metric trajectory.
- **Design.** A design's sampling-time derivative carries each clock's rate in time
  (`observation_time_derivatives.rs` in `mantra-information`).

A clock read only by an output is not a solver stop, since the dynamics do not read it. A trajectory
read is a limit of the trajectory, so at a dose's instant its own `event_side` decides, not the
clock's declared side. The Stage 6 trajectory model is `dA/dt = -K A`, output
`A / V + B time_since(last dose)`, with 100 mg at 0 and 12 h. It is run by the derived-metric
engine (#64) on both backends against its closed form (`clocks_trajectory_reads.rs` holds the same
case):

<!-- generated:clocks-trajectory:begin -->
| Metric | Closed form | Matrix exponential (status, error) | Integrator (same) | Control: the clock's own side, distance |
|---|---:|---:|---:|---:|
| integral 0-24 h | 102.252615 | 102.252615 (ok, 5.5e-12) | 102.2526219 (ok, 6.7e-08) | — |
| value at 12 h, `before` | 1.507179533 | 1.507179533 (ok, 1.0e-15) | 1.50717979 (ok, 1.7e-07) | 4.0e-01 |
| value at 12 h, `after` | 10.90717953 | 10.90717953 (ok, 1.6e-16) | 10.90717979 (ok, 2.4e-08) | — |
<!-- generated:clocks-trajectory:end -->

## Tests of the anchored clocks

The tests are `crates/mantra-engine/tests/clocks_anchored.rs` (the same systems, the
record clocks, an initial value re-evaluated at a reset, the refusals) and the text form in
`crates/mantra-authoring/src/expression_text.rs`. Two probes, a dynamics anchor never moved past
the state start and a side ignored at an anchor's own instant, each fail them. An anchored clock in
a dose value reads it at the dose's own record (Stage 6;
`a_dose_value_reads_its_clock_at_its_own_dose_record`, with a wrong-clock control); the transit
absorption history and the mammillary complex-dosing split refuse one by name. Not yet supported: a
dose anchor whose instant the model's own dose `lag`, `rate` or `duration` would move with the
parameters (refused by name).
