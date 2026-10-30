# Named clocks (issue #303)

A model reads time only through a clock it names. This page collects the evidence for each clock
as it lands: the literal event time `{"op": "time", "unit": ...}` (`docs/model-ir.md`, "The event
time"), the signed timeline it is read on, and the anchored clocks `time_since`/`time_until` with
`has_time_anchor` ("Anchored clocks").

## Engine against independent closed forms

`crates/mantra-engine/examples/clocks_evidence.rs` writes what MANTRA computes for each system
below on a quarter-hour grid to 24 h (`reports/engine.json`): the amount and its first `eta`
derivative under four steppers, and derivatives of orders 2 to 4 from the default integrator.
`validation/scripts/clocks_evidence.py` computes every expected value with no MANTRA code: the
closed form of each system, differentiated to fourth order by truncated Taylor series, and a
wrong-clock control. It writes `reports/agreement.json`, the figures and the tables here, and fails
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
<!-- generated:clocks-agreement:end -->

![Largest error of each order against its tolerance](assets/clocks_errors.svg)

`sine` and `delayed` read the literal `time`, `after_dose` and `redosed` read `time_since` the last
dose. The controls are the plausible wrong clocks: for `sine`, a time re-origined at each dose; for
`after_dose`, the literal time in place of the dose clock (the input then stays on after the second
dose); for `redosed`, the literal time as well (which is the `sine` system).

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
| a previous record in the dynamics | unsupported feature: `time_since` with anchor `previous_record` is read inside generic_ode dynamics, where it has no value: a previous record is defined only at a record (issue #303) |
| a clock unit that is not a time | validation error: unit check, generic_ode PK: d(A)/dt: `time_since` declares unit `mg`, which is not a time |
| an anchored clock in a dose value | unsupported feature: `time_since` with anchor `dose` is read in a dose value; an anchored clock in a dose value is not yet supported (issue #303), though the literal `time` is |
| an unguarded read at a record before any anchor | validation error: subject 1 reads `time_since` time_since {"anchor":{"kind":"dose","basis":"record"},"select":"last","side":"after","unit":{"symbol":"h"}} without a selected anchor at event time 1 (at an observation record); read it inside a `select` on its `has_time_anchor`, or supply the anchor (issue #303) |
| an unguarded read in the dynamics after the last anchor | validation error: subject 1 reads `time_until` time_until {"anchor":{"kind":"dose","basis":"record"},"select":"next","side":"before","unit":{"symbol":"h"}} without a selected anchor at event time 12 (inside generic_ode dynamics); read it inside a `select` on its `has_time_anchor`, or supply the anchor (issue #303) |
| a reset of an undeclared compartment | validation error: `time_since` anchors on a reset of compartment GUT, which the model does not declare (issue #303) |
<!-- generated:clocks-refusals:end -->

The tests are `crates/mantra-engine/tests/clocks_anchored.rs` (the same systems, the
record clocks, an initial value re-evaluated at a reset, the refusals) and the text form in
`crates/mantra-authoring/src/expression_text.rs`. Two probes, a dynamics anchor never moved past
the state start and a side ignored at an anchor's own instant, each fail them. Not yet supported:
an anchored clock in a dose value (refused by name; the literal `time` is accepted), and a dose
anchor whose instant the model's own dose `lag`, `rate` or `duration` would move with the
parameters (refused by name).
