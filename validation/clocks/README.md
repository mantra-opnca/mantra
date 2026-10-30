# Named clocks (issue #303)

A model reads time only through a clock it names. This page collects the evidence for each clock
as it lands. It holds the first one, the literal event time `{"op": "time", "unit": ...}`
(`docs/model-ir.md`, "The event time"), whose evidence is the test suite listed below.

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
