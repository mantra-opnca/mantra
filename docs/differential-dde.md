# Delay differential equations with constant lags (issue #22, DDE slice 1)

A `generic_ode` component may read a state's past: `x_j(t - tau)`, with `tau` a positive literal or
a population parameter. The model is then a delay differential equation (DDE), solved by the
method of steps over the same `bdf` and `tsit45` steppers every `generic_ode` uses, at value and
first order. Spike E3 (`validation/differential_classes/notes/dde.md`) fixed the design; this page
states what slice 1 carries, what it refuses and what evidence holds it.

## Grammar

```json
{"op": "delayed", "state": "A", "lag": {"source": "fixed", "id": "TAU"}, "unit": {"symbol": "h"}}
{"op": "delayed", "state": "A", "lag": {"source": "literal", "value": 1.5}, "unit": {"symbol": "h"}}
```

- `state` is a compartment of the same component. `lag` is a literal (finite, positive) or a
  population parameter whose domain excludes zero (`positive`, `greater_than` a non-negative
  bound, or `bounded` above a non-negative lower bound). `unit` is a time unit, held to the
  events' time unit at binding exactly as a `time` leaf's is; a lag parameter's declared unit must
  match it.
- A delayed leaf is legal only directly inside the component's `derivatives`. An individual
  parameter, an output, a likelihood, an initial value, a dose value, a processed value and a
  model event may not read one.
- Every state a delayed leaf reads declares its **history**, the values it held before the
  subject's state start. The history is part of the model and is never assumed:

```json
"history": {
  "A": {"kind": "value", "value": {"source": "literal", "value": 0.0}},
  "B": {"kind": "value", "value": {"source": "individual", "id": "B0_i"}},
  "C": {"kind": "series", "unit": {"symbol": "h"}, "offsets": [-4, -2, 0],
        "values": [1.0, 2.0, 2.5], "interpolation": "linear"}
}
```

  A `value` history is a literal or an individual parameter, evaluated at the past instant (its
  `time` leaf reads that instant, so it may be a function of time and of the parameters; it may
  not read a state, a delayed state, a clock other than `time`, a processed value or a register).
  A `series` is declared at offsets from the state start (strictly increasing, the last exactly 0),
  read `step` (right-continuous) or `linear`; a read before its first offset is refused by name.
  A history for a state no delayed leaf reads is refused, as is a missing one.
- The compiled plan holds the reads, the distinct lags and the histories
  (`CompiledOdeComponent::delays`, `ExecutableModelPlan::delays()`); `inspect-model` reports them
  under `components[0].delays`. A delayed read lowers to a synthetic `fixed` slot of the tape
  (`__delayed::<state>::<lag>`), which only the method-of-steps driver fills: any other evaluator
  that walks the tape fails with `mantra_model::delays::not_carried`, by name.
- The affine-state proof takes a delayed read as a nonlinear operation (`op: "delayed"`), so a DDE
  never executes on the matrix exponential, and `affine_split` reports `DelayedStates`.

## The driver (`crates/mantra-engine/src/ode/delay_driver.rs`)

- **History store.** Each accepted step stores `(t, y, y')` and the midpoint sample of the step
  from the stepper's dense output; between nodes the store is a quintic Hermite. The node and
  midpoint derivatives are the right-hand side re-evaluated there, never BDF's `dy`. The solution
  read at a step is the corrector's (`StepSolution::solution`), never BDF's predictor. The store is
  trimmed behind the lookback: the longest lag, twice that where a lag is a parameter.
- **Stops.** Every stop is at most the shortest lag past the last, so no step reads a value it has
  not stored. The driver also stops at every record and at every propagated discontinuity.
- **Breakpoints.** A source of order 0 (a bolus, an extravascular dose, a reset, a start value that
  differs from the history there, a step in a history series) or order 1 (an infusion's start or
  stop, a kink in a linear history series, a continuous start) propagates by every lag, to
  `BREAKPOINT_DEPTH = 5` generations. Two instants within `BREAKPOINT_MERGE = 1e-12` relative to
  `max(1, |t|)` are one stop, and a delayed read within that distance of a stored node is read at
  the node, so `t_j + tau - tau` lands on `t_j`'s jump from the right side.
- **Restarts.** The stepper restarts at every breakpoint and wherever a record changes the state or
  its inflows. Its first step after a restart is its own estimate, floored at
  `RESTART_STEP_FLOOR = 1e-3` times the last step not cut short by a stop.
- **First order.** The state carries its sensitivities in one augmented solve over the same
  steppers. A delayed read contributes `s_j(t - tau) - x_j'(t - tau) d tau / d p`, through a
  delayed slot whose derivatives are exactly those. At the first generation of an order-0 source
  through a parameter lag, the sensitivity jumps by `(f^- - f^+) d tau / d p`, `f^-` and `f^+` the
  state's right-hand side with that lag's read on either side of the jump (one lag at a time, so
  two lags that meet at a stop are corrected each by its own share).
- **Records on a moving breakpoint.** A record within `KINK_BAND = 1e-9` relative to `max(1, |t|)`
  of a breakpoint that a parameter lag moves, where the state's derivative jumps, has no
  derivative in the lag. The first-order pass refuses it by name; the value pass computes it.
- **Tolerances.** The run's `rtol`, per-state `atol` (`state_atol`), and `deriv_atol_factor` on the
  sensitivity slots; the step budget applies to each segment between restarts. The Jacobian the
  implicit stepper's Newton iteration reads is a directional difference of the augmented
  right-hand side: it steers the iteration only, never the solution the error test accepts.

## What slice 1 refuses, by name

- Second and higher order, and every reader that needs them: Laplace-family marginal objectives,
  the AGQ grid, expected-information and uncertainty that read a second-order pass. Every
  marginal fitter (`mantra fit`, `FixedEffectsLikelihood` on a plan with no random effect
  included) reads the conditional Hessian, so it fails on the first subject, by name; a first-order
  route for `FixedEffectsLikelihood` is not built in slice 1.
- Steppers other than `bdf` and `tsit45` (`auto`, `esdirk34`, `rodas4`, the jet steppers), the
  `affine_split` backend, the sparse linear solver, and `sensitivity_error_control = excluded`.
- The checkpointed adjoint, the directional solves, decision sensitivities, the second-order lane
  loop, the occasion-aware passes (IOV), output integrals over a window, the located crossings of
  a model-event trigger (time-to-event records included), an equilibrated state start.
- In the grammar: state-dependent, time-varying, distributed and neutral delays (only a constant
  lag is expressible); a vanishing or negative lag; transit dosing, processed values, model
  events, model-sourced dose values, a `gauss_hermite_cohort` and clock switches in the same
  model; a composition child with delays.
- At run time: a covariate series, clock switch or deferred dose that changes the dynamics partway
  through a subject (the driver does not yet stop at those).

## Evidence

`crates/mantra-engine/src/ode/delay_driver/tests.rs` and
`crates/mantra-fit/tests/delay_differential_fit.rs`; numbers in
`validation/differential_classes/slices/dde_handoff.md`.

- Values against the closed form of `y' = b y + a y(t - tau)` with a jump at the start and two
  boluses (`mantra-reference::dde`), and against the converged RK4 method of steps for a nonlinear
  delayed feedback and for two interleaved lags, under `tsit45` and `bdf`.
- First order in `a`, `b` and the lag against central differences of the value pass, with and
  without a jump through the lag.
- The cubic store with a step cap measured against the quintic store (the owner's first
  candidate): at a cap of a tenth of the lag its error does not follow the tolerance under
  `tsit45`; at a cap fine enough to follow it, it takes 3 to 46 times the steps. Quintic is used.
- A record on a moving breakpoint is refused at first order and computed at value order.
- The store holds a window's nodes over a thousand lags.
- `FixedEffectsLikelihood` of a delayed-inhibition model at first order (the production
  observation term and gradient summed over subjects, minimized by the production `lbfgs`)
  recovers every parameter, the lag included, and returns the same bits at 1, 2 and 8 threads;
  `fit_with_optimizer` on the same plan is refused by name.
