# Delay differential equations with constant lags (issue #22, DDE slices 1 and 2)

A `generic_ode` component may read a state's past: `x_j(t - tau)`, with `tau` a positive literal or
a population parameter. The model is then a delay differential equation (DDE), solved by the
method of steps over the same `bdf` and `tsit45` steppers every `generic_ode` uses, at value,
first, second and higher order (slice 2), so `mantra fit` fits it: `FixedEffectsLikelihood` with
no random effect, `LaplaceContinuous` with them. Spike E3
(`validation/differential_classes/notes/dde.md`) fixed the design; this page states what the
driver carries, what it refuses and what evidence holds it.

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

## Second order and above (slice 2, `delay_driver/carried.rs`)

Every fitter ends at a final-Hessian stage that reads the second-order pass, and the Laplace
objective's conditional modes and curvature read the second-order pass, its gradient the
third-order pass (`GradingPolicy::Gradient`) and its exact Hessian the fourth
(`GradingPolicy::Hessian`). The carried driver solves all of these: the same stops, store,
restarts and steppers as first order, over a `SecondOrderDual` or a `HigherOrderDual` per state.
The first-order driver is unchanged by it, bit for bit.

- **The delayed read.** With `tau = tau_0 + delta(p)` and `delta` a carrier of value zero, the read
  is exactly, in the carrier's algebra of order `K`,
  `x_j(t - tau) = sum_{k=0..K} (-delta)^k / k! X_j^(k)(t - tau_0)`, `X^(k)` the `k`-th time
  derivative of the carried trajectory (value and every parameter derivative). At first order this
  is slice 1's `s_j - x_j' tau_p`; at second order it adds
  `y_pq - y'_p tau_q - y'_q tau_p + y'' tau_p tau_q - y' tau_pq`. `X^(0)` and `X^(1)` are the
  store's interpolant and rate; before the state start the declared history is read at the moving
  instant itself (`ExecutableModelPlan::delay_history_shifted`).
- **Time jets.** `X^(k)` for `k >= 2` is never a time derivative of the stored interpolant: a
  node's values carry the stepper's local errors, and differentiating a piece through them `k`
  times amplifies them by `h^-k`. (That was the first design. At fourth order with the lag seeded,
  bdf at rtol 1e-6 took 1918 steps on a four-lag window and returned a fourth derivative wrong by
  6e13: the amplified error fed back into the error test and the step collapsed.) Each node and
  each piece's midpoint stores its *jets* `X^(2) .. X^(K)` instead, computed from the dynamics: the
  flow of the right-hand side over a time direction `e` appended to the carrier, exact because `e`
  has value zero, whose `k`-th derivative along `e` is `X^(k)` to parameter order `K - k` (all
  `delta^k X^(k)` reads). The delayed reads inside that flow are the stored jets' own. On a piece
  an entry is the quintic Hermite through the ends and midpoint with the next jet as its
  derivative, or the quadratic through the three values where the next jet carries no entry of
  its order.
- **The jet order `m`.** The series and the jets stop at `m`, the highest power of a lag's
  movement the carrier's shape keeps: `K` for a dense carrier or a lag that moves with a random
  effect, but a fixed-effect lag under the Laplace gradient's or Hessian's grading (at most one or
  two fixed-effect indices per slot) has `delta^3 = 0`, so `m = 2`, and `m = 1` under
  `ThetaLinear` (no jets). A term the truncation drops from a jet `X^(k)` carries at least
  `m + 1 - k` movements and reaches a read only times `delta^k`, so every slot the shape keeps is
  exact; on the delayed-inhibition fixture this cut the fixed-effects fit from 36.7 s to 10.7 s.
- **The jump correction.** A discontinuity of order `o` (a bolus 0, an infusion's start 1, a
  continuous start 1) reaches `x^(o+1)` through lag `k` at `s + tau_k`. Where a parameter moves
  that instant, `t* = t_0 + Delta(p)` with `Delta` the sum of the lag movements along the path that
  brought it (`2 tau` from the start moves by `2 delta`), the carrier is corrected there by
  composing the flows on either side, `X+ = Phi+_{-Delta}(Phi-_{Delta}(X-))` (`switch_jumps::flow`,
  exact in the carrier's algebra), `Phi-` reading the delayed values from before the
  discontinuity and `Phi+` from after it. At first order this is slice 1's `(f^- - f^+) tau_p`; an
  order-`o` discontinuity's correction is `O(Delta^(o+1))`, so a carrier of order `K` corrects every
  `o < K`: a kink matters at second order, where it adds `a^2` to `d^2 y / d tau^2` at `tau` in the
  closed-form test.
- **Records on a moving breakpoint.** As at first order, a record within `KINK_BAND` of a moving
  instant whose correction is not zero has no derivative of order `o + 1` and is refused by name.
- **Routing.** `simulate_subject_ode_forward_second_order_probing` and
  `simulate_subject_ode_forward_higher_order_driven` send a plan with delays to the carried driver;
  `auto` (the second-order default) runs tsit45 and falls back to bdf on a stiffness failure, as
  for any `generic_ode`.

## What is refused, by name

- At second order and above: two discontinuities meeting at one stop where at least one instant
  moves with a parameter lag and the other moves differently or not at all (their order flips with
  the parameters); a dose or reset on a moving breakpoint; a smoothly interpolated covariate in the
  dynamics (a moving breakpoint's correction would need its time derivatives); transit dosing; a
  dose deferred to a later time; analysis probes at higher order (as for every `generic_ode`); the
  occasion-aware fourth-order pass (the exact occasion closure, #293).
- Steppers other than `bdf` and `tsit45` (`esdirk34`, `rodas4`, the jet steppers) at every order;
  `auto` at value and first order (it is the second-order default and is accepted there); the
  `affine_split` backend, the sparse linear solver, and `sensitivity_error_control = excluded`.
- The checkpointed adjoint, the directional solves, decision sensitivities, the occasion-aware
  passes (IOV), output integrals over a window, the located crossings of a model-event trigger
  (time-to-event records included), an equilibrated state start. The second-order lane loop
  declines a delayed plan, which the scalar loop then carries; kernel programs record no
  `generic_ode` program.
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
  recovers every parameter, the lag included, and returns the same bits at 1, 2 and 8 threads.

Slice 2 (`crates/mantra-engine/src/ode/delay_driver/carried/tests.rs`, and the fit tests):

| Check | Oracle | Result |
| --- | --- | --- |
| Value, gradient, Hessian in `(a, tau)` of `y' = a y(t - tau)` either side of `tau`, `2 tau`, `3 tau` | closed form | tsit45 1.6e-15, 7.2e-15, 2.7e-14; bdf 6.4e-11, 2.7e-10, 8.3e-10 (rtol 1e-11) |
| The same with the moving-breakpoint correction withheld | closed form | Hessian off by 0.64 = `a^2`: the test fails without the correction |
| Every derivative through the fourth | closed form | tsit45 below 1e-13 at rtol 1e-6 to 1e-10; bdf follows the tolerance (fourth derivative 2.8e-6, 4.0e-7, 8.6e-9 at 1e-6, 1e-8, 1e-10) |
| Graded shapes (`Hessian`, `Gradient`, `ThetaLinear`), jets stopped at `m` | the dense pass | tsit45 at most 2.4e-15 in every kept slot |
| Delayed-inhibition fixture, second order | first-order gradient, and central differences of it | tsit45: 9.3e-11, Hessian 4.7e-8; bdf: 8.1e-9, 1.6e-6 |
| `LaplaceContinuous` adjoint gradient (random effect on `K`) | central differences of the objective | `log K` 5.4e-6, `log TAU` 5.1e-8 relative; 1 and 8 threads bit-identical |
| `fit_with_optimizer`, no random effect, default `rtr` | the first-order `lbfgs` fit | `FixedEffectsLikelihood`, converged, same estimate to 5 digits; 1 and 8 threads bit-identical |
| `fit_with_optimizer`, 32 subjects with a random effect on `K`, defaults | simulation truth | `LaplaceContinuous`, converged in 26 iterations; K +2.5%, KOUT -1.5%, IC50 -1.7%, R0 +0.4%, TAU -2.0%, omega +16% |

A record on a moving kink is refused at second order, the checkpointed adjoint refuses a delayed
plan by name, and the grammar refuses a state-dependent lag and a delayed read beside algebraic
variables.
