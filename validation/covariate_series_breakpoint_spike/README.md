# Series-change breakpoint spike, issue #60 Stage 2

A research spike, not a scientific-invariant gate: not wired into `just validation`. Answers the
question that has to be settled before Stage 2 (time-varying covariates bound to a declared event
series) touches production `ode.rs`/`dose_events.rs`/the analytical kernels, per the plan's own
stated practice of spiking a nontrivial numerical design first — matching the precedent already set
by `validation/checkpointed_adjoint_spike/` and `validation/solver-spike/`.

## The question

Stage 2's mechanism, per the plan: treat a series-change record as a **pure coefficient-recompute
boundary**. Unlike a dose or a `Reset`, the ODE state carries across a series-change record
completely unchanged — nothing jumps. The only thing that changes is that the covariate-dependent
individual parameter (e.g. `CL_i = CL_pop * (WT/70)^theta`) must be recomputed against the newly
resolved covariate value before the next segment integrates.

Every existing production boundary kind (dose amount, infusion rate on/off, `Reset`) already
reseeds the next segment from the previous segment's exact end state —
`solve_ode_segment`'s own doc comment already asserts diffsol "only ever integrates one smooth
segment at a time, seeded from an already-known `(y0, dy0/dp)`", proven in
`validation/solver-spike/README.md`. What has never been exercised is a boundary whose effect is
"recompute a coefficient from freshly-resolved data" rather than "mutate the state" — does
reseeding across *that* kind of boundary, with `mantra_model::ForwardValue` (the actual production
first-order forward-mode dual type) carrying the derivatives, still produce the mathematically
exact value and gradient?

## Method

A one-compartment IV-bolus system with allometric clearance scaling, `CL(WT) = CL_pop *
(WT/70)^theta`, has the closed-form segment solution `y(t1) = y(t0) * exp(-(CL/V)(t1-t0))`. A
subject's weight changes once, from `WT1` to `WT2`, at `t_break` strictly inside `[0, t_end]` — the
series-change breakpoint under test. Three independent computations of `y(t_end)` and its gradient
with respect to `[CL_pop, V, theta]` are cross-checked against each other, across
<!-- case-count:start -->
six
<!-- case-count:end -->
parameter cases (`crates/mantra-engine/examples/covariate_series_breakpoint_spike.rs`):

1. **Method under test** — two `ForwardValue`-typed closed-form segment solves: `y1 =
   f(y0, CL(WT1), V, t_break)`, then `y2 = f(y1, CL(WT2), V, t_end - t_break)`. `y1`'s value *and*
   its `ForwardValue` derivatives feed segment 2's initial condition unchanged — the "no jump,
   identity chaining" claim — and `CL` is recomputed from `WT2` for segment 2. This is exactly the
   mechanism Stage 2's production `apply_ode_boundary_effect`/analytical-kernel chaining would need
   to reproduce.
2. **Independent oracle #1** — the composed closed form `f(CL_pop, V, theta) = y0 *
   exp(-(CL1*t_break + CL2*(t_end-t_break))/V)` differentiated by hand, never touching
   `ForwardValue`/`DualNumber`.
3. **Independent oracle #2** — central finite differences on the same closed-form value function,
   a numerical check that also cross-validates oracle #1's hand-derived symbolic formula,
   independent of both the dual-number mechanism and the symbolic derivation.

A fourth check is a negative control matching this project's "must fail under the plausible wrong
implementation" testing philosophy: a naive implementation that resolves the covariate once at
`t=0` and never updates it — exactly what happens today, since `EventKind::SeriesEvent` records are
unconditionally dropped from the lowered execution stream before the ODE solver ever sees them —
is shown to disagree with the correct piecewise value on every case tested.

## Results

![Series-change breakpoint spike dashboard](assets/covariate-series-breakpoint-spike.png)

<!-- checks:start -->
| Check | Max across 6 cases | Gate | Met |
|---|---:|---:|---|
| Segmented `ForwardValue` value vs. closed-form oracle | 2.2e-16 | < 1e-10 | yes |
| Segmented `ForwardValue` gradient vs. symbolic oracle | 1.7e-14 | < 1e-10 | yes |
| Symbolic oracle vs. finite-difference (oracle self-check) | 6.3e-7 | < 1e-4 | yes |
| Monolithic-wrong-value vs. truth (negative control, *min* across cases) | 4.3e-3 | must be large | n/a (read the value) |
<!-- checks:end -->

The method-under-test agrees with both independent oracles to floating-point precision (the
`ForwardValue` chain rule has no approximation error to begin with — agreement at rounding level
just confirms no bug crept into the segment-reseed bookkeeping), the oracles agree with each other
to well within finite-difference precision, and the negative control confirms the breakpoint is
doing real work: on every case tested, silently dropping the series-change record (today's
production behavior) produces a value measurably different from the truth.

Reproduce with:

```sh
cargo run --release -p mantra-engine --example covariate_series_breakpoint_spike
python3 validation/scripts/plot_covariate_series_breakpoint_spike.py .
```

## What this does and does not settle

**Settled**: the core numerical mechanism — per-segment reseed of value *and* derivatives across a
boundary whose only effect is recomputing a covariate-dependent coefficient — is exact, for the
closed-form one-compartment case. Every existing kernel that already does per-segment reseeding at
other boundary kinds (dose, infusion, `Reset`) can extend to a series-change boundary by the same
principle: recompute the affected individual parameter(s) from the newly resolved covariate value,
leave the state itself untouched, continue the next segment seeded from the previous segment's
exact end.

**Not settled here** (left to production implementation, tasks #7-#11 of the issue #60 plan):

- **`generic_ode`'s diffsol-driven solve** specifically. This spike uses a hand-differentiated
  closed form, not diffsol. The per-segment-reseed *technique* diffsol itself needs is already
  proven for every other boundary kind (`validation/solver-spike/README.md`); this spike's
  contribution is narrowly that recomputing a *coefficient* (not just state) between segments
  composes correctly with forward-mode chain rule, which is a property of `ForwardValue` arithmetic
  and the segment-composition principle, not of which solver drives a given segment. A production
  diffsol-based nonlinear cross-check is still needed as part of that work, not skipped, but is not
  a further *design* risk this spike leaves open.
- **The adjoint (reverse-mode) path.** This spike only exercises first-order forward-mode
  `ForwardValue`. `validation/checkpointed_adjoint_spike/`'s own scope notes already flag the
  adjoint's reset-boundary chaining as its own delicate area (issue #105); Stage 2's adjoint
  support, if reused there at all, needs its own check.
- **Bind-time event-scoping classification.** This spike assumes the covariate-dependent
  individual parameter is already known to need recomputation at each breakpoint. Deciding *which*
  individual parameters need that treatment for a given model+population binding (a covariate id
  can resolve as time-invariant or series-backed only once an event document is in hand) is a
  separate, non-numerical bookkeeping problem — task #9 of the issue #60 plan.
