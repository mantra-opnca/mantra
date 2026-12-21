# DDE slices 1 and 2: handoff (issue #22)

Constant lags with an explicit history, by the method of steps over the diffsol `generic_ode`
steppers `bdf` and `tsit45`, at value and first order (slice 1) and at second and higher order
(slice 2, owner ruling "Build DDE second order now"), lags that are parameters included. The
user-facing page is `docs/differential-dde.md`. Slice 2's section comes first; slice 1's follows
unchanged except where slice 2 made a statement false (marked).

# Slice 2: second and higher order

## What the fit route requests

Read from the code (`mantra-fit` `dispatch.rs`, `mantra-information`
`population_conditional_nll_closure.rs`, `mantra-engine` `lib.rs`) and confirmed by the fits
below:

- Every fitter's final-Hessian stage and every conditional-mode search read the second-order pass
  (`second_order_pass` -> `simulate_subject_ode_forward_second_order_probing`), even for a plan
  with no random effect (a 0 x 0 conditional Hessian).
- The `LaplaceContinuous` gradient (`population_laplace_nll_implicit_adjoint_gradient`) reads a
  third-order pass (`GradingPolicy::Gradient`: at most one fixed-effect index per third-order
  slot), and `rtr`'s exact implicit-function Hessian a fourth-order pass
  (`GradingPolicy::Hessian`: at most two), both through
  `simulate_subject_ode_forward_higher_order_driven`.
- So the delayed read is carried at every order through 4, as the brief's "if so" required.

## Design

`crates/mantra-engine/src/ode/delay_driver/carried.rs` (new; module docs hold the derivation):

- **One driver for both carriers.** A `Carrier` trait over `SecondOrderDual` and
  `HigherOrderDual` (packing, the order `K`, the record push, and the time-direction operations
  below). The first-order driver's stops, schedule, propagation, quintic store, restarts and
  stepper loop are shared through a `System` trait and a `Course` (both factored out of the
  first-order code with its arithmetic unchanged).
- **Delayed read.** `x(t - tau) = sum_{k<=m} (-delta)^k / k! X^(k)(t - tau_0)` in the carrier's
  algebra, `delta = tau - tau_0` (value zero). `X^(0)`, `X^(1)`: the store's interpolant and rate.
  Before the state start the declared history is evaluated at the moving instant
  (`ExecutableModelPlan::delay_history_shifted`, new in `delays.rs`).
- **Time jets.** `X^(k)`, `k >= 2`, are stored per node and per midpoint, computed from the
  dynamics: the flow of the right-hand side over a time direction `e` appended to the carrier
  (`Carrier::extend`, `direction`, `slice`), exact because `e` has value zero. On a piece an entry
  is the quintic Hermite with the next jet as derivative, or the quadratic through the three
  values where the next jet holds no entry of that order (`Store::eval_jets`).
- **`m`, the jet order.** The series and the jets stop at `m`, the highest power of a lag's
  movement the carrier's shape keeps (`jet_order`): `K` for a dense shape or a lag with a random
  effect; 2 under the Laplace gradient's and Hessian's gradings for a fixed-effect lag; 1 under
  `ThetaLinear` (no jets at all). The truncation is exact in every slot the shape keeps (the
  module docs give the argument; the graded-shape test checks it to 2e-15).
- **Jump correction.** At a stop where a discontinuity of order `o < K` arrives along a lag path
  that a parameter moves, `X+ = Phi+_{-Delta}(Phi-_{Delta}(X-))` by `switch_jumps::flow`, `Delta`
  the summed movement of the path (`crossings` mirrors `propagate`'s traversal and keeps each
  crossing's path and source order). At first order the first-order driver keeps its own
  `(f^- - f^+) tau_p` code.
- **Newton Jacobian.** The value block's Jacobian by differences, applied to every coefficient
  block (block diagonal); it steers the iteration only.
- **Routing** in `ode.rs`: `simulate_subject_ode_forward_second_order_probing` and
  `simulate_subject_ode_forward_higher_order_driven` call `carried::simulate_subject_delayed` for
  a plan with delays (`auto` falls back from tsit45 to bdf as for every `generic_ode`); an
  occasion drive is still refused by name.

## Evidence (slice 2)

`cargo test -p mantra-engine --lib delay_driver` (15 tests),
`cargo test -p mantra-fit --test delay_differential_fit` (the heavy ones with `--ignored`).

| Test | What it holds | Result |
| --- | --- | --- |
| `second_order_matches_the_closed_form_on_both_sides_of_each_breakpoint` | `y' = a y(t - tau)`, history 1, `y(0) = 1` (a kink at the start), `a = -0.8`, `tau = 1`; 12 outputs a millitau either side of `tau, 2 tau, 3 tau`; value, gradient and Hessian in `(a, tau)` against the closed form `sum_k a^k (t - (k-1) tau)^k / k!` differentiated analytically; rtol 1e-11 | tsit45: value 1.6e-15, gradient 7.2e-15, Hessian 2.7e-14; bdf: 6.4e-11, 2.7e-10, 8.3e-10 |
| `without_the_correction_the_second_derivative_in_the_lag_fails` | the same with every moving-breakpoint correction withheld (a test-only switch) | value and gradient unchanged; Hessian off by 0.64 = `a^2` (the kink's second-order term): fails visibly |
| `fourth_order_matches_the_closed_form` | every derivative through the fourth (dense shape, 2 directions) at rtol 1e-6, 1e-8, 1e-10 | tsit45 at most 9.4e-14 at every order and tolerance (the solution is piecewise polynomial); bdf by order 0..4: 1.3e-7, 2.7e-7, 7.9e-7, 2.1e-6, 2.8e-6 (1e-6); 2.4e-8, 7.3e-8, 2.1e-7, 6.8e-7, 4.0e-7 (1e-8); 7.7e-10, 1.6e-9, 4.3e-9, 1.4e-8, 8.6e-9 (1e-10) |
| the same, before the time jets (first design: `X^(k)` the `k`-th derivative of the stored quintic) | measured, then replaced | tsit45 fourth derivative off by 1.2e-3 at rtol 1e-11 (worse than at 1e-8, 1.6e-5); bdf at rtol 1e-6: 1918 nodes instead of 200, fourth derivative off by 6e13, third by 4e4; at 1e-8 the bdf solve failed |
| `graded_shapes_stop_the_jets_early_and_keep_every_slot_exact` | lag a fixed effect, `a` a random effect, under `Hessian` (order 4, `m = 2`), `Gradient` (order 3, `m = 2`) and `ThetaLinear` (order 3, `m = 1`), every kept slot against the dense pass | tsit45 at most 2.4e-15; bdf 4.0e-9 to 1.3e-8 (its steps differ with the carried shape), rtol 1e-10 |
| `second_order_matches_central_differences_of_the_first_order_gradient` | `delayed_inhibition`, one subject dosed 10, 16 records; the second-order gradient against the first-order pass, and each Hessian row against central differences (step 1e-4 relative) of the validated first-order gradient at rtol 1e-12, all five structural parameters, the lag included | tsit45: gradient 9.3e-11, Hessian 4.7e-8 (rows or columns in TAU 2.5e-8); bdf: 8.1e-9, 1.6e-6 |
| `a_record_on_a_moving_kink_is_refused_at_second_order` | a record `1e-11` after `tau`, where the start's kink makes `y''` jump | second order refused by name ("derivative of order 2 jumps there"); first order computes it |
| `other_steppers_are_refused_by_name_at_second_and_higher_order` | rodas4, esdirk34, rodas4_jet, tsit45_jet, vern7_jet at second and higher order; and the default policy (`auto`, `bdf`) through the public entry points | refused by name; the defaults solve, the two passes agree to 1e-7 |
| `the_laplace_gradient_of_a_delay_model_matches_differences_and_is_thread_invariant` (mantra-fit) | `delayed_inhibition` with `K_i = K exp(ETA_K)`, omega 0.04, 6 simulated subjects; the `LaplaceContinuous` adjoint gradient (third-order pass) against central differences of the objective (step 1e-4 in log coordinates) in `K` and `TAU`; 1 against 8 threads | `log K`: adjoint 34.95056 against 34.95075 (5.4e-6 relative, the difference's own error at step 1e-4); `log TAU`: -330.672752 against -330.672735 (5.1e-8); all eight entries bit-identical at 1 and 8 threads; 1.0 s |
| `the_library_fit_of_a_delay_model_is_fixed_effects_likelihood_and_thread_invariant` (mantra-fit, heavy) | `fit_with_optimizer` at the default optimizer (`rtr`) on the slice-1 data (no random effect), start K x1.3, KOUT x0.7, IC50 x1.5, TAU x1.2 | objective `FixedEffectsLikelihood`; converged in 21 iterations (exact implicit-function Hessian), objective -114.564: K 0.30022, KOUT 0.49959, IC50 1.9951, R0 10.0048, TAU 2.00358 (the first-order lbfgs fit's estimate); objective and estimate bits equal at 1 and 8 threads; 10.7 s for both fits after the jet-order cap (36.7 s before; heavy) |
| `a_laplace_fit_recovers_a_delay_model_with_a_random_effect` (mantra-fit, heavy) | `K_i = K exp(ETA_K)`, omega 0.04, 32 subjects (doses 5 to 40 mg), 10 times x 2 endpoints, simulated with random effects and residual draws (seed 22); `fit_with_optimizer` at the defaults (`LaplaceContinuous`, `rtr`), start K x1.25, KOUT x0.8, IC50 x1.3, TAU x1.15, omega 0.1 | `LaplaceContinuous`, converged in 26 iterations, objective -450.815 (at the truth -446.825): K 0.3075 (+2.5%), KOUT 0.4923 (-1.5%), IC50 1.967 (-1.7%), R0 10.038 (+0.4%), TAU 1.960 (-2.0%), omega 0.0463 (+16%); 296 s (heavy). A first run (omega 0.09, 24 subjects, all jets to `K = 4`) converged too, K off by 13% with its objective below the truth's (a sample property at that size), in 450 s |

Non-delay plans: no bit moved. The routing in `ode.rs` is a `has_delays()` branch ahead of the
existing code; `delays.rs` gains a function and two refusal texts. The first-order driver's
arithmetic is unchanged (the `System`/`Course` factoring moves code, the store's jet rows are
empty for it and its `stored` hook is a no-op), and its tests print the same numbers as slice 1's
table to every digit shown (8.16e-11, 2.71e-9, 3.76e-11, 2.74e-9, 8.78e-12, 2.79e-9, 2.93e-9,
5.67e-7, 1.58e-9, 6.36e-7; store peaks 76/2586 and 128/11898).

## Decisions made without the owner (slice 2)

1. **Time jets instead of differentiating the store.** The first implementation read `X^(k)` as
   the `k`-th derivative of the stored quintic. It passed at second order, but at fourth order its
   error grew as the tolerance tightened and bdf's step collapsed (table above). The jets cost a
   flow of `m (m+1)` right-hand-side evaluations in the extended carrier per node and midpoint.
2. **`m` below `K` where the shape drops the powers.** Exact in every kept slot (argument in
   `carried.rs`'s `jet_order`, test above); it saves most of the jets' cost on the production
   gradings when the lag is a fixed effect.
3. **Refusals at second order and above**, each where the derivative is not defined or not
   carried: two discontinuities meeting at one stop with at least one moving and the two moving
   differently (order flips with the parameters); a dose or reset on a moving breakpoint; a record
   within `KINK_BAND` of a moving instant whose correction is not zero ("derivative of order
   `o + 1`"); a smooth covariate series in the dynamics (the corrections' flows would need its time
   derivatives); transit dosing and deferred doses; the occasion drive.
4. **The first-order path is untouched.** Its own jump correction stays; the flow-based correction
   is used from second order up (at first order the two agree analytically).
5. **Second-order default `auto` is accepted** for a delay plan (tsit45, then bdf on a stiffness
   failure), since it is every `generic_ode`'s second-order default; value and first order keep
   refusing `auto`, as in slice 1.
6. **Newton Jacobian block diagonal** (the value block by differences, applied to each
   coefficient block); it steers the iteration only.
7. **Test-only switch** `WITHOUT_CORRECTION` (`#[cfg(test)]` thread-local) withholds the
   corrections for the failing-implementation test; production never reads it.

## What stays refused (slice 2)

The occasion-aware passes at every order (IOV, the exact occasion closure's fourth-order pass);
the checkpointed adjoint (`--ode-gradient adjoint`); directional solves; decision sensitivities;
window integrals; model-event crossings and time-to-event records; an equilibrated start; steppers
other than bdf and tsit45 (and `auto` at value and first order); `affine_split`; the sparse
linear solver; `sensitivity_error_control = excluded`; the second-order lane loop declines a
delayed plan (the scalar loop carries it); kernel programs have no `generic_ode` program; the
grammar refusals of slice 1 (state-dependent, time-varying, vanishing, distributed and neutral
delays are not expressible; delay DAEs: a delayed read beside algebraic states is not offered by
the grammar); and the run-time refusals of decision 3.

## Drafted text (supersedes slice 1's drafts below where they differ)

Slice 1's drafts for `docs/model-ir.md`, `capabilities.md`, `grammar-boundary.md` and `CLAUDE.md`
say "value and first order only" and list second order, every marginal fitter and
`FixedEffectsLikelihood` as refused. Apply them with these replacements:

- `docs/model-ir.md`: replace "the second-order, higher-order, occasion-aware, directional,
  decision-probe and adjoint entry points refuse the plan by name first" with "the occasion-aware,
  directional, decision-probe and adjoint entry points refuse the plan by name first; the
  second-order and higher-order passes carry it (`delay_driver/carried.rs`)".
- `capabilities.md`, after the first-order sentence: "Second order and above (slice 2,
  `delay_driver/carried.rs`) carry the delayed read as its Taylor series in the lag's movement,
  `sum_k (-delta)^k / k! x^(k)(t - tau_0)`, with time jets `x^(k)` computed from the dynamics at
  every node and midpoint (never by differentiating the store), stopped at the highest power the
  carrier's shape keeps; a discontinuity a parameter moves is corrected by a flow forward on the
  left dynamics and back on the right. So `mantra fit` fits a DDE: `LaplaceContinuous` with random
  effects and `FixedEffectsLikelihood` without, at the default `rtr` (its exact implicit-function
  Hessian reads the fourth-order pass), bitwise at 1 and 8 threads." In **Refused by name**,
  delete "Second and higher order ... since each reads the conditional Hessian);" and add "two
  discontinuities meeting with a parameter moving them differently, a dose on a moving
  breakpoint, a smooth covariate series in the dynamics, and the occasion drive, from second order
  up; the moving-kink record refusal holds at every order at which the kink's derivative jumps".
  In **Evidence**, replace "`mantra fit` refused by name" with "the closed form through fourth
  order, central differences of the first-order gradient, the Laplace gradient against
  differences, the default fits with and without a random effect
  (`delay_driver/carried/tests.rs`, `delay_differential_fit.rs`)".
- `grammar-boundary.md`: "Value and first order only, on `bdf` and `tsit45`" becomes "Every
  derivative order on `bdf` and `tsit45` (and `auto` from second order up); the occasion-aware,
  directional, decision-probe and adjoint evaluators refuse".
- `CLAUDE.md`: "**Delay differential equations** (#22, `docs/differential-dde.md`): `delayed`
  state reads with a constant lag and a declared `history`, by the method of steps on
  `bdf`/`tsit45` at every order, so `mantra fit` fits them; occasion, adjoint, directional and
  decision evaluators refuse by name."
- Method credits (pending, no source read): the second-order and higher derivatives of a DDE in
  its lag and the discontinuity's moving instant follow Bellen and Zennaro, *Numerical Methods
  for Delay Differential Equations* (2003), ch. 4 and 7 (propagated breakpoints and their
  smoothness), and Baker, Paul and Wille (1995, the sensitivity of DDE solutions to the lag) as in
  slice 1's list; the time-jet construction is Taylor-mode differentiation (Griewank and Walther,
  *Evaluating Derivatives*, 2nd ed. 2008, ch. 13).

# Slice 1

## Files

- `crates/mantra-model/src/delays.rs` (new): the grammar types (`DelayedState`, `DelayLag`,
  `StateHistory`, `HistoryInterpolation`), the compiled form (`CompiledDelays`,
  `CompiledLag`, `CompiledDelayedRead`), compilation and its refusals, the declared history's
  evaluation (`ExecutableModelPlan::delay_history`, `delay_history_knots`,
  `delay_history_varies`), `refuse_delays`, `not_carried`, the `inspect-model` summary, tests.
- `crates/mantra-model/src/lib.rs`: `Expression::Delayed`; `StructuralComponent::GenericOde`'s
  `history` field (`#[serde(default, skip_serializing_if = "BTreeMap::is_empty")]`);
  `CompiledOdeComponent::delays`; the delayed leaf lowered to a synthetic `fixed` tape slot;
  every exhaustive `Expression` match; `refuse_misplaced` first in `ScientificModel::compile`;
  delay units in the binding's time-unit rule.
- `crates/mantra-model/src/{affine_state,unit_check,processed_values}.rs`,
  `composition/{flatten,lower}.rs`: the affine proof takes `delayed` as nonlinear
  (`AffineSplitUnavailable::DelayedStates`); the delayed leaf's unit is its state's; a composition
  child with delays is refused.
- `crates/mantra-engine/src/ode/delay_driver.rs` (new) and `ode/delay_driver/tests.rs` (new): the
  driver and its evidence. `crates/mantra-engine/src/ode.rs`: `mod delay_driver`; the routing in
  `simulate_subject_ode_forward_integrating_with`; refusals by name in the second-order,
  higher-order, occasion-aware (value, model-event, second-order), directional, decision-probe and
  checkpointed-adjoint entry points; the second-order lane loop declines a delayed plan.
- `crates/mantra-authoring`: the `delayed` node in the expression text (`delayed(A, lag=TAU,
  unit=h)`, `FieldKind::Lag`), the rename classifier (`delayed.state`, a lag's parameter id,
  `history` keys, `interpolation`), the model map (a delayed read is a state dependency and a
  detail; a lag parameter is a dependency of the derivative), `explain`'s field-kind word.
- `crates/mantra-cli/src/lib.rs`: `inspect-model` reports `components[0].delays`.
- `CompiledOdeComponent::delays` is boxed (`Option<Box<CompiledDelays>>`) to keep
  `CompiledComponent`'s variants within clippy's size bound.
- `crates/mantra-fit/tests/delay_differential_fit.rs` (new) and
  `validation/differential_classes/fixtures/dde/delayed_inhibition.model.json` (new).
- `history: Default::default()` added to every `GenericOde` literal in tests and examples
  (`mantra-engine` `ode.rs` tests, `mantra-information` `laplace_hessian_vector.rs`, `mantra-fit`
  examples and `tests/support.rs`). The first of these were applied by a script before an
  automated permission check stopped scripted edits under `crates/`; the area files had been read,
  and every later edit went through the editor.
- `docs/differential-dde.md` (new), this file.

## Schema drift (`just schemas` not run)

Two additions reach the generated schemas: the `delayed` variant of `Expression` (with
`DelayedState`, `DelayLag`) and `GenericOde.history` (with `StateHistory`,
`HistoryInterpolation`, reusing `InitialValueSource` and `Unit`). `just schemas` must regenerate
`schemas/`; `just schemas-check` will report the drift until then. Neither the field nor the node
changes the bytes or semantic hash of a package that does not use them (`history` is skipped when
empty). The new fixture lives under `validation/differential_classes/fixtures/dde/`, not
`fixtures/`, so it is not validated against the stale schema.

## Evidence (all at the commit of this slice)

`cargo test -p mantra-engine --lib delay_driver`, `cargo test -p mantra-model --lib delays`,
`cargo test -p mantra-fit --test delay_differential_fit`.

| Test | What it holds | Result |
| --- | --- | --- |
| `values_match_the_closed_form_through_boluses` | `y' = -0.3 y - 1.2 y(t-1)`, history 1, `y(0)=1.5`, boluses at 2.3 and 5.1, 40 outputs, rtol 1e-10, against `LinearDelayProblem` | tsit45 8.2e-11, bdf 2.7e-9 |
| `nonlinear_feedback_matches_the_rk4_oracle` | `y' = 2/(1+y(t-1.25)^2) - y`, bolus at 2, against `rk4_converged` (estimate 4e-12) | tsit45 3.8e-11, bdf 2.7e-9 |
| `two_lags_match_the_rk4_oracle` | `y' = -0.8 y(t-1) - 0.5 y y(t-0.75)`, bolus at 1.5 | tsit45 8.8e-12, bdf 2.8e-9 |
| `first_order_matches_central_differences_with_and_without_jumps` | d/dA, d/dB, d/dTAU (TAU a parameter) at rtol 1e-10 against central differences of the value pass at rtol 1e-12, step 1e-5; worst relative error | continuous start, no dose: tsit45 2.9e-9, bdf 5.7e-7; jump at the start and two boluses: tsit45 1.6e-9, bdf 6.4e-7 |
| the same, jump correction removed (probe, reverted) | the plausible wrong implementation | dy/dTAU off by 1.02 (tsit45): the test fails |
| `a_record_on_a_moving_breakpoint_is_refused_at_first_order` | a record 1e-11 from `t0 + TAU` with a jump at the start | first order refused by name; value computed; 1e-6 away computed; a literal lag computed |
| `unsupported_orders_and_methods_are_refused_by_name` | second order, higher order, rodas4, esdirk34, tsit45_jet, auto, `sensitivity_error_control = excluded`; and `simulate_subject` reaches the driver | refused by name; 1e-8 against the closed form |
| `the_history_store_is_bounded_by_the_lag` | 1000 time units, lag 1, ten boluses | tsit45 peak 76 nodes of 2586 pushed; bdf 128 of 11898 |
| `cubic_with_a_step_cap_against_quintic` | the owner's measurement (below) | quintic chosen; asserted |
| `delays::tests` (mantra-model) | compile, summary, tape refusal, seven grammar refusals | pass |
| `a_fixed_effects_fit_recovers_the_lag_and_is_thread_invariant` (mantra-fit) | `delayed_inhibition` (no random effect, 4 subjects, 2 endpoints, 80 records, tsit45 rtol 1e-9), start K x1.3, KOUT x0.7, IC50 x1.5, TAU x1.2. `FixedEffectsLikelihood` at first order: `observation_nll_joint_gradient` at an empty eta, summed through `mantra_exec`, minimized by `objective_line_search`'s `lbfgs`. `fit_with_optimizer` refuses by name | population value: first-order pass 15428.687890, value pass 15428.687884 (4e-10 relative). lbfgs converged (objective plateau) in 59 iterations: K 0.30022, KOUT 0.49959, IC50 1.9951, R0 10.0048, TAU 2.00358 (truth 0.3, 0.5, 2, 10, 2; the data carry a 1% wiggle); objective and estimate bits equal at 1, 2 and 8 threads |

### Cubic with a step cap against quintic (owner ruling: try cubic first)

The linear problem above (two boluses, a jump at the start), maximum error against the closed form
and, in brackets, the nodes the store received (accepted steps plus restarts: the cost). The cap
is a rolling stop every `cap * tau`; `rtol = atol`.

| method | rtol | quintic (production) | cubic, cap 0.1 tau | cubic, cap rtol^(1/4) tau |
| --- | --- | --- | --- | --- |
| tsit45 | 1e-6 | 8.8e-9 (149) | 2.5e-7 (231) | 5.6e-9 (462) |
| tsit45 | 1e-8 | 4.0e-9 (166) | 2.1e-7 (229) | 1.4e-10 (1082) |
| tsit45 | 1e-10 | 8.2e-11 (248) | 4.7e-8 (277) | 1.1e-10 (3335) |
| tsit45 | 1e-12 | 1.1e-10 (446) | 3.4e-9 (524) | 1.1e-10 (10017) |
| bdf | 1e-6 | 4.8e-7 (927) | 6.1e-8 (1415) | 5.1e-8 (3183) |
| bdf | 1e-8 | 3.7e-8 (1142) | 5.5e-9 (1823) | 4.7e-10 (9602) |
| bdf | 1e-10 | 2.7e-9 (1232) | 6.8e-10 (1782) | 1.1e-10 (29510) |
| bdf | 1e-12 | 9.4e-11 (1854) | 1.1e-10 (2243) | 1.1e-10 (85631) |

A coarse cap does not make the cubic follow the tolerance under tsit45 (2e-7 at rtol 1e-8, 5e-8 at
1e-10: the cubic is an order below the stepper and its error test cannot see it). A cap fine
enough to follow it costs 3 to 46 times the quintic store's steps. Neither meets "error within
~10x of the tolerance at a cost no worse than quintic", so the driver uses the quintic store (the
spike's design). Under bdf the cubic with a coarse cap is accurate (bdf's own order is low) but
still costs more steps than quintic. `HistoryPieces::Cubic` stays in the code for this test only.

## Drafted text for files this slice did not edit

### `docs/model-ir.md` (a new section after "State assignments")

**Delayed states (issue #22, DDE slice 1).** A `generic_ode` component's derivative may read a
state's value one constant lag ago: `{"op": "delayed", "state": S, "lag": L, "unit": U}`, `S` a
compartment of the same component, `L` `{"source": "literal", "value": tau}` (finite, positive) or
`{"source": "fixed", "id": P}` (a population parameter whose domain excludes zero: `positive`,
`greater_than` a non-negative bound, `bounded` above a non-negative lower bound; its unit, if
declared, equal to `U`), and `U` a time unit held to the events' time unit at binding as a `time`
leaf's is. The leaf is legal only directly inside the component's `derivatives` and is refused
first in compilation anywhere else. Each state a delayed leaf reads declares its past in the
component's `history` (keyed by state): `{"kind": "value", "value": <InitialValueSource>}` (a
literal, or an individual parameter evaluated at the past instant, whose `time` leaf reads that
instant; it may not read a state, a delayed state, another clock, a processed value or a register)
or `{"kind": "series", "unit": U, "offsets": [...], "values": [...], "interpolation": "step" |
"linear"}` (offsets from the state start, strictly increasing, the last exactly 0; a read before
the first offset is refused). A missing history, a history for a state no delayed leaf reads, a
vanishing or negative lag, and a delayed read in a model with transit dosing, processed values,
model events, model-sourced dose values, a `gauss_hermite_cohort` or clock switches are refused by
name; so is a composition child with delays. The compiled plan holds `CompiledOdeComponent::delays`
(distinct lags, distinct reads, histories). A delayed read lowers to a synthetic `fixed` tape slot
`__delayed::<state>::<lag>` that only the method-of-steps driver fills
(`crates/mantra-engine/src/ode/delay_driver.rs`, `docs/differential-dde.md`); every other
evaluator that walks the tape fails with `delays::not_carried`, and the second-order,
higher-order, occasion-aware, directional, decision-probe and adjoint entry points refuse the plan
by name first (`ExecutableModelPlan::refuse_delays`). The affine-state proof takes `delayed` as a
nonlinear operation, so a DDE never runs on the matrix exponential, and `affine_split` reports
`DelayedStates`. A package without delays keeps its bytes and semantic hash (`history` is not
written when empty).

### `docs/agent-context/capabilities.md` (a new paragraph)

**Delay differential equations, constant lags** (issue #22, DDE slice 1,
`docs/differential-dde.md`, `crates/mantra-engine/src/ode/delay_driver.rs`): a `generic_ode`
derivative may read `x_j(t - tau)` with `tau` a literal or a population parameter, and every state
so read declares its history. The method-of-steps driver solves it on `bdf` or `tsit45` at value
and first order: a quintic Hermite store of accepted steps (right-hand side re-evaluated at each
node and midpoint, the corrector's solution, trimmed behind the lookback), stops no further apart
than the shortest lag, a restart at every propagated discontinuity to depth 5 and at every state
change, the first step after a restart floored at 1e-3 of the last full step. First order carries
the sensitivities in one augmented solve; a parameter lag adds `-x'(t - tau) d tau/dp` to each
delayed read and the jump correction `(f^- - f^+) d tau/dp` at the first generation of each jump
of the state, one lag at a time.
- **Refused by name.** Second and higher order (so every Laplace-family objective, AGQ and any
  second-order expected information; every marginal fitter, `FixedEffectsLikelihood` with no
  random effect included, since each reads the conditional Hessian);
  steppers other than `bdf`/`tsit45`; `affine_split`; the sparse linear solver;
  `sensitivity_error_control = excluded`; the checkpointed adjoint; directional solves; decision
  sensitivities; occasion-aware (IOV) passes; window integrals; model-event crossings and
  time-to-event records; an equilibrated start; a record within `KINK_BAND = 1e-9` (relative to
  `max(1, |t|)`) of a breakpoint a parameter lag moves, at first order only; a covariate series,
  clock switch or deferred dose that changes the dynamics partway through a subject.
- **Evidence.** `ode/delay_driver/tests.rs` (closed form and RK4 oracles of `mantra-reference::dde`,
  first order against central differences with and without jumps through the lag, the cubic and
  quintic stores measured, the store's bound) and `crates/mantra-fit/tests/delay_differential_fit.rs`
  (`FixedEffectsLikelihood` at first order recovers the lag by `lbfgs`; 1/2/8 threads bitwise;
  `mantra fit` refused by name); numbers in
  `validation/differential_classes/slices/dde_handoff.md`.

### `docs/agent-context/grammar-boundary.md` (a bullet beside "Declared state assignments")

- Delayed states (#22 DDE slice 1, `docs/model-ir.md` "Delayed states", `mantra-model`'s
  `delays.rs`): `{"op": "delayed", "state", "lag", "unit"}` only directly inside a `generic_ode`
  component's derivatives, a constant lag (a positive literal or a population parameter whose
  domain excludes zero), and a required per-state `history` (`value` or `series`). It lowers to a
  synthetic tape slot that only the method-of-steps driver fills; every other evaluator fails with
  `delays::not_carried` or refuses the plan first with `refuse_delays`. Value and first order only,
  on `bdf` and `tsit45`. State-dependent, time-varying, distributed and neutral delays are not
  expressible; transit dosing, processed values, model events, model dose values, a
  `gauss_hermite_cohort`, clock switches and composition are refused beside a delayed read. A
  package without delays keeps its bytes and hash.

### `CLAUDE.md` (one line under "Other grammar features" or "Analysis requests")

- **Delay differential equations** (#22 slice 1, `docs/differential-dde.md`): `delayed` state
  reads with a constant lag and a declared `history`, solved by the method of steps at value and
  first order on `bdf`/`tsit45`; every other order and evaluator refuses by name.

## Method credits (`methods.json` / `bibliography.json` shaped; all `pending`, no source read)

```json
{
  "method": "delay-method-of-steps",
  "name": "generic_ode delayed states (method of steps)",
  "title": "Method of steps for constant-lag delay differential equations",
  "surfaces": [
    {"command": "inspect-model"},
    {"command": "simulate"},
    {"command": "fit"}
  ],
  "doc": "docs/differential-dde.md",
  "variant": "A constant-lag DDE solved interval by interval over an adaptive ODE stepper, with a quintic Hermite history from the stepper's dense output, restarts at propagated discontinuities to depth 5 and forward sensitivities with the jump correction for a parameter lag.",
  "credits": [
    {"key": "bellen2003", "role": "origin", "claim": "Numerical methods for DDEs: the method of steps, continuous extensions of Runge-Kutta methods as the history, and the tracking of propagated discontinuities.", "locator": "pending", "status": "pending", "pending_reason": "book not read in this session"},
    {"key": "shampine2001", "role": "implementation", "claim": "dde23: an explicit Runge-Kutta pair with its interpolant as the history, discontinuity tracking and restarts, the design this driver follows.", "locator": "pending", "status": "pending", "pending_reason": "paper not read in this session"},
    {"key": "hairer1993", "role": "background", "claim": "Dense output of Runge-Kutta methods and the starting-step rule diffsol's estimate follows.", "locator": "pending", "status": "pending", "pending_reason": "book not read in this session"}
  ]
}
```

```json
[
  {"key": "bellen2003", "type": "book", "authors": [{"family": "Bellen"}, {"family": "Zennaro"}], "title": "Numerical Methods for Delay Differential Equations", "publisher": "Oxford University Press", "year": 2003, "verification": {"status": "pending", "metadata_source": "memory", "pending_reason": "metadata from memory; needs a catalogue page"}},
  {"key": "shampine2001", "type": "article", "authors": [{"family": "Shampine"}, {"family": "Thompson"}], "title": "Solving DDEs in MATLAB", "container": "Applied Numerical Mathematics", "year": 2001, "verification": {"status": "pending", "metadata_source": "memory", "pending_reason": "metadata from memory; volume, pages and DOI need a catalogue page"}},
  {"key": "hairer1993", "type": "book", "authors": [{"family": "Hairer"}, {"family": "Norsett"}, {"family": "Wanner"}], "title": "Solving Ordinary Differential Equations I: Nonstiff Problems", "publisher": "Springer", "year": 1993, "verification": {"status": "pending", "metadata_source": "memory", "pending_reason": "metadata from memory; edition and pages need a catalogue page (hairer1993 may already exist in bibliography.json under another key)"}}
]
```

`tests/attribution.rs` may need a surface mapping for `inspect-model`'s new `delays` block; no
CLI flag was added.

## CLI flags

None. A DDE runs under the existing `--generic-ode-solver-value-only` and
`--generic-ode-solver-first-order` (`bdf`, the default, or `tsit45`); every other choice is refused
by name. `inspect-model` gains `components[0].delays`.

## Decisions made without the owner

1. **History shape.** `history` is a component-level map (like `initial_state`), a `value` (literal
   or individual parameter, which may read `time`) or a `series` declared at offsets from the
   state start (so the package holds no dataset time). `step` series are right-continuous.
2. **Lag domain.** A lag parameter must have a domain that excludes zero; `nonnegative` and `real`
   are refused rather than guarded at run time.
3. **`KINK_BAND = 1e-9`** relative to `max(1, |t|)`, and the band applies only where the state's
   right-hand side actually jumps at that breakpoint through a lag with a nonzero tangent
   (`f^- != f^+`); a record merely near a breakpoint of a literal lag is never refused.
4. **`BREAKPOINT_MERGE = 1e-12`** relative, and a delayed read within that distance of a stored
   node is read at the node: `t_j + tau - tau` is `t_j` only to rounding, and the read must take
   the jump's right side. (`mantra-reference`'s RK4 oracle does not snap, so its tests use lags and
   dose times exact in binary; with `tau = 1.3` and a bolus at 2 the oracle converges at first
   order only. Not changed here: it is a reference crate.)
5. **Jump correction per lag.** Where two lags' breakpoints meet, each lag's share of the jump is
   evaluated with that lag's read on the right and the others on the left.
6. **Jacobian.** The implicit stepper's Jacobian-vector product is a directional difference of the
   augmented right-hand side (as the spike's); it steers Newton only.
7. **Lookback.** The store keeps one longest lag behind (twice that with a parameter lag, per the
   ruling), trimmed in amortized batches; the step budget counts each segment between restarts.
8. **Refused rather than built in slice 1:** series covariates and clock switches that change the
   dynamics mid-subject (the driver would have to stop there), an equilibrated start, the sparse
   linear solver, `sensitivity_error_control = excluded`, `explain/notes.json` examples (the file
   keys one example per component kind; a delayed example would replace `generic_ode`'s).

## What stays refused (by name)

Second and higher order (Laplace, AGQ, second-order information, uncertainty that reads them);
steppers other than `bdf` and `tsit45`; `affine_split`; the sparse linear solver; `excluded`
sensitivity control; the checkpointed adjoint; directional solves; decision sensitivities;
kernel programs (no `generic_ode` program exists) and the second-order lane loop; occasion-aware
(IOV) passes; window integrals; model-event crossings and time-to-event records; an equilibrated
start; state-dependent, time-varying, distributed and neutral delays (not expressible); a vanishing
lag; transit dosing, processed values, model events, model dose values, `gauss_hermite_cohort`,
clock switches and composition beside a delayed read; mid-subject covariate series, switches and
deferred doses; a record on a breakpoint a parameter lag moves, at first order.

## What did not work or was not done

- (Resolved by slice 2, which carries the second-order pass.) **`mantra fit` does not fit a DDE,
  even with no random effect.** Every marginal fitter, including
  `FixedEffectsLikelihood` on a plan with no random effect, goes through the conditional-mode
  machinery, which reads the second-order pass (`observation_nll_gradient_hessian_through`, at the
  `FinalHessian` stage) even when the Hessian is 0x0. That pass is refused by name ("the
  second-order generic_ode solve does not carry delayed state reads"), as a subject failure, so
  `fit_with_optimizer` fails on the first subject. The slice's fit evidence is the same objective
  at first order, assembled in the test from production parts (see the table). A first-order route
  for `FixedEffectsLikelihood` (no conditional mode when `q = 0`, the gradient from
  `observation_nll_joint_gradient`) would make `mantra fit` work on a fixed-effects DDE; a DDE with
  random effects needs second order (slice 2). This is the main gap for the coordinator to
  decide on.
- The fit test was not run with the jump correction removed; the engine's derivative test was
  (dy/dTAU off by 1.02 without it), and is the probe for that defect.
- The RK4 oracle in `mantra-reference::dde` reads its store unsnapped (see decision 4).
- No `mantra model` authoring operation edits `history`; it is written through `set_component` or
  the generic `--set` path like `initial_state`.
- `explain/notes.json` has no delayed example (decision 8).
- Not run (per the brief): `just check`, `just validation`, `just schemas`, `just coverage`,
  `just check-r`. Coverage of the new driver is from its unit tests only.
