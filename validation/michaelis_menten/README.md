# `one_compartment_michaelis_menten` fixtures

Issue #32 asks for a library of analytically-solvable PK structures. Every other item on that list
is linear and solved via matrix eigendecomposition (`one_compartment_linear`, `mammillary_linear`).
Michaelis-Menten elimination, `dA/dt = -Vmax*A/(Km+A)`, is genuinely nonlinear and cannot be reached
that way — this directory validates `mantra_engine::michaelis_menten`, the closed-form kernel that
solves it exactly via the Lambert W function instead, promoted from the oracle
`crates/mantra-reference/src/nonlinear_ode.rs` was built to validate `generic_ode` against in
issue #31 (`fixtures/one_compartment_iv_bolus_michaelis_menten`, `validation/ode/`).

## Math and the "for free" higher-order claim

`A(t) = Km*W0(z)`, `z = (A0/Km)*exp((A0-Vmax*t)/Km)` — the exact solution (separate variables,
integrate, substitute `x = A/Km`), not an approximation. `W0` (principal branch of the Lambert W
function) is found via Halley's method on `w*e^w - z = 0`, run **directly on `T: DualNumber`**
(`crates/mantra-engine/src/michaelis_menten.rs::lambert_w0`) rather than as a hand-derived
per-order closed form: Halley's iteration is built purely from `+ - * / exp`, all of which
`ForwardValue`/`SecondOrderDual`/`HigherOrderDual` already implement exactly, so differentiating
*through* the (always-converged, never early-exited) iteration recovers that order's exact
sensitivities automatically — the same "generic propagation kernel, every order for free"
precedent `mammillary_linear`'s spectral-projector kernel already set for a different closed form.
This means production supports 0th-4th order uniformly with no extra code for the higher orders.

**Arbitrary multi-dose bolus sequences** (not just the single dose the `generic_ode` predecessor
fixture validated) are supported because the kinetics are autonomous: `propagate` reseeds `A0` to
the current state at each inter-event segment, exactly like every other kernel in this crate.

## Independent oracle, and why it stops at 2nd order

`mantra_reference::nonlinear_ode`'s Lambert W (a *separately implemented* Halley's method, on
plain `f64`) and its hand-derived `dW/dz`/`d²W/dz²` closed forms validate production through the
Hessian — algorithmically independent in the same sense `validation/ode/README.md`'s Michaelis-
Menten section already established (Halley root-finding is unrelated to diffsol's BDF stepper;
here it's unrelated to production only in *implementation*, both evaluating the same identity, the
best independence available for two implementations of one exact closed form).

**3rd/4th order is not independently validated.** The oracle's own module doc comment explains why
its scope stops at 2nd order: `log z` is not linear in `log Km` (the `1/Km` factor breaks it), so
the "pure exponential of a linear functional" trick the linear-kernel fixtures use for free
higher-order validation doesn't transfer, and a 3rd-/4th-order oracle would need a fresh,
undesigned multivariate Faà-di-Bruno expansion of `d³W/dz³`/`d⁴W/dz⁴` — deferred as disproportionate
effort (`mantra-fit`'s `DampedNewton`, the only current consumer, doesn't need past
the Hessian). Instead, `crates/mantra-engine/src/michaelis_menten.rs`'s
`tests::lambert_w0_higher_order_derivatives_are_converged_not_just_the_value` unit test confirms
3rd-/4th-order output is *converged* (stable as the Halley iteration count grows) — necessary
regression evidence, but explicitly **not** equivalent to an independent oracle: a converged-but-
wrong closed-form identity would pass that test too. See "Capability boundary" below.

## Fixture

`fixtures/one_compartment_michaelis_menten_multi_dose` — `Vmax=40 mg/h`, `Km=80 mg`, `V=50 L`,
lognormal IIV on `Vmax`, **two boluses** (`t=0`, dose 100 mg — comparable to `Km`, the adversarial
case the #24-#31 pattern calls for; `t=8`, dose 60 mg) with observations spanning both segments.

## State + first-order sensitivity comparison

Regenerate with `cargo run --release -p mantra-engine --example michaelis_menten_independent_oracle_validation`
(wired into `just validation`), producing
`validation/michaelis_menten/reports/one_compartment_michaelis_menten_multi_dose.json`. State
across the full two-dose trajectory; `[log Vmax, log Km, log V, eta_Vmax]` sensitivities on the
first segment (t < 8) — see the example's module doc comment for the closed-form `log V` identity
and the exponential-fixed-point `Vmax`/`eta` cluster mapping (both independent of the Lambert-W
oracle itself).

<!-- first-order:start -->
|  | max abs error |
|---|---:|
| state (full two-dose trajectory) | 2.1e-17 |
| sensitivity (first segment) | 3.3e-16 |
<!-- first-order:end -->

## Joint second-order (Hessian) comparison

Regenerate with `cargo run --release -p mantra-engine --example michaelis_menten_second_order_independent_oracle_validation`
(wired into `just validation`), producing
`validation/michaelis_menten/reports/one_compartment_michaelis_menten_multi_dose_second_order.json`.
First segment (t < 8), nontrivial `eta_Vmax = 0.15` so eta-direction Hessian entries are exercised:

<!-- second-order:start -->
|  | max abs error |
|---|---:|
| gradient | 6.7e-16 |
| Hessian | 1.1e-15 |
<!-- second-order:end -->

Both land at machine precision — tighter than `validation/ode/`'s diffsol-backed comparison for
the same kinetics
([`validation/ode/README.md`, Michaelis-Menten](../ode/README.md#nonlinear-genericode-fixture-michaelis-menten-elimination)),
since both sides of this comparison evaluate the same closed-form identity directly, with no
adaptive-solver tolerance in the loop on either side.

## Unit-level checks

`crates/mantra-engine/src/michaelis_menten.rs`'s own test module additionally checks:
- `lambert_w0` against known closed-form values (`W(0)=0`, `W(e)=1`, `W(1)=`Omega constant) and a
  round-trip (`w*e^w` reconstructs `z`) over a wide range of `z`.
- `propagate` against `mantra_reference::nonlinear_ode::michaelis_menten_state` directly (a fast
  regression check, not a substitute for the full independent-oracle example above), plus
  edge-case behavior (`A0=0` before any dose, `dt=0`) and a monotone-decay diagnostic sweep.
- The Halley-iteration-count convergence self-consistency check for 3rd/4th order named above.

## Capability boundary (not validated here — explicit gaps)

- **Infusion or extravascular dosing into a Michaelis-Menten-eliminating compartment**: no known
  general closed form (a constant zero-order forcing term breaks the separation-of-variables step)
  — rejected explicitly at the event loop; `generic_ode` already covers it numerically.
- **3rd-/4th-order sensitivities against an independent oracle**: not validated — see "Independent
  oracle, and why it stops at 2nd order" above. This is the one order-of-validation gap in this
  repository's analytical-kernel fixtures that isn't closed by an independent closed-form check,
  only by iteration-convergence self-consistency; hand-deriving `d³W/dz³`/`d⁴W/dz⁴` (or finding
  another independent method) is a natural follow-up if a future consumer needs beyond the Hessian.
- **Population-level fit/parameter-recovery evidence**: not built for this component — the same gap
  `validation/mammillary/README.md` documents for `mammillary_linear` and `generic_ode`.
