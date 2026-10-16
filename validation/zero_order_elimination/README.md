# `one_compartment_zero_order_elimination` fixtures

Issue #63 (a follow-up to issue #32's Michaelis-Menten promotion) asks for zero-order elimination,
`dA/dt = -K0`: a constant, amount-independent removal rate. Unlike first-order or Michaelis-Menten
elimination — both of which only approach zero asymptotically — this kinetics reaches exactly zero
in finite time and must stop there. Integrating `dA/dt = -K0` is itself trivial
(`A(t) = A0 - K0*t`); the entire scientific content of this component, and everything this
directory validates, is the **zero-clamp's derivative behavior**: `mantra_engine::
zero_order_elimination`, the closed-form kernel that evaluates `A(t) = max(A0 - K0*t, 0)`.

## Math and the clamp

`crates/mantra-engine/src/zero_order_elimination.rs::propagate` evaluates the clamp via
`DualNumber::max` against a true zero constant — the *same* generic branch-selection convention
`crates/mantra-model/src/higher_order_dual.rs` already established and unit-tests at the grammar
level (`min_max_select_the_correct_branch_and_average_at_an_exact_tie`), not a new one introduced
for this component. That module's doc comment works through why this is exact, not approximate, at
every sensitivity order:

- **Away from the tie**, `max` selects whichever operand is larger at the *current* parameter
  values — a smooth branch — and since the elimination time `t* = A0/K0` moves continuously with
  the parameters, a sufficiently small perturbation cannot flip which side of `t*` a fixed
  observation time falls on. So the selected branch's derivative genuinely *is* the local
  derivative of `A(t)`, not a one-sided approximation. In particular, for `t` strictly past the
  current `t*`, every derivative of `A` is exactly zero — the physical fact that the compartment
  stays empty under small perturbations, not a numerical artifact of clamping a near-zero value.
- **At the exact tie**, the one-sided derivatives from below and above genuinely disagree (a real
  kink), and the two branches are averaged — the same tie-breaking convention every other `min`/
  `max` use in the grammar already follows.

Because `propagate` composes `K0_i`'s already-differentiated value through only generic,
already-validated `DualNumber` primitives (`subtract`, `scale`, `max`) — no order-specific code —
every sensitivity order is supported uniformly, the same "generic propagation kernel, every order
for free" precedent `mammillary_linear` and `one_compartment_michaelis_menten` already set for
different closed forms.

**Arbitrary multi-dose bolus sequences, including revival after depletion**, are supported the
same way every other kernel in this crate supports them: `propagate` reseeds `A0` to the current
state at each inter-event segment. This composes correctly with the clamp with no extra
bookkeeping — once a segment returns the *exact* zero branch, every subsequent segment starting
from that state also selects zero until a new dose adds a positive amount back in, at which point
sensitivities are fresh from that dose onward with no dependence on the pre-depletion history.

## Independent oracle, and why it isn't scope-limited

`mantra_reference::zero_order_elimination` hand-derives the same clamp on plain `f64`, branch-
selecting via explicit comparisons — it never calls production's `DualNumber::max`, so this is a
genuinely separate code path checking the same claim, not a second call into the same primitive.
Unlike `nonlinear_ode.rs`'s Michaelis-Menten oracle (which stops at the Hessian because `log z` is
not linear in `log Km`), `A` here is **affine** in `K0` on each branch, so every derivative order
beyond the first is exactly zero on both branches — there is no hand-derived-formula scope limit
comparable to Michaelis-Menten's. The oracle's `state_and_second_order_sensitivity` accordingly
just returns `0.0` for `d²A/dK0²` directly, not a truncated approximation.

## Fixture

`fixtures/one_compartment_zero_order_elimination_multi_dose` — `K0=20 mg/h`, `V=50 L`, lognormal
IIV on `K0`, **two boluses** (`t=0`, dose 100 mg, `t*=5`; `t=10`, dose 60 mg — well after the first
dose's `t*=5`, so this is a genuine revival after full depletion, `t*=13` from the second dose).
Each dose's elimination time is straddled by three observations (`t=4,5,6` and `t=12,13,14`) —
"exactly at, just before, and just after the elimination time," per issue #63's own requirement,
exercised twice: once as an ordinary depletion, once as a depletion after revival.

## State + first-order sensitivity comparison

Regenerate with `cargo run --release -p mantra-engine --example zero_order_elimination_independent_oracle_validation`
(wired into `just validation`), producing
`validation/zero_order_elimination/reports/one_compartment_zero_order_elimination_multi_dose.json`.
State across the full two-dose trajectory (including the revival); `[log K0, log V, eta_K0]`
sensitivities on the first segment (`t < 10`) — see the example's module doc comment for the
closed-form `log V` identity and the exponential-fixed-point `K0`/`eta` cluster mapping.

<!-- first-order:start -->
|  | max abs error |
|---|---:|
| state (full two-dose trajectory, including revival) | 0 |
| sensitivity (first segment) | 0 |
<!-- first-order:end -->

Exact to the bit, including at both straddled elimination times — not merely machine-precision
close, unlike the Lambert-W-based `michaelis_menten` comparison, because both this component's
closed form and its independent oracle are built from plain `+ - *` and comparisons with no
transcendental root-find in the loop on either side.

## Joint second-order (Hessian) comparison

Regenerate with `cargo run --release -p mantra-engine --example zero_order_elimination_second_order_independent_oracle_validation`
(wired into `just validation`), producing
`validation/zero_order_elimination/reports/one_compartment_zero_order_elimination_multi_dose_second_order.json`.
First segment (`t < 10`), nontrivial `eta_K0 = 0.15` so eta-direction Hessian entries are
exercised:

<!-- second-order:start -->
|  | max abs error |
|---|---:|
| gradient | 0 |
| Hessian | 0 |
<!-- second-order:end -->

## Unit-level checks

`crates/mantra-engine/src/zero_order_elimination.rs`'s own test module additionally checks:
- `propagate` against the linear formula before depletion, the exact clamp after, continuity
  across `t*`, and — the derivative-behavior claim this component exists to validate — that
  `dA/dK0` is *exactly* zero (not merely small) strictly past `t*`, matches `-t` strictly before
  it, and that a later dose revives the compartment with fresh sensitivities independent of the
  pre-depletion history.
- `HigherOrderDual` third-/fourth-order entries stay finite and are exactly zero past depletion,
  confirming every order (not just the independently oracle-validated first/second) selects the
  clamp branch consistently.

`crates/mantra-reference/src/zero_order_elimination.rs`'s own test module checks the oracle itself
against a direct finite-difference cross-check away from the kink (finite differences are
meaningless exactly at a genuine kink, so this check is deliberately evaluated away from `t*`), and
the tie-averaging convention at an exact `t=t*` observation.

## Capability boundary (not validated here — explicit gaps)

- **Infusion or extravascular dosing into a zero-order-eliminating compartment**: no closed form
  derived here — rejected explicitly at the event loop; `generic_ode` already covers it
  numerically. (Note this is a distinct capability boundary from Michaelis-Menten's: superposing a
  constant infusion rate onto a constant elimination rate is not intrinsically hard the way it is
  for a nonlinear rate law, but combining it with the zero-clamp is a fresh closed form this issue
  did not ask for and this pass does not build.)
- **Population-level fit/parameter-recovery evidence**: not built for this component in this first
  slice — the same gap `validation/michaelis_menten/README.md` and
  `validation/mammillary/README.md` document for their own components.
