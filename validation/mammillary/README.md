# `mammillary_linear` fixtures

Issue #32 asks for a library of analytically-solvable PK structures, generalized for arbitrary
dosing. This directory validates the first slice of that: `mantra_engine::mammillary`, a
closed-form analytical kernel for a central compartment plus 1-3 peripheral compartments connected
only to the central compartment (classic mammillary PK), alongside the existing one-compartment
analytical kernel and `GenericOde`.

**Why exactly 1-3 peripherals, not arbitrary N**: the central+peripheral rate matrix's
characteristic polynomial has degree `1 + peripherals`. By the Abel-Ruffini theorem, only degree
≤ 4 admits a general closed-form (radical) root solution — so a genuinely *closed-form* mammillary
kernel is mathematically bounded at 3 peripheral compartments (quartic), full stop, not a
convenience cutoff. Zero peripherals is `one_compartment_linear`; 4+ peripherals is rejected at
compile time with a message pointing at `generic_ode`, which already solves that structure
numerically (issues #29-#31).

## Fixtures

Three fixtures span the full supported range, each with an **arbitrary multi-dose** event
sequence (not a single dose), exercising all three administration routes and all three root-solver
degrees:

| Fixture | Peripherals | Route | Root solver | Dosing |
|---|---|---|---|---|
| `fixtures/mammillary_two_compartment` | 1 | IV bolus | quadratic | two boluses (t=0, t=6) |
| `fixtures/mammillary_three_compartment` | 2 | infusion | cubic (trigonometric) | two infusions (t=0-4, t=10-14) |
| `fixtures/mammillary_four_compartment_extravascular` | 3 | first-order extravascular | Ferrari quartic + Ka-factored gut root | two doses (t=0, t=8) |

Rate constants in each fixture are well-separated (no two eigenvalues within an order of magnitude
of each other) — see "Capability boundary" below for why.

## Independent oracle

`crates/mantra-reference::ode::expm`/`linear_ode_state_and_sensitivity`/
`linear_ode_state_and_second_order_sensitivity`/`linear_ode_state_and_higher_order_sensitivity` —
the same permanent, checked-in deterministic matrix-exponential oracle `validation/ode/` uses for
`GenericOde` — validate the closed-form kernel here too. Production
(`mantra_engine::mammillary`: Faddeev-LeVerrier characteristic-polynomial coefficients, closed-form
quadratic/cubic/quartic root solvers, Sylvester's spectral-projector propagation formula) and the
oracle (scaling-and-squaring `expm`) share no algorithm, per AGENTS.md. Each example below builds
the oracle's system matrix directly from the fixture's own known mammillary structure — never from
the compiled model's individual-parameter expressions, which would defeat the independence this
validation is for.

**Scope**: state is validated across each fixture's *entire* multi-dose trajectory — the actual
"arbitrary dosing" claim — by stepping the oracle's own `expm` segment-by-segment with the same
dose/infusion/gut accounting the production event loop uses. Sensitivities (all orders) are
validated only on observations within the *first* dosing segment, since
`linear_ode_state_and_sensitivity`'s (and its second-/higher-order siblings') zero-sensitivity
initial-condition assumption cannot represent the sensitivity a state carries into a *later*
segment without extending those shared oracle functions. This exactly mirrors
`ode_independent_oracle_validation.rs`'s own scope (also a single bolus from `t=0`). Correctness of
sensitivities after the first segment follows from forward-mode differentiation's compositional
exactness applied to a `propagate` step already shown correct here, not from a second independent
re-derivation.

## State + first-order sensitivity comparison

Regenerate with `cargo run --release -p mantra-engine --example mammillary_independent_oracle_validation`
(wired into `just validation`), producing
`validation/mammillary/reports/mammillary_{two,three}_compartment.json` and
`mammillary_four_compartment_extravascular.json`.

**Two-compartment (1 peripheral, IV bolus, quadratic root solver)** — state across both boluses;
sensitivity on the first segment (t < 6):

| t | state abs error | sensitivity max abs error |
|---:|---:|---:|
| 1 | 0.0 | 8.9e-16 |
| 2 | 0.0 | 1.3e-15 |
| 4 | 1.8e-15 | 2.2e-15 |
| 8 | 4.4e-15 | — (2nd segment) |
| 12 | 8.9e-15 | — (2nd segment) |
| 24 | 1.3e-15 | — (2nd segment) |

**Three-compartment (2 peripherals, infusion, cubic root solver)** — state across both infusion
episodes; sensitivity on the first infusion (t < 4):

| t | state abs error | sensitivity max abs error |
|---:|---:|---:|
| 2 | 2.1e-15 | 1.2e-15 |
| 5 | 4.1e-15 | — (infusion stopped) |
| 8 | 2.6e-15 | — |
| 12 | 7.8e-16 | — |
| 18 | 2.2e-16 | — |
| 30 | 5.6e-17 | — |

**Four-compartment (3 peripherals, first-order extravascular absorption, Ferrari quartic root
solver + Ka-factored gut root)** — state across both doses; sensitivity on the first segment
(t < 8):

| t | state abs error | sensitivity max abs error |
|---:|---:|---:|
| 1 | 1.7e-14 | 2.5e-14 |
| 2 | 2.0e-14 | 4.4e-14 |
| 4 | 9.3e-15 | 3.8e-14 |
| 9 | 1.2e-14 | — (2nd segment) |
| 16 | 2.3e-14 | — |
| 36 | 2.7e-14 | — |

Errors land at machine precision (1e-14-1e-17) across all three fixtures, every observation, both
in state (full multi-dose trajectories) and first-order `[fixed_log; eta]` sensitivities — an order
of magnitude tighter than `validation/ode/`'s diffsol-backed comparison (1e-7-1e-9), since this
kernel is a closed-form evaluation with no adaptive-solver tolerance in the loop at all.

## Joint second-order (eta-Hessian) comparison

Regenerate with `cargo run --release -p mantra-engine --example mammillary_second_order_independent_oracle_validation`
(wired into `just validation`), producing
`validation/mammillary/reports/mammillary_three_compartment_second_order.json` — the
three-compartment (cubic) fixture, as a representative case (the eta-only Hessian exercises the
*solution's* nonlinearity in `CL`, not `A`'s dependence on `CL`, which is linear regardless of
peripheral count; see the example's module doc for why this reduces to a single-parameter oracle
call). First infusion segment (t < 4):

| t | gradient max abs error | Hessian max abs error |
|---:|---:|---:|
| 2 | 3.6e-16 | 2.8e-16 |

## Joint third-/fourth-order comparison

Regenerate with `cargo run --release -p mantra-engine --example mammillary_higher_order_independent_oracle_validation`
(wired into `just validation`), producing
`validation/mammillary/reports/mammillary_four_compartment_extravascular_higher_order.json` — the
four-compartment (quartic, extravascular) fixture, as the hardest representative case (exercises
the Ferrari quartic solver *and* the Ka-factored gut root together). Unlike the second-order
example, this needs no Bell-polynomial/Stirling-number chart-conversion step at all: every entry of
the gut-augmented matrix is a monomial in the natural parameters, so re-expressed in the joint
log/eta coordinate it becomes a pure exponential of a linear functional — exactly
`ode_higher_order_independent_oracle_validation.rs`'s own derivation, generalized from 4 natural
parameters to 9. First dosing segment (t < 8):

| t | d3 max abs error | d4 max abs error |
|---:|---:|---:|
| 1 | 1.7e-13 | 1.1e-12 |
| 2 | 2.6e-13 | 1.3e-12 |
| 4 | 2.7e-13 | 1.5e-12 |

Errors land at 1e-12-1e-16 across every validated order and fixture — see
`assets/mammillary-error-by-order.svg` below for all five orders side by side on one log-scale
axis, and `assets/mammillary-state-error.svg` for state error across each fixture's full multi-dose
trajectory.

![State error vs. time, all three fixtures](assets/mammillary-state-error.svg)

![Max abs error by sensitivity order](assets/mammillary-error-by-order.svg)

## Unit-level checks

`crates/mantra-engine/src/mammillary.rs`'s own test module additionally checks, independently of
the reports above:
- Faddeev-LeVerrier characteristic-polynomial coefficients and the resulting eigenvalues, at each
  supported degree (2/3/4), against values independently computed with `numpy.linalg.eigvals`
  before this module was written.
- `propagate` (homogeneous decay + infusion + gut forcing) at each degree, against concrete
  `scipy.linalg.expm`-derived golden values, as a fast regression test that does not require
  rebuilding the full oracle-validation examples.
- `propagate_stays_finite_across_a_wide_parameter_grid`: a diagnostic sweep across a wide grid of
  clearance/volume scales and step sizes, catching a real overflow bug found during development
  (`one_minus_exp_neg_over`'s non-series branch evaluates `exp(+|x|)`, which overflows for a large
  negative `lambda*dt` even though the true product with the correctly-underflowed `exp(lambda*dt)`
  is small and finite — fixed by routing the non-degenerate case through the direct
  subtract-and-divide form instead, which only ever evaluates `exp` at a non-positive argument; see
  `segment_convolution`'s doc comment).
- Grammar/compile-time boundary tests (`crates/mantra-model/src/lib.rs`):
  `mammillary_linear_rejects_zero_peripherals`, `mammillary_linear_rejects_more_than_three_peripherals`,
  `mammillary_linear_accepts_one_to_three_peripherals`.

## Capability boundary (not validated here — explicit gaps)

- **More than 3 peripheral compartments**: mathematically impossible for a closed-form kernel (see
  above) — not a scope choice. `generic_ode` already covers this numerically.
- **Near-degenerate or exactly repeated eigenvalues**: the Sylvester projector formula divides by
  `lambda_i - lambda_j`, and `quartic_roots`'s resolvent-root selection uses `DualNumber::max`
  (only mildly non-smooth exactly at a crossover) — neither is specially hardened for two
  peripheral rate constants that are very close to each other. The checked-in fixtures use
  well-separated rate constants (no two eigenvalues within an order of magnitude) so this is never
  exercised here; `crates/mantra-engine/src/mammillary.rs`'s module doc names the gap. Extreme
  overall scale (rate constants spanning >4-5 orders of magnitude combined with very large `dt`) is
  covered by the wide-parameter-grid unit test above and is not currently known to fail, but was
  not exhaustively swept beyond that grid.
- **Sensitivities across multiple dosing segments against an independent oracle**: validated only
  on the first segment per fixture, for the reason given under "Independent oracle" above.
  Correctness after the first segment relies on forward-mode AD's compositional exactness rather
  than a second independent check.
- **Population-level fit/parameter-recovery evidence** (mirroring `validation/basic/`'s simulate→
  fit→recover-truth pipeline): not built for `mammillary_linear` in this first slice — exactly as
  `GenericOde` still has none either (issues #29-#31/#35 never added a `validation/basic`-style
  fixture for it). A `fit` CLI smoke test against `fixtures/mammillary_two_compartment` succeeds
  cleanly at a small iteration count; a full multi-subject, well-identified population-recovery
  fixture is a natural follow-up, for `mammillary_linear` and `generic_ode` alike.
- **Zero-order absorption, dual (zero-to-first-order) absorption, Savic transit compartments,
  Michaelis-Menten/zero-order elimination as closed-form kernels, multi-depot absorption**: the
  rest of issue #32's model list — deliberately out of scope for this slice; see the issue for the
  full list and `docs/model-ir.md` for how a future closed-form kernel plugs into the same
  extension point `mammillary_linear` uses.
