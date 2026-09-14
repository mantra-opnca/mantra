# `mammillary_linear` fixtures

Issue #32 asks for a library of analytically-solvable PK structures, generalized for arbitrary
dosing. This directory validates `mantra_engine::mammillary`, a closed-form analytical kernel for
a central compartment, 0-3 peripheral (distributional) compartments connected only to central, and
any number of depot (absorption) compartments each connected only to central by a one-directional
edge — alongside the existing one-compartment analytical kernel and `GenericOde`.

**Why exactly 0-3 peripherals, not arbitrary N**: the central+peripheral rate matrix's
characteristic polynomial has degree `1 + peripherals`. By the Abel-Ruffini theorem, only degree
≤ 4 admits a general closed-form (radical) root solution — so a genuinely *closed-form* mammillary
kernel is mathematically bounded at 3 peripheral compartments (quartic), full stop, not a
convenience cutoff. Zero peripherals (and zero depots) is `one_compartment_linear`; 4+ peripherals
is rejected at compile time with a message pointing at `generic_ode`, which already solves that
structure numerically (issues #29-#31).

**Why depots are *not* subject to that same bound**: a depot's edge into central is
one-directional (unlike a peripheral's reversible distributional exchange), so the augmented
`[central+peripherals; depot_1; depot_2; ...]` system is block-triangular in that ordering — its
true spectrum is exactly the central+peripheral block's eigenvalues (root-solved, capped as above)
*union* each depot's own rate constant (already an eigenvalue, no root-finding needed). Production
never folds depots into the root-solved matrix at all; each depot's contribution to central is two
`segment_convolution` evaluations against the central+peripheral spectral decomposition (one for
its own decaying initial amount, one for constant zero-order forcing — see
`crates/mantra-engine/src/mammillary.rs`'s module doc comment for the direct-integration
derivation). Depot count is therefore unbounded — the direct multi-depot generalization of the
single decoupled `gut` scalar an earlier revision of this kernel had.

## Fixtures

Three fixtures span the full peripheral root-solver range, each with an **arbitrary multi-dose**
event sequence (not a single dose), exercising all three administration routes and all three root-
solver degrees:

| Fixture | Peripherals | Route | Root solver | Dosing |
|---|---|---|---|---|
| `fixtures/mammillary_two_compartment` | 1 | IV bolus | quadratic | two boluses (t=0, t=6) |
| `fixtures/mammillary_three_compartment` | 2 | infusion | cubic (trigonometric) | two infusions (t=0-4, t=10-14) |
| `fixtures/mammillary_four_compartment_extravascular` | 3 | first-order extravascular (1 depot, `dosing: bolus`) | Ferrari quartic (peripherals only — the depot doesn't add to this) | two doses (t=0, t=8) |

Two legacy depot-graph fixtures cover zero-order input into a depot and simultaneous split
first-order depots. These names predate issue #91 and must not be interpreted as the Holford
sequential K0KA/K0KA* models:

| Fixture | Peripherals | Depots | Root solver | Dosing |
|---|---|---|---|---|
| `fixtures/mammillary_dual_absorption` | 1 | 1, `dosing: zero_order` — zero-order input into a first-order depot | quadratic (peripheral block; depot needs none) | two finite dose episodes into the depot |
| `fixtures/mammillary_multi_depot_absorption` | 0 | 2, both `dosing: bolus`, `dose_fraction`-split (0.6/0.4) — dual-first-order multi-depot absorption | none (no peripherals; depots need none either) | two doses (t=0, t=8), each split across both depots |

The first-class `absorption` grammar now covers genuine parallel paths, zero-order input directly
to central, and sequential K0KA/K0KA*. Its independent SciPy ODE evidence is documented under
[`validation/analytical`](../analytical/README.md).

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

Regenerate the full study (every pre-second-dose timepoint) with `just mammillary-higher-order-full`,
producing `validation/mammillary/reports/mammillary_four_compartment_extravascular_higher_order.json`
— the four-compartment (quartic, extravascular) fixture, as the hardest representative case
(exercises the Ferrari quartic solver *and* the Ka-factored gut root together). `just validation`
runs a reduced `--mode smoke` slice inline instead (issue #168): same exhaustive joint-tensor-index
coverage (every entry of the third- and fourth-order tensors), just the last, most-cumulative
timepoint instead of all of them, written to
`reports/mammillary_four_compartment_extravascular_higher_order_smoke.json`. Unlike the
second-order example, this needs no Bell-polynomial/Stirling-number chart-conversion step at all:
every entry of the gut-augmented matrix is a monomial in the natural parameters, so re-expressed in
the joint log/eta coordinate it becomes a pure exponential of a linear functional — exactly
`ode_higher_order_independent_oracle_validation.rs`'s own derivation, generalized from 4 natural
parameters to 9. Full-study first dosing segment (t < 8):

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

## Legacy depot-graph comparison

Regenerated by the same `mammillary_independent_oracle_validation` example as the state +
first-order section above, producing
`validation/mammillary/reports/mammillary_{dual_absorption,multi_depot_absorption}.json`. Unlike
the three fixtures above (which hand-build the oracle matrix from the fixture's own known
mammillary structure), these two hand-build a *depot-augmented* system
(`augment_with_depots`/`oracle_depot_state_trajectory` in the example) and propagate the whole
thing with plain `expm` — deliberately never exploiting the block-triangular structure production
relies on, so the two remain algorithmically independent even though they're mathematically
equivalent.

**Zero-order input into a first-order depot** (the historically named
`mammillary_dual_absorption`: 1 peripheral, one `dosing: zero_order` depot) —
state across both infusion episodes into the depot; sensitivity on the first episode (t < 4), the
new depot-forcing math's derivative-correctness check (the unit-level cross-check below only
compares values):

| | max abs error |
|---|---:|
| state (full trajectory) | 4.7e-15 |
| sensitivity (first segment) | 1.1e-15 |

**Multiple/parallel depot absorption** (`mammillary_multi_depot_absorption`: 0 peripherals, two
`dosing: bolus` depots splitting one dose by `dose_fraction` 0.6/0.4) — state across both doses.
Sensitivities are not compared for this fixture; see "Capability boundary" below.

| | max abs error |
|---|---:|
| state (full trajectory) | 1.1e-14 |

Both land at machine precision, consistent with the three peripheral-only fixtures above.

## Unit-level checks

`crates/mantra-engine/src/mammillary.rs`'s own test module additionally checks, independently of
the reports above:
- Faddeev-LeVerrier characteristic-polynomial coefficients and the resulting eigenvalues, at each
  supported degree (2/3/4), against values independently computed with `numpy.linalg.eigvals`
  before this module was written.
- `propagate` (homogeneous decay + infusion + depot bolus/zero-order forcing) at each degree,
  against concrete `scipy.linalg.expm`-derived golden values (bolus/infusion/peripheral cases) and
  independently hand-derived closed forms (the depot cases — bolus-into-depot reproduces the
  predecessor `gut` scalar's golden value exactly, since it's the same physical system;
  zero-order-into-depot is checked against
  `Central(t) = F*[(1-exp(-k10*t))/k10 - (exp(-k10*t)-exp(-rate*t))/(rate-k10)]`, derived by direct
  integration and computed independently in Python), as a fast regression suite that does not
  require rebuilding the full oracle-validation examples.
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
  above) — not a scope choice. `generic_ode` already covers this numerically. Depot compartments
  are not subject to this bound (see above) and have no corresponding count restriction.
- **Near-degenerate or exactly repeated eigenvalues**: the Sylvester projector formula divides by
  `lambda_i - lambda_j`, and `quartic_roots`'s resolvent-root selection uses `DualNumber::max`
  (only mildly non-smooth exactly at a crossover) — neither is specially hardened for two
  peripheral rate constants that are very close to each other. The checked-in fixtures use
  well-separated rate constants (no two eigenvalues within an order of magnitude) so this is never
  exercised here; `crates/mantra-engine/src/mammillary.rs`'s module doc names the gap. Extreme
  overall scale (rate constants spanning >4-5 orders of magnitude combined with very large `dt`) is
  covered by the wide-parameter-grid unit test above and is not currently known to fail, but was
  not exhaustively swept beyond that grid. This applies equally to a depot `rate` that happens to
  equal `-lambda` for a central eigenvalue (handled by `segment_convolution`'s own near-zero
  branch, same as central's infusion forcing) or another depot's `rate` (harmless — depots never
  interact with each other).
- **Sensitivities across multiple dosing segments against an independent oracle**: validated only
  on the first segment per fixture, for the reason given under "Independent oracle" above.
  Correctness after the first segment relies on forward-mode AD's compositional exactness rather
  than a second independent check.
- **`dose_fraction` sensitivities against an independent oracle**: not validated at all (state
  only, `mammillary_multi_depot_absorption`) — `dose_fraction` is an individual-parameter-derived
  value that gives the post-dose *initial condition* nonzero sensitivity, which
  `mantra_reference::ode::linear_ode_state_and_sensitivity`'s zero-initial-sensitivity assumption
  cannot represent without extending that shared oracle function. Correctness here relies on
  forward-mode AD's compositional exactness (the fraction is just a `DualNumber::multiply` against
  the dose amount, an operation already exhaustively tested elsewhere) rather than an independent
  check; extending the oracle to a nonzero initial-sensitivity case is a natural follow-up shared
  with the "sensitivities after the first segment" gap above.
- **Depot-to-depot chaining (transit absorption, Savic-style continuous-shape or fixed-N Erlang),
  Michaelis-Menten/zero-order elimination as closed-form kernels**: deliberately out of scope —
  transit absorption is not a compartment-graph extension at all (it needs the regularized
  incomplete gamma function and its own multi-dose-history handling, a materially different closed
  form; see `crates/mantra-engine/src/mammillary.rs`'s module doc comment) and MM elimination is
  nonlinear (out of reach of this eigendecomposition-based kernel regardless — a separate
  structural component, if promoted). Simultaneous central-direct and depot dosing (e.g. an IV
  loading dose alongside an oral maintenance regimen) is also out of scope — `compile()` rejects
  it.
