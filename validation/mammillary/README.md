# `mammillary_linear` fixtures

Issue #32 asks for a library of analytically-solvable PK structures, generalized for arbitrary
dosing. This directory validates `mantra_engine::mammillary`, the kernel of a central compartment,
peripheral (distributional) compartments connected only to central, and any number of depot
(absorption) compartments each connected only to central by a one-directional edge — alongside the
existing one-compartment analytical kernel and `GenericOde`. Up to three peripherals it is a
closed-form analytical kernel; past three it executes on a matrix-exponential backend compilation
infers (issue #92, [below](#matrix-exponential-backend-issue-92)).

**Why the analytical kernel stops at 3 peripherals**: the central+peripheral rate matrix's
characteristic polynomial has degree `1 + peripherals`. By the Abel-Ruffini theorem, only degree
≤ 4 admits a general closed-form (radical) root solution — so a genuinely *closed-form* mammillary
kernel is mathematically bounded at 3 peripheral compartments (quartic), full stop, not a
convenience cutoff. Zero peripherals (and zero depots) is `one_compartment_linear`. With 4 or more
peripherals the component still compiles and is still `mammillary_linear`: compilation resolves it
to the matrix-exponential backend (`CompiledMammillaryLinear::backend`), which propagates the same
linear system by the Padé exponential of its rate matrix, and the plan reports that choice as the
notice `inferred_matrix_exponential_backend`. The choice is made from the peripheral count alone,
never from a numerical failure, and the package, its canonical form and its semantic hash do not
change.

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
| `fixtures/mammillary_five_compartment` | 4 | route set (`iv`): bolus and infusion | none: the matrix-exponential backend (issue #92) | a bolus and a 2 h infusion per subject, twelve subjects simulated from the model |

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

<!-- state-two-compartment:start -->
| t | state abs error | sensitivity max abs error |
|---:|---:|---:|
| 1 | 2.7e-15 | 3.3e-15 |
| 2 | 5.3e-15 | 5.8e-15 |
| 4 | 6.2e-15 | 5.0e-15 |
| 8 | 1.2e-14 | — (2nd segment) |
| 12 | 1.5e-14 | — |
| 24 | 2.7e-15 | — |
<!-- state-two-compartment:end -->

**Three-compartment (2 peripherals, infusion, cubic root solver)** — state across both infusion
episodes; sensitivity on the first infusion (t < 4):

<!-- state-three-compartment:start -->
| t | state abs error | sensitivity max abs error |
|---:|---:|---:|
| 2 | 2.0e-15 | 1.0e-15 |
| 5 | 4.0e-15 | — (infusion stopped) |
| 8 | 2.6e-15 | — |
| 12 | 7.8e-16 | — |
| 18 | 2.8e-16 | — |
| 30 | 8.3e-17 | — |
<!-- state-three-compartment:end -->

**Four-compartment (3 peripherals, first-order extravascular absorption, Ferrari quartic root
solver + Ka-factored gut root)** — state across both doses; sensitivity on the first segment
(t < 8):

<!-- state-four-compartment:start -->
| t | state abs error | sensitivity max abs error |
|---:|---:|---:|
| 1 | 1.8e-15 | 1.3e-15 |
| 2 | 4.9e-15 | 2.0e-15 |
| 4 | 7.5e-15 | 3.8e-15 |
| 9 | 9.8e-15 | — (2nd segment) |
| 16 | 3.1e-15 | — |
| 36 | 1.0e-14 | — |
<!-- state-four-compartment:end -->

<!-- first-order-range:start -->
Errors land at machine precision (between 8.3e-17 and 1.5e-14, zero aside) across all three fixtures, every observation, both
in state (full multi-dose trajectories) and first-order `[fixed_log; eta]` sensitivities, tighter
than [`validation/ode/`](../ode/README.md)'s diffsol-backed comparison, since this
kernel is a closed-form evaluation with no adaptive-solver tolerance in the loop at all.
<!-- first-order-range:end -->

## Joint second-order (eta-Hessian) comparison

Regenerate with `cargo run --release -p mantra-engine --example mammillary_second_order_independent_oracle_validation`
(wired into `just validation`), producing
`validation/mammillary/reports/mammillary_three_compartment_second_order.json` — the
three-compartment (cubic) fixture, as a representative case (the eta-only Hessian exercises the
*solution's* nonlinearity in `CL`, not `A`'s dependence on `CL`, which is linear regardless of
peripheral count; see the example's module doc for why this reduces to a single-parameter oracle
call). First infusion segment (t < 4):

<!-- second-order:start -->
| t | gradient max abs error | Hessian max abs error |
|---:|---:|---:|
| 2 | 3.0e-16 | 2.3e-16 |
<!-- second-order:end -->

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

<!-- higher-order:start -->
| t | d3 max abs error | d4 max abs error |
|---:|---:|---:|
| 1 | 1.5e-13 | 4.3e-13 |
| 2 | 2.0e-13 | 6.9e-13 |
| 4 | 1.5e-13 | 6.6e-13 |
<!-- higher-order:end -->

<!-- all-orders-range:start -->
Errors stay at or below 6.9e-13 (the fourth order, the largest) across every validated order and fixture; see
`assets/mammillary-error-by-order.svg` below for all five orders side by side on one log-scale
axis, and `assets/mammillary-state-error.svg` for state error across each fixture's full multi-dose
trajectory.
<!-- all-orders-range:end -->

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

<!-- dual-absorption:start -->
|  | max abs error |
|---|---:|
| state (full trajectory) | 3.8e-15 |
| sensitivity (first segment) | 7.2e-16 |
<!-- dual-absorption:end -->

**Multiple/parallel depot absorption** (`mammillary_multi_depot_absorption`: 0 peripherals, two
`dosing: bolus` depots splitting one dose by `dose_fraction` 0.6/0.4) — state across both doses.
Sensitivities are not compared for this fixture; see "Capability boundary" below.

<!-- multi-depot:start -->
|  | max abs error |
|---|---:|
| state (full trajectory) | 1.2e-14 |
<!-- multi-depot:end -->

Both land at machine precision, consistent with the three peripheral-only fixtures above.

## Unit-level checks

`crates/mantra-engine/src/mammillary.rs`'s own test module additionally checks, independently of
the reports above:
- Faddeev-LeVerrier characteristic-polynomial coefficients and the resulting eigenvalues, at each
  supported degree (2/3/4), against values independently computed with `numpy.linalg.eigvals`
  before this module was written.
- `the_elimination_eigenvalue_keeps_its_digits_when_the_intercompartmental_rate_is_huge`: the
  eigenvalue of smallest magnitude is taken from Vieta's product with the determinant formed from
  the parameters (`(-1)^n (CL/V) prod_i (Q_i/VP_i)`, `polish_smallest_root_by_vieta`), never from
  the closed form, whose `(-b + sqrt(b^2 - 4c)) / 2` (and the cubic's `m cos(theta) - b/3`, and
  the Faddeev-LeVerrier constant term itself) cancels to `|b| / |root|` of its digits. At `Q =
  1e8 L/h` against `CL = 4 L/h` the direct formula differs from the cancellation-free
  `2c / (b + sqrt(b^2 - 4c))` by more than `1e-10` relative; the kernel's agrees to `1e-13`. A
  two-compartment fit on one-compartment data walks `Q` to `1e13` (issue #50's screening
  campaign), where the closed form's elimination eigenvalue had no digits, every conditional-mode
  search failed, and the objective was noise the fit descended; with Vieta's product the
  objective is constant from `Q = 1e6` to `1e16` with every subject converged.
- `a_three_compartment_disposition_with_a_huge_exchange_rate_keeps_its_digits`: the spectral
  decomposition is formed from the arrowhead structure (`arrowhead_decomposition`): the
  characteristic polynomial `(l + k10) prod_i (l + ki1) + sum_i k1i l prod_(j!=i) (l + kj1)`,
  whose coefficients are sums of positive products, its roots bracketed by the peripheral rates
  (the secular equation is strictly monotone between consecutive ones) and found by a bracketed
  Newton iteration, and each projector `x y^T / (y^T x)` from the closed-form eigenvectors `x =
  (1, k1i / (l + ki1))`, `y = (1, ki1 / (l + ki1))`. Found by issue #50's external comparison: a
  three-compartment fit on one-compartment data walked its second exchange clearance to
  `Q2 = 1.8e8 L/h`, where the cubic closed form (`m cos(theta / 3) - b / 3` near `|arg| = 1`) gave
  both small eigenvalues to `1e-3` relative, the typical concentration was off by `1.4e-2`, and
  the fit's objective sat 1.29 nats below its true value; the test holds the eigenvalues to a
  60-digit `mpmath` solution at `1e-13` and the central amount to the 60-digit matrix exponential
  at `1e-10`, and asserts that the closed form misses there. With the structural decomposition
  that fit's objective is the exact infinite-`Q2` limit (the two-compartment model with central
  volume `V + VP2`) to `1e-8` from `Q2 = 1e7` to `1e16`. Coincident peripheral rates (within
  `1e-8`), whose root sits on the shared pole, keep the closed forms.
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
  `mammillary_linear_rejects_zero_peripherals`,
  `mammillary_linear_infers_the_matrix_exponential_backend_past_three_peripherals` (4, 7 and 11
  peripherals compile, report one notice, keep the model and its hash),
  `mammillary_depot_count_never_selects_the_matrix_exponential_backend` (three peripherals and six
  depots stay analytical), `mammillary_linear_accepts_one_to_three_peripherals`.

## Matrix-exponential backend (issue #92)

With more than three peripherals, `mammillary_linear` executes on the matrix-exponential backend
(`crates/mantra-engine/src/mammillary_exponential.rs`). The analytical kernel's two operations on a
disposition each have an exact matrix-exponential form there, and nothing above them changes:

- **A segment step**: the state `[central, peripheral_1..P, depot_1..M]` under the generator with
  the rate matrix in its leading block, each depot's first-order edge into central, and the
  constant inputs (an intravenous infusion into central, a zero-order input into a depot) in an
  augmented column — `kernel_steps::matrix_exponential::advance`, the step the authored
  `matrix_exponential` kernel takes.
- **An absorption-history input convolved with the disposition**: `amount` times the last column
  of `exp([[A, ka e_0], [0, -ka]] t)` for a first-order input, and `amount / D (G(t) - G(t - D))`
  with `G` the last column of `exp([[A, e_0], [0, 0]] t)` for a constant one; the K0KA, K0KA\*,
  parallel and carried-over histories are sums of those.

Events, route admission, depot targets and fractions, initial state and reset, the points at
which the individual parameters are re-evaluated (covariate breakpoints, occasion and period
switches), the absorption histories and their carry across a boundary, and the `central / V`
read-out are the kernel's own on either backend. A subject on this backend runs the scalar loop,
not a lane pass (`lane_passes::LANE_CAPABILITIES`, readiness `inferred_backend`); the result is
the same.

Regenerated by `just validation`: the tables come from the tests that assert on them
(`crates/mantra-engine/tests/mammillary_matrix_exponential_backend.rs` and the grid in
`mammillary_exponential.rs`, written under `MANTRA_MAMMILLARY_BACKEND_TABLE_DIR` to
`reports/matrix_exponential_backend/`), and `validation/scripts/mammillary_matrix_exponential_evidence.py`
asserts what this section states and renders it (`--check` in `just validation`).

### The forced backend against the analytical one

`ExecutableModelPlan::with_mammillary_backend` puts the matrix-exponential backend on a plan with
one to three peripherals, so the same model and events run through both algorithms. Normwise
relative disagreement over every read, value through joint fourth order, on multi-dose
trajectories (overlapping infusions, a route set, depots by bolus and zero-order with fitted
fractions, an initial state with partial and full resets, a fitted lag that moves segment
boundaries, every absorption-history family with fitted and event-supplied lag and
bioavailability):

<!-- generated:backend_agreement:begin -->
| Case (forced backend vs analytical) | value | first | second | third | fourth |
|---|---:|---:|---:|---:|---:|
| central, 1 peripherals | 9.3e-15 | 1.1e-14 | 1.8e-14 | 5.5e-14 | 1.5e-13 |
| central, 2 peripherals | 4.3e-15 | 7.2e-15 | 2.0e-14 | 5.9e-14 | 4.4e-13 |
| central, 3 peripherals | 1.1e-14 | 8.7e-15 | 2.5e-14 | 1.4e-13 | 6.4e-13 |
| depots, 1 peripherals | 3.0e-14 | 3.4e-14 | 3.9e-14 | 5.1e-14 | 1.4e-13 |
| depots, 3 peripherals | 3.4e-14 | 2.7e-14 | 2.9e-14 | 9.3e-14 | 2.9e-13 |
| route set | 2.6e-14 | 4.0e-14 | 5.6e-14 | 9.3e-14 | 2.8e-13 |
| initial state and resets | 7.8e-15 | 1.1e-14 | 1.6e-14 | 2.4e-14 | 1.1e-13 |
| fitted lag | 2.6e-15 | 3.0e-15 | 3.9e-15 | 9.1e-15 | 8.5e-15 |
| first_order, 1 peripherals | 8.6e-15 | 8.8e-15 | 8.8e-15 | 8.4e-15 | 1.4e-14 |
| zero_order, 1 peripherals | 6.0e-14 | 3.5e-14 | 3.2e-14 | 5.3e-14 | 2.6e-14 |
| parallel, 1 peripherals | 3.5e-14 | 2.1e-14 | 1.8e-14 | 2.0e-14 | 1.3e-14 |
| k0ka, 1 peripherals | 3.2e-14 | 1.8e-14 | 2.0e-14 | 2.0e-14 | 1.4e-14 |
| k0ka_star, 1 peripherals | 3.4e-14 | 2.1e-14 | 2.2e-14 | 5.3e-13 | 5.3e-12 |
<!-- generated:backend_agreement:end -->

The same comparison at three peripherals for every absorption family runs in `just check-heavy`;
under occasions (state carried across three dose-triggered occasions, central dosing and a K0KA
history in flight at each boundary) and at series-covariate breakpoints it is
`occasion_kernel_derivatives.rs` and `occasion_series_covariates.rs`, and on the population
`LaplaceContinuous` objective (objective, conditional modes and log-determinants of
`fixtures/mammillary_three_compartment`) `the_laplace_population_objective_is_the_same_on_either_backend`.

### Against an independent reference

`mantra_reference::ode::linear_ode_state_and_higher_order_sensitivity` — a Taylor exponential of
the block-augmented sensitivity system, sharing nothing with either backend — after one bolus, in
`(log CL, log Q_1, log V_P)`, value through fourth order. Past three peripherals only the
matrix-exponential backend executes; eleven peripherals (twelve compartments) is checked in
`just check-heavy`.

<!-- generated:backend_reference:begin -->
| Peripherals | Backend | value | first | second | third | fourth |
|---:|---|---:|---:|---:|---:|---:|
| 1 | analytical | 2.4e-14 | 2.2e-14 | 2.0e-14 | 4.9e-14 | 9.6e-14 |
| 1 | matrix exponential | 2.8e-14 | 2.6e-14 | 2.3e-14 | 2.2e-14 | 2.3e-14 |
| 2 | analytical | 1.9e-14 | 1.6e-14 | 2.1e-14 | 7.9e-14 | 3.3e-13 |
| 2 | matrix exponential | 1.9e-14 | 1.6e-14 | 1.1e-14 | 3.0e-14 | 1.4e-14 |
| 3 | analytical | 2.0e-14 | 2.5e-14 | 3.1e-14 | 1.0e-13 | 4.2e-12 |
| 3 | matrix exponential | 1.7e-14 | 1.9e-14 | 2.2e-14 | 2.1e-13 | 2.1e-14 |
| 4 | matrix exponential | 1.7e-14 | 1.0e-14 | 1.4e-14 | 8.1e-14 | 2.2e-14 |
| 7 | matrix exponential | 9.4e-14 | 5.8e-14 | 1.9e-13 | 8.1e-14 | 2.8e-13 |
<!-- generated:backend_reference:end -->

Across whole multi-dose trajectories the reference is `mantra_reference::jet` (dense third-order
jets of the parameters, a jet-valued Taylor exponential per segment and the dose accounting written
out), so every derivative a state carries into a later segment, and the one a fitted dose fraction
gives a post-dose state, is checked: bolus, infusion and bolus in `(log CL, log V, log Q_1)`, and
two depots splitting each dose in `(log CL, log KA_1, log FR_1)`.

<!-- generated:backend_post_dose:begin -->
| Trajectory | Peripherals | Backend | value | first | second | third |
|---|---:|---|---:|---:|---:|---:|
| bolus, infusion, bolus | 2 | matrix exponential | 1.5e-14 | 1.6e-14 | 2.5e-14 | 3.7e-14 |
| bolus, infusion, bolus | 2 | analytical | 8.3e-15 | 1.1e-14 | 2.6e-14 | 9.5e-14 |
| bolus, infusion, bolus | 4 | matrix exponential | 2.5e-14 | 2.4e-14 | 6.9e-14 | 7.6e-14 |
| bolus, infusion, bolus | 7 | matrix exponential | 2.8e-14 | 2.9e-14 | 3.4e-14 | 4.9e-14 |
| two depots, fitted fractions | 4 | matrix exponential | 1.5e-14 | 2.2e-14 | 2.7e-14 | 2.1e-14 |
<!-- generated:backend_post_dose:end -->

### A rate near a disposition eigenvalue

A first-order input whose rate is near, or on, the negative of a disposition eigenvalue
(the `on` row of the table below) is a near-repeated eigenvalue of the system with the input as a
state. The matrix-exponential backend has no such case. The analytical convolution
`(exp(λt) - exp(-ka t)) / (λ + ka)` cancels there, and each order of derivative loses a further
factor of `λ + ka`: issue #285 (found under #92) widened its series band from `|x| <= 1e-4` to `|x| <= 0.5`
(`kernel_steps::PHI_SERIES_BAND`, 20 terms), which keeps every order to rounding, and replaced the
absorption history's own `t exp(λt)` within `1e-8` of the singularity, which was the value but not
its derivative in `λ + ka`. The zero-order row is the slow-mode case of a quotient by one rate,
which does not compound.

<!-- generated:backend_near_resonance:begin -->
| ka | Placement | Backend | value | first | second | third | fourth |
|---:|---|---|---:|---:|---:|---:|---:|
| 2.5000 | separated | matrix exponential | 2.4e-13 | 2.0e-13 | 1.4e-13 | 2.2e-12 | 1.4e-13 |
| 2.5000 | separated | analytical | 2.1e-13 | 1.8e-13 | 1.2e-13 | 2.0e-12 | 1.5e-13 |
| 0.8000 | near | matrix exponential | 4.4e-14 | 3.1e-14 | 1.6e-14 | 1.5e-12 | 1.9e-14 |
| 0.8000 | near | analytical | 2.5e-14 | 1.4e-14 | 2.0e-14 | 1.3e-12 | 8.0e-13 |
| 0.7845 | on | matrix exponential | 4.5e-14 | 3.1e-14 | 3.0e-14 | 1.5e-12 | 2.5e-14 |
| 0.7845 | on | analytical | 2.6e-14 | 1.5e-14 | 2.6e-14 | 1.2e-12 | 8.9e-13 |
| 0.7429 | k0ka_star near | analytical vs matrix exponential | 5.2e-14 | 3.9e-14 | 4.6e-14 | 2.0e-13 | 1.3e-12 |
| - | zero-order, slow mode | analytical | 1.8e-14 | 2.9e-14 | 1.6e-14 | 5.4e-14 | 8.5e-12 |
| - | zero-order, slow mode | matrix exponential | 1.8e-14 | 2.8e-14 | 1.6e-14 | 5.6e-14 | 6.6e-14 |
<!-- generated:backend_near_resonance:end -->

### Positivity and mass

Sixty grids of four to eleven peripherals and two depots with rate constants from `1e-4` to `1e4`
per hour (a stiffness up to `1e8`), over `1e-3`, `1` and `100` hours: the propagator of a
compartmental system is nonnegative, no column sums to more than one, and every column sums to one
when nothing is eliminated. Scaling and squaring has a forward error of `eps` of the generator's
norm, the independent Taylor reference as much as the Padé approximant, so each is stated relative
to `max(1, |K t|_1)`:

<!-- generated:backend_adversarial_grid:begin -->
| Over 60 grids, each relative to max(1, \|K t\|_1) | Worst |
|---|---:|
| Most negative propagator entry | 0 |
| Largest column-sum excess over one | 8.6e-16 |
| Largest mass change with CL = 0 (Padé backend) | 1.3e-15 |
| Largest mass change with CL = 0 (Taylor reference) | 9.4e-16 |
| Bound asserted | 4.0e-15 |
<!-- generated:backend_adversarial_grid:end -->

### Every consumer reads the plan

`fixtures/mammillary_five_compartment` (four peripherals, an IV bolus and an infusion per subject,
twelve subjects) through the CLI: `inspect-model` reports the resolved backend and the notice,
every model-and-events command says the notice once on stderr, a run bundle carries it in
`model.compilation_notices`, and `--solver-telemetry` counts the exponentials by generator
dimension (`matrix_exponential_propagations`). `simulate`, `evaluate-population`, `diagnostics`,
`information` and `geometry` run on it, and the default `Rtr` fit:

<!-- generated:backend_cli:begin -->
| fixtures/mammillary_five_compartment | Result |
|---|---|
| `inspect-model` resolved backend | matrix_exponential |
| notice code | `inferred_matrix_exponential_backend` |
| peripheral count | 4 |
| `fit` (default `Rtr`) converged | true |
| `fit` iterations | 10 |
| `fit` objective | 188.5816 |
<!-- generated:backend_cli:end -->

### Cost by dimension

On demand (`just mammillary-matrix-exponential-benchmark`): one subject (two doses, twenty reads)
per model, every peripheral sharing one clearance and one volume scaled by constants so the
derivative carrier has the same width at every dimension. The log-log slope of time against
dimension over 5, 8 and 12 compartments is held below `3.5`, a dense `n^3` exponential per segment
and nothing worse; `the_matrix_exponential_backend_forms_one_exponential_per_step_and_input_part`
holds the count of exponentials itself to one per segment step and one per absorption input part a
read convolves.

<!-- generated:backend_benchmark:begin -->
| Order | Backend | Compartments | ms per subject | Peak KiB |
|---|---|---:|---:|---:|
| value | matrix exponential | 2 | 0.033 | 20 |
| value | analytical | 2 | 0.008 | 19 |
| value | matrix exponential | 3 | 0.053 | 23 |
| value | analytical | 3 | 0.012 | 20 |
| value | matrix exponential | 4 | 0.082 | 27 |
| value | analytical | 4 | 0.019 | 22 |
| value | matrix exponential | 5 | 0.132 | 32 |
| value | matrix exponential | 8 | 0.395 | 51 |
| value | matrix exponential | 12 | 1.166 | 89 |
| first | matrix exponential | 2 | 0.193 | 26 |
| first | analytical | 2 | 0.026 | 21 |
| first | matrix exponential | 3 | 0.410 | 34 |
| first | analytical | 3 | 0.053 | 23 |
| first | matrix exponential | 4 | 0.716 | 43 |
| first | analytical | 4 | 0.106 | 26 |
| first | matrix exponential | 5 | 1.248 | 55 |
| first | matrix exponential | 8 | 4.143 | 102 |
| first | matrix exponential | 12 | 12.681 | 193 |
| joint second | matrix exponential | 2 | 0.133 | 65 |
| joint second | analytical | 2 | 0.047 | 43 |
| joint second | matrix exponential | 3 | 0.291 | 96 |
| joint second | analytical | 3 | 0.089 | 46 |
| joint second | matrix exponential | 4 | 0.524 | 136 |
| joint second | analytical | 4 | 0.160 | 60 |
| joint second | matrix exponential | 5 | 0.952 | 185 |
| joint second | matrix exponential | 8 | 3.271 | 383 |
| joint second | matrix exponential | 12 | 10.511 | 770 |
| joint fourth | matrix exponential | 2 | 4.784 | 298 |
| joint fourth | analytical | 2 | 1.512 | 103 |
| joint fourth | matrix exponential | 3 | 12.904 | 481 |
| joint fourth | analytical | 3 | 3.498 | 151 |
| joint fourth | matrix exponential | 4 | 26.035 | 717 |
| joint fourth | analytical | 4 | 7.123 | 269 |
| joint fourth | matrix exponential | 5 | 50.382 | 1004 |
| joint fourth | matrix exponential | 8 | 194.417 | 2176 |
| joint fourth | matrix exponential | 12 | 662.847 | 4465 |

| Order | log-log slope, 5 to 12 compartments |
|---|---:|
| first | 2.65 |
| joint fourth | 2.94 |
| joint second | 2.74 |
| value | 2.48 |

Computed at `3241c0ab8d563d5d17ba4df8d1ce6fd5e06cdf12` (working tree dirty: true).
<!-- generated:backend_benchmark:end -->

![Reference agreement by dimension and cost by dimension](assets/matrix-exponential-backend.png)

## Complex administration (issue #171)

A `complex` dosing mode (and the route-set `extravascular: {kind: "complex"}`) splits each
instantaneous oral dose between depots and a closed-form absorption submodel; a depot may declare a
`release` (its share enters at a constant rate over a duration after a lag); and the Savic transit
submodel (a `Gamma(N, ktr)` input into central, `N` fitted) now executes in this kernel. The
motivating case is `fixtures/mammillary_complex_transit_late_depot.model.json`: 70% of each dose is
absorbed by the transit input, and 30% enters a late depot over 3 h, starting 4 h after the dose,
then leaves first-order; a two-compartment disposition. The grammar, the share rules and the
refusals are in `docs/model-ir.md`.

**Against two independent oracles.** `crates/mantra-engine/examples/mammillary_complex_independent_oracle_validation.rs`
puts a random effect on every individual parameter and runs three doses (0, 12, 24 h) with reads on
a 0.25 h grid and just either side of every release-window edge. Oracle A superposes the transit
share, by adaptive-Simpson quadrature of the Gamma input against the disposition modes
(`mantra_reference::transit_absorption`), with the depot share, by the matrix exponential of the
depot-and-disposition system with the release rate as an augmented input column, stepped edge to
edge (`mantra_reference::ode::expm`). Oracle B integrates the whole forced system as one ODE by RK4
(`mantra_reference::generic_ode_transit`). Neither shares an algorithm with the production kernel.

<!-- complex-oracle:start -->
| oracle | max relative error of the concentration |
|---|---:|
| A: transit quadrature + depot matrix exponential | 2.4e-12 |
| B: one RK4 integration of the forced system | 2.4e-12 |
| B against itself at twice the step | 7.0e-13 |
| A against B | 2.9e-13 |
<!-- complex-oracle:end -->

The first-order eta derivatives reach every kinetic and timing quantity (the transit rate and shape,
the late depot's rate, the split fraction, the release's duration and lag) and are held to
Richardson-extrapolated central differences of oracle A; "relative" is the error over the largest
derivative of that parameter.

<!-- complex-sensitivities:start -->
| parameter (eta of) | max abs error | largest derivative | relative |
|---|---:|---:|---:|
| CL | 1.6e-12 | 9.0e-01 | 1.8e-12 |
| V | 2.5e-12 | 1.0e+00 | 2.4e-12 |
| Q | 1.4e-12 | 3.5e-01 | 4.1e-12 |
| VP | 1.0e-12 | 3.2e-01 | 3.3e-12 |
| KTR | 3.6e-12 | 1.4e+00 | 2.5e-12 |
| NTR | 7.5e-12 | 1.6e+00 | 4.7e-12 |
| KA_LATE | 2.6e-12 | 1.9e-01 | 1.4e-11 |
| F_LATE | 1.9e-12 | 6.1e-01 | 3.2e-12 |
| D_LATE | 4.5e-12 | 3.8e-01 | 1.2e-11 |
| LAG_LATE | 2.6e-11 | 6.0e-01 | 4.3e-11 |
<!-- complex-sensitivities:end -->

The engine's own tests (`crates/mantra-engine/tests/mammillary_complex.rs`) add: a transit submodel
equals `transit_absorption_linear` at every order (fitted and fixed shape); a release equals a
zero-order depot fed by the equivalent lagged finite-duration dose; a complex dose equals its shares
run one mechanism at a time; second-order derivatives against central differences; the route form
scopes its bioavailability to the oral route; non-transit complex dosing carries across occasion
boundaries; and every refusal is named.

**Parameter recovery.** `validation/scripts/generate_mammillary_complex_population.py` simulates 40
subjects (three 100 mg doses, 25 samples each, log-normal IIV on CL, V and ktr, combined residual
error) with SciPy alone (`solve_ivp` with the transit input from `scipy.stats.gamma`). `mantra fit`
with the default `rtr` optimizer, from a start displaced on every parameter, recovers the truth; the
standard errors are the fit's own qualified uncertainty report. Every estimate lies within three
standard errors of the truth (asserted). The relative errors are reported, not bounded: the late
depot's absorption rate is the least informed (its SE is about 20% of the estimate), and its error is
within one SE.

<!-- complex-recovery:start -->
| parameter | truth | start | estimate | SE | error | error / SE |
|---|---:|---:|---:|---:|---:|---:|
| CL | 4 | 5 | 4.092 | 0.2 | +2.3% | +0.46 |
| V | 30 | 24 | 30.15 | 1.6 | +0.5% | +0.09 |
| Q | 6 | 4.5 | 6.698 | 0.5 | +11.6% | +1.39 |
| VP | 50 | 65 | 47.76 | 2.3 | -4.5% | -0.96 |
| KTR | 2.5 | 1.8 | 2.518 | 0.17 | +0.7% | +0.11 |
| NTR | 3.5 | 2.4 | 3.392 | 0.08 | -3.1% | -1.35 |
| KA_LATE | 0.6 | 0.9 | 0.7375 | 0.15 | +22.9% | +0.93 |
| F_LATE | 0.3 | 0.45 | 0.2879 | 0.016 | -4.0% | -0.75 |
| D_LATE | 3 | 2 | 3.156 | 0.32 | +5.2% | +0.49 |
| LAG_LATE | 4 | 3 | 4.07 | 0.17 | +1.7% | +0.41 |
<!-- complex-recovery:end -->

Two misspecified declarations fitted to the same data are the controls: (a) the transit share
replaced by first-order absorption, and (b) the late share entering its depot at once (no release).
Each converges, and each is worse than the complex model by far more than any parameter count could
account for (asserted at 20 objective units).

<!-- complex-controls:start -->
| model | objective | vs complex | iterations | converged |
|---|---:|---:|---:|---|
| complex (transit + released depot) | -559.75 | — | 44 | yes |
| control (a): first-order in place of transit | -72.31 | +487.44 | 102 | yes |
| control (b): late share enters its depot at once | -404.10 | +155.65 | 152 | yes |
<!-- complex-controls:end -->

![Complex administration: the two shares of one dose against both oracles, and the controls](assets/complex-administration.png)

Regenerated by `just validation` (the example, the generator, the three fits and
`validation/scripts/mammillary_complex_evidence.py`, which asserts every claim above and renders
these tables and the figure).

**Found along the way, and fixed.** A series-covariate breakpoint replaced the disposition without
folding an absorption history into the state, so a dose given before the breakpoint was read back
through the new disposition from its own dose time; it is now folded exactly as at an occasion
boundary (`an_absorption_history_crosses_a_series_covariate_breakpoint_like_depot_state`, against a
bolus depot at the same rate). And a zero-order depot infusion's static stop rebuilt the forcing
left by another, still running infusion as a constant, dropping its derivative through the depot's
fraction (`overlapping_zero_order_depot_infusions_keep_their_fraction_derivative`).

## Capability boundary (not validated here — explicit gaps)

- **More than 3 peripheral compartments on the analytical kernel**: mathematically impossible for a
  closed-form kernel (see above) — not a scope choice. Such a component executes on the
  matrix-exponential backend instead, validated in the next section. Depot compartments are not
  subject to this bound and never select that backend.
- **Near-degenerate or exactly repeated eigenvalues of the disposition block**: the Sylvester
  projector formula divides by `lambda_i - lambda_j`, and `quartic_roots`'s resolvent-root
  selection uses `DualNumber::max` (only mildly non-smooth exactly at a crossover) — neither is
  specially hardened for two peripheral rate constants that are very close to each other, and
  compilation does not switch backends for them (issue #92 leaves that to a separately declared
  backend policy). The checked-in fixtures use well-separated rate constants. A depot or
  absorption rate near `-lambda` for a central eigenvalue is a different case — a near-repeated
  eigenvalue of the system with the input as a state — and is measured below
  (`backend_near_resonance`): the analytical convolution keeps every order to within `1e-9` of the
  reference there since its series band was widened (issue #285).
- **Sensitivities across multiple dosing segments against an independent oracle**: the
  `mantra_reference::ode` sections above validate only the first segment per fixture, for the
  reason given under "Independent oracle". The jet reference of the next section
  (`backend_post_dose`) carries derivatives through the state across whole multi-dose
  trajectories, through the third order, on both backends at two peripherals and on the
  matrix-exponential backend at four and seven; the fourth order after the first segment rests on
  the forced-backend agreement and forward-mode AD's compositional exactness.
- **`dose_fraction` sensitivities against an independent oracle**: validated through the third
  order by the jet reference (`backend_post_dose`, two depots splitting each dose by fitted
  fractions, the fraction a reference coordinate), on the matrix-exponential backend; on the
  analytical backend by the forced-backend agreement through the fourth order.
- **Depot-to-depot chaining, Michaelis-Menten/zero-order elimination as closed-form kernels**:
  out of scope. Transit absorption is not depot chaining: it executes as a closed-form submodel
  (issue #171, above), on the analytical backend only (refused on the matrix-exponential one), and
  not under occasion- or period-level effects or across a series-covariate breakpoint, since a
  Gamma-density input has no state to carry. MM elimination is nonlinear (out of reach of this
  eigendecomposition-based kernel regardless — a separate structural component, if promoted).
  Within one dose, central-direct and depot dosing together is out of scope; a route set
  (`dosing: {mode: "routes"}`) gives an IV loading dose alongside an oral regimen per event.
