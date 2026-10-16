# `GenericOde` (diffsol) fixtures

Issue #29 wires diffsol's plain-Rust closure API (`rhs_sens_implicit`/`init_sens`/`bdf_sens`/
`solve_dense_sensitivities` — no DiffSL/LLVM) into `mantra-engine`'s event-propagation loop as a
second component executor (`mantra_engine::ode`), alongside the existing closed-form
one-compartment analytical kernel. Issue #4's spike (`validation/solver-spike/README.md`)
established the decision and evidence that diffsol reproduces an independent closed-form oracle
to within numerical noise across its fixtures; this directory is the production-integration
counterpart to that evidence, on the new `StructuralComponent::GenericOde` grammar path itself.

## Fixture

`fixtures/two_compartment_iv_bolus.model.json` + `.events.json`: a two-compartment IV-bolus model
expressed via `GenericOde` (`compartments: ["Central", "Peripheral"]`, coupled linear transfer
expressions referencing `Expression::State` for inter-compartment coupling), not a re-expression
of the existing one-compartment analytical fixture — this exercises inter-compartment `State`
references, which a single-compartment model never would. Kept linear (not the general nonlinear
RHS the grammar itself supports) since no independent nonlinear oracle existed yet at the time;
see "Nonlinear GenericOde fixture (Michaelis-Menten elimination)" below for issue #31's fixture,
which validates the genuinely nonlinear case.

## Independent oracle

`crates/mantra-reference/src/ode.rs`'s `expm`/`linear_ode_state_and_sensitivity` is a permanent,
checked-in port of the solver spike's deterministic matrix-exponential approach
(scaling-and-squaring plus a fixed-order Taylor sum — never an adaptive/error-controlled step).
The oracle's system matrix `A(p)`/`dA/dp` for this fixture is hand-derived directly in
`crates/mantra-engine/examples/ode_independent_oracle_validation.rs` from the fixture's own known
two-compartment structure — never from the compiled model's `Expression` tree, which would
defeat the independence this validation is for. Production (diffsol's adaptive BDF stepper, via
`mantra_engine::simulate_subject_with_sensitivities`) and the oracle (a closed-form linear-algebra
evaluation) share no algorithm, per AGENTS.md.

## State + first-order sensitivity comparison

`validation/ode/reports/two_compartment_iv_bolus.json` (regenerate with
`cargo run --release -p mantra-engine --example ode_independent_oracle_validation`, wired into
`just validation`) compares production against the oracle at every observation time, for both the
`Central`-compartment state and its first-order forward sensitivities in `[fixed_log(CL, V1, Q,
V2); eta_CL]` coordinates (`dy/d(log CL) = dy/dCL_i * CL_i` — the log-positive chart's chain rule,
the same identity `ode::seed_fixed_and_random` uses in production):

<!-- linear-first-order:start -->
| t | state abs error | sensitivity max abs error |
|---:|---:|---:|
| 0.5 | 1.3e-8 | 6.4e-8 |
| 1 | 8.1e-8 | 3.7e-7 |
| 2 | 2.9e-7 | 1.2e-6 |
| 4 | 2.5e-7 | 7.3e-7 |
| 8 | 2.6e-7 | 2.2e-7 |
| 16 | 1.4e-8 | 9.9e-8 |

Across the observation times the errors range over: state 1.3e-8 to 2.9e-7; sensitivity 6.4e-8 to 1.2e-6.
<!-- linear-first-order:end -->

The solve runs at the tolerances diffsol is configured with (`rtol=1e-8`, `atol=1e-10` — see
`ode::solve_ode_segment`); the solver spike's own convergence evidence is in
[`validation/solver-spike/README.md`](../solver-spike/README.md).

## Joint second-order (Hessian) sensitivity comparison

`validation/ode/reports/two_compartment_iv_bolus_second_order.json` (regenerate with
`cargo run --release -p mantra-engine --example ode_second_order_independent_oracle_validation`,
wired into `just validation`) compares production
(`mantra_engine::simulate_subject_with_joint_second_order_sensitivities`, the forward-over-forward
augmented-diffsol solve issue #30 milestone 2 adds) against
`mantra_reference::ode::linear_ode_state_and_second_order_sensitivity` — the same
matrix-exponential oracle extended to second order via one further block-augmented `expm` call
(see that function's doc comment) — at every observation time, for the joint `[log CL, log V1, log
Q, log V2, eta_CL]` gradient and Hessian:

<!-- linear-second-order:start -->
| t | gradient max abs error | Hessian max abs error |
|---:|---:|---:|
| 0.5 | 7.1e-10 | 2.3e-9 |
| 1 | 1.1e-8 | 4.1e-8 |
| 2 | 1.2e-9 | 6.3e-9 |
| 4 | 1.9e-8 | 1.8e-8 |
| 8 | 1.9e-9 | 4.9e-9 |
| 16 | 3.4e-9 | 9.1e-9 |

Across the observation times the errors range over: gradient 7.1e-10 to 1.9e-8; Hessian 2.3e-9 to 4.1e-8.
<!-- linear-second-order:end -->

The comparison is evaluated at a nontrivial `eta = 0.15` (not `eta = 0`) so every Hessian entry —
including the `eta`-direction ones — is genuinely exercised. The oracle composes its second partials of `A(CL_i, V1_i, Q_i, V2_i)`
into the joint coordinate via the same log-positive-chart identity `joint_second_order_individual_values`
uses for individual parameters, applied one level up to the ODE state `y` itself — `log CL` and
`eta_CL` form one "cluster" (`CL_i = CL * exp(eta_CL)` is an exponential fixed point under
differentiation in either generating direction, exactly, at any point), while `log V1`, `log Q`,
`log V2` are each their own singleton cluster; see the example's module doc for the full derivation.

## Joint third-/fourth-order sensitivity comparison

`validation/ode/reports/two_compartment_iv_bolus_higher_order.json` (regenerate with
`cargo run --release -p mantra-engine --example ode_higher_order_independent_oracle_validation`,
wired into `just validation`) compares production
(`mantra_engine::simulate_subject_with_joint_higher_order_sensitivities`, issue #30 milestone 3)
against `mantra_reference::ode::linear_ode_state_and_higher_order_sensitivity` — the matrix-
exponential oracle generalized to *arbitrary* order via the standard multivariate Leibniz
product-rule expansion, rather than a hand-extended block construction (see that function's doc
comment; cross-checked internally against the independently hand-derived second-order function
before being trusted for orders 3/4 —
`higher_order_sensitivity_agrees_with_independently_implemented_second_order_function` in
`crates/mantra-reference/src/ode.rs`) — at every observation time, over every third-/fourth-order
mixed partial of the joint `[log CL, log V1, log Q, log V2, eta_CL]` coordinate:

<!-- linear-higher-order:start -->
| t | d3 max abs error | d4 max abs error |
|---:|---:|---:|
| 0.5 | 2.7e-7 | 1.4e-6 |
| 1 | 9.5e-7 | 4.3e-6 |
| 2 | 1.6e-6 | 5.3e-6 |
| 4 | 3.9e-7 | 5.9e-6 |
| 8 | 1.0e-6 | 5.1e-6 |
| 16 | 1.1e-7 | 1.5e-6 |

Across the observation times the errors range over: d3 1.1e-7 to 1.6e-6; d4 1.4e-6 to 5.9e-6.
<!-- linear-higher-order:end -->

The oracle derives
`A`'s joint-coordinate partial derivatives *directly* (not via a separate natural-parameter layer
composed with a chart-conversion step, the way the second-order example does): re-expressing each
of `A`'s monomial terms as a pure exponential of a linear functional of the joint coordinate makes
every mixed partial a simple product of rates — see the example's module doc for the full
derivation. On the production side, the augmented diffsol state and `HigherOrderDual` now share
canonical (non-decreasing) multi-indices for third-/fourth-order mixed partials. Dense packing at
this fixture's joint dimension (5) made the augmented d0-d4 state 781 entries per compartment and
the diffsol solve did not finish in five minutes; the derivative-only order-3/order-4 portion is
126 symmetric entries, and the equivalent packed solve finishes in low single-digit seconds — see
`ode.rs`'s module doc for the full rationale.

## Nonlinear GenericOde fixture (Michaelis-Menten elimination)

Every fixture above is linear (`dy/dt = A(p)*y` for a parameter-dependent but state-independent
`A`), checked against `mantra-reference::ode`'s matrix-exponential oracle — which is itself
linear-only by construction and so cannot validate the grammar's actual nonlinear capability
(`Expression::Divide` with a `State`-dependent denominator, n-ary `Expression::Multiply` over
`State` references). Issue #31 closes this, the last open capability gap for `generic_ode`.

### Fixture

`fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` + `.events.json`: a single-
compartment IV-bolus model with Michaelis-Menten (saturable) elimination,
`dCentral/dt = -Vmax_i*Central/(Km_i+Central)` — a genuinely nonlinear RHS (the denominator
references `State::Central` directly), with `Dose = 100 mg` chosen comparable to `Km = 80 mg` so
the fixture is exercised well inside the nonlinear (mixed-order) regime rather than degenerating
to near-zero-order or near-first-order kinetics at either extreme. `Vmax_i = Vmax*exp(eta_Vmax)`
carries the fixture's one random effect; `Km_i = Km` has none.

### Independent oracle

`crates/mantra-reference/src/nonlinear_ode.rs` is a permanent, checked-in closed-form oracle
**unrelated** to `mantra-reference::ode`'s matrix-exponential approach — Michaelis-Menten
elimination has an *exact* solution via the Lambert W function: separating variables and
integrating `dA/dt = -Vmax*A/(Km+A)` gives `Km*ln(A/A0) + (A-A0) = -Vmax*t`; substituting
`x = A/Km` turns this into `x*e^x = z`, i.e. `A(t) = Km*W0(z)` for
`z = (A0/Km)*exp((A0-Vmax*t)/Km)`. `W0` (the principal branch) is evaluated by **Halley's method**
on the root-finding problem `w*e^w - z = 0` — a scalar transcendental root-find, algorithmically
unrelated to diffsol's adaptive multistep BDF stepper, in the same spirit `mantra-reference::ode`'s
scaling-and-squaring `expm` was accepted as independent of diffsol in
`validation/solver-spike/README.md`. First- and second-order parameter sensitivities are obtained
by chain-ruling the standard (independently re-derived, not merely quoted — see that module's own
tests) Lambert-W derivative identities `dW/dz = W/(z(1+W))` and
`d²W/dz² = -W²(W+2)/(z²(1+W)³)` through `z(Vmax, Km, t)`.

### State + first-order sensitivity comparison

`validation/ode/reports/one_compartment_michaelis_menten.json` (regenerate with
`cargo run --release -p mantra-engine --example ode_nonlinear_independent_oracle_validation`, wired
into `just validation`) compares production (diffsol-backed, via
`mantra_engine::simulate_subject_with_sensitivities`) against the oracle at every observation time,
for the `Central`-compartment state and its first-order forward sensitivities in
`[fixed_log(Vmax, Km); eta_Vmax]` coordinates:

<!-- mm-first-order:start -->
| t | state abs error | sensitivity max abs error |
|---:|---:|---:|
| 0.5 | 2.1e-10 | 1.9e-9 |
| 1 | 1.2e-8 | 7.3e-8 |
| 2 | 7.5e-8 | 5.0e-7 |
| 4 | 2.5e-7 | 2.8e-6 |
| 8 | 4.7e-8 | 1.2e-6 |
| 12 | 5.4e-8 | 4.1e-7 |

Across the observation times the errors range over: state 2.1e-10 to 2.5e-7; sensitivity 1.9e-9 to 2.8e-6.
<!-- mm-first-order:end -->

The production forward-sensitivity solve agrees with the closed form to solver tolerance for a
genuinely state-dependent RHS, not just a state-independent one.

### Joint second-order (Hessian) sensitivity comparison

`validation/ode/reports/one_compartment_michaelis_menten_second_order.json` (regenerate with
`cargo run --release -p mantra-engine --example
ode_nonlinear_second_order_independent_oracle_validation`, wired into `just validation`) compares
production (`mantra_engine::simulate_subject_with_joint_second_order_sensitivities`) against
`mantra_reference::nonlinear_ode::michaelis_menten_state_and_second_order_sensitivity` at every
observation time, for the joint `[log Vmax, log Km, eta_Vmax]` gradient and Hessian, evaluated at a
nontrivial `eta = 0.15` so every Hessian entry — including the `eta`-direction ones — is genuinely
exercised:

<!-- mm-second-order:start -->
| t | gradient max abs error | Hessian max abs error |
|---:|---:|---:|
| 0.5 | 1.6e-8 | 8.6e-8 |
| 1 | 3.4e-8 | 1.8e-7 |
| 2 | 1.6e-8 | 7.3e-8 |
| 4 | 2.7e-9 | 1.4e-8 |
| 8 | 3.2e-8 | 6.3e-8 |
| 12 | 3.1e-9 | 2.0e-8 |

Across the observation times the errors range over: gradient 2.7e-9 to 3.4e-8; Hessian 1.4e-8 to 1.8e-7.
<!-- mm-second-order:end -->

The oracle composes its raw `[Vmax, Km]`-indexed sensitivities into the joint coordinate via the
same same-cluster/cross-cluster identities the linear fixture's second-order example uses
(`Vmax` and `eta_Vmax` share a cluster since `Vmax_i = Vmax*exp(eta_Vmax)`; `Km` is a singleton
cluster) — see `ode_nonlinear_second_order_independent_oracle_validation.rs`'s module doc for the
full derivation.

### Scope limit: no third-/fourth-order validation against this oracle

Unlike the linear fixture, **third-/fourth-order sensitivities are not validated against this
nonlinear oracle**, and this is a deliberate, documented stopping point, not a silent omission. The
linear fixture's higher-order oracle (`linear_ode_state_and_higher_order_sensitivity`) exploits
that every entry of its system matrix `A(p)` is a pure monomial in the natural parameters, so `A`
becomes a pure exponential of a *linear* functional of the joint log/eta coordinate —
differentiating an exponential in a linear direction is just repeated multiplication by a fixed
rate vector, at any order, for free. Here, `log z = log(A0) - log(Km) + (A0-Vmax*t)/Km` is **not**
linear in `log Km` (the `1/Km` factor breaks it), so that shortcut does not transfer: a third-/
fourth-order oracle would need a fresh, undesigned multivariate Faà-di-Bruno expansion of
`Km*W(z(θ))` composed with nested `W'''`/`W''''` closed forms, by hand. This is judged out of scope
for issue #31.

This does not block anything in production: `EtaOptimizerMode::DampedNewton` (issue #30's actual
consumer of Hessian-order eta-sensitivity) only needs the second-order (Hessian) eta-sensitivity
validated above; `GenericOde`'s third-/fourth-order code paths already have generic correctness
coverage via `crates/mantra-engine/src/ode.rs`'s own
`generic_ode_joint_higher_order_dual_matches_analytical_kernel_at_fixed_point`-style unit tests
(cross-checked against the linear analytical kernel at a fixed point), just not against a
genuinely nonlinear independent closed form.

## Unit-level AD/wiring checks

`crates/mantra-engine/src/ode.rs`'s own test module additionally checks, independently of this
report:
- Bolus-only state and sensitivities against the scalar closed form `Dose * exp(-(CL/V)*t)` and
  its exact log(CL) derivative, cross-checked against a central finite difference over a full
  re-simulation (exercising `rhs`/`init` and `jac`/`sens` respectively).
- Multi-segment infusion start/stop chaining against the closed-form infusion/decay formulas.
- `OralDose` is rejected for `GenericOde` components (no builtin administration route).
- `EtaOptimizerMode::DampedNewton` (eta-only second-order Hessian, issue #30) against a hand-derived
  closed-form eta-Hessian and a finite-difference cross-check
  (`generic_ode_eta_hessian_matches_closed_form_and_finite_difference`), and against the
  already-independent closed-form `OneCompartmentLinear` kernel's own `SecondOrderDual` propagation
  at a fixed eta, scaled for the two kernels' differing prediction conventions
  (`PredictionSource::Compartment` gives raw amount; `PredictionSource::CentralConcentration`
  divides by volume) — `generic_ode_eta_hessian_matches_analytical_kernel_at_fixed_eta`.
  `mantra_engine::evaluate_subject`/`evaluate_population` (the `LaplaceContinuous` objective) now
  support `GenericOde` kernels under both `EtaOptimizerMode`s — the sole conditional-mode fitting
  path for `GenericOde` since issue #35 removed the `ode` module's own duplicate.
- The joint `[fixed_log; eta]` second-order gradient/Hessian, similarly cross-checked against the
  analytical kernel at a fixed point on the `[CL; eta]` sub-block (the sub-block unaffected by the
  two kernels' differing volume-dependent endpoint conventions —
  `generic_ode_joint_second_order_hessian_matches_analytical_kernel_at_fixed_point`), and the joint
  `HigherOrderDual` (third-/fourth-order) sibling of that same check
  (`generic_ode_joint_higher_order_dual_matches_analytical_kernel_at_fixed_point`).
- End-to-end via `mantra_information::subject_implicit_function_theorem_closure` *and*
  `subject_laplace_implicit_function_theorem_closure` now succeeding for a `GenericOde`-backed
  population (`subject_implicit_function_theorem_closure_supports_generic_ode` in
  `crates/mantra-information/src/lib.rs`), and via `mantra-fit`'s `fit_euclidean` now converging on
  a `GenericOde`-backed population (`fit_euclidean_supports_generic_ode_population` in
  `crates/mantra-fit/src/lib.rs`).

## Capability boundary (not validated here — explicit gaps)

- Third-/fourth-order sensitivities against a genuinely nonlinear closed-form oracle: see the
  Michaelis-Menten section's "Scope limit" above — the linear fixture's monomial/pure-exponential
  higher-order trick does not transfer to the Lambert-W closed form, and a fresh multivariate
  Faà-di-Bruno expansion was judged out of scope for issue #31. `GenericOde`'s third-/fourth-order
  code paths remain covered against the linear analytical kernel at a fixed point
  (`crates/mantra-engine/src/ode.rs`'s own unit tests), just not against an independent nonlinear
  oracle at those orders.

Issue #31's own gap — a genuine nonlinear-RHS fixture with its own independent oracle — is closed
by the Michaelis-Menten section above (state, first-, and second-order sensitivities).
