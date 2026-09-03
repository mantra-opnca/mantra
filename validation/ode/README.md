# `GenericOde` (diffsol) fixtures

Issue #29 wires diffsol's plain-Rust closure API (`rhs_sens_implicit`/`init_sens`/`bdf_sens`/
`solve_dense_sensitivities` — no DiffSL/LLVM) into `mantra-engine`'s event-propagation loop as a
second component executor (`mantra_engine::ode`), alongside the existing closed-form
one-compartment analytical kernel. Issue #4's spike (`validation/solver-spike/README.md`)
established the decision and evidence that diffsol reproduces an independent closed-form oracle
to within numerical noise across 19 fixtures; this directory is the production-integration
counterpart to that evidence, on the new `StructuralComponent::GenericOde` grammar path itself.

## Fixture

`fixtures/two_compartment_iv_bolus.model.json` + `.events.json`: a two-compartment IV-bolus model
expressed via `GenericOde` (`compartments: ["Central", "Peripheral"]`, coupled linear transfer
expressions referencing `Expression::State` for inter-compartment coupling), not a re-expression
of the existing one-compartment analytical fixture — this exercises inter-compartment `State`
references, which a single-compartment model never would. Kept linear (not the general nonlinear
RHS the grammar itself supports) because there is no independent nonlinear oracle yet; validating
a genuine nonlinear system is issue #31's job.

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

| t | state abs error | sensitivity max abs error |
|---:|---:|---:|
| 0.5 | 4.8e-9 | 2.3e-8 |
| 1 | 2.5e-8 | 1.1e-7 |
| 2 | 1.7e-7 | 7.0e-7 |
| 4 | 5.5e-8 | 1.5e-7 |
| 8 | 1.4e-7 | 1.1e-7 |
| 16 | 1.5e-9 | 1.2e-8 |

Errors land at 1e-7-1e-9 across every observation time, in line with the tolerances diffsol was
configured with (`rtol=1e-8`, `atol=1e-10` — see `ode::solve_ode_segment`) and consistent with the
convergence behavior the solver spike documented across its 19 fixtures.

## Unit-level AD/wiring checks

`crates/mantra-engine/src/ode.rs`'s own test module additionally checks, independently of this
report:
- Bolus-only state and sensitivities against the scalar closed form `Dose * exp(-(CL/V)*t)` and
  its exact log(CL) derivative, cross-checked against a central finite difference over a full
  re-simulation (exercising `rhs`/`init` and `jac`/`sens` respectively).
- Multi-segment infusion start/stop chaining against the closed-form infusion/decay formulas.
- `OralDose` is rejected for `GenericOde` components (no builtin administration route).
- `evaluate_subject_conditional_mode` requires `EtaOptimizerMode::FisherScoring` and rejects
  `DampedNewton`; `mantra_engine::evaluate_subject`/`evaluate_population` (the `LaplaceContinuous`
  objective) reject `GenericOde` kernels outright under either mode — see the capability boundary
  documented in `mantra_engine::ode`'s module doc and `docs/architecture.md`.

## Capability boundary (not validated here — explicit gaps)

- Second-order (Hessian) eta-sensitivity for `DampedNewton` mode and the `LaplaceContinuous`
  population objective's post-convergence log-determinant term: diffsol's public API gives
  first-order forward sensitivities only. Tracked as issue #30.
- A genuine nonlinear-RHS fixture (e.g. TMDD-like saturable elimination): no independent oracle
  exists for a nonlinear system without importing a second numerical solver as "ground truth,"
  which would undermine the independent-oracle discipline this directory is built on. Tracked as
  issue #31.
